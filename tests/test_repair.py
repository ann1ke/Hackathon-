"""Repair afterwards (synthpop_constraints.repair): the post-hoc approach used for comparison."""

import numpy as np
import pandas as pd
import pytest

from synthpop_constraints import RuleSet
from synthpop_constraints.repair import repair


@pytest.fixture()
def original():
    rng = np.random.default_rng(0)
    n = 300
    kind = rng.choice(["A", "B"], size=n)
    start = rng.integers(0, 100, size=n).astype(float)
    end = start + rng.integers(0, 50, size=n)
    end[rng.random(n) < 0.2] = np.nan
    level = np.where(kind == "A", rng.integers(1, 4, n), rng.integers(1, 7, n)).astype(float)
    return pd.DataFrame({"kind": pd.Series(kind, dtype="str"), "start": start, "end": end,
                         "level": level, "span": end - start})


RULES = {
    "rules": [
        {"id": "order", "if": "notna(end)", "then": "end >= start", "target": "end"},
        {"id": "level", "if": "kind == 'A'", "then": "level <= 3", "target": "level"},
    ],
    "derive": [{"column": "span", "expression": "end - start", "missing": "propagate"}],
}


def _broken(original):
    bad = original.copy()
    bad.loc[0:9, "end"] = bad.loc[0:9, "start"] - 5          # breaks "order"
    a = bad.index[bad["kind"] == "A"][:7]
    bad.loc[a, "level"] = 6.0                                   # breaks "level"
    bad.loc[20:24, "span"] = 999.0                              # wrong derived value
    return bad


def test_repair_removes_every_violation_and_counts_what_it_changed(original):
    rules = RuleSet.from_dict(RULES)
    assert not rules.violations(original).any().any()
    bad = _broken(original)
    assert rules.violations(bad).any(axis=1).sum() > 0

    fixed, report = repair(bad, original, rules, seed=1)

    assert not rules.violations(fixed).any().any()
    assert (fixed["span"].fillna(-1) == (fixed["end"] - fixed["start"]).fillna(-1)).all()
    assert report["columns"]["level"]["overwritten"] == 7
    assert report["columns"]["level"]["infeasible"] == 0
    assert report["derived"]["span"] >= 5
    # untouched rows keep their values; every change is reported
    assert report["rows_changed"] == int(((fixed != bad) & ~(fixed.isna() & bad.isna())).any(axis=1).sum())
    assert fixed.loc[100:].drop(columns="span").equals(bad.loc[100:].drop(columns="span"))


def test_repair_draws_only_observed_values_and_is_reproducible(original):
    rules = RuleSet.from_dict(RULES)
    bad = _broken(original)
    a, _ = repair(bad, original, rules, seed=7)
    b, _ = repair(bad, original, rules, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["level"].dropna()) <= set(original["level"].dropna())


def test_repair_counts_infeasible_rows_instead_of_hiding_them(original):
    rules = RuleSet.from_dict({"rules": [{"id": "level", "if": "kind == 'A'", "then": "level <= 3",
                                          "target": "level"}]})
    only_high = original.assign(level=6.0)                      # no observed value is valid
    bad = original.copy()
    bad.loc[bad["kind"] == "A", "level"] = 6.0
    fixed, report = repair(bad, only_high, rules, seed=1)
    n_a = int((bad["kind"] == "A").sum())
    assert report["columns"]["level"]["infeasible"] == n_a
    assert int(rules.violations(fixed).any(axis=1).sum()) == n_a
