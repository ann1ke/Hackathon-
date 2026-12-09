"""Behaviour of the rule-aware synthesis methods inside a real synthpop-py Synthesiser.

The data here is small and artificial, generated in the test with a fixed seed.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from synthpop import Synthesiser
from synthpop.methods import CartMethod, SampleMethod

from synthpop_constraints import (
    ConstrainedMethod,
    DerivedMethod,
    InfeasibleRowsError,
    RuleSet,
    RuleWarning,
    constrained_synthesiser,
    enforcement_report,
)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 400
    kind = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    start = rng.integers(0, 100, size=n).astype(float)
    end = start + rng.integers(0, 50, size=n)
    end[rng.random(n) < 0.2] = np.nan
    level = np.where(kind == "A", rng.integers(1, 4, n), rng.integers(1, 7, n)).astype(float)
    flag = np.where((kind == "C") & (rng.random(n) < 0.5), "special", rng.choice(["x", "y"], size=n))
    return pd.DataFrame({
        "kind": pd.Series(kind, dtype="str"),
        "start": start,
        "end": end,
        "level": level,
        "flag": pd.Series(flag, dtype="str"),
    })


RULES = {
    "rules": [
        {"id": "order", "if": "notna(end)", "then": "end >= start", "target": "end"},
        {"id": "level", "if": "kind == 'A'", "then": "level <= 3", "target": "level"},
        {"id": "flag", "if": "flag == 'special'", "then": "kind == 'C'", "target": "flag"},
    ],
    "derive": [],
}


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def test_original_data_follows_the_rules(data):
    assert not RuleSet.from_dict(RULES).violations(data).any().any()


def test_unconstrained_cart_violates_but_constrained_does_not(data):
    rules = RuleSet.from_dict(RULES)
    plain = _quiet(lambda: Synthesiser(random_seed=1).fit(data).generate(5000))
    assert rules.violations(plain).any(axis=1).sum() > 0  # the problem exists

    synth = constrained_synthesiser(rules, data, random_seed=1)
    syn = _quiet(lambda: synth.fit(data).generate(5000))
    assert not rules.violations(syn).any().any()
    assert list(syn.columns) == synth.column_order_
    report = enforcement_report(synth)
    assert set(report["column"]) == {"end", "level", "flag"}
    assert report["infeasible"].sum() == 0
    assert (report["fixed_by_resampling"] + report["fixed_by_fallback"] == report["invalid_first_draw"]).all()


def test_dtypes_and_missing_values_are_preserved(data):
    synth = constrained_synthesiser(RuleSet.from_dict(RULES), data, random_seed=3)
    syn = _quiet(lambda: synth.fit(data).generate(3000))
    for col in data.columns:
        assert syn[col].dtype == data[col].dtype, col
    assert 0.1 < syn["end"].isna().mean() < 0.3  # missingness is still learned
    assert set(syn["kind"].dropna()) <= set(data["kind"])


def test_reproducible_with_seed(data):
    rules = RuleSet.from_dict(RULES)

    def run(seed):
        return _quiet(lambda: constrained_synthesiser(rules, data, random_seed=seed).fit(data).generate(2000))

    pd.testing.assert_frame_equal(run(5), run(5))
    assert not run(5).equals(run(6))


def test_works_with_other_base_methods(data):
    rules = RuleSet.from_dict(RULES)
    synth = constrained_synthesiser(rules, data, random_seed=2, default_syn_method=SampleMethod())
    syn = _quiet(lambda: synth.fit(data).generate(2000))
    assert not rules.violations(syn).any().any()


def test_fallback_when_resampling_cannot_fix(data):
    # SampleMethod ignores predictors; with 0 redraws everything falls to the fallback
    rules = RuleSet.from_dict(RULES)
    synth = constrained_synthesiser(rules, data, random_seed=2, default_syn_method=SampleMethod(), max_attempts=0)
    syn = _quiet(lambda: synth.fit(data).generate(2000))
    assert not rules.violations(syn).any().any()
    report = enforcement_report(synth)
    assert report["fixed_by_resampling"].sum() == 0 and report["fixed_by_fallback"].sum() > 0


def test_infeasible_rows_are_reported_never_hidden(data):
    # 'level' must exceed 10 for kind A, but no observed level does: infeasible
    rules = RuleSet.from_dict({"rules": [{"id": "impossible", "if": "kind == 'A'", "then": "level > 10",
                                          "target": "level"}]})
    with pytest.warns(RuleWarning):  # the original data already violates it
        synth = constrained_synthesiser(rules, data, random_seed=1).fit(data)
    with pytest.warns(RuleWarning, match="no valid value"):
        syn = synth.generate(1000)
    report = enforcement_report(synth)
    n_bad = int(rules.violations(syn).any(axis=1).sum())
    assert n_bad > 0 and report.loc[0, "infeasible"] == n_bad

    strict = constrained_synthesiser(rules, data, random_seed=1, on_infeasible="raise")
    _quiet(lambda: strict.fit(data))
    with pytest.raises(InfeasibleRowsError):
        strict.generate(1000)


def test_wrong_column_order_is_refused(data):
    method = ConstrainedMethod(RuleSet.from_dict(RULES).constraints[:1])
    with pytest.raises(ValueError, match="not synthesised before"):
        Synthesiser(column_order=["end", "start", "kind", "level", "flag"],
                     special_syn_method={"end": method}).fit(data)


def test_rule_features_are_added_only_when_informative(data):
    rules = RuleSet.from_dict(RULES)
    m = _quiet(lambda: ConstrainedMethod([rules.constraints[2]]).fit(data[["kind"]], data["flag"]))
    assert m.rule_feature_values_ == ["special"]
    m = _quiet(lambda: ConstrainedMethod([rules.constraints[2]], rule_features=False).fit(data[["kind"]],
                                                                                          data["flag"]))
    assert m.rule_feature_values_ == []


def test_clone_keeps_configuration():
    rules = RuleSet.from_dict(RULES)
    m = ConstrainedMethod(rules.constraints, base_method=CartMethod(), max_attempts=7)
    c = clone(m)
    assert c.max_attempts == 7 and c.constraints[0].id == "order" and c.constraints is not m.constraints


class TestDerivedMethod:
    def test_propagate(self, data):
        rules = RuleSet.from_dict({"derive": [{"column": "level", "expression": "end - start"}]})
        syn = _quiet(lambda: constrained_synthesiser(rules, data, random_seed=1).fit(data).generate(1000))
        expected = syn["end"] - syn["start"]
        pd.testing.assert_series_equal(syn["level"], expected, check_names=False)

    def test_model_missingness(self, data):
        d = data.assign(gap=lambda f: (f["end"] - f["start"]).where(f["kind"] != "B"))
        rules = RuleSet.from_dict({"derive": [{"column": "gap", "expression": "end - start", "missing": "model"}]})
        syn = _quiet(lambda: constrained_synthesiser(rules, d, random_seed=1).fit(d).generate(3000))
        present = syn["gap"].notna()
        assert (syn.loc[present, "gap"] == (syn["end"] - syn["start"])[present]).all()
        assert syn.loc[syn["kind"] == "B", "gap"].isna().mean() > 0.9  # learned: B has no gap

    def test_warns_when_derivation_does_not_match_original(self, data):
        with pytest.warns(RuleWarning, match="differs"):
            DerivedMethod(RuleSet().expression("start + 1")).fit(data[["start"]], data["level"])
