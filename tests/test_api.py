"""The shared entry point synthesise(data, rules, mode, n, seed) -> (synthetic_df, report)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthpop_constraints import RuleSet
from synthpop_constraints.api import (
    SynthesisInputError,
    available_modes,
    evaluate,
    load_rules,
    register_mode,
    synthesise,
)

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "examples" / "students" / "rules.toml"
sys.path.insert(0, str(ROOT / "examples" / "students"))
from make_data import make_pupils  # noqa: E402


@pytest.fixture(scope="module")
def pupils() -> pd.DataFrame:
    return make_pupils(n=600, seed=3)


def test_fast_mode_follows_every_rule_and_reports(pupils):
    syn, report = synthesise(pupils, RULES, mode="fast", n=800, seed=5)
    assert syn.shape == (800, len(pupils.columns)) and list(syn.columns) == list(pupils.columns)
    assert report["mode"] == "fast" and report["rows"] == 800 and report["seed"] == 5
    assert report["rows_with_violation"] == 0
    assert all(r["violations"] == 0 for r in report["violations"])
    assert {r["rule"] for r in report["violations"]} == {c.id for c in RuleSet.from_file(RULES).constraints}
    assert report["quality"]["pairs"] > 0 and report["quality"]["mean"] >= 0
    assert report["details"]["enforcement"]  # what the rule-aware columns did
    json.dumps(report)  # the report is JSON-serialisable as is


def test_same_seed_same_data_and_default_n(pupils):
    a, _ = synthesise(pupils, RULES, seed=11)
    b, _ = synthesise(pupils, RULES, seed=11)
    assert len(a) == len(pupils)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("form", ["path", "str_path", "toml_text", "dict", "ruleset"])
def test_rules_can_be_given_in_any_form(form):
    text = RULES.read_text()
    import tomllib

    given = {"path": RULES, "str_path": str(RULES), "toml_text": text, "dict": tomllib.loads(text),
             "ruleset": RuleSet.from_file(RULES)}[form]
    assert len(load_rules(given).constraints) == len(RuleSet.from_file(RULES).constraints)


def test_no_rules_is_plain_synthesis(pupils):
    syn, report = synthesise(pupils, None, n=200, seed=1)
    assert len(syn) == 200 and report["violations"] == [] and report["rows_with_violation"] == 0


@pytest.mark.parametrize("rules, n, mode, message", [
    ('[[rules]]\nid = "x"\nthen = "no_such_column > 1"', None, "fast", "not in the data: ['no_such_column']"),
    ('[[rules]\nid = "x"', None, "fast", "not valid TOML"),
    ('[[rules]]\nid = "x"\nthen = "age >"', None, "fast", "invalid rule"),
    (RULES, None, "warp_speed", "unknown mode 'warp_speed'"),
    (RULES, 0, "fast", "n must be a positive whole number"),
    (RULES, 2.5, "fast", "n must be a positive whole number"),
    (ROOT / "nope.toml", None, "fast", "rule file not found"),
])
def test_clear_errors(pupils, rules, n, mode, message):
    with pytest.raises(SynthesisInputError, match=None) as exc:
        synthesise(pupils, rules, mode=mode, n=n)
    assert message in str(exc.value)


def test_bad_data_gives_clear_errors():
    with pytest.raises(SynthesisInputError, match="DataFrame"):
        synthesise([[1, 2]], None)
    with pytest.raises(SynthesisInputError, match="empty"):
        synthesise(pd.DataFrame(), None)
    with pytest.raises(SynthesisInputError, match="at least 10"):
        synthesise(pd.DataFrame({"a": [1, 2], "b": [3, 4]}), None)


def test_a_registered_mode_is_available_and_gets_the_same_report(pupils):
    from synthpop_constraints import api

    calls = []

    def other_mode(data, rules, n, seed):
        calls.append((n, seed))
        return api._fast(data, rules, n, seed)[0], {"note": "test mode"}

    register_mode("test_other", other_mode, description="for tests")
    try:
        assert list(available_modes())[0] == "fast"  # the default stays first
        assert available_modes()["test_other"].label == "Test other"
        _, report = synthesise(pupils, RULES, mode="test_other", n=50, seed=2)
        assert calls[0] == (50, 2) and report["mode"] == "test_other" and report["details"] == {"note": "test mode"}
        assert report["rows_with_violation"] == 0
    finally:
        api._MODES.pop("test_other", None)


def test_no_mode_returns_an_exact_copy_of_a_real_record(pupils):
    from synthpop_constraints.privacy import copy_mask

    coarse = pupils.iloc[:, :4]            # few columns: the engine reproduces many real rows
    syn, report = synthesise(coarse, None, mode="fast", n=600, seed=3)
    assert len(syn) == 600 and not copy_mask(syn, coarse).any()
    p = report["privacy"]
    assert p["exact_copies"] == 0 and p["exact_copies_removed"] > 0 and p["replacement_rounds"] >= 1
    assert {"near_copies", "near_copy_percentage", "dcr_p05", "dcr_median", "measured_rows"} <= set(p)
    again, _ = synthesise(coarse, None, mode="fast", n=600, seed=3)
    pd.testing.assert_frame_equal(syn, again)                      # still reproducible


def test_a_mode_that_only_copies_is_refused(pupils):
    from synthpop_constraints import api

    register_mode("test_copy", lambda data, rules, n, seed: (data.sample(n, replace=True, random_state=seed), {}))
    try:
        with pytest.raises(SynthesisInputError, match="copies of a real record"):
            synthesise(pupils, RULES, mode="test_copy", n=50, seed=2)
    finally:
        api._MODES.pop("test_copy", None)


# --- derived columns, impossible rules (review findings) ---------------------------------------------

def _margin_data(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5000, n)
    x = y + rng.integers(0, 4000, n)
    return pd.DataFrame({"x": x, "y": y, "g": rng.choice(list("abc"), n), "w": rng.normal(size=n), "margin": x - y})


MARGIN_RULES = {"rules": [{"id": "pos", "then": "margin >= 0"}],
                "derive": [{"column": "margin", "expression": "x - y"}]}


@pytest.mark.parametrize("mode", ["fast", "balanced"])
@pytest.mark.parametrize("target", [None, "margin"])
def test_a_rule_on_a_derived_column_never_overwrites_the_computed_value(mode, target):
    data = _margin_data()
    spec = {**MARGIN_RULES, "rules": [{**MARGIN_RULES["rules"][0], **({"target": target} if target else {})}]}
    syn, report = synthesise(data, spec, mode=mode, n=1000, seed=1)
    assert (syn["margin"] == syn["x"] - syn["y"]).all()      # the formula holds ...
    assert (syn["margin"] >= 0).all()                        # ... and so does the rule about its result
    assert report["rows_with_violation"] == 0
    assert report["derivations"] == [{"column": "margin", "expression": "x - y", "description": "",
                                      "mismatches": 0, "percentage": 0.0}]
    at = report["details"]["constraints_at"]
    assert "margin" not in at and at in ({"x": ["pos"]}, {"y": ["pos"]})   # enforced on an input, not on the result


def test_the_final_check_verifies_derived_columns():
    data = _margin_data()
    rules = load_rules(MARGIN_RULES)
    wrong = data.copy()
    wrong.loc[:9, "margin"] += 1          # still >= 0: only the formula is broken
    report = evaluate(data, wrong, rules)
    assert report["violations"][0]["violations"] == 0
    assert report["derivations"][0]["mismatches"] == 10 and report["rows_with_violation"] == 10
    assert evaluate(data, data, rules)["rows_with_violation"] == 0


@pytest.mark.parametrize("mode", ["fast", "balanced"])
def test_no_mode_returns_rows_that_break_an_impossible_rule(mode):
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"a": rng.integers(0, 10, 300), "b": rng.choice(list("uv"), 300),
                         "c": rng.normal(size=300)})
    with pytest.raises(SynthesisInputError, match="no data was generated"):
        synthesise(data, {"rules": [{"id": "impossible", "then": "a > 100"}]}, mode=mode, n=100, seed=1)
