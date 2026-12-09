import json

import numpy as np
import pandas as pd
import pytest

from synthpop_constraints import OrderingError, RuleSet, plan_column_order, synthesis_plan
from synthpop_constraints.ordering import enforcement_column

SPEC = {
    "aliases": {"t": "type", "y": "year"},
    "tables": {"max_year": {"A": 4, "B": 6}},
    "rules": [
        {"id": "r1", "if": "notna(t)", "then": "y <= max_year[t]", "target": "y", "description": "max year"},
        {"id": "r2", "then": "start <= end"},
    ],
    "derive": [{"column": "duration", "expression": "end - start"}],
}


def test_from_dict_and_check():
    rules = RuleSet.from_dict(SPEC)
    assert [c.id for c in rules.constraints] == ["r1", "r2"]
    assert rules.constraints[0].target == "year"  # alias resolved
    df = pd.DataFrame({"type": ["A", "B", None], "year": [5, 6, 9], "start": [1, 3, 2], "end": [2, 2, np.nan],
                       "duration": [1, -1, np.nan]})
    v = rules.violations(df)
    assert v["r1"].tolist() == [True, False, False]
    assert v["r2"].tolist() == [False, True, True]  # missing end: requirement not met
    report = rules.check(df)
    assert report.set_index("rule")["violations"].to_dict() == {"r1": 1, "r2": 2}


def test_from_files(tmp_path):
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(SPEC))
    assert len(RuleSet.from_file(path).constraints) == 2
    toml = tmp_path / "rules.toml"
    toml.write_text('[[rules]]\nid = "a"\nthen = "x > 0"\n')
    assert RuleSet.from_file(toml).constraints[0].id == "a"
    with pytest.raises(ValueError, match="unsupported"):
        RuleSet.from_file(tmp_path / "rules.yaml")


@pytest.mark.parametrize("spec, message", [
    ({"rules": [{"id": "a"}]}, "'then' is required"),
    ({"rules": [{"then": "x > 0", "when": "y"}]}, "unknown keys"),
    ({"rule": []}, "unknown keys"),
    ({"rules": [{"id": "a", "then": "x > 0"}, {"id": "a", "then": "x > 1"}]}, "duplicate"),
    ({"rules": [{"id": "a", "then": "x > 0", "target": "z"}]}, "not one of its columns"),
    ({"derive": [{"column": "x", "expression": "x + 1"}]}, "itself"),
    ({"derive": [{"column": "x", "expression": "y", "missing": "drop"}]}, "missing"),
])
def test_invalid_specs(spec, message):
    with pytest.raises(ValueError, match=message):
        RuleSet.from_dict(spec)


def test_validate_columns():
    with pytest.raises(ValueError, match="not in the data"):
        RuleSet.from_dict(SPEC).validate_columns(["type", "year"])


class TestOrdering:
    columns = ["year", "end", "duration", "type", "start"]

    def test_plan_moves_only_what_rules_require(self):
        rules = RuleSet.from_dict(SPEC)
        order = plan_column_order(self.columns, rules)
        assert order == ["end", "type", "year", "start", "duration"]
        plan = synthesis_plan(rules, self.columns)
        assert plan["moved_columns"] == ["year", "duration"]
        # r2 has no target: it acts at whichever of its columns comes last
        assert plan["constraints_at"] == {"year": ["r1"], "start": ["r2"]}

    def test_unchanged_when_already_valid(self):
        rules = RuleSet.from_dict(SPEC)
        good = ["type", "year", "start", "end", "duration"]
        assert plan_column_order(good, rules) == good

    def test_cycle_is_reported(self):
        rules = RuleSet.from_dict({"rules": [
            {"id": "a", "then": "x < y", "target": "x"},
            {"id": "b", "then": "y < x", "target": "y"},
        ]})
        with pytest.raises(OrderingError, match="cyclic"):
            plan_column_order(["x", "y"], rules)

    def test_fixed_order_is_validated(self):
        rules = RuleSet.from_dict(SPEC)
        with pytest.raises(OrderingError, match="targets 'year'"):
            enforcement_column(rules.constraints[0], ["year", "type"])
        with pytest.raises(OrderingError, match="before its inputs"):
            synthesis_plan(rules, self.columns, column_order=["type", "year", "duration", "start", "end"])

    def test_untargeted_rule_acts_at_last_column(self):
        rules = RuleSet.from_dict(SPEC)
        assert enforcement_column(rules.constraints[1], ["end", "start"]) == "start"


def test_a_rule_on_a_derived_column_is_enforced_on_its_inputs():
    from synthpop_constraints.ordering import assign_constraints, plan_column_order

    rules = RuleSet.from_dict({"rules": [{"id": "pos", "then": "margin >= 0", "target": "margin"},
                                         {"id": "cap", "then": "total <= limit", "target": "limit"}],
                               "derive": [{"column": "margin", "expression": "x - y"},
                                          {"column": "total", "expression": "margin + z"}]})
    order = plan_column_order(["margin", "total", "limit", "x", "y", "z"], rules)
    assert order.index("limit") > max(order.index(c) for c in "xyz")     # 'total' follows from x, y and z
    at = {col: [c.id for c in cons] for col, cons in assign_constraints(rules, order).items()}
    assert at == {"y": ["pos"], "limit": ["cap"]}
    assert enforcement_column(rules.constraints[0], order) == "margin"   # without the rule set: as before
