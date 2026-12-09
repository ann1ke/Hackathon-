"""S1: the second example works with configuration only."""

import sys
import warnings
from pathlib import Path

from synthpop_constraints import RuleSet, constrained_synthesiser

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "students"
sys.path.insert(0, str(EXAMPLE))

from make_data import make_pupils  # noqa: E402


def test_students_rules_hold_in_synthetic_data():
    data = make_pupils(n=600)
    rules = RuleSet.from_file(EXAMPLE / "rules.toml")
    assert not rules.violations(data).any().any()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        syn = constrained_synthesiser(rules, data, random_seed=11).fit(data).generate(4000)
    assert not rules.violations(syn).any().any()
    assert (syn["graduation_date"].dropna() == (syn["enrolment_date"] + syn["days_to_graduate"]).dropna()).all()
