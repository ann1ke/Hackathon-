"""Regression tests for the opt-in CART method and the production wrappers."""

import os
from pathlib import Path

import pandas as pd
import pytest
from sklearn.base import clone

from synthpop_constraints import Expression, RuleSet, constrained_synthesiser, enforcement_report
from synthpop_constraints.calibrated import CalibratedCart

ROOT = Path(__file__).resolve().parents[1]
START = Path(os.environ.get("ONEGOV3_REPO", ROOT.parent / "onegov3-synthpop-py"))


def test_reject_future_input():
    x = pd.DataFrame({"first": range(100)})
    y = pd.Series(range(100), name="second")
    with pytest.raises(ValueError, match="earlier predictors"):
        CalibratedCart(derived=Expression("abs(second - future)")).fit(x, y)


def test_small_batch_and_clone():
    x = pd.DataFrame({"first": range(100)})
    y = pd.Series(range(100), name="second")
    m = clone(CalibratedCart(draws=3)).fit(x, y)
    assert m.draws == 3
    assert m.transform(x.iloc[8:15]).index.equals(x.iloc[8:15].index)
    with pytest.raises(ValueError):
        CalibratedCart(draws=1).fit(x, y)


@pytest.mark.parametrize("seed", [42, 123])
def test_calibrated_rules(seed, monkeypatch):
    monkeypatch.syspath_prepend(str(START / "src"))
    checker = pytest.importorskip("rulecheck")
    orig = pd.read_csv(START / "data/Synthetic_Homicide.csv")
    rules = RuleSet.from_file(ROOT / "examples/homicide/rules.toml")
    d = rules.derivations[0]

    def make():
        opts = dict(draws=8, passes=7, bins=25)
        model = constrained_synthesiser(
            rules,
            orig,
            random_seed=seed,
            on_infeasible="raise",
            default_syn_method=CalibratedCart(**opts),
            special_syn_method={"Age of main perpetrator": CalibratedCart(**opts, derived=d.expression)},
        )
        syn = model.fit(orig).generate(600)
        assert sorted(syn) == sorted(orig)
        syn = syn[list(orig)]
        assert syn.shape == (600, 22) and syn.dtypes.equals(orig.dtypes)
        masks = checker.violations(syn)
        assert len(masks) == 10 and not any(m.any() for m in masks.values())
        pd.testing.assert_series_equal(syn[d.column], d.expression.evaluate(syn), check_names=False)
        audit = enforcement_report(model)
        assert audit.redraw_rounds.max() <= 100 and not audit.infeasible.sum()
        return syn

    pd.testing.assert_frame_equal(make(), make())


def test_calibrated_students(monkeypatch):
    path = ROOT / "examples/students"
    monkeypatch.syspath_prepend(str(path))
    from make_data import make_pupils

    x = make_pupils(n=600)
    rules = RuleSet.from_file(path / "rules.toml")
    model = constrained_synthesiser(
        rules, x, random_seed=11, default_syn_method=CalibratedCart(), on_infeasible="raise"
    )
    y = model.fit(x).generate(800)
    assert len(y) == 800 and not rules.violations(y).any().any()
