import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from synthpop.reproducibility import RandomStateManager

from synthpop_constraints import RuleSet
from synthpop_constraints.advanced import AdvancedCart, advanced_model, cell_map
from synthpop_constraints.calibrated import CalibratedCart

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from export_no_exact_matches import exact_mask, replace_matches


@pytest.mark.parametrize("categorical", [True, False])
def test_draws_match_original(categorical):
    x = pd.DataFrame({"a": np.arange(400) % 11, "b": ["x", "y", None, "z"] * 100})
    y = pd.Series((["q", "u", None, "q"] if categorical else [1.0, 2.0, np.nan, 4.0]) * 100, name="out")

    def simulate(cls):
        with RandomStateManager(seed=88):
            m = cls(draws=5, passes=3, bins=10).fit(x, y)
            return m.transform(x)

    pd.testing.assert_series_equal(simulate(CalibratedCart), simulate(AdvancedCart), check_exact=True)


@pytest.mark.parametrize("conditional", [True, False])
def test_pool(conditional):
    p = np.array([0.1, 0.4, 0.1, 0.4])
    ids, mass = cell_map(p, 2, 10, 2, conditional)
    assert (ids[0] != ids[2]) == conditional
    assert ids[1] != ids[3]
    assert np.isclose(mass.sum(), 1)


def test_guard():
    ref = pd.DataFrame({"a": [1.0, 1.0], "b": [np.nan, np.nan]})
    y = pd.DataFrame({"a": [1.0, 3.0], "b": [np.nan, 4.0]})
    assert exact_mask(ref, y).tolist() == [True, False]
    with pytest.raises(RuntimeError):
        replace_matches(ref, y, lambda n, i: ref, lambda f: None, attempts=2)
    result, num = replace_matches(ref, y, lambda n, i: y.iloc[1:], lambda f: None)
    assert num == 1 and result.equals(y.iloc[[1, 1]].reset_index(drop=True))


def test_students(monkeypatch):
    folder = ROOT / "examples/students"
    monkeypatch.syspath_prepend(str(folder))
    from make_data import make_pupils

    x = make_pupils(600)
    spec = RuleSet.from_file(folder / "rules.toml")
    m = advanced_model(x, spec, 11, minimum=3, conditional=True, shrink=1, filter_rules=True, adaptive=True, tol=0.005)
    m.fit(x)
    y = m.generate(650)
    assert not spec.violations(y).any().any()
    pd.testing.assert_frame_equal(y, m.generate(650))
    assert not m.generate(32, random_seed=13).equals(m.generate(32, random_seed=14))


def test_params():
    assert clone(AdvancedCart(shrink=2)).shrink == 2
    with pytest.raises(ValueError):
        AdvancedCart(clip=0.5).fit(None, None)


def test_near_guard_and_missing():
    from synthpop_constraints.distance_guard import near_mask, replace_near

    ref = pd.DataFrame({"a": [0.0, 100.0, np.nan], "b": ["a", "b", None]})
    y = pd.DataFrame({"a": [2.0, 10.0, np.nan, 20.0], "b": ["a", "a", None, "b"]})
    assert near_mask(ref, y, 0.05).tolist() == [True, False, True, False]

    def fresh(n, i):
        return y.iloc[[1, 3]]

    z, count = replace_near(ref, y, fresh, lambda f: None, 0.05)
    assert count == 2 and not near_mask(ref, z, 0.05).any()
    pd.testing.assert_frame_equal(y.iloc[[1, 3]], z.iloc[[1, 3]])
    with pytest.raises(RuntimeError):
        replace_near(ref, y, lambda n, i: ref, lambda f: None, 0.05, attempts=1)


def test_raw_replay(monkeypatch):
    folder = ROOT / "examples/students"
    monkeypatch.syspath_prepend(str(folder))
    from make_data import make_pupils

    x = make_pupils(500)
    spec = RuleSet.from_file(folder / "rules.toml")
    from synthpop_constraints import constrained_synthesiser, synthesis_plan

    order = synthesis_plan(spec, x.columns)["column_order"]
    methods = {
        max(d.expression.columns, key=order.index): CalibratedCart(8, 7, 25, d.expression) for d in spec.derivations
    }
    base = constrained_synthesiser(
        spec, x, random_seed=42, default_syn_method=CalibratedCart(8, 7, 25), special_syn_method=methods
    )
    pd.testing.assert_frame_equal(
        base.fit(x).generate(500), advanced_model(x, spec, 42).fit(x).generate(500), check_exact=True
    )


def test_adaptive_batches():
    from synthpop_constraints.distance_guard import replace_near

    ref = pd.DataFrame({"a": [0.0, 100.0]})
    requests = []

    def fresh(n, i):
        requests.append(n)
        return pd.DataFrame({"a": np.where(np.arange(n) % 4 == 0, 50.0, 0.0)})

    y, count = replace_near(ref, pd.DataFrame({"a": np.zeros(100)}), fresh, lambda f: None, 0.05, adaptive_batch=True)
    assert count == 100 and len(requests) == 2 and requests[1] > requests[0] and y.a.eq(50).all()
