"""The synthesise() entry point, the pairwise calibrator and the privacy signals."""

import numpy as np
import pandas as pd
import pytest

from synthpop_constraints import RuleSet, constrained_synthesiser
from synthpop_constraints.calibration import PairwiseCalibrator
from synthpop_constraints.modes import MODES, Profile, synthesise
from synthpop_constraints.privacy import closest_record_distance, exact_matches, privacy_summary


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 400
    start = rng.integers(0, 100, n).astype(float)
    end = start + rng.integers(0, 50, n)
    end[rng.random(n) < 0.2] = np.nan
    kind = rng.choice(["a", "b", "c"], n, p=[0.6, 0.3, 0.1])
    score = np.where(kind == "a", rng.normal(0, 1, n), rng.normal(3, 1, n)).round(2)
    return pd.DataFrame({"start": start, "end": end, "kind": kind, "score": score})


@pytest.fixture(scope="module")
def rules():
    return RuleSet.from_dict({"rules": [
        {"id": "order", "if": "notna(end)", "then": "end >= start", "target": "end"},
        {"id": "c-high", "if": "kind == 'c'", "then": "score > -10", "target": "score"},
    ]})


@pytest.mark.parametrize("mode", list(MODES))
def test_every_mode_follows_the_rules(data, rules, mode):
    syn, report = synthesise(data, rules, mode=mode, n=1000, seed=1)
    assert syn.shape == (1000, data.shape[1]) and list(syn.columns) == list(data.columns)
    assert report["rows_with_violation"] == 0 and set(report["violations"].values()) == {0}
    assert not rules.violations(syn).any().any()
    assert report["mode"] == mode and report["seconds"]["total"] > 0


def test_fast_is_the_plain_engine(data, rules):
    syn, _ = synthesise(data, rules, mode="fast", n=500, seed=3)
    plain = constrained_synthesiser(rules, data, random_seed=3, on_infeasible="raise").fit(data).generate(500)
    pd.testing.assert_frame_equal(syn, plain[list(data.columns)].reset_index(drop=True))


def test_same_seed_same_data_and_default_n(data, rules):
    a, _ = synthesise(data, rules, mode="balanced", seed=5)
    b, _ = synthesise(data, rules, mode="balanced", seed=5)
    assert len(a) == len(data)
    pd.testing.assert_frame_equal(a, b)


def test_selection_only_keeps_generated_rows_once(data, rules):
    profile = Profile(oversample=3)
    syn, report = synthesise(data, rules, mode=profile, n=600, seed=2)
    pool = constrained_synthesiser(rules, data, random_seed=2, on_infeasible="raise").fit(data).generate(1800)
    pool = pool[list(data.columns)]
    merged = syn.merge(pool.drop_duplicates(), how="left", indicator=True)
    assert (merged["_merge"] == "both").all()                       # nothing edited or invented
    assert syn.value_counts(dropna=False).max() <= pool.value_counts(dropna=False).max()
    assert report["selection"]["pool_rows"] == 1800


def test_unknown_mode(data, rules):
    with pytest.raises(ValueError, match="mode must be one of"):
        synthesise(data, rules, mode="best")


def test_calibrator_moves_tables_toward_the_reference():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.choice(["p", "q"], 2000, p=[0.7, 0.3]), "y": rng.normal(0, 1, 2000)})
    pool = pd.DataFrame({"x": rng.choice(["p", "q"], 8000, p=[0.5, 0.5]), "y": rng.normal(0.3, 1, 8000)})
    picked, info = PairwiseCalibrator(min_count=5, privacy_guard=False).fit(ref).select(
        pool, 2000, np.random.default_rng(0))
    assert len(picked) == 2000 and not picked.index.duplicated().any()
    assert abs((picked["x"] == "p").mean() - 0.7) < 0.02 < abs((pool["x"] == "p").mean() - 0.7)
    assert abs(picked["y"].mean()) < 0.06
    assert info["pool_rows"] == 8000


def test_privacy_guard_keeps_the_distance_distribution():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"x": rng.choice(["p", "q", "r"], 300), "y": rng.normal(0, 1, 300).round(1)})
    pool = pd.DataFrame({"x": rng.choice(["p", "q", "r"], 6000), "y": rng.normal(0.5, 1.5, 6000).round(1)})
    base = closest_record_distance(pool, ref)[0]
    threshold = np.quantile(base, 0.3)
    engine = (base <= threshold).mean()   # what the pool (the plain engine) does

    def share_close(guard):
        picked, _ = PairwiseCalibrator(min_count=2, privacy_guard=guard).fit(ref).select(
            pool, 1500, np.random.default_rng(0))
        return (closest_record_distance(picked, ref)[0] <= threshold).mean()

    assert abs(share_close(True) - engine) < 0.03 < share_close(False) - engine


def test_privacy_signals():
    real = pd.DataFrame({"a": ["x", "y", None], "b": [0.0, 10.0, np.nan]})
    syn = pd.DataFrame({"a": ["x", "y", None, "x"], "b": [0.0, 5.0, np.nan, np.nan]})
    assert exact_matches(syn, real) == 2
    dist = closest_record_distance(syn, real)[0]
    assert dist == pytest.approx([0.0, 0.25, 0.0, 0.5])
    summary = privacy_summary(syn, real, real.iloc[:1])
    assert summary["exact_match_rate_train"] == 0.5 and 0 <= summary["share_closer_to_train"] <= 1
