"""The hybrid and max_fidelity modes (through the shared synthesise()), the calibrator, privacy signals."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from synthpop_constraints import RuleSet, constrained_synthesiser
from synthpop_constraints.api import available_modes, synthesise
from synthpop_constraints.calibration import PairwiseCalibrator
from synthpop_constraints.modes import MODES, Profile, run_profile
from synthpop_constraints.privacy import closest_record_distance, copy_mask, exact_matches, privacy_summary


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


def test_modes_are_registered_in_the_shared_api():
    modes = available_modes()
    assert list(modes)[0] == "fast"                       # the default stays the first
    assert list(modes) == ["fast", "hybrid", "max_fidelity"]
    assert set(MODES) == set(modes) - {"fast"}
    assert modes["max_fidelity"].label == "Max fidelity" and modes["hybrid"].description


@pytest.mark.parametrize("mode", ["fast", "hybrid", "max_fidelity"])
def test_every_mode_follows_the_rules(data, rules, mode):
    syn, report = synthesise(data, rules, mode=mode, n=1000, seed=1)
    assert syn.shape == (1000, data.shape[1]) and list(syn.columns) == list(data.columns)
    assert report["rows_with_violation"] == 0 and {v["violations"] for v in report["violations"]} == {0}
    assert not rules.violations(syn).any().any() and not copy_mask(syn, data).any()
    assert report["privacy"]["exact_copies"] == 0 and report["mode"] == mode and report["quality"]["mean"] > 0
    if mode != "fast":
        assert report["details"]["selection"]["pool_rows"] == 1000 * MODES[mode].oversample


def test_fast_is_the_plain_engine_without_its_copies(data, rules):
    syn, _ = synthesise(data, rules, mode="fast", n=500, seed=3)
    plain = constrained_synthesiser(rules, data, random_seed=3, on_infeasible="raise").fit(data).generate(500)
    plain = plain[list(data.columns)].reset_index(drop=True)
    copies = copy_mask(plain, data)          # only rows where the engine copied a real record are replaced
    pd.testing.assert_frame_equal(syn[~copies], plain[~copies])
    assert not copy_mask(syn, data).any()


def test_same_seed_same_data_and_default_n(data, rules):
    a, _ = synthesise(data, rules, mode="hybrid", seed=5)
    b, _ = synthesise(data, rules, mode="hybrid", seed=5)
    assert len(a) == len(data)
    pd.testing.assert_frame_equal(a, b)


def test_selection_only_keeps_generated_rows_once(data, rules):
    syn, details = run_profile(data, rules, 600, 2, Profile(oversample=3))
    pool = constrained_synthesiser(rules, data, random_seed=2, on_infeasible="raise").fit(data).generate(1800)
    pool = pool[list(data.columns)]
    merged = syn.merge(pool.drop_duplicates(), how="left", indicator=True)
    assert (merged["_merge"] == "both").all()                       # nothing edited or invented
    assert syn.value_counts(dropna=False).max() <= pool.value_counts(dropna=False).max()
    assert details["selection"]["pool_rows"] == 1800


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
    ref = pd.DataFrame({"x": rng.choice(["p", "q", "r"], 300), "y": rng.normal(0, 1, 300)})       # no copies
    pool = pd.DataFrame({"x": rng.choice(["p", "q", "r"], 6000), "y": rng.normal(0.5, 1.5, 6000)})
    base = closest_record_distance(pool, ref)[0]
    threshold = np.quantile(base, 0.3)
    engine = (base <= threshold).mean()   # what the pool (the plain engine) does

    def share_close(guard):
        picked, _ = PairwiseCalibrator(min_count=2, privacy_guard=guard).fit(ref).select(
            pool, 1500, np.random.default_rng(0))
        return (closest_record_distance(picked, ref)[0] <= threshold).mean()

    assert abs(share_close(True) - engine) < 0.03 < share_close(False) - engine


def test_calibrator_never_selects_a_copy_of_a_reference_row():
    rng = np.random.default_rng(3)
    ref = pd.DataFrame({"x": rng.choice(["p", "q", "r"], 200), "y": rng.integers(0, 30, 200).astype(float)})
    pool = pd.DataFrame({"x": rng.choice(["p", "q", "r"], 5000), "y": rng.integers(0, 40, 5000).astype(float)})
    assert copy_mask(pool, ref).mean() > 0.3
    picked, info = PairwiseCalibrator(min_count=2).fit(ref).select(pool, 800, np.random.default_rng(0))
    assert len(picked) == 800 and not copy_mask(picked, ref).any()
    assert info["pool_rows_equal_to_a_reference_row"] == copy_mask(pool, ref).sum()


def test_rare_near_copies_are_excluded_and_common_ones_only_reported(data, rules):
    from synthpop_constraints.privacy import disclosive_rows

    wide = data.assign(**{f"noise{i}": np.random.default_rng(i).normal(size=len(data)) for i in range(4)})
    syn, report = synthesise(wide, rules, mode="fast", n=800, seed=4)        # continuous columns: copies are rare
    assert report["privacy"]["near_copies_excluded"] and report["privacy"]["near_copies"] == 0
    exact, near, _ = disclosive_rows(syn, wide, exclude_near=True)
    assert not exact.any() and not near.any()
    coarse = data[["kind"]].assign(flag=data["start"] > 50)                 # two coarse columns: copies are the norm
    exact, near, excluded = disclosive_rows(coarse.sample(200, random_state=1), coarse)
    assert exact.all() and not excluded and not near.any()


def test_near_copies_and_report():
    from synthpop_constraints.privacy import privacy_report

    real = pd.DataFrame({"a": ["x", "y", "z"], "b": [0.0, 10.0, np.nan], "c": [1, 2, 3]})
    syn = pd.DataFrame({"a": ["x", "x", "z", "y"], "b": [0.0, 0.0, 4.0, 0.0], "c": [1, 9, 3, 3]})
    differing = closest_record_distance(syn, real, mismatches=True)[0]
    assert differing.round().tolist() == [0, 1, 1, 2]     # copy, one column differs (twice), two differ
    report = privacy_report(syn, real)
    assert report["exact_copies"] == 1 and report["near_copies"] == 2 and report["dcr_min"] == 0.0


def test_privacy_signals():
    real = pd.DataFrame({"a": ["x", "y", None], "b": [0.0, 10.0, np.nan]})
    syn = pd.DataFrame({"a": ["x", "y", None, "x"], "b": [0.0, 5.0, np.nan, np.nan]})
    assert exact_matches(syn, real) == 2
    dist = closest_record_distance(syn, real)[0]
    assert dist == pytest.approx([0.0, 0.25, 0.0, 0.5])
    summary = privacy_summary(syn, real, real.iloc[:1])
    assert summary["exact_match_rate_train"] == 0.5 and 0 <= summary["share_closer_to_train"] <= 1


def test_enforcement_counts_cover_every_engine_and_replacement_batches(data, rules):
    from synthpop_constraints.synthesis import merge_enforcement

    a = [{"column": "x", "rules": "r", "invalid_first_draw": 3, "fixed_by_resampling": 2, "fixed_by_fallback": 1,
          "infeasible": 0, "redraw_rounds": 4}]
    b = [{**a[0], "invalid_first_draw": 5, "fixed_by_resampling": 5, "fixed_by_fallback": 0, "redraw_rounds": 2}]
    assert merge_enforcement([a, b]) == [{"column": "x", "rules": "r", "invalid_first_draw": 8,
                                          "fixed_by_resampling": 7, "fixed_by_fallback": 1, "infeasible": 0,
                                          "redraw_rounds": 4}]
    assert merge_enforcement([]) == []

    wide = data.assign(**{f"noise{i}": np.random.default_rng(i).normal(size=len(data)) for i in range(3)})
    _, mixed = synthesise(wide, rules, mode="max_fidelity", n=300, seed=5)
    _, hybrid = synthesise(wide, rules, mode="hybrid", n=300, seed=5)
    assert mixed["details"]["engines"] == 2 and hybrid["details"]["engines"] == 3   # + the calibrated engine
    assert hybrid["details"]["pool_rows"] == mixed["details"]["pool_rows"]          # same pool size
    assert mixed["details"]["pool_rows"] == 300 * MODES["max_fidelity"].oversample
    assert mixed["replacement"] == {"batches": 0, "rows_generated": 0, "enforcement": []}

    coarse = data.assign(start=data["start"].round(-1), end=data["end"].round(-1),             # copies are common
                         score=data["score"].round())
    _, report = synthesise(coarse, rules, mode="fast", n=300, seed=5)
    assert report["privacy"]["exact_copies_removed"] > 0
    assert report["replacement"]["batches"] == report["privacy"]["replacement_rounds"] > 0
    assert report["replacement"]["rows_generated"] > 0


def test_hybrid_replaces_a_quarter_of_the_pool_with_calibrated_rows(data, rules):
    assert MODES["hybrid"] == replace(MODES["max_fidelity"], calibrated_percent=25)
    syn, details = run_profile(data, rules, 500, 4, MODES["hybrid"])
    assert details["engines"] == 3 and details["pool_rows"] == 500 * 8      # the pool is not larger
    assert len(syn) == 500 and not rules.violations(syn).any().any()
    odd, odd_details = run_profile(data, rules, 333, 4, replace(MODES["hybrid"], oversample=3, calibrated_percent=10))
    assert odd_details["pool_rows"] == 999 and len(odd) == 333             # shares add up when they do not divide
    with pytest.raises(ValueError, match="calibrated_percent"):
        run_profile(data, rules, 100, 1, replace(MODES["hybrid"], calibrated_percent=100))
    with pytest.raises(ValueError, match="selection step"):
        run_profile(data, rules, 100, 1, Profile(calibrated_percent=25))
