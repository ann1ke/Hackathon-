"""The ``balanced`` and ``max_fidelity`` modes of :func:`synthpop_constraints.api.synthesise`.

Every mode generates rows with the rule engine (:func:`constrained_synthesiser`), so every
row satisfies the rules by construction. ``fast`` (registered in :mod:`.api`) returns ``n`` rows of
the engine. The modes here let the same engine generate a larger pool of valid rows, and
:class:`~synthpop_constraints.calibration.PairwiseCalibrator` keeps ``n`` of them so that the
one- and two-way tables follow the original data more closely. Rows are never edited.

The modes are registered with :func:`synthpop_constraints.api.register_mode`; there is one entry
point, ``synthesise``. See docs/modes.md for measurements, rejected alternatives and limitations.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from .api import register_mode
from .calibration import PairwiseCalibrator
from .rules import RuleSet
from .synthesis import constrained_synthesiser, enforcement_report, merge_enforcement, synthesis_plan

__all__ = ["MODES", "Profile", "run_profile"]


@dataclass(frozen=True)
class Profile:
    """Settings of one mode.

    :param oversample: pool size as a multiple of ``n``; 1 means no selection step.
    :param min_count: two-way cells with fewer original rows than this share one target
        (see :class:`PairwiseCalibrator`); higher = less fitting to the sample.
    :param passes: raking passes.
    :param bins: quantile bins per numeric column in two-way tables.
    :param privacy_guard: keep the distance-to-closest-record distribution of the plain engine.
    :param tiers: see :class:`PairwiseCalibrator`.
    :param leaf: minimum leaf size of the CART trees; 0 = synthpop-py's default (5).
    :param pool_leaves: build the pool in equal parts from engines with these leaf sizes (overrides ``leaf``).
    :param proposals: 0 = plain CART draws; k > 1 = :class:`CalibratedCart` with k proposals per row.
    """

    oversample: int = 1
    min_count: int = 30
    passes: int = 10
    bins: int = 25
    proposals: int = 0
    proposal_passes: int = 7
    privacy_guard: bool = True
    tiers: tuple[int, ...] = ()
    leaf: int = 0
    bastian_percent: int = 0
    pool_leaves: tuple[int, ...] = ()


MODES: dict[str, Profile] = {
    "balanced": Profile(oversample=2, min_count=30, passes=10),
    "max_fidelity": Profile(oversample=8, min_count=10, passes=16, pool_leaves=(5, 20)),
}


def _engine(data: pd.DataFrame, rules: RuleSet, seed: int | None, profile: Profile):
    if not profile.proposals:
        method = None
        if profile.leaf:
            from synthpop.methods.cart_synth import tune_cart

            method = tune_cart(profile.leaf, rare_categories_threshold=5)
        return constrained_synthesiser(rules, data, random_seed=seed, on_infeasible="raise",
                                       default_syn_method=method)
    from .calibrated import CalibratedCart

    settings = {"draws": profile.proposals, "passes": profile.proposal_passes, "bins": profile.bins}
    order = synthesis_plan(rules, data.columns)["column_order"]
    special = {}
    for d in rules.derivations:   # calibrate the derived value at its last input
        last = max(d.expression.columns, key=order.index)
        special[last] = CalibratedCart(**settings, derived=d.expression)
    return constrained_synthesiser(rules, data, random_seed=seed, on_infeasible="raise",
                                   default_syn_method=CalibratedCart(**settings), special_syn_method=special)


def run_profile(data: pd.DataFrame, rules: RuleSet, n: int, seed: int | None,
                profile: Profile) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate ``n * oversample`` rule-valid rows and keep ``n`` (all of them if ``oversample`` is 1).

    :return: the synthetic rows (columns in the order of ``data``) and JSON-serialisable details:
        the settings, timings, what the engine did per column and what the selection did.
    """
    if profile.oversample < 1:
        raise ValueError("oversample must be at least 1")
    columns = list(data.columns)
    t0 = time.perf_counter()
    # one engine, or one per leaf size: equal parts of the pool from engines with different leaf sizes
    variants = [replace(profile, leaf=leaf) for leaf in profile.pool_leaves] or [profile]
    total = n * profile.oversample
    share = -(-total // len(variants))
    sizes = [share] * len(variants)
    if profile.bastian_percent:
        calibrated = total * profile.bastian_percent // 100
        plain = total - calibrated
        sizes = [plain // len(variants) + int(i < plain % len(variants)) for i in range(len(variants))]
        variants.append(Profile(proposals=8, proposal_passes=7, bins=25))
        sizes.append(calibrated)
    engines = [_engine(data, rules, seed, variant).fit(data) for variant in variants]
    t1 = time.perf_counter()
    pool = pd.concat([engine.generate(size)[columns] for engine, size in zip(engines, sizes, strict=True)],
                     ignore_index=True)
    t2 = time.perf_counter()
    selection: dict[str, Any] | None = None
    if profile.oversample > 1:
        calibrator = PairwiseCalibrator(bins=profile.bins, passes=profile.passes, min_count=profile.min_count,
                                        tiers=tuple(profile.tiers),
                                        privacy_guard=profile.privacy_guard).fit(data)
        synthetic, selection = calibrator.select(pool, n, np.random.default_rng(seed))
    else:
        synthetic = pool.reset_index(drop=True)
    t3 = time.perf_counter()
    plan = synthesis_plan(rules, columns)
    return synthetic, {
        "profile": asdict(profile),
        "seconds": {"fit": round(t1 - t0, 2), "generate": round(t2 - t1, 2), "select": round(t3 - t2, 2)},
        "column_order": list(engines[0].column_order_),
        "engines": len(engines),
        "pool_rows": len(pool),
        "moved_columns": plan["moved_columns"],
        "constraints_at": plan["constraints_at"],
        # counts over the whole pool, added up over every engine that contributed to it
        "enforcement": merge_enforcement([enforcement_report(e).to_dict("records") for e in engines]),
        "selection": selection,
    }


def _mode(name: str):
    def run(data: pd.DataFrame, rules: RuleSet, n: int, seed: int | None) -> tuple[pd.DataFrame, dict[str, Any]]:
        return run_profile(data, rules, n, seed, MODES[name])

    return run


register_mode(
    "balanced", _mode("balanced"), label="Balanced",
    description="Fast engine generates 2x the rows; keeps those that make the one- and two-way tables follow the "
                "original data. Better S_pMSE, about 3x the time of Fast.")
register_mode(
    "max_fidelity", _mode("max_fidelity"), label="Max fidelity",
    description="Pool of 8x the rows, half from the usual trees and half from smoother trees (leaf size 20), and a "
                "finer calibration. Best S_pMSE among supported modes in the measured benchmark; "
                "about 13x the time of Fast.")


def with_settings(mode: str, **changes: Any) -> Profile:
    """A copy of a mode's profile with some settings changed (for experiments)."""
    return replace(MODES[mode], **changes)
