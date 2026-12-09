"""One entry point with three quality/cost trade-offs: :func:`synthesise`.

Every mode generates rows with the rule engine (:func:`constrained_synthesiser`), so every
row satisfies the rules by construction. The modes differ in what happens around it:

* ``fast``: the engine as it is; ``n`` rows from sequential CART with rules enforced.
* ``balanced`` / ``high_fidelity``: the same engine generates a larger pool of valid rows and
  :class:`~synthpop_constraints.calibration.PairwiseCalibrator` keeps ``n`` of them so that the
  one- and two-way tables follow the original data more closely. Rows are never edited.

See docs/modes.md for measurements, rejected alternatives and limitations.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .calibration import PairwiseCalibrator
from .rules import RuleSet
from .synthesis import constrained_synthesiser, enforcement_report, synthesis_plan

__all__ = ["MODES", "Profile", "synthesise"]


@dataclass(frozen=True)
class Profile:
    """Settings of one mode.

    :param oversample: pool size as a multiple of ``n``; 1 means no selection step.
    :param min_count: two-way cells with fewer original rows than this share one target
        (see :class:`PairwiseCalibrator`); higher = less fitting to the sample.
    :param passes: raking passes.
    :param bins: quantile bins per numeric column in two-way tables.
    :param privacy_guard: keep the distance-to-closest-record distribution of the plain engine.
    :param proposals: 0 = plain CART draws; k > 1 = :class:`CalibratedCart` with k proposals per row.
    """

    oversample: int = 1
    min_count: int = 30
    passes: int = 10
    bins: int = 25
    proposals: int = 0
    proposal_passes: int = 7
    privacy_guard: bool = True


MODES: dict[str, Profile] = {
    "fast": Profile(oversample=1),
    "balanced": Profile(oversample=2, min_count=30, passes=10),
    "high_fidelity": Profile(oversample=4, min_count=30, passes=16),
}


def _engine(data: pd.DataFrame, rules: RuleSet, seed: int | None, profile: Profile):
    if not profile.proposals:
        return constrained_synthesiser(rules, data, random_seed=seed, on_infeasible="raise")
    from .calibrated import CalibratedCart

    settings = {"draws": profile.proposals, "passes": profile.proposal_passes, "bins": profile.bins}
    order = synthesis_plan(rules, data.columns)["column_order"]
    special = {}
    for d in rules.derivations:   # calibrate the derived value at its last input
        last = max(d.expression.columns, key=order.index)
        special[last] = CalibratedCart(**settings, derived=d.expression)
    return constrained_synthesiser(rules, data, random_seed=seed, on_infeasible="raise",
                                   default_syn_method=CalibratedCart(**settings), special_syn_method=special)


def synthesise(data: pd.DataFrame, rules: RuleSet | str | Path, mode: str | Profile = "fast",
               n: int | None = None, seed: int | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Synthesise ``n`` rows that follow ``rules``.

    :param data: the original data.
    :param rules: a :class:`RuleSet` or the path of a rule file (TOML/JSON).
    :param mode: ``"fast"``, ``"balanced"`` or ``"high_fidelity"`` (or a :class:`Profile`).
    :param n: number of synthetic rows; default: as many as ``data``.
    :param seed: for reproducibility.
    :return: the synthetic data (columns in the order of ``data``) and a report: timings,
        violations per rule (always checked on the returned rows), what the engine did per
        column, and what the selection step did.
    """
    if isinstance(mode, Profile):
        profile, name = mode, "custom"
    elif mode in MODES:
        profile, name = MODES[mode], mode
    else:
        raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode!r}")
    if not isinstance(rules, RuleSet):
        rules = RuleSet.from_file(rules)
    n = len(data) if n is None else int(n)
    if n < 1 or profile.oversample < 1:
        raise ValueError("n and oversample must be at least 1")
    columns = list(data.columns)

    t0 = time.perf_counter()
    engine = _engine(data, rules, seed, profile).fit(data)
    t1 = time.perf_counter()
    pool = engine.generate(n * profile.oversample)[columns]
    t2 = time.perf_counter()
    selection: dict[str, Any] | None = None
    if profile.oversample > 1:
        calibrator = PairwiseCalibrator(bins=profile.bins, passes=profile.passes,
                                        min_count=profile.min_count,
                                        privacy_guard=profile.privacy_guard).fit(data)
        synthetic, selection = calibrator.select(pool, n, np.random.default_rng(seed))
    else:
        synthetic = pool.reset_index(drop=True)
    t3 = time.perf_counter()

    check = rules.check(synthetic)
    report = {
        "mode": name,
        "profile": asdict(profile),
        "n": n,
        "seed": seed,
        "seconds": {"fit": t1 - t0, "generate": t2 - t1, "select": t3 - t2, "total": t3 - t0},
        "violations": {str(k): int(v) for k, v in zip(check["rule"], check["violations"], strict=True)},
        "rows_with_violation": int(rules.violations(synthetic).any(axis=1).sum()),
        "column_order": list(engine.column_order_),
        "enforcement": enforcement_report(engine).to_dict("records"),
        "selection": selection,
    }
    return synthetic, report


def with_settings(mode: str, **changes: Any) -> Profile:
    """A copy of a mode's profile with some settings changed (for experiments)."""
    return replace(MODES[mode], **changes)
