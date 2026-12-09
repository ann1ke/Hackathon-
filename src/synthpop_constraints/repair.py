"""Repair afterwards: make an already generated dataset follow the rules (for comparison).

This is the *post-hoc* alternative to enforcing rules during synthesis. It is not used by any
mode of :func:`synthpop_constraints.api.synthesise`; it exists so that the two approaches can be
compared on the same rules and the same data (``examples/homicide/compare_repair.py``).

:func:`repair` works on any rule set, with no knowledge of a particular dataset:

1. Every derived column is recomputed from its inputs (for DUO's data: the age difference),
   again after every repair pass.
2. For every rule, in the planned column order, the rule's ``target`` value of each violating row
   is replaced by an observed value of that column (from the original data) that satisfies every
   rule on that column for that row, drawn with the original frequencies. Where the old value was
   missing (present), a valid missing (present) value is preferred. This is the same fallback the
   engine uses, but here it is applied to the whole violating row instead of after redraws from
   the conditional model.
3. Rows for which no observed value is valid are *infeasible*: they keep their value and are counted.

Nothing is done silently: the returned report counts, per column, how many values were overwritten
and how many rows remain infeasible.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .ordering import assign_constraints, plan_column_order
from .rules import Constraint, RuleSet

__all__ = ["repair"]


def _invalid(frame: pd.DataFrame, constraints: list[Constraint]) -> pd.Series:
    out = pd.Series(False, index=frame.index)
    for c in constraints:
        out |= c.violations(frame)
    return out


def _allowed(rows: pd.DataFrame, column: str, candidates: pd.Series, constraints: list[Constraint],
             max_cells: int = 500_000) -> np.ndarray:
    """Boolean matrix (rows x candidates): would this value of ``column`` satisfy the rules for this row?"""
    k = len(candidates)
    out = np.zeros((len(rows), k), dtype=bool)
    values = candidates.to_numpy(dtype=object)
    chunk = max(1, max_cells // max(k, 1))
    for start in range(0, len(rows), chunk):
        part = rows.iloc[start:start + chunk]
        n = len(part)
        cross = part.loc[part.index.repeat(k)].reset_index(drop=True)
        cross[column] = pd.Series(np.tile(values, n), dtype=candidates.dtype)
        out[start:start + n] = ~_invalid(cross, constraints).to_numpy().reshape(n, k)
    return out


def repair(synthetic: pd.DataFrame, original: pd.DataFrame, rules: RuleSet,
           seed: int | None = None, max_passes: int = 3) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Overwrite the values that break ``rules`` in ``synthetic``; see the module docstring.

    :param max_passes: repeat the per-column repair while a change at one column breaks a rule elsewhere.
    :return: the repaired copy, and a JSON-serialisable report: ``derived`` (values recomputed per derived
        column), ``columns`` (per target column: rules, values overwritten, rows infeasible), ``passes``
        and ``rows_changed`` (rows with at least one overwritten or recomputed value).
    """
    rng = np.random.default_rng(seed)
    columns = list(synthetic.columns)
    rules.validate_columns(columns)
    out = synthetic.copy().reset_index(drop=True)
    before = out.copy()

    def derive() -> None:
        for d in rules.derivations:
            new = d.expression.evaluate(out)
            try:
                new = new.astype(out[d.column].dtype)
            except (TypeError, ValueError):
                pass
            out[d.column] = new.to_numpy()

    derive()
    order = plan_column_order(columns, rules)
    at_column = assign_constraints(rules, order)
    stats = {col: {"rules": [c.id for c in cons], "overwritten": 0, "infeasible": 0}
             for col, cons in at_column.items()}
    passes = 0
    while passes < max_passes:
        passes += 1
        changed = False
        for column, constraints in at_column.items():
            bad = _invalid(out, constraints)
            if not bad.any():
                stats[column]["infeasible"] = 0
                continue
            idx = bad.index[bad.to_numpy()]
            counts = original[column].value_counts(dropna=False, sort=False)
            candidates = pd.Series(list(counts.index), dtype=out[column].dtype)
            weights = counts.to_numpy(dtype=float)
            rows = out.loc[idx]
            valid = _allowed(rows, column, candidates, constraints)
            same = rows[column].isna().to_numpy()[:, None] == candidates.isna().to_numpy()[None, :]
            preferred = valid & same
            valid = np.where(preferred.any(axis=1, keepdims=True), preferred, valid)
            w = valid * weights
            totals = w.sum(axis=1)
            u = rng.random(len(idx)) * totals
            pick = (w.cumsum(axis=1) <= u[:, None]).sum(axis=1).clip(max=len(candidates) - 1)
            ok = totals > 0
            fixed = idx[ok]
            out.loc[fixed, column] = pd.Series(candidates.to_numpy(dtype=object)[pick][ok], index=fixed,
                                               dtype=out[column].dtype)
            stats[column]["overwritten"] += int(ok.sum())
            stats[column]["infeasible"] = int((~ok).sum())
            changed = changed or bool(ok.any())
        derive()   # a repaired input changes its derived columns
        if not changed:
            break

    differs = (out != before) & ~(out.isna() & before.isna())
    report = {
        "derived": {d.column: int(differs[d.column].sum()) for d in rules.derivations},
        "columns": stats,
        "passes": passes,
        "rows_changed": int(differs.any(axis=1).sum()),
        "values_changed_per_column": {c: int(v) for c, v in differs.sum().items() if v},
    }
    return out, report
