"""Turn a :class:`RuleSet` into a regular synthpop-py :class:`~synthpop.Synthesiser`.

Nothing in synthpop-py is changed. The rules are expressed through its own
extension points:

* ``column_order``: computed with :func:`plan_column_order` (or given by you and validated);
* ``special_syn_method``: a :class:`ConstrainedMethod` for every column where a rule
  is enforced and a :class:`DerivedMethod` for every derived column.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pandas as pd
from synthpop import Synthesiser
from synthpop.methods import BaseSynthMethod

from .methods import ConstrainedMethod, DerivedMethod, InfeasiblePolicy
from .ordering import OrderingError, assign_constraints, plan_column_order
from .rules import RuleSet

MethodLike = BaseSynthMethod | Callable[[], BaseSynthMethod]


def _longest_common_subsequence(a: Sequence[str], b: Sequence[str]) -> list[str]:
    """Columns that keep their relative order; the others are the ones that were moved."""
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            table[i][j] = table[i + 1][j + 1] + 1 if a[i] == b[j] else max(table[i + 1][j], table[i][j + 1])
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i, j = i + 1, j + 1
        elif table[i + 1][j] >= table[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def synthesis_plan(rules: RuleSet, columns: Sequence[str], column_order: Sequence[str] | None = None,
                   preferred_order: Sequence[str] | None = None) -> dict[str, Any]:
    """Explain how the rules will be applied: the order, and which rules act at which column.

    :param column_order: a fixed order to validate. If ``None``, an order is planned
        that stays as close as possible to ``preferred_order`` (default: ``columns``).
    """
    columns = list(columns)
    rules.validate_columns(columns)
    if column_order is None:
        order = plan_column_order(columns, rules, preferred_order)
    else:
        order = list(column_order)
        if sorted(order) != sorted(columns):
            raise ValueError("column_order must contain every column exactly once")
    position = {c: i for i, c in enumerate(order)}
    for d in rules.derivations:
        late = [c for c in d.columns if position[c] > position[d.column]]
        if late:
            raise OrderingError(f"derived column {d.column!r} is synthesised before its inputs {late}")
    enforced = assign_constraints(rules, order)
    reference = list(preferred_order) if preferred_order is not None else columns
    kept = set(_longest_common_subsequence(reference, order))
    moved = [c for c in order if c not in kept]
    return {
        "column_order": order,
        "moved_columns": moved,
        "constraints_at": {col: [c.id for c in cons] for col, cons in enforced.items()},
        "derived": {d.column: str(d.expression) for d in rules.derivations},
    }


def constrained_synthesiser(
    rules: RuleSet,
    data: pd.DataFrame | Sequence[str],
    *,
    random_seed: int | None = None,
    column_order: Sequence[str] | None = None,
    preferred_order: Sequence[str] | None = None,
    default_syn_method: MethodLike | None = None,
    special_syn_method: Mapping[str, MethodLike] | None = None,
    max_attempts: int = 100,
    fallback: bool = True,
    on_infeasible: InfeasiblePolicy = "warn",
    rule_features: bool = True,
) -> Synthesiser:
    """Create an (unfitted) synthpop-py ``Synthesiser`` that follows ``rules``.

    :param rules: the business rules.
    :param data: the original data, or just its column names.
    :param random_seed: passed to ``Synthesiser``.
    :param column_order: use this order instead of planning one; it is validated against the rules.
    :param preferred_order: the order to stay close to when planning (default: the data's column order).
    :param default_syn_method: as in ``Synthesiser``; also the base method of rule-aware columns.
    :param special_syn_method: as in ``Synthesiser``; a method given here for a rule-aware column
        becomes the base method that :class:`ConstrainedMethod` draws from.
    :param max_attempts: see :class:`ConstrainedMethod`.
    :param fallback: see :class:`ConstrainedMethod`.
    :param on_infeasible: see :class:`ConstrainedMethod`.
    :param rule_features: see :class:`ConstrainedMethod`.
    """
    columns = list(data.columns) if isinstance(data, pd.DataFrame) else list(data)
    plan = synthesis_plan(rules, columns, column_order, preferred_order)
    order = plan["column_order"]
    methods: dict[str, MethodLike] = dict(special_syn_method or {})

    for d in rules.derivations:
        methods[d.column] = DerivedMethod(d.expression, d.missing,
                                          base_method=methods.get(d.column, default_syn_method))
    # A derived column is never wrapped: a rule about it is enforced on the columns it follows from
    # (assign_constraints), so its computed value is never overwritten.
    for column, constraints in assign_constraints(rules, order).items():
        methods[column] = ConstrainedMethod(
            constraints, base_method=methods.get(column, default_syn_method),
            max_attempts=max_attempts, fallback=fallback, on_infeasible=on_infeasible,
            rule_features=rule_features, derivations=rules.derivations,
        )
    return Synthesiser(random_seed=random_seed, column_order=order,
                       default_syn_method=default_syn_method, special_syn_method=methods)


def merge_enforcement(reports: Sequence[Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """Add up enforcement reports (records of :func:`enforcement_report`) of several engines or batches.

    Counts are summed per column; ``redraw_rounds`` is the largest number of rounds any of them used.
    """
    out: dict[str, dict[str, Any]] = {}
    for report in reports:
        for row in report:
            total = out.setdefault(row["column"], {**row, **{k: 0 for k in row if k not in ("column", "rules")}})
            for key, value in row.items():
                if key == "redraw_rounds":
                    total[key] = max(total[key], value)
                elif key not in ("column", "rules"):
                    total[key] += value
    return list(out.values())


def enforcement_report(synthesiser: Synthesiser) -> pd.DataFrame:
    """What the rule-aware methods did during the last ``generate``: one row per column.

    Columns: rules enforced, rows invalid at the first draw, fixed by resampling,
    fixed by the fallback, infeasible (still violating), and redraw rounds used.
    """
    rows = []
    for column in synthesiser.column_order_:
        model = synthesiser.models_[column]
        report = getattr(model, "report_", None)
        if report is None:
            continue
        rows.append({
            "column": column,
            "rules": ", ".join(report["rules"]),
            "invalid_first_draw": report["rows_invalid_first_draw"],
            "fixed_by_resampling": report["fixed_by_resampling"],
            "fixed_by_fallback": report["fixed_by_fallback"],
            "infeasible": report["infeasible"],
            "redraw_rounds": report["attempts_used"],
        })
    return pd.DataFrame(rows)
