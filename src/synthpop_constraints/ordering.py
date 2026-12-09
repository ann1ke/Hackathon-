"""Synthesis order: which column each rule acts on, and an order that makes that possible.

synthpop-py synthesises column by column. A rule can only steer a column if
all other columns of the rule are already known at that moment. This module

* derives the dependencies that rules impose (``target`` after the other
  columns of its rule; a derived column after its inputs),
* computes a column order that respects them while staying as close as
  possible to a preferred order (stable topological sort),
* assigns every constraint to the column where it is enforced.
"""

from __future__ import annotations

from collections.abc import Sequence

from .rules import Constraint, RuleSet


class OrderingError(ValueError):
    """The rules impose dependencies that no column order can satisfy."""


def dependencies(rules: RuleSet) -> dict[str, set[str]]:
    """``{column: columns that must be synthesised before it}``."""
    deps: dict[str, set[str]] = {}
    for c in rules.constraints:
        if c.target is not None:
            deps.setdefault(c.target, set()).update(set(c.columns) - {c.target})
    for d in rules.derivations:
        deps.setdefault(d.column, set()).update(d.columns)
    return deps


def plan_column_order(columns: Sequence[str], rules: RuleSet, preferred: Sequence[str] | None = None) -> list[str]:
    """Return a column order that satisfies the rules' dependencies.

    Among all valid orders, this picks the one that stays closest to
    ``preferred`` (default: ``columns``): at each step it takes the earliest
    column in the preferred order whose dependencies are already placed. A
    column is only moved when a rule requires it.

    :raises OrderingError: if the dependencies contain a cycle.
    """
    preferred = list(preferred if preferred is not None else columns)
    if sorted(preferred) != sorted(columns):
        raise ValueError("preferred order must contain exactly the data columns")
    rules.validate_columns(columns)
    deps = {col: dep & set(columns) for col, dep in dependencies(rules).items()}
    rank = {col: i for i, col in enumerate(preferred)}

    placed: list[str] = []
    done: set[str] = set()
    remaining = list(preferred)
    while remaining:
        for col in remaining:
            if deps.get(col, set()) <= done:
                break
        else:
            raise OrderingError(
                "the rules impose a cyclic synthesis order between these columns: "
                f"{_describe_cycle(remaining, deps)}. Change a rule's 'target' or split the rule."
            )
        placed.append(col)
        done.add(col)
        remaining.remove(col)
        remaining.sort(key=rank.__getitem__)
    return placed


def _describe_cycle(remaining: list[str], deps: dict[str, set[str]]) -> str:
    blocked = {c: sorted(deps.get(c, set()) & set(remaining)) for c in remaining if deps.get(c, set()) & set(remaining)}
    return "; ".join(f"{c!r} needs {d}" for c, d in blocked.items())


def enforcement_column(constraint: Constraint, order: Sequence[str]) -> str:
    """The column at which ``constraint`` is enforced, given a synthesis order.

    :raises OrderingError: if the constraint has a ``target`` that is not the
        last of its columns in ``order``.
    """
    position = {col: i for i, col in enumerate(order)}
    missing = [c for c in constraint.columns if c not in position]
    if missing:
        raise OrderingError(f"constraint {constraint.id}: columns {missing} are not synthesised")
    last = max(constraint.columns, key=position.__getitem__)
    if constraint.target is not None and constraint.target != last:
        raise OrderingError(
            f"constraint {constraint.id} targets {constraint.target!r}, but {last!r} is synthesised after it. "
            "Use plan_column_order() or put the target after the rule's other columns."
        )
    return last


def assign_constraints(rules: RuleSet, order: Sequence[str]) -> dict[str, list[Constraint]]:
    """``{column: constraints enforced when that column is synthesised}``."""
    out: dict[str, list[Constraint]] = {}
    for c in rules.constraints:
        out.setdefault(enforcement_column(c, order), []).append(c)
    return out
