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


def base_columns(columns: Sequence[str], rules: RuleSet) -> set[str]:
    """``columns`` with every derived column replaced by the columns it is computed from (recursively).

    A derived column cannot be adjusted to satisfy a rule: its value follows from its inputs. A rule
    that mentions a derived column is therefore a rule about those inputs.
    """
    derived = {d.column: d.columns for d in rules.derivations}
    out: set[str] = set()
    todo, seen = list(columns), set()
    while todo:
        col = todo.pop()
        if col in seen:
            continue
        seen.add(col)
        if col in derived:
            todo += derived[col]
        else:
            out.add(col)
    return out


def dependencies(rules: RuleSet) -> dict[str, set[str]]:
    """``{column: columns that must be synthesised before it}``."""
    deps: dict[str, set[str]] = {}
    derived = {d.column for d in rules.derivations}
    for c in rules.constraints:
        if c.target is not None and c.target not in derived:   # a derived target cannot be adjusted: see below
            others = set(c.columns) - {c.target}
            # derived columns that follow from the target come after it; the rule then needs their other inputs
            after = {col for col in others & derived if c.target in base_columns([col], rules)}
            deps.setdefault(c.target, set()).update((others - after) | (base_columns(after, rules) - {c.target}))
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


def enforcement_column(constraint: Constraint, order: Sequence[str], rules: RuleSet | None = None) -> str:
    """The column at which ``constraint`` is enforced, given a synthesis order.

    With ``rules``, a derived column is never the enforcement column: its value is computed, so the
    rule is enforced at the last of the columns it is computed from (and of the rule's other columns).
    A ``target`` that names a derived column is ignored for the same reason.

    :raises OrderingError: if the constraint has a ``target`` that is not the
        last of its columns in ``order``.
    """
    position = {col: i for i, col in enumerate(order)}
    missing = [c for c in constraint.columns if c not in position]
    if missing:
        raise OrderingError(f"constraint {constraint.id}: columns {missing} are not synthesised")
    derived = {d.column for d in rules.derivations} if rules is not None else set()
    columns = base_columns(constraint.columns, rules) if derived else set(constraint.columns)
    if not columns:
        raise OrderingError(f"constraint {constraint.id} only involves columns that are computed from constants")
    last = max(columns, key=position.__getitem__)
    if constraint.target is not None and constraint.target not in derived and constraint.target != last:
        raise OrderingError(
            f"constraint {constraint.id} targets {constraint.target!r}, but {last!r} is synthesised after it. "
            "Use plan_column_order() or put the target after the rule's other columns."
        )
    return last


def assign_constraints(rules: RuleSet, order: Sequence[str]) -> dict[str, list[Constraint]]:
    """``{column: constraints enforced when that column is synthesised}``."""
    out: dict[str, list[Constraint]] = {}
    for c in rules.constraints:
        out.setdefault(enforcement_column(c, order, rules), []).append(c)
    return out
