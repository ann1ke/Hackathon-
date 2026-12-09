"""Business rules as data: constraints and derived columns.

A :class:`RuleSet` is dataset-agnostic. It holds

* :class:`Constraint` objects: ``if <condition> then <requirement>`` per row.
  A row violates the constraint when the condition is true and the requirement
  is not.
* :class:`Derivation` objects: a column that follows from other columns
  (passive synthesis), such as a difference of two ages.
* lookup tables and column aliases used by the expressions.

Rule sets can be written in TOML or JSON (no extra dependencies) or built in
Python. They are evaluated independently of synthesis with :meth:`RuleSet.check`,
so rule compliance can be used as a quality metric on any dataset.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from .expressions import Expression

MissingPolicy = Literal["propagate", "model"]


@dataclass(frozen=True)
class Constraint:
    """A row-level rule: ``if condition then requirement``.

    :param id: short identifier, used in reports.
    :param then: requirement expression; must be true for every row where ``when`` holds.
    :param when: optional condition expression; if omitted the requirement always applies.
    :param target: the column that is adjusted to satisfy the rule during synthesis.
        All other columns of the rule are synthesised before it (see
        :func:`~synthpop_constraints.ordering.plan_column_order`).
        If omitted, the rule is enforced at whichever of its columns is synthesised last.
    :param description: human readable explanation.
    """

    id: str
    then: Expression
    when: Expression | None = None
    target: str | None = None
    description: str = ""

    @property
    def columns(self) -> tuple[str, ...]:
        cols = list(self.when.columns) if self.when is not None else []
        cols += list(self.then.columns)
        return tuple(dict.fromkeys(cols))

    def violations(self, df: pd.DataFrame) -> pd.Series:
        """Boolean Series: ``True`` where a row violates this constraint."""
        required = self.then.evaluate_bool(df)
        if self.when is None:
            return ~required
        return self.when.evaluate_bool(df) & ~required

    def __str__(self) -> str:
        cond = f"if {self.when} " if self.when is not None else ""
        return f"[{self.id}] {cond}then {self.then}"


@dataclass(frozen=True)
class Derivation:
    """A column computed from other columns instead of being synthesised.

    :param column: the derived column.
    :param expression: how to compute it.
    :param missing: ``"propagate"``: the column is exactly the expression (missing
        when the expression is missing). ``"model"``: the base synthesis method
        decides *whether* the value is missing (learned from the data), the
        expression decides *what* the value is.
    """

    column: str
    expression: Expression
    missing: MissingPolicy = "propagate"
    description: str = ""

    def __post_init__(self) -> None:
        if self.missing not in ("propagate", "model"):
            raise ValueError(f"Derivation.missing must be 'propagate' or 'model', got {self.missing!r}")
        if self.column in self.expression.columns:
            raise ValueError(f"derived column {self.column!r} cannot depend on itself")

    @property
    def columns(self) -> tuple[str, ...]:
        return self.expression.columns


@dataclass(frozen=True)
class RuleSet:
    """A collection of constraints and derivations for one dataset."""

    constraints: tuple[Constraint, ...] = ()
    derivations: tuple[Derivation, ...] = ()
    aliases: Mapping[str, str] = field(default_factory=dict)
    tables: Mapping[str, Mapping[Any, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ids = [c.id for c in self.constraints]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate constraint ids: {dupes}")
        derived = [d.column for d in self.derivations]
        dupes = sorted({c for c in derived if derived.count(c) > 1})
        if dupes:
            raise ValueError(f"column derived more than once: {dupes}")
        for c in self.constraints:
            if c.target is not None and c.target not in c.columns:
                raise ValueError(f"constraint {c.id}: target {c.target!r} is not one of its columns {c.columns}")

    # construction ----------------------------------------------------------
    def expression(self, source: str) -> Expression:
        """Compile an expression with this rule set's aliases and tables."""
        return Expression(source, aliases=dict(self.aliases), tables=dict(self.tables))

    @classmethod
    def from_dict(cls, spec: Mapping[str, Any]) -> RuleSet:
        """Build a rule set from a plain mapping (the parsed form of a TOML/JSON file).

        Expected keys: ``aliases`` (``{name: column}``), ``tables``
        (``{name: {key: value or [values]}}``), ``rules`` (list of
        ``{id, if?, then, target?, description?}``) and ``derive`` (list of
        ``{column, expression, missing?, description?}``).
        """
        unknown = set(spec) - {"aliases", "tables", "rules", "derive", "meta"}
        if unknown:
            raise ValueError(f"unknown keys in rule specification: {sorted(unknown)}")
        aliases = dict(spec.get("aliases", {}))
        tables = {name: dict(t) for name, t in spec.get("tables", {}).items()}
        base = cls(aliases=aliases, tables=tables)

        def _alias(name: str | None) -> str | None:
            return aliases.get(name, name) if name is not None else None

        constraints = []
        for i, r in enumerate(spec.get("rules", [])):
            unknown = set(r) - {"id", "if", "then", "target", "description"}
            if unknown:
                raise ValueError(f"rule #{i + 1}: unknown keys {sorted(unknown)}")
            if "then" not in r:
                raise ValueError(f"rule #{i + 1}: 'then' is required")
            constraints.append(Constraint(
                id=str(r.get("id", i + 1)),
                when=base.expression(r["if"]) if r.get("if") else None,
                then=base.expression(r["then"]),
                target=_alias(r.get("target")),
                description=r.get("description", ""),
            ))
        derivations = []
        for i, d in enumerate(spec.get("derive", [])):
            unknown = set(d) - {"column", "expression", "missing", "description"}
            if unknown:
                raise ValueError(f"derivation #{i + 1}: unknown keys {sorted(unknown)}")
            derivations.append(Derivation(
                column=_alias(d["column"]),
                expression=base.expression(d["expression"]),
                missing=d.get("missing", "propagate"),
                description=d.get("description", ""),
            ))
        return cls(tuple(constraints), tuple(derivations), aliases, tables)

    @classmethod
    def from_file(cls, path: str | Path) -> RuleSet:
        """Load a rule set from a ``.toml`` or ``.json`` file."""
        path = Path(path)
        if path.suffix == ".toml":
            with path.open("rb") as f:
                return cls.from_dict(tomllib.load(f))
        if path.suffix == ".json":
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        raise ValueError(f"unsupported rule file type {path.suffix!r}; use .toml or .json")

    def replace(self, *, constraints: Iterable[Constraint] | None = None,
                derivations: Iterable[Derivation] | None = None) -> RuleSet:
        """A copy with other constraints and/or derivations (same aliases and tables)."""
        return RuleSet(
            tuple(self.constraints if constraints is None else constraints),
            tuple(self.derivations if derivations is None else derivations),
            self.aliases, self.tables,
        )

    # inspection ------------------------------------------------------------
    @property
    def columns(self) -> tuple[str, ...]:
        cols: list[str] = []
        for c in self.constraints:
            cols += c.columns
        for d in self.derivations:
            cols += [d.column, *d.columns]
        return tuple(dict.fromkeys(cols))

    def validate_columns(self, columns: Sequence[str]) -> None:
        """Raise if a rule refers to a column that is not in ``columns``."""
        missing = [c for c in self.columns if c not in set(columns)]
        if missing:
            raise ValueError(f"rules refer to columns that are not in the data: {missing}")

    def violations(self, df: pd.DataFrame) -> pd.DataFrame:
        """One boolean column per constraint id: ``True`` marks a violating row."""
        return pd.DataFrame({c.id: c.violations(df) for c in self.constraints}, index=df.index)

    def check(self, df: pd.DataFrame) -> pd.DataFrame:
        """Number and share of violating rows per constraint."""
        v = self.violations(df)
        n = len(df)
        return pd.DataFrame([
            {"rule": c.id, "description": c.description, "violations": int(v[c.id].sum()),
             "percentage": round(100 * float(v[c.id].sum()) / n, 2) if n else 0.0}
            for c in self.constraints
        ])
