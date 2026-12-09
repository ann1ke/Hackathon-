"""The privacy boundary between the data and a language model.

The language model never sees a data row. All it gets is a :class:`DatasetCard`: column
names, types, missing shares, and the category labels of low-cardinality columns that occur
at least ``min_cell`` times. Counts that come back from deterministic tools pass through
:func:`suppress`, so small cells (fewer than ``min_cell`` rows) are never disclosed: the
usual small-cell rule of statistical disclosure control.

:class:`OutboundGuard` is a second line of defence. Before any request leaves the process,
it scans the payload for values of the data that were *not* disclosed on purpose (rare
categories, high-cardinality text) and blocks the request if one is found.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


class PrivacyViolation(RuntimeError):
    """A request to a language model would disclose data that the policy keeps private."""


@dataclass(frozen=True)
class PrivacyPolicy:
    """What may be shown to a language model.

    :param min_cell: counts below this are reported as ``"<min_cell"``; categories that
        occur fewer times are not named.
    :param max_categories: columns with more distinct values are treated as free text:
        their values are never named.
    :param disclose_numeric_range: if ``True``, numeric columns show a coarse range (5th
        and 95th percentile, 2 significant digits). Off by default.
    :param max_tool_calls: budget of deterministic tool calls per agent turn. Bounds how
        many aggregate queries a model can make (differencing attacks need many).
    """

    min_cell: int = 10
    max_categories: int = 30
    disclose_numeric_range: bool = False
    max_tool_calls: int = 60

    def __post_init__(self) -> None:
        if self.min_cell < 1:
            raise ValueError("min_cell must be at least 1")


def suppress(count: int | np.integer, policy: PrivacyPolicy) -> int | str:
    """A count as a model may see it: exact if 0 or at least ``min_cell``, else ``"<min_cell"``."""
    count = int(count)
    if count == 0 or count >= policy.min_cell:
        return count
    return f"<{policy.min_cell}"


def _is_unix_seconds(s: pd.Series) -> bool:
    values = s.dropna()
    if values.empty or not pd.api.types.is_numeric_dtype(values):
        return False
    integral = bool(np.all(np.mod(values.to_numpy(dtype=float), 1) == 0))
    # 1980-01-01 .. 2100-01-01 in seconds
    return integral and bool(values.min() >= 315_532_800) and bool(values.max() <= 4_102_444_800)


def _round_sig(x: float, digits: int = 2) -> float:
    if x == 0 or not np.isfinite(x):
        return float(x)
    return float(round(x, -int(np.floor(np.log10(abs(x)))) + digits - 1))


@dataclass(frozen=True)
class ColumnCard:
    name: str
    kind: str  # "categorical", "numeric" or "text"
    dtype: str
    missing: str  # e.g. "none", "<10 rows", "31%"
    values: tuple[str, ...] = ()  # disclosed category labels (each occurs >= min_cell times)
    hidden_values: int = 0  # distinct values not disclosed (rare, or the column is free text)
    integer_valued: bool | None = None
    hint: str = ""
    range: tuple[float, float] | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "kind": self.kind, "dtype": self.dtype, "missing": self.missing}
        if self.values:
            out["values"] = list(self.values)
        if self.hidden_values:
            out["values_not_disclosed"] = self.hidden_values
        if self.integer_valued is not None:
            out["integer_valued"] = self.integer_valued
        if self.hint:
            out["hint"] = self.hint
        if self.range is not None:
            out["approx_range_p5_p95"] = list(self.range)
        return out


@dataclass(frozen=True)
class DatasetCard:
    """A privacy-filtered description of a dataset: everything a model may know about it."""

    n_rows: int
    columns: tuple[ColumnCard, ...]
    policy: PrivacyPolicy = field(default_factory=PrivacyPolicy)

    @classmethod
    def from_frame(cls, df: pd.DataFrame, policy: PrivacyPolicy | None = None) -> DatasetCard:
        policy = policy or PrivacyPolicy()
        cards = []
        for col in df.columns:
            s = df[col]
            n_missing = int(s.isna().sum())
            if n_missing == 0:
                missing = "none"
            elif n_missing < policy.min_cell:
                missing = f"<{policy.min_cell} rows"
            else:
                missing = f"{round(100 * n_missing / len(df))}%"
            numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            n_distinct = int(s.nunique(dropna=True))
            if numeric:
                values = s.dropna().to_numpy(dtype=float)
                integral = bool(values.size) and bool(np.all(np.mod(values, 1) == 0))
                hint = "Unix timestamp in seconds; compare as numbers" if _is_unix_seconds(s) else ""
                rng = None
                if policy.disclose_numeric_range and values.size >= policy.min_cell:
                    lo, hi = np.quantile(values, [0.05, 0.95])
                    rng = (_round_sig(lo), _round_sig(hi))
                cards.append(ColumnCard(col, "numeric", str(s.dtype), missing, integer_valued=integral,
                                        hint=hint, range=rng))
            elif n_distinct <= policy.max_categories:
                counts = s.value_counts(dropna=True)
                shown = tuple(str(v) for v, c in counts.items() if c >= policy.min_cell)
                cards.append(ColumnCard(col, "categorical", str(s.dtype), missing, values=tuple(sorted(shown)),
                                        hidden_values=n_distinct - len(shown)))
            else:
                cards.append(ColumnCard(col, "text", str(s.dtype), missing, hidden_values=n_distinct,
                                        hint="free text or high-cardinality: values are not disclosed"))
        return cls(len(df), tuple(cards), policy)

    def column(self, name: str) -> ColumnCard:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    def disclosed_values(self, column: str) -> frozenset[str]:
        return frozenset(self.column(column).values)

    def as_dict(self) -> dict[str, Any]:
        return {"n_rows": self.n_rows, "small_counts_suppressed_below": self.policy.min_cell,
                "columns": [c.as_dict() for c in self.columns]}


_WORD = re.compile(r"\w", re.UNICODE)


class OutboundGuard:
    """Blocks a request that contains values of the data that were not disclosed on purpose.

    Sensitive tokens are the string values of the data that the :class:`DatasetCard` does
    not show (rare categories, free-text columns), unless they also appear in an *allowed*
    source: column names, disclosed categories, lookup tables or text the user wrote
    themselves. Short tokens (< ``min_length`` characters) are ignored to avoid matching
    ordinary words.
    """

    def __init__(self, df: pd.DataFrame, card: DatasetCard, allowed: Iterable[str] = (), min_length: int = 4):
        allowed_set = {str(a).casefold() for a in allowed}
        allowed_set |= {c.casefold() for c in card.names}
        for c in card.columns:
            allowed_set |= {v.casefold() for v in c.values}
        sensitive: set[str] = set()
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                continue
            disclosed = card.disclosed_values(col)
            for v in s.dropna().unique():
                text = str(v)
                if text in disclosed or len(text) < min_length or not _WORD.search(text):
                    continue
                if text.casefold() not in allowed_set:
                    sensitive.add(text)
        self._sensitive = sorted(sensitive, key=len, reverse=True)
        self._allowed = allowed_set
        self._pattern = re.compile("|".join(re.escape(t) for t in self._sensitive), re.IGNORECASE) \
            if self._sensitive else None

    def allow(self, texts: Iterable[str]) -> None:
        """Text the user wrote themselves may be repeated to the model."""
        new = {str(t).casefold() for t in texts}
        self._allowed |= new
        self._sensitive = [t for t in self._sensitive if t.casefold() not in new
                           and not any(t.casefold() in a for a in new)]
        self._pattern = re.compile("|".join(re.escape(t) for t in self._sensitive), re.IGNORECASE) \
            if self._sensitive else None

    @property
    def n_sensitive(self) -> int:
        return len(self._sensitive)

    def check(self, payload: Any) -> None:
        """Raise :class:`PrivacyViolation` if ``payload`` contains a sensitive value."""
        if self._pattern is None:
            return
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
        match = self._pattern.search(text)
        if match:
            # do not echo the value itself into logs or exceptions
            raise PrivacyViolation(
                f"blocked: the request contains a value of the data that is not disclosed "
                f"(at character {match.start()}, length {len(match.group(0))})"
            )


def allowed_from_tables(tables: Mapping[str, Mapping[Any, Any]]) -> set[str]:
    """All keys and values of user-provided lookup tables (user knowledge, not data)."""
    out: set[str] = set()
    for name, table in tables.items():
        out.add(str(name))
        for k, v in table.items():
            out.add(str(k))
            if isinstance(v, (list, tuple, set, frozenset)):
                out |= {str(x) for x in v}
            else:
                out.add(str(v))
    return out
