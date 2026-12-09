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
REDACTED = "[redacted]"


class Fixed(str):
    """Text that ships with the application: prompt instructions, tool schemas, fixed sentences.

    It is written by us, not derived from any dataset, so it cannot disclose a data value even when
    one of its words happens to equal a value of the data. The guard does not scan a ``Fixed`` string.

    The marker is about *where the text comes from*, never about what it says: the same word in a
    tool result, a validation message or any other string is scanned as usual. Any operation that
    builds a new string (``+``, ``format``, ``join``, a JSON round trip) gives a plain ``str``, which
    is scanned in full. Never wrap dynamic content in ``Fixed``.
    """

    __slots__ = ()


class Composed(str):
    """A message made of fixed application text and dynamic parts; see :func:`compose`."""

    parts: tuple[str, ...] = ()


def compose(*parts: str, sep: str = "\n\n") -> Composed:
    """Join ``parts`` (with blank lines by default), remembering which parts are :class:`Fixed`.

    The guard scans every part that is not ``Fixed``; the fixed parts are the application's own headings
    and instructions. Nothing is skipped because a neighbour is trusted.
    """
    pieces: list[str] = []
    for i, part in enumerate(parts):
        if i and sep:
            pieces.append(Fixed(sep))
        pieces.append(part)
    out = Composed("".join(pieces))
    out.parts = tuple(pieces)
    return out


def fixed_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    """``fields`` with its keys marked as :class:`Fixed`: for dictionaries whose keys are field names written
    in the code (``{"error": ...}``). The values keep their own status and are scanned as usual."""
    return {Fixed(k): v for k, v in fields.items()}


def dumps(obj: Any) -> Composed:
    """``json.dumps(obj, ensure_ascii=False)`` that remembers which keys and strings are :class:`Fixed`.

    Used for tool results: field names and fixed instructions written in the code stay recognisable as
    application text, every other string is dynamic and scanned by the guard, now and on every later turn.
    """
    pieces: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            pieces.append(Fixed("{"))
            for i, (key, item) in enumerate(value.items()):
                if i:
                    pieces.append(Fixed(", "))
                text = json.dumps(str(key), ensure_ascii=False)
                pieces.extend([Fixed(text) if isinstance(key, Fixed) else text, Fixed(": ")])
                walk(item)
            pieces.append(Fixed("}"))
        elif isinstance(value, (list, tuple, set, frozenset)):
            pieces.append(Fixed("["))
            for i, item in enumerate(value):
                if i:
                    pieces.append(Fixed(", "))
                walk(item)
            pieces.append(Fixed("]"))
        else:
            text = json.dumps(value, ensure_ascii=False, default=str)
            pieces.append(Fixed(text) if isinstance(value, Fixed) else text)

    walk(obj)
    out = Composed("".join(pieces))
    out.parts = tuple(pieces)
    return out


def mark_fixed(obj: Any) -> Any:
    """A copy of a constant structure (a tool schema) with every string, keys included, marked as :class:`Fixed`."""
    if isinstance(obj, str):
        return Fixed(obj)
    if isinstance(obj, Mapping):
        return {mark_fixed(k): mark_fixed(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [mark_fixed(v) for v in obj]
    return obj


class OutboundGuard:
    """Blocks a request that contains values of the data that were not disclosed on purpose.

    Sensitive tokens are the string values of the data that the :class:`DatasetCard` does
    not show (rare categories, free-text columns), unless they also appear in an *allowed*
    source: column names, disclosed categories, lookup tables or text the user wrote
    themselves. Short tokens (< ``min_length`` characters) are ignored to avoid matching
    ordinary words.

    Two things are not a disclosure, and each is scoped to the place where it occurs:

    * :class:`Fixed` application text (prompt instructions, tool schemas) is not scanned: it is the
      same for every dataset. The same word anywhere else is still checked.
    * A sensitive token that lies entirely inside an occurrence of a deliberately disclosed text
      (a column name, an alias, a lookup-table entry, a disclosed label) is that text, not the
      value: the column name ``"Region or city"`` may be sent although ``"city"`` is also a hidden
      label. Outside such an occurrence the token is blocked as before, and the occurrence must be the
      whole text: a name that runs on into more letters or digits shelters nothing.

    Everything else is scanned wherever it appears: the dataset card, tool results, validation
    messages, the model's own messages and every later turn. Strings that hold JSON (tool results,
    tool-call arguments) are also scanned after decoding, so escaping cannot hide a value.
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
        self._compile()

    def _compile(self) -> None:
        self._pattern = re.compile("|".join(re.escape(t) for t in self._sensitive), re.IGNORECASE) \
            if self._sensitive else None
        # disclosed texts that contain a sensitive token: an occurrence of one of them shelters that token
        tokens = [t.casefold() for t in self._sensitive]
        shelters = sorted((a for a in self._allowed if any(t in a and t != a for t in tokens)), key=len, reverse=True)
        # ... as a whole: not when more letters or digits follow or precede it ("Region or city" does not
        # shelter anything in "Region or citywide")
        self._shelters = re.compile("|".join(rf"(?<!\w){re.escape(a)}(?!\w)" for a in shelters),
                                    re.IGNORECASE) if shelters else None

    def allow(self, texts: Iterable[str]) -> None:
        """Text the user wrote themselves may be repeated to the model."""
        new = {str(t).casefold() for t in texts}
        self._allowed |= new
        self._sensitive = [t for t in self._sensitive if t.casefold() not in new
                           and not any(t.casefold() in a for a in new)]
        self._compile()

    @property
    def n_sensitive(self) -> int:
        return len(self._sensitive)

    # --- scanning --------------------------------------------------------------------------------
    def _findings(self, text: str) -> list[tuple[int, int]]:
        """Spans of sensitive tokens in ``text`` that are not inside an occurrence of a disclosed text."""
        if self._pattern is None or not text:
            return []
        sheltered: list[tuple[int, int]] = []
        if self._shelters is not None:
            pos = 0
            while (m := self._shelters.search(text, pos)) is not None:
                sheltered.append(m.span())
                pos = m.start() + 1   # overlapping occurrences count too
        found: list[tuple[int, int]] = []
        pos = 0
        while (m := self._pattern.search(text, pos)) is not None:
            start, end = m.span()
            if not any(a <= start and end <= b for a, b in sheltered):
                found.append((start, end))
            pos = start + 1           # a longer value may start inside a permitted match
        return found

    def _strings(self, obj: Any, path: str = "request") -> Iterable[tuple[str, str]]:
        """Every string of ``obj`` that can carry dataset values, with its place in the request."""
        if isinstance(obj, Fixed):
            return
        if isinstance(obj, Composed):
            if "".join(obj.parts) == obj:                # untouched since compose(): scan its dynamic parts
                for i, part in enumerate(obj.parts):
                    yield from self._strings(part, f"{path}, part {i + 1}")
                return
            obj = str(obj)                               # anything else: scan all of it
        if isinstance(obj, str):
            yield path, obj
            if obj[:1] in ('[', '{', '"'):               # JSON in a string: tool results, tool-call arguments
                try:
                    inner = json.loads(obj)
                except ValueError:
                    return
                yield from self._strings(inner, path + " (decoded)")
        elif isinstance(obj, Mapping):
            for key, value in obj.items():
                yield from self._strings(key, f"{path}.{key} (key)" if not isinstance(key, Fixed) else path)
                yield from self._strings(value, f"{path}.{key}")
        elif isinstance(obj, (list, tuple, set, frozenset)):
            for i, value in enumerate(obj):
                yield from self._strings(value, f"{path}[{i}]")
        elif obj is not None and not isinstance(obj, (bool, int, float)):
            yield path, str(obj)

    def check(self, payload: Any) -> None:
        """Raise :class:`PrivacyViolation` if ``payload`` contains a sensitive value."""
        if self._pattern is None:
            return
        for path, text in self._strings(payload):
            found = self._findings(text)
            if found:
                start, end = found[0]
                # say where, never what: the value itself must not reach logs or exceptions
                raise PrivacyViolation(
                    f"blocked: the request contains a value of the data that is not disclosed "
                    f"(in {_safe_path(path)}, at character {start}, length {end - start})"
                )

    def redact(self, obj: Any) -> tuple[Any, int]:
        """A copy of ``obj`` in which every sensitive value is replaced by ``[redacted]``, and how many were.

        For content that is produced from the data on the way to the model (tool results, validation
        messages): an undisclosed value is removed at its source, before it is logged or sent.
        """
        count = 0

        def clean(value: Any) -> Any:
            nonlocal count
            if isinstance(value, (Fixed, bool, int, float)) or value is None:
                return value
            if isinstance(value, str):
                found = self._findings(str(value))
                if not found:
                    return value
                count += len(found)
                out, last = [], 0
                for start, end in found:
                    if start < last:      # overlapping values: already covered
                        continue
                    out += [value[last:start], REDACTED]
                    last = end
                return "".join(out) + value[last:]
            if isinstance(value, Mapping):
                return {clean(k): clean(v) for k, v in value.items()}
            if isinstance(value, (list, tuple, set, frozenset)):
                return [clean(v) for v in value]
            return clean(str(value))

        return clean(obj), count


def _safe_path(path: str) -> str:
    """The place of a finding without any text that could come from the data (dictionary keys are dropped
    unless they are the fixed fields of a chat request)."""
    known = {"messages", "tools", "response_format", "content", "tool_calls", "function", "arguments", "name",
             "role", "tool_call_id"}
    return re.sub(r"\.([^.\[\] ,(]+)", lambda m: m.group(0) if m.group(1) in known else ".<field>", path)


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
