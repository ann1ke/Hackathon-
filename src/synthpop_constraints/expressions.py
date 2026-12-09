"""A small, safe expression language for row-level business rules.

Expressions are parsed with Python's :mod:`ast` module and checked against a
whitelist of node types, so a rule file can never execute arbitrary code.
They are evaluated column-wise (vectorised) on a :class:`pandas.DataFrame`.

Syntax
------
* Columns: ``\\`Column with spaces\\``` (backticks) or a bare identifier that is
  a column name or an alias.
* Literals: numbers, strings, ``True``/``False``, lists/tuples of literals.
* Arithmetic: ``+ - * / // %`` and unary ``-``.
* Comparisons: ``== != < <= > >=``, ``in`` and ``not in`` (chains allowed).
* Logic: ``and``, ``or``, ``not``; conditional ``a if cond else b``.
* Functions: ``isna(x)``, ``notna(x)``, ``all_notna(a, b, ...)``,
  ``any_na(a, b, ...)``, ``abs(x)``, ``round(x[, digits])``,
  ``minimum(a, b)``, ``maximum(a, b)``.
* Lookup tables: ``TABLE[key]``. On the right of ``in`` it is the set of
  allowed values for that key; elsewhere it is the value for that key.

Missing values
--------------
Missing values follow pandas semantics, so a rule written here gives the same
answer as the equivalent pandas code:

* any comparison with a missing value is ``False``, except ``!=``, which is ``True``;
* ``x in [...]`` is ``False`` when ``x`` is missing;
* arithmetic with a missing value gives a missing value;
* in ``and``/``or``/``not`` a missing value counts as ``False``.

Handle missing values explicitly with ``isna``/``notna`` where they matter.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

_BACKTICK = re.compile(r"`([^`]+)`")

_FUNCTIONS = {"isna", "notna", "all_notna", "any_na", "abs", "round", "minimum", "maximum"}

_ALLOWED_NODES = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.IfExp, ast.Call, ast.Name, ast.Load, ast.Constant, ast.List, ast.Tuple, ast.Subscript,
)


class ExpressionError(ValueError):
    """Raised when an expression cannot be parsed or uses unsupported syntax."""


@dataclass(frozen=True)
class Expression:
    """A compiled, validated rule expression.

    :param source: the expression text, as the user wrote it.
    :param aliases: optional mapping ``identifier -> column name``.
    :param tables: optional lookup tables ``name -> {key: value or list of values}``.
    """

    source: str
    aliases: Mapping[str, str] = field(default_factory=dict)
    tables: Mapping[str, Mapping[Any, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        placeholders: dict[str, str] = {}

        def _replace(match: re.Match) -> str:
            name = f"__col{len(placeholders)}__"
            placeholders[name] = match.group(1)
            return name

        text = _BACKTICK.sub(_replace, self.source)
        try:
            tree = ast.parse(text.strip(), mode="eval")
        except SyntaxError as exc:
            raise ExpressionError(f"cannot parse expression {self.source!r}: {exc.msg}") from exc

        columns: list[str] = []
        _validate(tree, self, placeholders, columns)
        object.__setattr__(self, "_tree", tree)
        object.__setattr__(self, "_placeholders", placeholders)
        object.__setattr__(self, "_columns", tuple(dict.fromkeys(columns)))

    @property
    def columns(self) -> tuple[str, ...]:
        """The data columns this expression reads, in order of first use."""
        return self._columns  # type: ignore[attr-defined]

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        """Evaluate on every row of ``df``; always returns a Series aligned with ``df``."""
        missing = [c for c in self.columns if c not in df.columns]
        if missing:
            raise KeyError(f"expression {self.source!r} needs columns that are not in the data: {missing}")
        result = _Evaluator(self, df).visit(self._tree.body)  # type: ignore[attr-defined]
        if not isinstance(result, pd.Series):
            result = pd.Series([result] * len(df), index=df.index)
        return result

    def evaluate_bool(self, df: pd.DataFrame) -> pd.Series:
        """Evaluate as a condition: missing counts as ``False``."""
        return _as_bool(self.evaluate(df))

    def __str__(self) -> str:
        return self.source


def _resolve_name(name: str, expr: Expression, placeholders: Mapping[str, str]) -> tuple[str, str]:
    """Classify an identifier as ``("column", name)`` or ``("table", name)``."""
    if name in placeholders:
        return "column", placeholders[name]
    if name in expr.tables:
        return "table", name
    if name in expr.aliases:
        return "column", expr.aliases[name]
    return "column", name


def _validate(node: ast.AST, expr: Expression, placeholders: Mapping[str, str], columns: list[str]) -> None:
    for child in ast.walk(node):
        if not isinstance(child, _ALLOWED_NODES):
            raise ExpressionError(f"unsupported syntax {type(child).__name__} in expression {expr.source!r}")
        if isinstance(child, ast.Call):
            if not isinstance(child.func, ast.Name) or child.func.id not in _FUNCTIONS:
                func = getattr(child.func, "id", ast.unparse(child.func))
                raise ExpressionError(
                    f"unknown function {func!r} in {expr.source!r}; allowed: {sorted(_FUNCTIONS)}"
                )
            if child.keywords:
                raise ExpressionError(f"keyword arguments are not supported in {expr.source!r}")
        if isinstance(child, ast.Subscript):
            if not isinstance(child.value, ast.Name) or child.value.id not in expr.tables:
                raise ExpressionError(
                    f"only lookup tables can be indexed in {expr.source!r}; known tables: {sorted(expr.tables)}"
                )
        if isinstance(child, ast.Constant) and not isinstance(child.value, (int, float, str, bool)):
            raise ExpressionError(f"unsupported constant {child.value!r} in {expr.source!r}")
    # collect column references (function names are not columns)
    func_names = {id(c.func) for c in ast.walk(node) if isinstance(c, ast.Call)}
    table_names = {id(c.value) for c in ast.walk(node) if isinstance(c, ast.Subscript)}
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and id(child) not in func_names and id(child) not in table_names:
            kind, name = _resolve_name(child.id, expr, placeholders)
            if kind == "table":
                raise ExpressionError(f"table {name!r} must be indexed, e.g. {name}[column], in {expr.source!r}")
            columns.append(name)


def _as_bool(value: Any) -> pd.Series | bool:
    if isinstance(value, pd.Series):
        if pd.api.types.is_bool_dtype(value.dtype):
            return value.astype("boolean").fillna(False).astype(bool)
        if pd.api.types.is_numeric_dtype(value.dtype):
            return value.notna() & (value.fillna(0) != 0)
        return pd.Series([bool(v) if not pd.isna(v) else False for v in value], index=value.index, dtype=bool)
    return bool(value) if not pd.isna(value) else False


class _TableLookup:
    """Per-row lookup result, materialised lazily depending on its context."""

    def __init__(self, table: Mapping[Any, Any], keys: pd.Series | Any) -> None:
        self.table = table
        self.keys = keys

    def values(self) -> pd.Series | Any:
        if isinstance(self.keys, pd.Series):
            return self.keys.map(lambda k: self.table.get(k, np.nan) if not pd.isna(k) else np.nan)
        return self.table.get(self.keys, np.nan)

    def contains(self, item: pd.Series | Any, index: pd.Index) -> pd.Series:
        keys = self.keys if isinstance(self.keys, pd.Series) else pd.Series([self.keys] * len(index), index=index)
        items = item if isinstance(item, pd.Series) else pd.Series([item] * len(index), index=index)
        sets = {k: frozenset(v) if isinstance(v, (list, tuple, set, frozenset)) else frozenset([v])
                for k, v in self.table.items()}
        empty: frozenset = frozenset()
        out = [
            (not pd.isna(i)) and (not pd.isna(k)) and i in sets.get(k, empty)
            for i, k in zip(items.to_numpy(dtype=object), keys.to_numpy(dtype=object), strict=True)
        ]
        return pd.Series(out, index=index, dtype=bool)


class _Evaluator(ast.NodeVisitor):
    def __init__(self, expr: Expression, df: pd.DataFrame) -> None:
        self.expr = expr
        self.df = df

    # leaves ---------------------------------------------------------------
    def visit_Constant(self, node: ast.Constant) -> Any:
        return node.value

    def visit_Name(self, node: ast.Name) -> Any:
        _, name = _resolve_name(node.id, self.expr, self.expr._placeholders)  # type: ignore[attr-defined]
        return self.df[name]

    def visit_List(self, node: ast.List) -> list:
        return [self.visit(e) for e in node.elts]

    visit_Tuple = visit_List

    def visit_Subscript(self, node: ast.Subscript) -> _TableLookup:
        table = self.expr.tables[node.value.id]  # type: ignore[attr-defined]
        return _TableLookup(table, self.visit(node.slice))

    # operators ------------------------------------------------------------
    def visit_BoolOp(self, node: ast.BoolOp) -> pd.Series | bool:
        values = [_as_bool(self._value(v)) for v in node.values]
        result = values[0]
        for v in values[1:]:
            result = (result & v) if isinstance(node.op, ast.And) else (result | v)
        return result

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        operand = self._value(node.operand)
        if isinstance(node.op, ast.Not):
            return ~_as_bool(operand) if isinstance(operand, pd.Series) else not _as_bool(operand)
        if isinstance(node.op, ast.USub):
            return -operand
        return +operand

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        left, right = self._value(node.left), self._value(node.right)
        ops = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
               ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b}
        try:
            return ops[type(node.op)](left, right)
        except TypeError as exc:
            raise ExpressionError(f"type error in {self.expr.source!r}: {exc}") from exc

    def visit_Compare(self, node: ast.Compare) -> pd.Series | bool:
        left = node.left
        result: pd.Series | bool = True
        for op, right in zip(node.ops, node.comparators, strict=True):
            part = self._compare(op, left, right)
            result = (result & part) if isinstance(result, pd.Series) or isinstance(part, pd.Series) else (
                result and part)
            left = right
        return result

    def _compare(self, op: ast.cmpop, left_node: ast.AST, right_node: ast.AST) -> pd.Series | bool:
        left = self._value(left_node)
        if isinstance(op, (ast.In, ast.NotIn)):
            right = self.visit(right_node)
            if isinstance(right, _TableLookup):
                inside = right.contains(left, self.df.index)
            elif isinstance(right, list):
                if isinstance(left, pd.Series):
                    inside = left.isin(right) & left.notna()
                else:
                    inside = (not pd.isna(left)) and left in right
            else:
                raise ExpressionError(f"'in' needs a list or a table lookup on the right in {self.expr.source!r}")
            return ~inside if isinstance(op, ast.NotIn) and isinstance(inside, pd.Series) else (
                (not inside) if isinstance(op, ast.NotIn) else inside)
        right = self._value(right_node)
        if not isinstance(left, pd.Series) and not isinstance(right, pd.Series):
            if pd.isna(left) or pd.isna(right):
                return isinstance(op, ast.NotEq)
        ops = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
               ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b}
        try:
            out = ops[type(op)](left, right)
        except TypeError as exc:
            raise ExpressionError(f"cannot compare in {self.expr.source!r}: {exc}") from exc
        if isinstance(out, pd.Series):
            # comparisons with missing values: False, except != which is True (pandas semantics)
            out = out.astype("boolean").fillna(isinstance(op, ast.NotEq)).astype(bool)
        return out

    def visit_IfExp(self, node: ast.IfExp) -> Any:
        cond = _as_bool(self._value(node.test))
        body, orelse = self._value(node.body), self._value(node.orelse)
        if not isinstance(cond, pd.Series):
            return body if cond else orelse
        body_s = body if isinstance(body, pd.Series) else pd.Series([body] * len(self.df), index=self.df.index)
        else_s = orelse if isinstance(orelse, pd.Series) else pd.Series([orelse] * len(self.df), index=self.df.index)
        return body_s.where(cond, else_s)

    def visit_Call(self, node: ast.Call) -> Any:
        name = node.func.id  # type: ignore[attr-defined]
        args = [self._value(a) for a in node.args]
        index = self.df.index

        def _series(x: Any) -> pd.Series:
            return x if isinstance(x, pd.Series) else pd.Series([x] * len(index), index=index)

        def _arity(n_min: int, n_max: int | None = None) -> None:
            n_max = n_min if n_max is None else n_max
            if not n_min <= len(args) <= n_max:
                raise ExpressionError(f"{name}() takes {n_min}..{n_max} arguments in {self.expr.source!r}")

        if name == "isna":
            _arity(1)
            return _series(args[0]).isna()
        if name == "notna":
            _arity(1)
            return _series(args[0]).notna()
        if name == "all_notna":
            _arity(1, 10_000)
            return pd.concat([_series(a).notna() for a in args], axis=1).all(axis=1)
        if name == "any_na":
            _arity(1, 10_000)
            return pd.concat([_series(a).isna() for a in args], axis=1).any(axis=1)
        if name == "abs":
            _arity(1)
            return abs(args[0])
        if name == "round":
            _arity(1, 2)
            digits = int(args[1]) if len(args) == 2 else 0
            return args[0].round(digits) if isinstance(args[0], pd.Series) else round(args[0], digits)
        if name in ("minimum", "maximum"):
            _arity(2)
            frame = pd.concat([_series(args[0]), _series(args[1])], axis=1)
            # missing if any argument is missing, like arithmetic
            res = frame.min(axis=1) if name == "minimum" else frame.max(axis=1)
            return res.where(frame.notna().all(axis=1))
        raise ExpressionError(f"unknown function {name!r}")  # pragma: no cover - blocked by _validate

    def _value(self, node: ast.AST) -> Any:
        value = self.visit(node)
        return value.values() if isinstance(value, _TableLookup) else value

    def generic_visit(self, node: ast.AST) -> Any:  # pragma: no cover - blocked by _validate
        raise ExpressionError(f"unsupported syntax {type(node).__name__} in {self.expr.source!r}")
