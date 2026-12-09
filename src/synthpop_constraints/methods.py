"""Rule-aware synthesis methods that plug into synthpop-py via ``special_syn_method``.

* :class:`ConstrainedMethod` wraps any synthesis method (CART by default) and
  only returns values that satisfy the constraints acting on its column.
* :class:`DerivedMethod` computes a column from other columns (passive synthesis).

How :class:`ConstrainedMethod` chooses a value for one row
------------------------------------------------------------
1. Draw from the wrapped method, e.g. from the CART leaf the row falls in.
2. If the row violates a constraint, draw again *from the same conditional
   distribution* (only for the violating rows), up to ``max_attempts`` times.
   This is rejection sampling: the accepted value follows the wrapped
   method's distribution restricted to valid values, P(y | x, rules hold).
3. Rows that still violate fall back to the column's observed values (the
   marginal distribution of the original data), restricted to the values that
   are valid for that row, weighted by their frequency. If the drawn value was
   missing (or present), valid missing (or present) values are preferred, so
   the learned missingness pattern is kept where possible.
4. If no observed value is valid, the row is *infeasible*: the earlier columns
   leave no valid option. Depending on ``on_infeasible`` the method raises, or
   keeps the drawn value and warns. It never hides these rows: the counts of
   every step are in ``report_``.

Randomness comes from synthpop-py's ``RandomStateManager``, so results are
reproducible with ``Synthesiser(random_seed=...)``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import Literal, Self

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from synthpop.methods import BaseSynthMethod, CartMethod
from synthpop.reproducibility import RandomStateManager

from .expressions import Expression
from .rules import Constraint, Derivation

InfeasiblePolicy = Literal["raise", "warn", "ignore"]


class InfeasibleRowsError(RuntimeError):
    """No valid value exists for some rows, given the columns synthesised before."""


class RuleWarning(UserWarning):
    """Warnings about rules: violations in the original data or infeasible rows."""


def _new_method(method: BaseSynthMethod | Callable[[], BaseSynthMethod] | None) -> BaseSynthMethod:
    if method is None:
        return CartMethod()
    if isinstance(method, BaseSynthMethod):
        return clone(method)
    if callable(method):
        new = method()
        if not isinstance(new, BaseSynthMethod):
            raise TypeError(f"base_method factory returned {type(new).__name__}, not a BaseSynthMethod")
        return new
    raise TypeError(f"base_method must be a BaseSynthMethod, a factory or None, got {type(method).__name__}")


def _check_columns(needed: Sequence[str], available: Sequence[str], what: str, target: str) -> None:
    missing = [c for c in needed if c not in set(available)]
    if missing:
        raise ValueError(
            f"{what} for column {target!r} needs {missing}, which are not synthesised before {target!r}. "
            "Put them earlier in column_order (plan_column_order does this for you)."
        )


class DerivedMethod(BaseSynthMethod):
    """Passive synthesis: compute the column from earlier columns.

    :param expression: an :class:`~synthpop_constraints.expressions.Expression` over earlier columns.
    :param missing: ``"propagate"`` (value = expression, missing when the expression is missing) or
        ``"model"`` (``base_method`` learns *when* the value is missing; the expression gives the value).
    :param base_method: only used with ``missing="model"``; default ``CartMethod()``.
    """

    def __init__(self, expression: Expression | None = None, missing: str = "propagate",
                 base_method: BaseSynthMethod | Callable[[], BaseSynthMethod] | None = None) -> None:
        super().__init__()
        self.expression = expression
        self.missing = missing
        self.base_method = base_method

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
        if self.expression is None:
            raise ValueError("DerivedMethod needs an expression")
        if self.missing not in ("propagate", "model"):
            raise ValueError(f"missing must be 'propagate' or 'model', got {self.missing!r}")
        _check_columns(self.expression.columns, list(X.columns), "the derivation", str(y.name))
        self.target_name_ = y.name
        self.target_dtype_ = y.dtype
        self.feature_names_in_ = list(X.columns)
        if self.missing == "model":
            self.base_ = _new_method(self.base_method).fit(X, y)

        # Transparency: how well does the derivation describe the original data?
        computed = self.expression.evaluate(X)
        both = computed.notna() & y.notna()
        self.training_mismatches_ = int((both & (computed != y)).sum())
        self.training_missing_mismatches_ = int((computed.isna() != y.isna()).sum())
        if self.training_mismatches_:
            warnings.warn(
                f"derivation of {y.name!r} differs from the original data in {self.training_mismatches_} rows",
                RuleWarning, stacklevel=2,
            )
        if self.missing == "propagate" and self.training_missing_mismatches_:
            warnings.warn(
                f"derivation of {y.name!r}: missingness differs from the original data in "
                f"{self.training_missing_mismatches_} rows; consider missing='model'",
                RuleWarning, stacklevel=2,
            )
        return self

    def transform(self, X: pd.DataFrame) -> pd.Series:
        if not hasattr(self, "target_name_"):
            raise NotFittedError("DerivedMethod is not fitted yet")
        values = self.expression.evaluate(X)
        if self.missing == "model":
            present = self.base_.transform(X).notna().to_numpy()
            values = values.where(present)
        try:
            values = values.astype(self.target_dtype_)
        except (TypeError, ValueError):
            pass  # e.g. an integer column with missing values stays float
        return pd.Series(values.to_numpy(), index=X.index, name=self.target_name_)

    def get_feature_names_out(self, input_features=None):
        if not hasattr(self, "target_name_"):
            raise NotFittedError("DerivedMethod is not fitted yet")
        return [self.target_name_]


class ConstrainedMethod(BaseSynthMethod):
    """Synthesise a column with a base method, but only accept values that satisfy the constraints.

    :param constraints: the constraints enforced at this column. All their other columns
        must be synthesised before this one.
    :param base_method: the synthesis method to draw from; default ``CartMethod()``. May be an
        instance or a zero-argument factory such as ``tune_cart()``.
    :param max_attempts: maximum number of redraws from the base method for violating rows.
    :param fallback: if ``True``, rows that still violate after ``max_attempts`` get a value
        drawn from the observed values of the column that is valid for that row.
    :param on_infeasible: what to do with rows for which no valid value exists:
        ``"raise"`` an :class:`InfeasibleRowsError`, ``"warn"`` (keep the drawn value) or ``"ignore"``.
    :param rule_features: if ``True`` and the column has at most ``max_rule_features`` distinct
        values, the base method also gets one predictor per value: "is this value allowed by the
        rules for this row?" (0/1). The base method can then learn how often a value occurs
        *where it is allowed*, instead of having its probability mass rejected afterwards.
        Without this, a value that is allowed in few rows (such as 'confession', which needs a
        complete record) becomes rarer than in the original data.
    :param max_rule_features: maximum number of distinct values for ``rule_features``.
    :param derivations: derived columns of the rule set. A constraint may mention a derived column
        that is synthesised after this one (it is computed from this column): its value is then
        computed here to judge the rule, so the rule is enforced on the column it follows from.

    After ``transform``, ``report_`` holds the counts of each step.
    """

    def __init__(self, constraints: Sequence[Constraint] = (),
                 base_method: BaseSynthMethod | Callable[[], BaseSynthMethod] | None = None,
                 max_attempts: int = 100, fallback: bool = True,
                 on_infeasible: InfeasiblePolicy = "warn",
                 rule_features: bool = True, max_rule_features: int = 20,
                 derivations: Sequence[Derivation] = ()) -> None:
        super().__init__()
        self.derivations = derivations
        self.constraints = constraints
        self.base_method = base_method
        self.max_attempts = max_attempts
        self.fallback = fallback
        self.on_infeasible = on_infeasible
        self.rule_features = rule_features
        self.max_rule_features = max_rule_features

    # fitting ---------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
        if self.on_infeasible not in ("raise", "warn", "ignore"):
            raise ValueError(f"on_infeasible must be 'raise', 'warn' or 'ignore', got {self.on_infeasible!r}")
        if self.max_attempts < 0:
            raise ValueError("max_attempts must be >= 0")
        target = y.name
        # derived columns the constraints need that are not known yet: computed from X and the target
        known, needed = set(X.columns) | {target}, {col for c in self.constraints for col in c.columns}
        pending = [d for d in self.derivations if d.column not in known]
        while True:   # a needed derived column needs its inputs, which may be derived too
            more = {col for d in pending if d.column in needed for col in d.columns} - needed
            if not more:
                break
            needed |= more
        self.computed_: list[Derivation] = []
        while True:   # in an order in which each can be computed
            ready = [d for d in pending if d.column in needed and set(d.columns) <= known]
            if not ready:
                break
            self.computed_ += ready
            known |= {d.column for d in ready}
            pending = [d for d in pending if d.column not in known]
        for c in self.constraints:
            follows = {d.column for d in self.computed_}
            if target not in c.columns and not follows & set(c.columns):
                raise ValueError(f"constraint {c.id} does not involve column {target!r}")
            _check_columns([col for col in c.columns if col != target], sorted(known - {target}, key=str),
                           f"constraint {c.id}", str(target))
        self.target_name_ = target
        self.target_dtype_ = y.dtype
        self.feature_names_in_ = list(X.columns)

        counts = y.value_counts(dropna=False, sort=False)
        self.candidates_ = list(counts.index)
        self.candidate_weights_ = counts.to_numpy(dtype=float)

        self.rule_feature_values_ = []
        if self.rule_features and len(self.candidates_) <= self.max_rule_features:
            allowed = self._allowed(X, self.candidates_)
            # only informative features: allowed in some rows and not in others
            self.rule_feature_values_ = [v for v, col in zip(self.candidates_, allowed.T, strict=True)
                                         if 0 < col.sum() < len(col)]
        self.base_ = _new_method(self.base_method).fit(self._with_rule_features(X), y)

        # Transparency: the original data should follow the rules; report if it does not.
        frame = self._complete(X.assign(**{str(target): y.to_numpy()}))
        self.training_violations_ = {c.id: int(c.violations(frame).sum()) for c in self.constraints}
        broken = {k: v for k, v in self.training_violations_.items() if v}
        if broken:
            warnings.warn(f"the original data violates rules at column {target!r}: {broken}",
                          RuleWarning, stacklevel=2)
        return self

    # generation --------------------------------------------------------------
    def _complete(self, frame: pd.DataFrame) -> pd.DataFrame:
        """``frame`` plus the derived columns that follow from it and are needed by the constraints."""
        if not self.computed_:
            return frame
        frame = frame.copy()
        for d in self.computed_:
            frame[d.column] = d.expression.evaluate(frame)
        return frame

    def _invalid(self, frame: pd.DataFrame) -> pd.Series:
        frame = self._complete(frame)
        out = pd.Series(False, index=frame.index)
        for c in self.constraints:
            out |= c.violations(frame)
        return out

    def _allowed(self, rows: pd.DataFrame, values: Sequence, max_cells: int = 500_000) -> np.ndarray:
        """Boolean matrix (rows x values): would this value of the target satisfy the rules for this row?"""
        k = len(values)
        out = np.zeros((len(rows), k), dtype=bool)
        if k == 0 or len(rows) == 0:
            return out
        cand = pd.Series(list(values), dtype=self.target_dtype_).to_numpy(dtype=object)
        chunk = max(1, max_cells // k)
        for start in range(0, len(rows), chunk):
            part = rows.iloc[start:start + chunk]
            n = len(part)
            cross = part.loc[part.index.repeat(k)].reset_index(drop=True)
            cross[self.target_name_] = pd.Series(np.tile(cand, n), dtype=self.target_dtype_)
            out[start:start + n] = ~self._invalid(cross).to_numpy().reshape(n, k)
        return out

    def _with_rule_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """``X`` plus one 0/1 predictor per value in ``rule_feature_values_``."""
        if not self.rule_feature_values_:
            return X
        allowed = self._allowed(X, self.rule_feature_values_).astype(np.int8)
        names = [f"__allowed__[{v}]" for v in self.rule_feature_values_]
        return pd.concat([X, pd.DataFrame(allowed, index=X.index, columns=names)], axis=1)

    def transform(self, X: pd.DataFrame) -> pd.Series:
        if not hasattr(self, "base_"):
            raise NotFittedError("ConstrainedMethod is not fitted yet")
        target = self.target_name_
        X_base = self._with_rule_features(X)
        drawn = self.base_.transform(X_base)
        frame = X.copy()
        frame[target] = pd.Series(drawn.to_numpy(), index=X.index, dtype=self.target_dtype_)

        completed = self._complete(frame)
        initial = {c.id: int(c.violations(completed).sum()) for c in self.constraints}
        invalid = self._invalid(frame)
        n_initial = int(invalid.sum())
        attempts_used = 0
        seed = RandomStateManager.create_instance_seed() if n_initial else None

        # 2. rejection sampling from the base method's conditional distribution
        for attempt in range(1, self.max_attempts + 1):
            idx = invalid.index[invalid.to_numpy()]
            if len(idx) == 0:
                break
            attempts_used = attempt
            with RandomStateManager([seed, attempt]):
                redrawn = self.base_.transform(X_base.loc[idx])
            frame.loc[idx, target] = pd.Series(redrawn.to_numpy(), index=idx, dtype=self.target_dtype_)
            invalid.loc[idx] = self._invalid(frame.loc[idx]).to_numpy()
        n_after_resampling = int(invalid.sum())

        # 3. fallback: observed values that are valid for the row
        if n_after_resampling and self.fallback:
            rng = np.random.default_rng([seed, self.max_attempts + 1])
            idx = invalid.index[invalid.to_numpy()]
            chosen, ok = self._fallback(frame.loc[idx], rng)
            fixed = idx[ok]
            frame.loc[fixed, target] = pd.Series(chosen[ok], index=fixed, dtype=self.target_dtype_)
            invalid.loc[fixed] = False
        n_infeasible = int(invalid.sum())

        self.report_ = {
            "column": target,
            "rules": [c.id for c in self.constraints],
            "rows": len(X),
            "violations_first_draw": initial,
            "rows_invalid_first_draw": n_initial,
            "fixed_by_resampling": n_initial - n_after_resampling,
            "fixed_by_fallback": n_after_resampling - n_infeasible,
            "infeasible": n_infeasible,
            "attempts_used": attempts_used,
        }

        # 4. rows without any valid value
        if n_infeasible:
            message = (f"{n_infeasible} rows have no valid value for column {target!r} given the earlier columns "
                       f"(rules {[c.id for c in self.constraints]}).")
            if self.on_infeasible == "raise":
                raise InfeasibleRowsError(message)
            if self.on_infeasible == "warn":
                warnings.warn(message + " They keep the drawn value and still violate.", RuleWarning, stacklevel=2)
        return frame[target].rename(target)

    def _fallback(self, rows: pd.DataFrame, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """For each row, sample an observed value of the column that satisfies the constraints.

        :return: the chosen values, and a mask of the rows for which a valid value exists.
        """
        k = len(self.candidates_)
        cand = pd.Series(self.candidates_, dtype=self.target_dtype_)
        valid = self._allowed(rows, self.candidates_)
        # Keep the base method's decision on missingness where possible: if the drawn value
        # was missing (present), prefer a valid missing (present) candidate.
        same_missingness = rows[self.target_name_].isna().to_numpy()[:, None] == cand.isna().to_numpy()[None, :]
        preferred = valid & same_missingness
        valid = np.where(preferred.any(axis=1, keepdims=True), preferred, valid)
        weights = valid * self.candidate_weights_
        totals = weights.sum(axis=1)
        u = rng.random(len(rows)) * totals
        pick = (weights.cumsum(axis=1) <= u[:, None]).sum(axis=1).clip(max=k - 1)
        return cand.to_numpy(dtype=object)[pick], totals > 0

    def get_feature_names_out(self, input_features=None):
        if not hasattr(self, "target_name_"):
            raise NotFittedError("ConstrainedMethod is not fitted yet")
        return [self.target_name_]
