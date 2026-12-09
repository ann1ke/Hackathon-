"""Optional batch calibration of CART proposals using earlier variables only."""

import numpy as np
import pandas as pd
from synthpop.methods import CartMethod
from synthpop.reproducibility import RandomStateManager


class Bins:
    """Reference quantiles or categorical levels, with missingness as a separate bin."""

    def __init__(self, s, bins):
        self.numeric = pd.api.types.is_numeric_dtype(s) and s.nunique() > bins
        if self.numeric:
            self.edges = np.unique(np.quantile(s.dropna(), np.linspace(0, 1, bins + 1)))[1:-1]
            self.size = len(self.edges) + 2
        else:
            self.levels = pd.Index(s.dropna().unique())
            self.size = len(self.levels) + 1

    def codes(self, s):
        if self.numeric:
            return np.where(
                s.isna(), 0, np.searchsorted(self.edges, s.to_numpy(dtype=float, na_value=np.nan), side="right") + 1
            )
        return self.levels.get_indexer(s) + 1


class CalibratedCart(CartMethod):
    """Choose one of several CART draws per row using damped contingency table updates."""

    def __init__(self, draws=4, passes=4, bins=20, derived=None):
        super().__init__()
        self.draws = draws
        self.passes = passes
        self.bins = bins
        self.derived = derived

    def fit(self, X, y):
        if self.draws < 2 or self.passes < 1 or self.bins < 2:
            raise ValueError("Invalid calibration settings")
        super().fit(X, y)
        self.seed_ = RandomStateManager.create_instance_seed()
        self.target_bins_ = Bins(y, self.bins)
        w = self.target_bins_.size
        target = self.target_bins_.codes(y)
        self.tables_ = []
        for c in X:
            if str(c).startswith("__allowed__") or X[c].nunique() > 128 and not pd.api.types.is_numeric_dtype(X[c]):
                continue
            b = Bins(X[c], self.bins)
            if w * b.size > 20000:
                continue
            counts = np.bincount(b.codes(X[c]) * w + target, minlength=b.size * w)
            self.tables_.append((c, b, counts / len(y)))
        self.extra_ = []
        if self.derived is not None:
            if y.name not in self.derived.columns or not set(self.derived.columns) <= (set(X) | {y.name}):
                raise ValueError("Derivation needs target and earlier predictors only")
            z = self.derived.evaluate(X.assign(**{y.name: y}))
            self.derived_bins_ = Bins(z, self.bins)
            zcodes = self.derived_bins_.codes(z)
            for c, b, _ in self.tables_:
                width = self.derived_bins_.size
                if b.size * width <= 20000:
                    counts = np.bincount(b.codes(X[c]) * width + zcodes, minlength=b.size * width)
                    self.extra_.append((c, b, counts / len(y)))
        return self

    def transform(self, X):
        n = len(X)
        if n < 256 or not self.tables_:
            return super().transform(X)
        k = self.draws
        pool = super().transform(pd.concat([X] * k, ignore_index=True))
        target = self.target_bins_.codes(pool).reshape(k, n)
        tables = [
            ((b.codes(X[c]) * self.target_bins_.size + target).astype(np.int32), p * n) for c, b, p in self.tables_
        ]
        if self.extra_:
            prior = [c for c in self.derived.columns if c != pool.name]
            frame = pd.concat([X[prior]] * k, ignore_index=True)
            frame[pool.name] = pool
            z = self.derived_bins_.codes(self.derived.evaluate(frame)).reshape(k, n)
            tables.extend(
                ((b.codes(X[c]) * self.derived_bins_.size + z).astype(np.int32), p * n) for c, b, p in self.extra_
            )
        weights = np.full((k, n), 1 / k)
        for _ in range(self.passes):
            for ix, expected in tables:
                observed = np.bincount(ix.ravel(), weights.ravel(), minlength=len(expected))
                ratio = np.clip((expected + 1) / (observed + 1), 0.05, 20)
                weights *= np.power(ratio, 0.65)[ix]
                weights /= weights.sum(axis=0)
        rng = RandomStateManager.create_rng(self.seed_)
        chosen = (np.cumsum(weights[:-1], axis=0) < rng.random(n)).sum(axis=0)
        result = pool.iloc[chosen * n + np.arange(n)]
        result.index = X.index
        return result
