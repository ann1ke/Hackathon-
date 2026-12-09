"""Experimental, opt-in CalibratedCart. No changes to the production estimator."""

from importlib.metadata import version
from time import perf_counter

import numpy as np
import pandas as pd
from synthpop import utils
from synthpop.methods import CartMethod, tree_utils
from synthpop.methods.cart_synth import MissingValuePredictor, TreeClassifierMethod
from synthpop.reproducibility import RandomStateManager

from .calibrated import CalibratedCart
from .ordering import assign_constraints
from .synthesis import constrained_synthesiser, synthesis_plan


def cell_map(p, width, n, minimum, conditional):
    """Collapse weak cells globally or within each predictor level."""
    if not minimum:
        return np.arange(len(p), dtype=np.int32), p
    keep = np.rint(p * n) >= minimum
    groups = np.arange(len(p)) // width if conditional else np.zeros(len(p), int)
    groups[keep] = groups.max() + 1 + np.arange(keep.sum())
    _, idx = np.unique(groups, return_inverse=True)
    return idx.astype(np.int32), np.bincount(idx, weights=p)


def leaves(method, raw, k):
    encoded = {c: method.encoders_[c].transform(v) if c in method.encoders_ else v for c, v in raw.items()}
    matrix = tree_utils._build_feature_matrix(encoded, method.feature_order_)
    return method.tree_sampler_.sample_from_leaves(np.tile(method.tree_.apply(matrix), k))


class AdvancedCart(CalibratedCart):
    def __init__(
        self,
        draws=8,
        passes=7,
        bins=25,
        derived=None,
        minimum=0,
        conditional=False,
        shrink=0.0,
        damping=0.65,
        clip=20.0,
        tol=0.0,
        constraints=(),
        adaptive=False,
    ):
        super().__init__(draws, passes, bins, derived)
        self.minimum = minimum
        self.conditional = conditional
        self.shrink = shrink
        self.damping = damping
        self.clip = clip
        self.tol = tol
        self.constraints = constraints
        self.adaptive = adaptive

    def fit(self, X, y):
        if self.minimum < 0 or self.shrink < 0 or self.clip < 1 or self.tol < 0 or not 0 < self.damping <= 1:
            raise ValueError("Invalid regularization")
        self.training_n_ = len(y)
        self.calibration_seconds_ = 0.0
        self.cached_ = version("synthpop-py") == "1.0.0"
        return super().fit(X, y)

    def proposals(self, X, k):
        """Use DUO 1.0.0's fitted encoders, missingness tree and empirical sampler."""
        if not self.cached_:
            return CartMethod.transform(self, pd.concat([X] * k, ignore_index=True))
        m = self.method_
        raw = utils._to_standardised_array_dict(X[self.feature_names_in_])
        values = leaves(m, raw, k)
        h = m.missing_handler_
        if isinstance(h, MissingValuePredictor):
            if h._all_missing:
                values = np.full(len(values), np.nan)
            elif not h._none_missing:
                mask = leaves(h, raw, k).astype(bool)
                values = np.array(values, copy=True, dtype=h.target_dtype_)
                values[mask] = np.nan
        else:
            values = h.post_synth_transform(raw, values)
        if isinstance(m, TreeClassifierMethod):
            values = values.astype(utils.str_dtype, copy=False)
        return pd.Series(values, name=self.target_name_, dtype=self.target_dtype_)

    def transform(self, X):
        n = len(X)
        if n < 256 or not self.tables_:
            return super().transform(X)
        k = min(4, self.draws) if self.adaptive and self.target_bins_.size <= 3 else self.draws
        pool = self.proposals(X, k)
        start = perf_counter()
        target = self.target_bins_.codes(pool).reshape(k, n)
        codes = {c: b.codes(X[c]) for c, b, _ in self.tables_}
        weights = np.full((k, n), 1 / k)
        if self.constraints:
            prior = list(set().union(*(c.columns for c in self.constraints)) - {pool.name})
            frame = pd.concat([X[prior]] * k, ignore_index=True)
            frame[pool.name] = pool
            for constraint in self.constraints:
                weights[constraint.violations(frame).to_numpy(bool).reshape(k, n)] = 0
            # Empty support is delegated to the original rejection and fallback wrapper.
            weights[:, weights.sum(axis=0) == 0] = 1 / k
            weights /= weights.sum(axis=0)
        tables = []

        def add(source, width, values):
            for c, _, p in source:
                mapping, prob = cell_map(p, width, self.training_n_, self.minimum, self.conditional)
                if len(prob) < 2:
                    continue
                ids = mapping[codes[c] * width + values]
                expected = prob * n
                if self.shrink:
                    # Shrink toward the available conditional proposal distribution.
                    prior = np.bincount(ids.ravel(), weights.ravel(), minlength=len(prob))
                    support = prob * self.training_n_
                    expected = prior + (expected - prior) * support / (support + self.shrink)
                    expected *= n / expected.sum()
                tables.append((ids, expected))

        add(self.tables_, self.target_bins_.size, target)
        if self.extra_:
            prior = [c for c in self.derived.columns if c != pool.name]
            frame = pd.concat([X[prior]] * k, ignore_index=True)
            frame[pool.name] = pool
            add(
                self.extra_,
                self.derived_bins_.size,
                self.derived_bins_.codes(self.derived.evaluate(frame)).reshape(k, n),
            )
        for _ in range(self.passes):
            if self.tol:
                previous = weights.copy()
            for ids, expected in tables:
                observed = np.bincount(ids.ravel(), weights.ravel(), minlength=len(expected))
                ratio = np.clip((expected + 1) / (observed + 1), 1 / self.clip, self.clip)
                weights *= np.power(ratio, self.damping)[ids]
                weights /= weights.sum(axis=0)
            if self.tol and np.abs(weights - previous).sum() / n < self.tol:
                break
        rng = RandomStateManager.create_rng(self.seed_)
        chosen = (np.cumsum(weights[:-1], axis=0) < rng.random(n)).sum(axis=0)
        result = pool.iloc[chosen * n + np.arange(n)]
        result.index = X.index
        self.calibration_seconds_ += perf_counter() - start
        return result


def advanced_model(x, rules, seed, filter_rules=False, **cfg):
    order = synthesis_plan(rules, x.columns)["column_order"]
    derived = {max(d.expression.columns, key=order.index): d.expression for d in rules.derivations}
    constraints = assign_constraints(rules, order) if filter_rules else {}
    methods = {
        c: AdvancedCart(**cfg, derived=derived.get(c), constraints=tuple(constraints.get(c, ())))
        for c in set(derived) | set(constraints)
    }
    return constrained_synthesiser(
        rules,
        x,
        random_seed=seed,
        on_infeasible="raise",
        default_syn_method=AdvancedCart(**cfg),
        special_syn_method=methods,
    )
