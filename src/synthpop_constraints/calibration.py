"""Pairwise calibration by selection: pick rows from a pool of rule-valid synthetic rows.

The rule engine generates every row; this module only decides *which* of the
generated rows to keep. Because business rules are row-level, any subset of
valid rows is valid. Rows are never edited and never drawn from the real data.

Method (raking / iterative proportional fitting on rows):

1. Discretise every column with bins learned from the reference data
   (quantiles for numeric columns, levels for others, missing as its own level).
2. For every column and every pair of columns, the target is the reference table.
   Two-way cells with fewer than ``min_count`` reference rows (including cells the
   reference does not have at all) are pooled: they share one target, their total. How
   the pool spreads its rows over those sparse cells is left as the engine made it, so
   the selection does not chase single records. A higher ``min_count`` fits the sample less.
3. Row weights are multiplied by ``target / current`` table by table, for a few
   passes. Weights are capped so that no row can be kept with probability > 1:
   the frequency of any generated row rises by at most ``pool size / n``.
4. ``n`` rows are drawn without replacement (systematic sampling).

Privacy guard (``privacy_guard=True``): fitting tables of the real data pulls the selection
toward the real records. The guard adds one more table to the raking: the distance of each pool
row to its closest real record, binned, with the *pool's own* shares as target. The selected rows
are then no closer to real records than the rows the engine generates by itself, at every
threshold of the grid. A pool row equal to a real record gets weight 0: it is never selected.
The same holds for near-copies (one column differs) when they are rare, see ``privacy.disclosive_rows``.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

__all__ = ["PairwiseCalibrator"]

# thresholds (pool quantiles) of the distance to the closest real record; dense where it matters
GUARD_QUANTILES = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15,
                   0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class _Codes:
    """Integer codes for one column: 0 = missing, 1.. = quantile bin or level, last = unseen level."""

    def __init__(self, s: pd.Series, bins: int) -> None:
        self.numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        values = s.dropna()
        if self.numeric:
            unique = np.unique(values.to_numpy(dtype=float))
            if len(unique) <= bins:
                self.edges = unique[1:]
            else:
                self.edges = np.unique(np.quantile(values.to_numpy(dtype=float),
                                                   np.linspace(0, 1, bins + 1)))[1:-1]
            self.size = len(self.edges) + 2
        else:
            self.levels = pd.Index(values.unique())
            self.size = len(self.levels) + 2

    def __call__(self, s: pd.Series) -> np.ndarray:
        if self.numeric:
            x = s.to_numpy(dtype=float, na_value=np.nan)
            return np.where(np.isnan(x), 0, np.searchsorted(self.edges, x, side="right") + 1).astype(np.int32)
        codes = self.levels.get_indexer(s) + 1
        codes[(codes == 0) & s.notna().to_numpy()] = self.size - 1
        return codes.astype(np.int32)


class PoolTooSmallError(ValueError):
    """Too few generated rows are left to select from once copies of real records are set aside."""


class PairwiseCalibrator:
    """Learn one- and two-way reference tables; weight and select rows of a pool to match them.

    :param bins: quantile bins per numeric column in the two-way tables.
    :param fine_bins: quantile bins per numeric column in the one-way tables.
    :param passes: raking passes over all tables.
    :param min_count: two-way cells with fewer reference rows share one target (see module docstring).
    :param tiers: split the sparse cells into groups by reference count, each with its own shared
        target: ``tiers=(3, 10)`` with ``min_count=30`` gives the groups 0-2, 3-9 and 10-29 rows.
        Default: one group. The first group always contains the cells the reference does not have.
    :param privacy_guard: keep the distribution of the distance to the closest reference record
        equal to the pool's (see module docstring).
    :param max_cells: two-way tables with more cells than this are skipped.
    """

    def __init__(self, bins: int = 25, fine_bins: int = 100, passes: int = 10, min_count: int = 3,
                 max_cells: int = 20_000, privacy_guard: bool = True, tiers: tuple[int, ...] = ()) -> None:
        self.tiers = tuple(tiers)
        self.privacy_guard = privacy_guard
        self.bins = bins
        self.fine_bins = fine_bins
        self.passes = passes
        self.min_count = min_count
        self.max_cells = max_cells

    def fit(self, reference: pd.DataFrame) -> PairwiseCalibrator:
        self.columns_ = list(reference.columns)
        self.n_ref_ = len(reference)
        self.reference_ = reference
        self.coders_ = [_Codes(reference[c], self.bins) for c in self.columns_]
        self.fine_ = [_Codes(reference[c], self.fine_bins) for c in self.columns_]
        codes = self._codes(reference, self.coders_)
        fine = self._codes(reference, self.fine_)
        self.tables_: list[tuple[int, int, np.ndarray]] = []   # (i, j, counts); j == -1: one-way (fine)
        for i, coder in enumerate(self.fine_):
            self.tables_.append((i, -1, np.bincount(fine[:, i], minlength=coder.size).astype(float)))
        for i, j in combinations(range(len(self.columns_)), 2):
            size = self.coders_[i].size * self.coders_[j].size
            if size <= self.max_cells:
                index = codes[:, i] * self.coders_[j].size + codes[:, j]
                self.tables_.append((i, j, np.bincount(index, minlength=size).astype(float)))
        return self

    def _codes(self, frame: pd.DataFrame, coders: list[_Codes]) -> np.ndarray:
        return np.column_stack([coder(frame[c]) for c, coder in zip(self.columns_, coders, strict=True)])

    def weights(self, pool: pd.DataFrame, n: int) -> tuple[np.ndarray, dict]:
        """Inclusion probabilities (sum ``n``, each at most 1) for the rows of ``pool``."""
        w, info, _ = self._weights(pool, n)
        return w, info

    def _weights(self, pool: pd.DataFrame, n: int) -> tuple[np.ndarray, dict, np.ndarray | None]:
        m = len(pool)
        if n > m:
            raise ValueError("the pool must hold at least n rows")
        codes = self._codes(pool, self.coders_)
        fine = self._codes(pool, self.fine_)
        w = np.full(m, n / m)
        uncovered = 0.0
        guard = guard_target = None
        if self.privacy_guard:
            from .privacy import closest_record_distance, disclosive_rows

            distance = closest_record_distance(pool, self.reference_)[0]
            edges = np.unique(np.quantile(distance, GUARD_QUANTILES))
            exact, near, near_excluded = disclosive_rows(pool, self.reference_)
            copies = exact | near
            guard = np.where(copies, 0, np.searchsorted(edges, distance, side="right") + 1)
            guard_target = np.bincount(guard).astype(float)
            guard_target[0] = 0.0   # copies (and near-copies, when rare) of a real record are never selected
            if guard_target.sum() < n:
                raise PoolTooSmallError(
                    "the pool holds fewer than n rows that are not (near-)copies of a real record")
            guard_target *= n / guard_target.sum()
            w[copies] = 0.0
            w *= n / w.sum()
        for p in range(self.passes):
            for i, j, counts in self.tables_:
                index = fine[:, i] if j < 0 else codes[:, i] * self.coders_[j].size + codes[:, j]
                current = np.bincount(index, weights=w, minlength=len(counts))
                if p == 0 and j >= 0:
                    uncovered = max(uncovered, counts[current == 0].sum() / self.n_ref_)
                if j >= 0 and self.min_count > 1:   # pool sparse cells: one shared target per tier
                    target = counts * (n / self.n_ref_)
                    ratio = np.divide(target, current, out=np.zeros_like(target), where=current > 0)
                    edges = [0, *self.tiers, self.min_count]
                    for low, high in zip(edges[:-1], edges[1:], strict=True):
                        sparse = (counts >= low) & (counts < high)
                        total = current[sparse].sum()
                        ratio[sparse] = target[sparse].sum() / total if total > 0 else 0.0
                else:
                    target = counts * (n / self.n_ref_)
                    ratio = np.divide(target, current, out=np.zeros_like(target), where=current > 0)
                w *= ratio[index]
                w = self._cap(w, n)
            if guard is not None:   # last in every pass, so it holds most exactly at the end
                current = np.bincount(guard, weights=w, minlength=len(guard_target))
                w *= np.divide(guard_target, current, out=np.zeros_like(current), where=current > 0)[guard]
                w = self._cap(w, n)
        info = {"pool_rows": m, "max_uncovered_reference_share": float(uncovered),
                "rows_at_cap": int((w >= 1 - 1e-9).sum()),
                "effective_pool_rows": float(w.sum() ** 2 / np.square(w).sum()),
                "privacy_guard": guard is not None}
        if guard is not None:
            info["pool_rows_equal_to_a_reference_row"] = int(exact.sum())   # never selected
            info["pool_near_copies"] = int(near.sum()) if near_excluded else None   # never selected
            info["near_copies_excluded"] = near_excluded
        return w, info, guard

    @staticmethod
    def _cap(w: np.ndarray, n: int) -> np.ndarray:
        """Scale to sum ``n`` with every weight at most 1 (water-filling)."""
        w = w * (n / w.sum())
        for _ in range(20):
            over = w > 1
            if not over.any():
                break
            w[over] = 1.0
            free = ~over
            rest = n - over.sum()
            total = w[free].sum()
            if total <= 0 or rest <= 0:
                break
            w[free] *= rest / total
        return np.minimum(w, 1.0)

    def select(self, pool: pd.DataFrame, n: int, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
        """``n`` distinct rows of ``pool``, drawn with the calibrated inclusion probabilities."""
        w, info, guard = self._weights(pool, n)
        order = rng.permutation(len(pool))
        if guard is not None:   # stratify by distance bin: the guard then holds per sample, not just on average
            order = order[np.argsort(guard[order], kind="stable")]
        cum = np.cumsum(w[order])
        cum *= n / cum[-1]
        picks = np.searchsorted(cum, rng.random() + np.arange(n), side="right").clip(max=len(pool) - 1)
        chosen = order[np.unique(picks)]
        if len(chosen) < n:   # numerical ties only; fill with the heaviest unused rows
            unused = np.setdiff1d(order[w[order] > 0], chosen)
            chosen = np.concatenate([chosen, unused[np.argsort(-w[unused])[: n - len(chosen)]]])
        chosen = rng.permutation(chosen)
        return pool.iloc[chosen].reset_index(drop=True), info
