"""Simple disclosure signals: exact matches and distance to the closest real record.

Compare the same numbers for records the generator saw (training) and records it did not
(holdout). A generator that copies is closer to the training records than to the holdout.
These are signals, not a privacy guarantee.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["closest_record_distance", "exact_matches", "privacy_summary"]


def exact_matches(synthetic: pd.DataFrame, real: pd.DataFrame) -> int:
    """Number of synthetic rows equal to some real row in every column (missing equals missing)."""
    columns = list(real.columns)
    return int(synthetic[columns].merge(real.drop_duplicates(), how="inner", on=columns).shape[0])


def _encode(frames: list[pd.DataFrame]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per frame: numeric block scaled to [0, 1] (missing = 2) and one-hot categories (missing = own level)."""
    both = pd.concat(frames, ignore_index=True)
    numeric = [c for c in both if pd.api.types.is_numeric_dtype(both[c])]
    other = [c for c in both if c not in numeric]
    low = both[numeric].min().to_numpy(dtype=float)
    span = (both[numeric].max().to_numpy(dtype=float) - low)
    span[~(span > 0)] = 1.0
    levels = {c: pd.Index(both[c].dropna().unique()) for c in other}
    width = sum(len(v) + 1 for v in levels.values())
    out = []
    for f in frames:
        num = (f[numeric].to_numpy(dtype=float, na_value=np.nan) - low) / span
        num = np.where(np.isnan(num), 2.0, num).astype(np.float32)
        hot = np.zeros((len(f), width), dtype=np.float32)
        start = 0
        for c in other:
            hot[np.arange(len(f)), start + levels[c].get_indexer(f[c]) + 1] = 1.0
            start += len(levels[c]) + 1
        out.append((num, hot))
    return out


def closest_record_distance(synthetic: pd.DataFrame, *reals: pd.DataFrame, chunk: int = 2048) -> list[np.ndarray]:
    """Gower distance from every synthetic row to its closest row in each real dataset.

    Per column: categories differ = 1; numbers = |a - b| / range; missing vs value = 1; both missing = 0.
    The distance is the mean over columns (0 = identical).
    """
    columns = list(reals[0].columns)
    encoded = _encode([synthetic[columns], *[r[columns] for r in reals]])
    (s_num, s_hot), rest = encoded[0], encoded[1:]
    p = len(columns)
    n_cat = p - s_num.shape[1]
    results = []
    for r_num, r_hot in rest:
        best = np.empty(len(synthetic), dtype=np.float32)
        for start in range(0, len(synthetic), chunk):
            d = n_cat - s_hot[start:start + chunk] @ r_hot.T
            for k in range(s_num.shape[1]):   # missing is coded 2: |2 - v| >= 1 -> 1, |2 - 2| = 0
                d += np.minimum(np.abs(s_num[start:start + chunk, k, None] - r_num[None, :, k]), 1.0)
            best[start:start + chunk] = d.min(axis=1) / p
        results.append(np.maximum(best, 0.0))
    return results


def privacy_summary(synthetic: pd.DataFrame, train: pd.DataFrame, holdout: pd.DataFrame | None = None,
                    sample: int = 5000, seed: int = 0) -> dict[str, float]:
    """Exact-match rates (all rows) and distance to the closest record (a random sample of rows)."""
    n = len(synthetic)
    out: dict[str, float] = {"exact_match_rate_train": exact_matches(synthetic, train) / n}
    part = synthetic.sample(min(sample, n), random_state=seed)
    reals = [train] if holdout is None else [train, holdout]
    dist = closest_record_distance(part, *reals)
    out["dcr_train_median"] = float(np.median(dist[0]))
    out["dcr_train_p05"] = float(np.quantile(dist[0], 0.05))
    out["dcr_train_share_below_0.05"] = float((dist[0] < 0.05).mean())
    if holdout is not None:
        out["exact_match_rate_holdout"] = exact_matches(synthetic, holdout) / n
        out["dcr_holdout_median"] = float(np.median(dist[1]))
        out["dcr_holdout_p05"] = float(np.quantile(dist[1], 0.05))
        # 0.5 = no closer to training than to unseen records (ties count half)
        out["share_closer_to_train"] = float(((dist[0] < dist[1]) + 0.5 * (dist[0] == dist[1])).mean())
    return out
