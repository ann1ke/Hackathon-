"""Optional whole-row rejection using training ranges only."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def near_mask(ref, frame, threshold):
    """Exact Gower cutoff with categorical lower bound and clipped numeric distances."""
    if not 0 < threshold <= 1:
        raise ValueError("Invalid distance cutoff")
    numeric = [c for c in ref if pd.api.types.is_numeric_dtype(ref[c]) and not pd.api.types.is_bool_dtype(ref[c])]
    cats = [c for c in ref if c not in numeric]
    both = pd.concat([ref, frame], ignore_index=True)
    codes = np.column_stack([pd.factorize(both[c])[0] for c in cats]) if cats else None
    vals = both[numeric].to_numpy(dtype=float, na_value=np.nan)
    span = (ref[numeric].max() - ref[numeric].min()).to_numpy(dtype=float, na_value=np.nan)
    span = np.where(span > 0, span, 1.0)
    n = len(ref)
    limit = threshold * len(ref.columns)
    out = np.zeros(len(frame), bool)
    for start in range(0, len(frame), 256):
        pos = n + start
        size = min(256, len(frame) - start)
        diff = (
            np.rint(cdist(codes[pos : pos + size], codes[:n], "hamming") * len(cats)) if cats else np.zeros((size, n))
        )
        i, j = np.where(diff < limit)
        cost = diff[i, j]
        for col, scale in enumerate(span):
            a, b = vals[pos + i, col], vals[j, col]
            cost += np.where(np.isnan(a) | np.isnan(b), np.isnan(a) != np.isnan(b), np.minimum(abs(a - b) / scale, 1))
        out[start + i[cost < limit]] = True
    return out


def replace_near(ref, y, fresh, validate, threshold, attempts=5, adaptive_batch=False):
    validate(y)
    result = y.copy()
    todo = np.flatnonzero(near_mask(ref, y, threshold))
    total = len(todo)
    acceptance = 1.0
    for attempt in range(attempts):
        if not len(todo):
            break
        pool = fresh(max(32, int(np.ceil(1.1 * len(todo) / acceptance))), attempt)
        validate(pool)
        good = pool.loc[~near_mask(ref, pool, threshold)].iloc[: len(todo)]
        if adaptive_batch:
            acceptance = max(0.2, len(good) / len(pool))
        for col, c in enumerate(result):
            result.iloc[todo[: len(good)], col] = good[c].to_numpy()
        todo = todo[len(good) :]
    if len(todo):
        raise RuntimeError("Insufficient distinct replacements")
    validate(result)
    return result, total
