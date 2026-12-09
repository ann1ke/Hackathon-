"""Metrics run only on the reloaded export. DCR uses the supplied guard protocol."""

import time

import numpy as np
import pandas as pd
from export_no_exact_matches import exact_mask
from optimize_quality import pairwise_quality, tvd
from synthpop.utility_metrics import pairwise_spmse
from validate_guarded_model import gower_distances


def evaluate(train, hold, z, dest, row, sample):
    t = time.perf_counter()
    refs = [train] if hold is None else [train, hold]
    ds = gower_distances([z], refs, sample)[0]
    row.update(distance_seconds=time.perf_counter() - t, dcr_sample=min(len(z), sample))
    t = time.perf_counter()
    for prefix, x, d in zip(["", "test_"][: len(refs)], refs, ds, strict=True):
        pairs = (pairwise_quality if row["official"] else pairwise_spmse)(x, z)
        a = pairs.S_pMSE.astype(float)
        if len(a) != len(x.columns) * (len(x.columns) + 1) // 2 or not np.isfinite(a).all():
            raise ValueError("Incomplete scores")
        pairs.to_csv(dest / (prefix + "pairs.csv"), index=False)
        m = pd.DataFrame(
            dict(reference_na=x.isna().mean(), synthetic_na=z.isna().mean(), tvd={c: tvd(x[c], z[c]) for c in x})
        )
        m.to_csv(dest / (prefix + "marginals.csv"))
        stats = dict(
            mean=a.mean(),
            median=a.median(),
            p95=a.quantile(0.95),
            maximum=a.max(),
            tvd=m.tvd.mean(),
            missing_mae=(m.reference_na - m.synthetic_na).abs().mean(),
            matches=int(exact_mask(x, z).sum()),
            minimum=d.min(),
            p01=np.quantile(d, 0.01),
            p05=np.quantile(d, 0.05),
            dcr_median=np.median(d),
            below01=100 * np.mean(d < 0.01),
            below05=100 * np.mean(d < 0.05),
        )
        row.update({prefix + k: v for k, v in stats.items()})
    if hold is not None:
        row["closer"] = 100 * np.mean((ds[0] < ds[1]) + 0.5 * (ds[0] == ds[1]))
    # Fraction matching a unique full categorical signature in training.
    cats = [c for c in train if not pd.api.types.is_numeric_dtype(train[c])]
    if cats:
        unique = train[cats].drop_duplicates(keep=False)
        row["unique_cat_pct"] = 100 * exact_mask(unique, z[cats]).mean()
    row["evaluation_seconds"] = time.perf_counter() - t
