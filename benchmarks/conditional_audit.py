"""Weighted conditional TVD on training-defined bins for every directed pair."""

import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from optimize_quality import DATA, digest
from synthpop_constraints.calibrated import Bins


def audit(root, out):
    x = pd.read_csv(DATA)
    bins = {c: Bins(x[c], 20) for c in x}
    ref = {c: b.codes(x[c]) for c, b in bins.items()}
    rows = []
    for f in Path(root).glob("*/*/report.json"):
        r = json.loads(f.read_text())
        if r["split"] or r["n"] != 50000 or r["data"] != digest(DATA):
            continue
        label = f.parents[1].name.split("-")[0] if r["method"] == "candidate" else r["method"]
        y = pd.read_csv(f.with_name("synthetic.csv"))
        syn = {c: b.codes(y[c]) for c, b in bins.items()}
        for i, c in enumerate(x):
            for d in list(x)[i + 1 :]:
                shape = (bins[c].size, bins[d].size)

                def joint(z):
                    return np.bincount(z[c] * shape[1] + z[d], minlength=np.prod(shape)).reshape(shape)

                a, b = joint(ref), joint(syn)
                for u, v, p, q in [(c, d, a, b), (d, c, a.T, b.T)]:
                    w = p.sum(1)
                    h = q.sum(1)
                    tv = 0.5 * abs(p / np.maximum(w[:, None], 1) - q / np.maximum(h[:, None], 1)).sum(1)
                    tv[h == 0] = 1
                    rows.append((label, r["seed"], u, v, w @ tv / w.sum()))
    df = pd.DataFrame(rows, columns=["model", "seed", "condition", "target", "weighted_tvd"])
    df.to_csv(out, index=False)
    print(df.groupby("model").weighted_tvd.mean())


if __name__ == "__main__":
    audit(*sys.argv[1:])
