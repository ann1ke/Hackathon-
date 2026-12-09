"""Recompute the supplied 20k-sample Gower protocol jointly within each 50k job."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from optimize_quality import DATA, digest
from validate_guarded_model import gower_distances


def recheck(root):
    root = Path(root)
    x = pd.read_csv(DATA)
    groups = {}
    for path in sorted(root.glob("*/*/report.json")):
        r = json.loads(path.read_text())
        if r["n"] == 50000 and r["data"] == digest(DATA):
            groups.setdefault((r["seed"], r["split"]), []).append(path.parent)
    for (seed, split), dirs in groups.items():
        names = [str(d.relative_to(root)) for d in dirs]
        if all(
            (d / "shared.json").exists() and json.loads((d / "shared.json").read_text())["group"] == names for d in dirs
        ):
            continue
        refs = [x]
        if split is not None:
            idx = np.random.default_rng(split).permutation(len(x))
            refs = [x.iloc[a] for a in np.split(idx, [len(x) // 2])]
        frames = [pd.read_csv(d / "synthetic.csv") for d in dirs]
        t = time.perf_counter()
        distances = gower_distances(frames, refs, 20000)
        elapsed = time.perf_counter() - t
        for d, ds in zip(dirs, distances, strict=True):
            info = dict(group=names, dcr_sample=20000, group_distance_seconds=elapsed)
            for prefix, a in zip(["", "test_"][: len(ds)], ds, strict=True):
                values = dict(
                    minimum=a.min(),
                    p01=np.quantile(a, 0.01),
                    p05=np.quantile(a, 0.05),
                    dcr_median=np.median(a),
                    below01=100 * np.mean(a < 0.01),
                    below05=100 * np.mean(a < 0.05),
                )
                info.update({prefix + k: v for k, v in values.items()})
            if split is not None:
                info["closer"] = 100 * np.mean((ds[0] < ds[1]) + 0.5 * (ds[0] == ds[1]))
            (d / "shared.json").write_text(json.dumps(info, indent=2))
        print(seed, split, len(dirs), flush=True)


if __name__ == "__main__":
    recheck(sys.argv[1])
