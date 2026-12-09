"""Development experiments behind the modes: every candidate setting, on full data and on dev holdout splits.

    python benchmarks/experiments.py --challenge ../onegov3-synthpop-py            # run the grid (slow)
    python benchmarks/experiments.py --report                                      # rebuild experiments.md

Each run is ``benchmark_modes.py --one x --profile {...}`` (50,000 rows, seed 2834727): once fitted on all
rows and once per development split (fit on half, score on the other half). The development splits are
not the splits of the final benchmark's "untouched" table. Results: results/modes/experiments.json and .md.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "modes"
DEV_SPLITS = [1901, 7, 11, 22, 33]
REFERENCES = ["baseline", "fast", "calibrated_cart"]   # run as they are, for comparison


def _p(**settings):
    return {"oversample": 4, "min_count": 30, "passes": 16} | settings


# label -> (what it is, Profile settings)
GRID: dict[str, tuple[str, dict]] = {
    "pool4_reference": ("development reference: leaf 5, pool 4x, threshold 30", _p()),
    "m20": ("threshold 20", _p(min_count=20)),
    "m10": ("threshold 10", _p(min_count=10)),
    "m5": ("threshold 5", _p(min_count=5)),
    "o8_L5_m10": ("threshold 10, pool 8x", _p(oversample=8, min_count=10)),
    "t10": ("sparse cells in two tiers (0-9, 10-29)", _p(tiers=[10])),
    "t3_10": ("sparse cells in three tiers (0-2, 3-9, 10-29)", _p(tiers=[3, 10])),
    "t1_3_10": ("sparse cells in four tiers (0, 1-2, 3-9, 10-29)", _p(tiers=[1, 3, 10])),
    "m20_t3": ("threshold 20, two tiers (0-2, 3-19)", _p(min_count=20, tiers=[3])),
    "leaf3": ("engine with leaf 3", _p(leaf=3)),
    "leaf10": ("engine with leaf 10", _p(leaf=10)),
    "leaf10_t3_10": ("engine with leaf 10, three tiers", _p(leaf=10, tiers=[3, 10])),
    **{f"L{leaf}_m{m}": (f"engine with leaf {leaf}, threshold {m}", _p(leaf=leaf, min_count=m))
       for leaf in (10, 15, 20) for m in (5, 10, 20)},
    **{f"o8_L{leaf}_m10": (f"engine with leaf {leaf}, threshold 10, pool 8x", _p(leaf=leaf, min_count=10, oversample=8))
       for leaf in (10, 15, 20)},
    "o8_L10_m20": ("engine with leaf 10, threshold 20, pool 8x", _p(leaf=10, min_count=20, oversample=8)),
    "mix5_20_m20": ("mixed pool leaf 5 + 20, threshold 20", _p(pool_leaves=[5, 20], min_count=20)),
    "mix5_20_m10": ("mixed pool leaf 5 + 20, threshold 10", _p(pool_leaves=[5, 20], min_count=10)),
    "mix5_20_o6_m10": ("mixed pool leaf 5 + 20, threshold 10, pool 6x",
                       _p(pool_leaves=[5, 20], min_count=10, oversample=6)),
    "mix5_20_o6_m10_p30": ("mixed pool leaf 5 + 20, threshold 10, pool 6x, 30 passes",
                           _p(pool_leaves=[5, 20], min_count=10, oversample=6, passes=30)),
    "mix5_20_o6_m5": ("mixed pool leaf 5 + 20, threshold 5, pool 6x",
                      _p(pool_leaves=[5, 20], min_count=5, oversample=6)),
    "mix5_20_o8_m10": ("mixed pool leaf 5 + 20, threshold 10, pool 8x",
                       _p(pool_leaves=[5, 20], min_count=10, oversample=8)),
    "mix5_20_o8_m5": ("mixed pool leaf 5 + 20, threshold 5, pool 8x",
                      _p(pool_leaves=[5, 20], min_count=5, oversample=8)),
    "mix5_10_20_o6_m10": ("mixed pool leaf 5 + 10 + 20, threshold 10, pool 6x",
                          _p(pool_leaves=[5, 10, 20], min_count=10, oversample=6)),
    "mix5_40_o6_m10": ("mixed pool leaf 5 + 40, threshold 10, pool 6x",
                       _p(pool_leaves=[5, 40], min_count=10, oversample=6)),
    "mix3_20_o6_m10": ("mixed pool leaf 3 + 20, threshold 10, pool 6x",
                       _p(pool_leaves=[3, 20], min_count=10, oversample=6)),
}
DESCRIPTIONS = {k: v[0] for k, v in GRID.items()} | {
    "baseline": "synthpop-py defaults, no rules", "fast": "fast: the engine alone",
    "calibrated_cart": "CART proposal calibration (the 8.38 run)",
    "m30": "threshold 30 (as the 4x reference; run before exact copies were excluded, like m5, m10 and m20)"}


def run_grid(challenge: str, workers: int) -> list[dict]:
    jobs = [(label, "x", split, settings) for split in [None, *DEV_SPLITS] for label, (_, settings) in GRID.items()]
    jobs += [(m, m, split, None) for split in [None, *DEV_SPLITS] for m in REFERENCES]

    def launch(job):
        label, method, split, settings = job
        cmd = [sys.executable, str(ROOT / "benchmarks" / "benchmark_modes.py"), "--challenge", challenge,
               "--one", method, "--label", label]
        cmd += ["--split", str(split)] if split is not None else []
        cmd += ["--profile", json.dumps(settings)] if settings else []
        done = subprocess.run(cmd, capture_output=True, text=True,
                              env=os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        if done.returncode:
            raise RuntimeError(f"{job}: {done.stderr[-2000:]}")
        return json.loads(done.stdout.strip().splitlines()[-1])

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(launch, jobs))


def summary(runs: list[dict]) -> pd.DataFrame:
    """One row per setting: official score, and means over the development splits."""
    d = pd.DataFrame(runs)
    d = d[d["split"].isna() | d["split"].isin(DEV_SPLITS)]
    rows = []
    for label, g in d.groupby("method", sort=False):
        full, half = g[g["split"].isna()], g[g["split"].notna()]
        if full.empty or half.empty:
            continue
        rows.append({
            "setting": label,
            "what": DESCRIPTIONS.get(label, ""),
            "official S_pMSE": round(float(full["spmse_mean"].mean()), 2),
            "holdout S_pMSE": round(float(half["holdout_spmse_mean"].mean()), 1),
            "dev splits": int(half["split"].nunique()),
            "DCR 5th pct (train half)": round(float(half["dcr_train_p05"].mean()), 4),
            "closer to train": f"{100 * half['share_closer_to_train'].mean():.1f}%",
            "exact copies per 50,000 (train half)": round(float(half["exact_match_rate_train"].mean() * 50_000), 1),
            "rows with a violation": int(g["rows_with_violation"].sum()),
        })
    return pd.DataFrame(rows).sort_values("official S_pMSE").reset_index(drop=True)


def write_report(runs: list[dict]) -> pd.DataFrame:
    table = summary(runs)
    lines = ["| " + " | ".join(table.columns) + " |", "|---|---|" + "---:|" * (len(table.columns) - 2)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    text = ("# Development experiments\n\nGenerated by `benchmarks/experiments.py`; do not edit by hand. 50,000 rows, "
            "seed 2834727.\nOfficial S_pMSE: fitted on all rows. The other columns: mean over the development "
            f"splits {DEV_SPLITS} (fit on half, score against the other half; not every setting ran on all of them, "
            "see 'dev splits').\nSettings are `Profile` values for `modes.run_profile`; sorted by official score. "
            "A lower official score only counts if holdout and distance to the closest record are not worse.\n\n"
            + "\n".join(lines) + "\n")
    (OUT / "experiments.md").write_text(text, encoding="utf-8")
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--challenge", default=os.environ.get("ONEGOV3_REPO", str(ROOT.parent / "onegov3-synthpop-py")))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report", action="store_true", help="only rebuild experiments.md from experiments.json")
    args = parser.parse_args()
    path = OUT / "experiments.json"
    if not args.report:
        path.write_text(json.dumps(run_grid(args.challenge, args.workers), indent=1), encoding="utf-8")
    print(write_report(json.loads(path.read_text())).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
