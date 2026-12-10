"""Turn the runs of benchmark_modes.py into results/modes/benchmark.md (and .json)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

UNTOUCHED_SPLITS = [99, 2024, 555]   # must match benchmark_modes.py

LABELS = {
    "baseline": "baseline (synthpop-py defaults, no rules)",
    "fast": "fast",
    "hybrid": "hybrid (measured in a separate run, see docs/modes.md)",
    "max_fidelity": "max_fidelity",
    "calibrated_cart": "rejected: CART proposal calibration (the 8.38 run)",
    "copy": "control: resampled training rows (pure copying)",
}


def _table(frame: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(frame.columns) + " |", "|---|" + "---:|" * (len(frame.columns) - 1)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def _pm(s: pd.Series, digits: int = 2) -> str:
    return f"{s.mean():.{digits}f} ± {s.std(ddof=1):.{digits}f}" if len(s) > 1 else f"{s.mean():.{digits}f}"


def write_report(runs: list[dict], out: Path) -> None:
    d = pd.DataFrame(runs)
    order = [m for m in LABELS if m in set(d["method"])]
    n = int(d["n"].iloc[0])
    official = d[d["split"].isna()]
    holdout = d[d["split"].notna()]
    first = official[official["seed"] == official["seed"].iloc[0]].set_index("method")

    rows = []
    for m in order:
        g = official[official["method"] == m]
        if g.empty:
            continue
        rows.append({
            "method": LABELS[m],
            f"S_pMSE mean, seed {int(first.loc[m, 'seed'])}": f"{first.loc[m, 'spmse_mean']:.2f}",
            f"S_pMSE mean, {len(g)} seeds": _pm(g["spmse_mean"]),
            "median": _pm(g["spmse_median"]),
            "max": _pm(g["spmse_max"]),
            "rows with a violation (all seeds)": f"{int(g['rows_with_violation'].sum()):,}",
            "rulecheck --strict": "pass" if (g["rulecheck_strict_exit"] == 0).all() else "FAIL",
            "exact copies per run": _pm(g["exact_match_rate_train"] * n, 1),
            "copies removed per run": ("not removed" if g["exact_copies_removed"].isna().all()
                                       else _pm(g["exact_copies_removed"].astype(float), 1)),
            "near-copies per 50,000": _pm(g["near_copy_rate_train"] * n, 1),
            "near-copies removed per run": ("not removed" if g["near_copies_removed"].isna().all()
                                            else _pm(g["near_copies_removed"].astype(float), 1)),
            "DCR 5th pct": _pm(g["dcr_train_p05"], 4),
            "DCR median": _pm(g["dcr_train_median"], 4),
            "seconds": f"{first.loc[m, 'seconds']:.1f}",
            "peak memory MB": f"{first.loc[m, 'peak_memory_mb']:.0f}",
        })
    t_official = pd.DataFrame(rows)

    def holdout_table(part: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for m in order:
            g = part[part["method"] == m]
            if g.empty:
                continue
            rows.append({
                "method": LABELS[m],
                "S_pMSE vs train half": _pm(g["spmse_mean"]),
                "S_pMSE vs holdout half": _pm(g["holdout_spmse_mean"], 1),
                "rows with a violation": f"{int(g['rows_with_violation'].sum()):,}",
                "exact copies train / holdout": f"{g['exact_match_rate_train'].mean() * n:.1f} / "
                                                f"{g['exact_match_rate_holdout'].mean() * n:.1f}",
                "near-copies train / holdout": f"{g['near_copy_rate_train'].mean() * n:.1f} / "
                                               f"{g['near_copy_rate_holdout'].mean() * n:.1f}",
                "DCR 5th pct train / holdout": f"{g['dcr_train_p05'].mean():.4f} / {g['dcr_holdout_p05'].mean():.4f}",
                "DCR median train / holdout": f"{g['dcr_train_median'].mean():.4f} / "
                                              f"{g['dcr_holdout_median'].mean():.4f}",
                "closer to train than holdout": f"{100 * g['share_closer_to_train'].mean():.1f}%",
            })
        return pd.DataFrame(rows)

    t_holdout = holdout_table(holdout)
    untouched = holdout[holdout["split"].isin(UNTOUCHED_SPLITS)]
    t_untouched = holdout_table(untouched)

    per_run = d.assign(
        split=d["split"].map(lambda x: "all rows" if pd.isna(x) else f"half, split {int(x)}"),
        holdout=d.get("holdout_spmse_mean", pd.Series(dtype=float)).map(lambda x: "" if pd.isna(x) else f"{x:.1f}"),
        exact=(d["exact_match_rate_train"] * n).round().astype(int),
        dcr=d["dcr_train_p05"].round(4),
    )[["method", "split", "seed", "spmse_mean", "holdout", "rows_with_violation", "exact", "dcr", "seconds"]]
    per_run.columns = ["method", "fit on", "seed", "S_pMSE mean", "S_pMSE vs holdout", "rows with a violation",
                       "exact matches", "DCR 5th pct", "seconds (parallel unless first seed, all rows)"]
    seeds = ", ".join(str(int(s)) for s in official["seed"].unique())
    splits = ", ".join(str(int(s)) for s in holdout["split"].unique())
    text = f"""# Mode benchmark

Generated by `benchmarks/benchmark_modes.py`; do not edit by hand. {n:,} synthetic rows per run.
± is the sample standard deviation over runs. See docs/modes.md for how to read this.

## Official setting: fit on all original rows

Scored with DUO's rulecheck and pairwise S_pMSE (the functions behind `scripts/evaluate.py`), seeds {seeds}.
Exact copies: synthetic rows identical to an original row in all columns (the modes replace them, the baseline
and the rejected configuration are shown as they come). Near-copies: rows that differ from an original row in
exactly one column, scaled to 50,000 rows. DCR: Gower distance to the
closest original row (20,000 sampled synthetic rows). Seconds (fit + generate + select) and peak process memory
after synthesis are from the first seed's run, executed alone.

{_table(t_official)}

## Holdout: fit on half of the original rows

Split seeds {splits}, synthesis seed {int(holdout['seed'].iloc[0]) if len(holdout) else ''}. The generator sees
only the train half. Lower S_pMSE against the holdout half = better generalisation; a copying generator is
good against train and bad against holdout (see the control). "Closer to train" is 50% for a generator that is
no closer to the records it saw than to records it did not see.

{_table(t_holdout)}

### Only the splits that were never used while choosing the mode settings

Split seeds {", ".join(str(int(x)) for x in untouched["split"].unique())}.

{_table(t_untouched)}

## Every run

{_table(per_run)}
"""
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.md").write_text(text, encoding="utf-8")
    summary = {"official": t_official.to_dict("records"), "holdout": t_holdout.to_dict("records"),
               "holdout_untouched_splits": t_untouched.to_dict("records")}
    (out / "benchmark.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    write_report(json.loads((folder / "runs.json").read_text()), folder)
