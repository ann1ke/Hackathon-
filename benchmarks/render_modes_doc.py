"""Fill docs/modes.template.md (-> docs/modes.md) and the README block with the numbers of runs.json."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UNTOUCHED_SPLITS = [99, 2024, 555]   # must match benchmark_modes.py


def tokens(runs: list[dict]) -> dict[str, str]:
    d = pd.DataFrame(runs)
    n = int(d["n"].iloc[0])
    out: dict[str, str] = {}
    for m, g in d.groupby("method"):
        full, half = g[g["split"].isna()], g[g["split"].notna()]
        if len(full):
            first = full.iloc[0]
            out |= {
                f"{m}.first": f"{first['spmse_mean']:.2f}",
                f"{m}.mean": f"{full['spmse_mean'].mean():.2f} ± {full['spmse_mean'].std(ddof=1):.2f}",
                f"{m}.mean0": f"{full['spmse_mean'].mean():.2f}",
                f"{m}.viol": f"{full['rows_with_violation'].mean():,.0f}",
                f"{m}.exact": f"{full['exact_match_rate_train'].mean() * n:.1f}",
                f"{m}.exact0": f"{full['exact_match_rate_train'].mean() * n:.1f}",
                f"{m}.p05": f"{full['dcr_train_p05'].mean():.4f}",
                f"{m}.sec": f"{first['seconds']:.1f}",
                f"{m}.mem": f"{first['peak_memory_mb']:,.0f}",
            }
        if len(half):
            u = half[half["split"].isin(UNTOUCHED_SPLITS)]
            out |= {
                f"{m}.train": f"{half['spmse_mean'].mean():.1f}",
                f"{m}.hold": f"{half['holdout_spmse_mean'].mean():.1f}",
                f"{m}.hold0": f"{half['holdout_spmse_mean'].mean():.1f}",
                f"{m}.hold_u": f"{u['holdout_spmse_mean'].mean():.1f}",
                f"{m}.exact_th": f"{half['exact_match_rate_train'].mean() * n:,.1f} / "
                                 f"{half['exact_match_rate_holdout'].mean() * n:.1f}",
                f"{m}.exact_train0": f"{half['exact_match_rate_train'].mean() * n:,.0f}",
                f"{m}.exact_hold0": f"{half['exact_match_rate_holdout'].mean() * n:.1f}",
                f"{m}.p05_th": f"{half['dcr_train_p05'].mean():.4f} / {half['dcr_holdout_p05'].mean():.4f}",
                f"{m}.p05_train0": f"{half['dcr_train_p05'].mean():.3f}",
                f"{m}.med_th": f"{half['dcr_train_median'].mean():.4f} / {half['dcr_holdout_median'].mean():.4f}",
                f"{m}.closer": f"{100 * half['share_closer_to_train'].mean():.1f}%",
            }

    def mean(method: str, column: str, full: bool) -> float:
        g = d[(d["method"] == method) & (d["split"].isna() == full)]
        return float(g[column].mean())

    fast, hf, base = (mean(m, "spmse_mean", True) for m in ("fast", "high_fidelity", "baseline"))
    h_fast, h_hf, h_cc = (mean(m, "holdout_spmse_mean", False) for m in ("fast", "high_fidelity", "calibrated_cart"))
    first = d[(d["method"] == "high_fidelity") & d["split"].isna()].iloc[0]
    first_fast = d[(d["method"] == "fast") & d["split"].isna()].iloc[0]
    out |= {
        "hf_gain": f"{100 * (1 - hf / fast):.0f}",
        "hf_vs_base": f"{100 * (1 - hf / base):.0f}",
        "hf_hold_gain": f"{100 * (1 - h_hf / h_fast):.0f}",
        "cc_hold_worse": f"{100 * (h_cc / h_fast - 1):.0f}",
        "hf_gen": f"{first['engine_seconds']['generate']:.0f}",
        "hf_sel": f"{first['engine_seconds']['select']:.0f}",
        "hf_slow": f"{first['seconds'] / first_fast['seconds']:.0f}",
        "hf_memx": f"{first['peak_memory_mb'] / first_fast['peak_memory_mb']:.1f}",
    }
    return out


def main() -> int:
    runs = json.loads((ROOT / "results" / "modes" / "runs.json").read_text())
    values = tokens(runs)
    template = (ROOT / "docs" / "modes.template.md").read_text(encoding="utf-8")
    missing = sorted({t for t in re.findall(r"@@([\w.]+)@@", template) if t not in values})
    if missing:
        raise SystemExit(f"no value for {missing}")
    text = re.sub(r"@@([\w.]+)@@", lambda t: values[t.group(1)], template)
    header = "<!-- Rendered by benchmarks/render_modes_doc.py from docs/modes.template.md; edit the template. -->\n"
    (ROOT / "docs" / "modes.md").write_text(header + text, encoding="utf-8")
    block = re.sub(r"@@([\w.]+)@@", lambda t: values[t.group(1)],
                   (ROOT / "docs" / "readme_modes.template.md").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start, end = readme.index("<!-- modes:start"), readme.index("<!-- modes:end -->")
    start = readme.index("\n", start) + 1
    (ROOT / "README.md").write_text(readme[:start] + block + readme[end:], encoding="utf-8")
    print(f"docs/modes.md and the README block written with {len(values)} values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
