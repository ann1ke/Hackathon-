"""Fill docs/templates/modes.template.md (-> docs/modes.md) and the README block with the numbers of the runs."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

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
                f"{m}.near": f"{full['near_copy_rate_train'].mean() * n:.1f}",
                f"{m}.near_removed": ("not removed" if full["near_copies_removed"].isna().all()
                                      else f"{full['near_copies_removed'].astype(float).mean():.1f}"),
                f"{m}.removed": ("not removed" if full["exact_copies_removed"].isna().all()
                                 else f"{full['exact_copies_removed'].astype(float).mean():.1f}"),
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
                f"{m}.near_th": f"{half['near_copy_rate_train'].mean() * n:.1f} / "
                                f"{half['near_copy_rate_holdout'].mean() * n:.1f}",
            }

    def mean(method: str, column: str, full: bool) -> float:
        g = d[(d["method"] == method) & (d["split"].isna() == full)]
        return float(g[column].mean())

    if "hybrid.mem" in out:   # hybrid was timed on another machine: max_fidelity's time x the paired ratio
        pair = pd.read_csv(ROOT / "results" / "hybrid_pool.csv")
        pair = pair[pair["split"] == "full"].groupby("percent")["seconds"].mean()
        out["hybrid.sec_est"] = f"{float(out['max_fidelity.sec']) * pair[25] / pair[0]:.0f}"
    h_fast = mean("fast", "holdout_spmse_mean", False)
    h_cc = mean("calibrated_cart", "holdout_spmse_mean", False)
    first_fast = d[(d["method"] == "fast") & d["split"].isna()].iloc[0]
    out["cc_hold_worse"] = f"{100 * (h_cc / h_fast - 1):.0f}"
    if (d["method"] == "max_fidelity").any():
        first_mf = d[(d["method"] == "max_fidelity") & d["split"].isna()].iloc[0]
        by_split = d[d["split"].notna()].pivot_table(index="split", columns="method", values="holdout_spmse_mean")
        modes = d[d["method"].isin(["fast", "hybrid", "max_fidelity"])]
        out |= {
            "mf_slow": f"{first_mf['seconds'] / first_fast['seconds']:.0f}",
            "mf_hold_wins_base": str(int((by_split["max_fidelity"] < by_split["baseline"]).sum())),
            "mode_copies_total": str(int(round((modes["exact_match_rate_train"] * modes["n"]).sum()))),
            "mode_runs": str(len(modes)),
            "mode_near_total": str(int(round((modes["near_copy_rate_train"] * 20_000).sum()))),
            "baseline_near_total": str(int(round(
                (d[d["method"] == "baseline"]["near_copy_rate_train"] * 20_000).sum()))),
            "baseline_runs": str(int((d["method"] == "baseline").sum())),
        }
    return out


def official_table(official: list[dict]) -> str:
    """Per-rule counts of DUO's scripts/evaluate.py at the official seed: baseline and the three modes, one run each."""
    order = ("baseline", "fast", "hybrid", "max_fidelity")
    shown = sorted((o for o in official if o["label"] in order), key=lambda o: order.index(o["label"]))
    head = "| Rule (DUO's rulecheck) | " + " | ".join(
        "baseline (synthpop-py defaults)" if o["label"] == "baseline" else f"`{o['label']}`" for o in shown) + " |"
    lines = [head, "|---|" + "---:|" * len(shown)]
    for i, rule in enumerate(shown[0]["rules"]):
        lines.append(f"| {rule['rule']} {rule['description']} | "
                     + " | ".join(f"{o['rules'][i]['violations']:,}" for o in shown) + " |")
    lines.append("| **Rows with at least 1 violation** | "
                 + " | ".join(f"**{o['rows_with_violation']:,}**" for o in shown) + " |")
    spmse = [o["spmse"] for o in shown]
    key = next(k for k in spmse[0] if "mean" in k) if isinstance(spmse[0], dict) else None
    lines.append("| S_pMSE mean (lower is better) | "
                 + " | ".join(f"{(s[key] if key else s):.2f}" for s in spmse) + " |")
    return "\n".join(lines)


def all_runs() -> list[dict]:
    """The benchmark runs plus the later runs of ``hybrid``; the retired ``balanced`` mode is left out."""
    runs = json.loads((ROOT / "results" / "modes" / "runs.json").read_text())
    runs = [r for r in runs if r["method"] != "balanced"]
    return runs + json.loads((ROOT / "results" / "modes" / "hybrid_runs.json").read_text())


def paired_tokens() -> dict[str, str]:
    """results/hybrid_pool.csv: ``max_fidelity`` (0%) and ``hybrid`` (25% calibrated rows) on the same runner."""
    d = pd.read_csv(ROOT / "results" / "hybrid_pool.csv")
    full, half = d[d["split"] == "full"], d[d["split"] != "full"]
    out: dict[str, str] = {}
    for percent, name in ((0, "mf"), (10, "p10"), (25, "hybrid")):
        f, h = full[full["percent"] == percent], half[half["percent"] == percent]
        out |= {f"pair.{name}.full": f"{f['full_or_train'].mean():.2f}",
                f"pair.{name}.train": f"{h['full_or_train'].mean():.1f}",
                f"pair.{name}.hold": f"{h['holdout'].mean():.1f}", f"pair.{name}.sec": f"{f['seconds'].mean():.0f}"}
    hold = half.pivot(index="split", columns="percent", values="holdout")
    ratio = full[full["percent"] == 25]["seconds"].mean() / full[full["percent"] == 0]["seconds"].mean()
    out |= {"pair.hold_worse": f"{100 * (hold[25].mean() / hold[0].mean() - 1):.0f}",
            "pair.hold_worse_splits": str(int((hold[25] > hold[0]).sum())), "pair.splits": str(len(hold)),
            "pair.slow": f"{ratio:.1f}", "pair.runs": str(len(d)),
            "pair.bad": str(int(d[["copies", "violations"]].to_numpy().sum()))}
    return out


def extra_tokens() -> dict[str, str]:
    """Numbers of the development experiments and of the second dataset."""
    from experiments import summary

    out: dict[str, str] = {}
    prov = json.loads((ROOT / "results" / "modes" / "provenance.json").read_text())
    official = json.loads((ROOT / "results" / "modes" / "official_evaluate.json").read_text())
    official += json.loads((ROOT / "results" / "modes" / "official_evaluate_hybrid.json").read_text())
    out |= paired_tokens()
    dirty = " + local changes" if prov["code_changed_since_commit"] else ""
    out |= {"prov.commit": prov["code_commit"][:10] + dirty,
            "prov.challenge": prov["challenge_commit"][:10], "prov.sha256": prov["input_sha256"],
            "prov.python": prov["python"], "prov.platform": prov["platform"], "prov.command": prov["command"],
            "prov.packages": ", ".join(f"{k} {v}" for k, v in prov["packages"].items()),
            "official.table": official_table(official)}
    table = summary(json.loads((ROOT / "results" / "modes" / "experiments.json").read_text()))
    for row in table.itertuples(index=False):
        out |= {f"exp.{row[0]}.official": f"{row[2]:.2f}", f"exp.{row[0]}.holdout": f"{row[3]:.1f}",
                f"exp.{row[0]}.splits": str(row[4]), f"exp.{row[0]}.dcr": f"{row[5]:.4f}"}
    # the benchmark run made just before near-copies were excluded: what prompted that change
    before = pd.DataFrame(json.loads((ROOT / "results" / "modes" / "runs_before_near_copy_exclusion.json").read_text()))
    for name in ("fast", "baseline"):
        g = before[before["method"] == name]
        out[f"prev.{name}.near"] = str(int(round((g["near_copy_rate_train"] * 20_000).sum())))
        out[f"prev.{name}.rows"] = f"{len(g) * 20_000:,}"
    students = json.loads((ROOT / "results" / "modes" / "students.json").read_text())
    for name, values in students.items():
        for key, value in values.items():
            out[f"stu.{name}.{key}"] = f"{value:,}" if isinstance(value, int) else str(value)
    return out


def main() -> int:
    from report_modes import write_report

    runs = all_runs()
    write_report(runs, ROOT / "results" / "modes")   # benchmark.md with the same runs as this document
    values = tokens(runs) | extra_tokens()
    template = (ROOT / "docs" / "templates" / "modes.template.md").read_text(encoding="utf-8")
    missing = sorted({t for t in re.findall(r"@@([\w.]+)@@", template) if t not in values})
    if missing:
        raise SystemExit(f"no value for {missing}")
    text = re.sub(r"@@([\w.]+)@@", lambda t: values[t.group(1)], template)
    header = "<!-- Rendered by benchmarks/render_modes_doc.py from docs/templates/modes.template.md; edit the template. -->\n"
    (ROOT / "docs" / "modes.md").write_text(header + text, encoding="utf-8")
    block = re.sub(r"@@([\w.]+)@@", lambda t: values[t.group(1)],
                   (ROOT / "docs" / "templates" / "readme_modes.template.md").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start, end = readme.index("<!-- modes:start"), readme.index("<!-- modes:end -->")
    start = readme.index("\n", start) + 1
    (ROOT / "README.md").write_text(readme[:start] + block + readme[end:], encoding="utf-8")
    print(f"docs/modes.md and the README block written with {len(values)} values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
