"""Portable offline leaderboard. Paired differences are candidate minus guarded."""

import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import t


def report(root, out):
    out.mkdir(parents=True, exist_ok=True)
    records = []
    pairs = []
    for f in sorted(root.glob("*/*/report.json")):
        r = json.loads(f.read_text())
        extra = f.with_name("shared.json")
        if extra.exists():
            r.update(json.loads(extra.read_text()))
        r["run"] = str(f.parent.relative_to(root))
        r["label"] = r["method"] if r["method"] != "candidate" else f.parents[1].name.split("-")[0]
        r["scenario"] = (
            "students"
            if not r["official"]
            else ("fitted" if not r["split"] else ("reserved" if r["split"] in [99, 2024, 555] else "development"))
        )
        records.append(r)
        for prefix in ["", "test_"]:
            p = f.with_name(prefix + "pairs.csv")
            if p.exists():
                a = pd.read_csv(p)
                for k in ["label", "run", "n", "split", "seed", "scenario"]:
                    a[k] = r[k]
                a["reference"] = prefix or "train"
                pairs.append(a)
    df = pd.DataFrame(records)
    df["pareto"] = False
    keys = ["data", "n", "seed", "split"]
    for _, g in df.groupby(keys, dropna=False):
        valid = g[(g.invalid == 0) & (g.matches == 0)]
        cols = ["mean", "tvd", "below05", "seconds", "peak_mib"] + (["test_mean"] if g.holdout.iloc[0] else [])
        x = valid[cols].to_numpy()
        for i, v in enumerate(x):
            df.loc[valid.index[i], "pareto"] = not ((x <= v).all(1) & (x < v).any(1)).any()
    df.to_csv(out / "leaderboard.csv", index=False)
    pp = pd.concat(pairs, ignore_index=True)
    cols = ["n", "seed", "split", "scenario", "reference", "column1", "column2"]
    pp = pp.merge(
        pp[pp.label == "guarded"][cols + ["S_pMSE"]].rename(columns={"S_pMSE": "baseline"}),
        on=cols,
        how="left",
        validate="m:1",
    )
    pp["delta"] = pp.S_pMSE - pp.baseline
    pp.to_csv(out / "pairs.csv", index=False)
    sel = pp[(pp.label == "mixed") & (pp.n == 50000)]
    sel.groupby(["scenario", "reference", "column1", "column2"]).delta.agg(["mean", "min", "max", "count"]).sort_values(
        "mean", ascending=False
    ).to_csv(out / "relationship_changes.csv")
    metrics = "mean median p95 maximum tvd missing_mae matches minimum p01 p05 dcr_median below01 below05 closer unique_cat_pct seconds peak_mib guard test_mean test_median test_p95 test_maximum".split()
    summary = []
    for name, g in [
        ("full", df[(df.n == 50000) & (df.holdout == 0)]),
        ("holdout", df[(df.n == 50000) & (df.holdout > 0)]),
        ("reserved", df[(df.n == 50000) & (df.scenario == "reserved")]),
    ]:
        for control in ["guarded", "fast"]:
            for metric in metrics:
                if metric not in g:
                    continue
                a = g.pivot(index="seed" if name == "full" else "split", columns="label", values=metric)
                if not {"mixed", control} <= set(a):
                    continue
                a = a[["mixed", control]].dropna()
                d = a.mixed - a[control]
                if len(d) < 2:
                    continue
                half = t.ppf(0.975, len(d) - 1) * d.sem()
                summary.append(
                    dict(
                        stage=name,
                        control=control,
                        metric=metric,
                        n=len(d),
                        baseline=a[control].mean(),
                        candidate=a.mixed.mean(),
                        delta=d.mean(),
                        lo=d.mean() - half,
                        hi=d.mean() + half,
                    )
                )
    pd.DataFrame(summary).to_csv(out / "paired.csv", index=False)
    failures = [p.parent.name for p in root.glob("*/FAILED.txt")]
    data = df.drop(columns=["source", "enforcement", "packages", "group"], errors="ignore").to_json(
        orient="records", double_precision=9
    )
    html = Path(__file__).with_name("advanced_template.html").read_text(encoding="utf8")
    (out / "dashboard.html").write_text(
        html.replace("/*DATA*/", data.replace("</", "<\\/")).replace("/*FAIL*/", json.dumps(failures)), encoding="utf8"
    )


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
