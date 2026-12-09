"""C2: a self-contained HTML page with violations and quality per approach.

    python examples/homicide/make_chart.py      # reads results/comparison.json

Two separate charts (two measures, two axes - never one dual-axis chart) plus a table view.
Plotly ships with synthpop-py, so no extra dependency is needed.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
OURS = "enforce"
HIGHLIGHT, MUTED = "#257de0", "#b4b4b4"  # reference palette slot 1; neutral for the other approaches
TEXT, TEXT_2 = "#191919", "#666666"
LABELS = {
    "baseline": "synthpop-py defaults",
    "discard": "discard violating rows",
    "order_only": "rule-based order only",
    "enforce": "rules during synthesis (ours)",
    "enforce_split": "ours, default order, rule 6.4 split",
    "enforce_no_derive": "ours, age difference not derived",
    "enforce_no_features": "ours, without rule features",
}


def main() -> int:
    if sys.argv[1:] == ["--quality"]:
        from quality_chart import render

        render(ROOT / "results" / "quality", LABELS)
        return 0
    data = json.loads((ROOT / "results" / "comparison.json").read_text(encoding="utf-8"))
    results = data["results"]
    names = [LABELS.get(r["label"], r["label"]) for r in results][::-1]
    keys = [r["label"] for r in results][::-1]
    viol = [r["rows_with_violation"] for r in results][::-1]
    mean = [r["spmse"]["mean"] for r in results][::-1]
    colors = [HIGHLIGHT if k == OURS else MUTED for k in keys]

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08, shared_yaxes=True,
                        subplot_titles=("Rows breaking at least one rule", "Mean pairwise S_pMSE (lower is better)"))
    fig.add_bar(y=names, x=viol, orientation="h", marker_color=colors, row=1, col=1,
                text=[f"{v:,}" for v in viol], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}<br>%{x:,} of 50,000 rows<extra></extra>")
    fig.add_bar(y=names, x=mean, orientation="h", marker_color=colors, row=1, col=2,
                text=[f"{v:.1f}" for v in mean], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}<br>mean S_pMSE %{x:.2f}<extra></extra>")
    fig.update_traces(marker_line_width=0, textfont_color=TEXT)
    fig.update_layout(
        showlegend=False, height=440, margin=dict(l=10, r=60, t=50, b=30), bargap=0.35,
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font=dict(color=TEXT, size=13),
        hoverlabel=dict(bgcolor="#ffffff", font_color=TEXT),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#ececec", zeroline=False, tickfont_color=TEXT_2)
    fig.update_yaxes(showgrid=False, tickfont_color=TEXT)
    fig.update_xaxes(title_text="rows, of 50,000", row=1, col=1, title_font_color=TEXT_2)

    rows = "".join(
        f"<tr><td>{html.escape(LABELS.get(r['label'], r['label']))}</td><td>{r['rows_with_violation']:,}</td>"
        f"<td>{r['spmse']['mean']:.2f}</td><td>{r['spmse']['median']:.2f}</td><td>{r['spmse']['max']:.2f}</td></tr>"
        for r in results
    )
    settings = data["settings"]
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Business rules in synthpop-py: violations and quality</title>
<style>body{{font-family:system-ui,sans-serif;color:{TEXT};max-width:1100px;margin:24px auto;padding:0 16px}}
p,caption{{color:{TEXT_2}}} table{{border-collapse:collapse;margin-top:16px}}
td,th{{padding:4px 12px;border-bottom:1px solid #ececec;text-align:right}} td:first-child,th:first-child{{text-align:left}}</style>
</head><body>
<h1>Business rules in synthpop-py</h1>
<p>DUO's homicide dataset, {settings['n']:,} synthetic rows, seed {settings['seed']}. Violations counted with rulecheck,
quality with synthpop-py's pairwise S_pMSE (as in scripts/evaluate.py). The highlighted bar is our approach.</p>
{fig.to_html(full_html=False, include_plotlyjs=True, config={"displaylogo": False})}
<table><caption>Table view</caption>
<thead><tr><th>Approach</th><th>Rows with a violation</th><th>S_pMSE mean</th><th>median</th><th>max</th></tr></thead>
<tbody>{rows}</tbody></table>
</body></html>"""
    out = ROOT / "results" / "chart.html"
    out.write_text(page, encoding="utf-8")
    print(f"Written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

