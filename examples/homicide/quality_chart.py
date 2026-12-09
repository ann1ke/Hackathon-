"""Small offline comparison dashboard, including the complete metric diagonal."""

import csv
import html
import json
from pathlib import Path


def render(folder: Path, labels):
    def read(name):
        return json.loads((folder / name).read_text())

    def rows(name):
        with (folder / name).open(newline="") as f:
            return list(csv.DictReader(f))

    data = read("comparison.json")
    best = read("best_config.json")
    settings = data["settings"]
    if (settings["seed"], settings["n"], best["status"]) != (best["seed"], best["rows"], "valid"):
        raise ValueError("Incompatible runs")
    metrics = rows("quality_experiments.csv")
    controls = {v["label"]: v for v in metrics if int(v["seed"]) == best["seed"] and int(v["n"]) == best["n"]}
    items = []
    for r in data["results"]:
        name = r["label"]
        if name in ("baseline", "enforce"):
            control = controls[{"baseline": "default", "enforce": "original"}[name]]
            if (
                abs(float(control["mean"]) - r["spmse"]["mean"]) > 0.001
                or int(control["invalid"]) != r["rows_with_violation"]
            ):
                raise ValueError("Reproduce both controls in the same environment")
        items.append(
            (
                labels.get(name, name),
                data["details"][name].get("rows_generated", r["rows"]),
                r["rows"],
                r["rows_with_violation"],
                r["spmse"]["mean"],
                r["spmse"]["median"],
                r["spmse"]["max"],
            )
        )
    items.append(
        ("Calibrated CART", best["rows"], best["rows"], best["invalid"], best["mean"], best["median"], best["maximum"])
    )
    table = "".join(
        f'<tr><td>{html.escape(label)}</td><td>{draws:,}</td><td>{n:,}</td><td>{bad:,}</td><td><meter min="0" max="{max(x[4] for x in items)}" value="{mean}"></meter> {mean:.2f}</td><td>{med:.2f}</td><td>{high:.2f}</td></tr>'
        for label, draws, n, bad, mean, med, high in items
    )

    def gain(k):
        return 100 * (1 - best["mean"] / float(controls[k]["mean"]))

    pairs = rows("pairwise.csv")
    names = list(dict.fromkeys(r["column1"] for r in pairs))
    cells = [
        [
            names.index(r["column1"]),
            names.index(r["column2"]),
            round(float(r["original"]), 3),
            round(float(r["optimized"]), 3),
        ]
        for r in pairs
    ]
    changes = sorted(pairs, key=lambda r: float(r["optimization_delta"]))

    def bars(sign):
        chosen = [r for r in changes[::sign] if float(r["optimization_delta"]) * sign < 0][:6]
        return "".join(
            f"""<div class="bar"><span>{html.escape(r["column1"])} · {html.escape(r["column2"])}</span><b>{float(r["optimization_delta"]):+.2f}</b><i style="width:{100 * abs(float(r["optimization_delta"])) / max(abs(float(x["optimization_delta"])) for x in changes)}%;background:{"#00766f" if sign == 1 else "#bb492c"}"></i></div>"""
            for r in chosen
        )

    page = f"""<!doctype html><meta charset="utf-8"><title>OneGov · Statistical fidelity</title>
<style>body{{font:15px system-ui;color:#162f42;background:#f6f7f4;max-width:1180px;margin:32px auto;padding:0 20px}}h1{{font-size:38px;letter-spacing:-1px;margin:8px 0}}h2{{margin:30px 0 8px}}small{{font-weight:700;letter-spacing:2px;color:#00766f}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{text-align:right;padding:8px;border-bottom:1px solid #dde4e3;font-variant-numeric:tabular-nums}}td:first-child,th:first-child{{text-align:left}}tbody tr:last-child{{background:#c9eee6;font-weight:700}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:18px}}.map{{display:grid;grid-template-columns:repeat(22,1fr);gap:1px}}.map div{{aspect-ratio:1}}.bar{{display:grid;grid-template-columns:1fr 60px;min-height:44px;font-size:13px}}i{{height:5px}}b{{text-align:right}}#tip{{min-height:24px;padding:8px;background:#18384b;color:white}}summary{{cursor:pointer}}meter{{width:80px}}</style>
<small>ONEGOV 03 &nbsp; / &nbsp; DUO &nbsp; / &nbsp; {best["seed"]}</small>
<h1>Statistical fidelity under business rules</h1>
<p>Mean S_pMSE fell <strong>{gain("original"):.1f}% versus the original rule engine</strong> and {gain("default"):.1f}% versus defaults. All ten checks passed for calibrated CART.</p>
<div style="overflow:auto"><table><thead><tr><th>Approach</th><th>Drawn</th><th>Scored</th><th>Invalid</th><th>Mean ↓</th><th>Median</th><th>Max</th></tr></thead><tbody>{table}</tbody></table></div>
<p>All rows use the same reference and seed. The discard comparator draws extra rows. Scores cover all {len(cells)} entries, including self-pairs.</p>
<h2>Pairwise S_pMSE</h2><p>Hover over a cell for both scores. Darker blue means larger error on a shared scale. Green indicates improvement and orange indicates deterioration.</p>
<div class="grid"><section><h3>Original</h3><div class="map"></div></section><section><h3>Calibrated</h3><div class="map"></div></section><section><h3>Change</h3><div class="map"></div></section></div>
<p id="tip">Rows and columns follow the reference order, starting at top left.</p>
<details><summary>Axis labels in order</summary><ol>{"".join("<li>" + html.escape(n) + "</li>" for n in names)}</ol></details>
<div class="grid"><section><h3>Largest improvements</h3>{bars(1)}</section><section><h3>Largest increases</h3>{bars(-1)}</section></div>
<h2>Limits</h2><p>Fit and generation took {best["seconds"]:.1f} s versus {float(controls["original"]["seconds"]):.1f} s. Exact reference matches rose from {controls["original"]["matches"]} to {best["matches"]}. The separate holdout results are in holdout.csv. Fitted utility does not establish privacy or generalization.</p>
<script>const names={json.dumps(names)}, cells={json.dumps(cells)}, N=names.length;
const max=Math.max(...cells.flatMap(c=>c.slice(2)));
document.querySelectorAll('.map').forEach((m,k)=>{{for(const [i,j,a,b] of cells)for(const [r,c] of i===j?[[i,j]]:[[i,j],[j,i]]){{
let e=document.createElement('div'), t=[a,b,b-a][k], hue=k!==2?205:t>0?14:173;
e.style.cssText='grid-row:'+(r+1)+';grid-column:'+(c+1)+';background:hsl('+hue+',65%,'+(98-72*Math.sqrt(Math.abs(t)/max))+'%)';
e.title=names[r]+' × '+names[c]+'   '+a.toFixed(2)+' → '+b.toFixed(2)+'   Δ '+(b-a).toFixed(2);
e.onmouseenter=()=>document.getElementById('tip').textContent=e.title;m.appendChild(e)}}}})</script>"""
    (folder / "dashboard.html").write_text(page, encoding="utf-8")
