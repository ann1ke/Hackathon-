"""Enforce during synthesis versus repair afterwards, on DUO's data at the official settings.

Usage (from the repository root, with onegov3-synthpop-py next to it for data and rulecheck):

    python examples/homicide/compare_repair.py --challenge ../onegov3-synthpop-py

Approaches (50,000 rows, seed 2834727):

baseline        synthpop-py defaults, as DUO's scripts/baseline.py
repair          the baseline, then :func:`synthpop_constraints.repair.repair`: derived columns are
                recomputed and every value that breaks a rule is overwritten with a valid observed value
discard         the baseline model generates extra rows; every row that breaks a rule is dropped
fast            rules enforced during synthesis (``synthesise(mode="fast")``)
max_fidelity    rules enforced during synthesis plus calibrated selection (``mode="max_fidelity"``)

Scored with DUO's rulecheck and pairwise S_pMSE (``rulecheck.evaluate``, the functions of
``scripts/evaluate.py``). Also written: per-column distance to the original distribution, the
shares of 'Main evidence type', and a holdout check (fit on a random half of the original rows,
S_pMSE against the half the generator did not see). Output: results/repair/.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from synthpop import Synthesiser

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthpop_constraints import RuleSet  # noqa: E402
from synthpop_constraints.api import synthesise  # noqa: E402
from synthpop_constraints.diagnostics import category_shares, marginal_distance  # noqa: E402
from synthpop_constraints.repair import repair  # noqa: E402

SEED = 2834727
N = 50_000
SPLIT = 1901   # same first holdout split as benchmarks/benchmark_modes.py


def baseline(orig, rules, n, seed):
    return Synthesiser(random_seed=seed).fit(orig).generate(n)[list(orig.columns)], {}


def repaired(orig, rules, n, seed):
    syn, _ = baseline(orig, rules, n, seed)
    return repair(syn, orig, rules, seed=seed)


def discard(orig, rules, n, seed):
    synth = Synthesiser(random_seed=seed).fit(orig)
    kept, rows, drawn, attempt = [], 0, 0, 0
    while rows < n:
        batch = synth.generate(4 * n, random_seed=seed + attempt)
        drawn += len(batch)
        ok = ~rules.violations(batch).any(axis=1)
        kept.append(batch[ok])
        rows += int(ok.sum())
        attempt += 1
    syn = pd.concat(kept, ignore_index=True).iloc[:n][list(orig.columns)]
    return syn, {"rows_generated": drawn, "share_discarded": round(1 - rows / drawn, 4)}


def mode(name):
    def run(orig, rules, n, seed):
        syn, report = synthesise(orig, rules, mode=name, n=n, seed=seed)
        return syn, {"fallback_rows": sum(r["fixed_by_fallback"] for r in report["details"]["enforcement"]),
                     "exact_copies_removed": report["privacy"]["exact_copies_removed"]}
    return run


APPROACHES = {"baseline": baseline, "repair": repaired, "discard": discard,
              "fast": mode("fast"), "max_fidelity": mode("max_fidelity")}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--challenge", type=Path, default=ROOT.parent / "onegov3-synthpop-py")
    parser.add_argument("--rules", type=Path, default=HERE / "rules.toml")
    parser.add_argument("--n", type=int, default=N)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "repair")
    parser.add_argument("--only", nargs="+", choices=list(APPROACHES), help="run only these (baseline always runs)")
    parser.add_argument("--no-holdout", action="store_true", help="skip the holdout check")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(args.challenge / "src"))
    from rulecheck.evaluate import biggest_changes, evaluate, frame_to_markdown, markdown_table

    warnings.simplefilter("ignore")
    orig = pd.read_csv(args.challenge / "data" / "Synthetic_Homicide.csv")
    rules = RuleSet.from_file(args.rules)
    names = [k for k in APPROACHES if not args.only or k in args.only or k == "baseline"]

    datasets, infos = {}, {}
    for name in names:
        t0 = time.perf_counter()
        syn, info = APPROACHES[name](orig, rules, args.n, args.seed)
        info["seconds"] = round(time.perf_counter() - t0, 1)
        print(f"{name}: {info['seconds']} s", flush=True)
        datasets[name], infos[name] = syn.reset_index(drop=True), info

    results = [evaluate(orig, syn, label=name) for name, syn in datasets.items()]

    holdout: dict[str, float] = {}
    if not args.no_holdout:
        order = np.random.default_rng(SPLIT).permutation(len(orig))
        half = len(orig) // 2
        train = orig.iloc[order[:half]].reset_index(drop=True)
        test = orig.iloc[order[half:]].reset_index(drop=True)
        for name in names:
            if name == "max_fidelity":
                continue   # its holdout numbers are in results/modes/benchmark.md (5 splits)
            syn, _ = APPROACHES[name](train, rules, args.n, args.seed)
            holdout[name] = round(evaluate(test, syn, label=name)["spmse"]["mean"], 2)
            print(f"holdout {name}: {holdout[name]}", flush=True)

    text = ["# Enforce during synthesis versus repair afterwards\n",
            f"{args.n:,} rows, seed {args.seed}, DUO's data; rules and S_pMSE from DUO's rulecheck "
            "(`rulecheck.evaluate`, as `scripts/evaluate.py`). Written by `examples/homicide/compare_repair.py`.\n",
            markdown_table(results)]
    if "repair" in infos:
        rep = infos["repair"]
        text.append("\n## What the repair overwrote\n")
        text.append(f"Rows with at least one changed value: {rep['rows_changed']:,} of {args.n:,}.\n")
        table = pd.DataFrame([{"column": c, "values changed": v}
                              for c, v in rep["values_changed_per_column"].items()])
        text.append(frame_to_markdown(table))
    if holdout:
        text.append(f"\n## Holdout check (fit on half of the original rows, split {SPLIT})\n")
        text.append("S_pMSE mean of the synthetic rows against the half the generator did not see "
                    "(lower is better):\n")
        text.append(frame_to_markdown(pd.DataFrame([{"approach": k, "holdout S_pMSE mean": v}
                                                    for k, v in holdout.items()])))
    for other in results[1:]:
        text.append(f"\nColumn pairs whose S_pMSE increased most from baseline to {other['label']}:\n")
        text.append(frame_to_markdown(biggest_changes(results[0], other, top=5)))
    tvd = marginal_distance(orig, datasets)
    text.append("\n## Per-column distance to the original (total variation distance, lower is better)\n")
    text.append(frame_to_markdown(tvd.round(4).reset_index(names="column")))
    shares = category_shares("Main evidence type", {"original": orig, **datasets})
    text.append("\n## Share of each 'Main evidence type' (%)\n")
    text.append(frame_to_markdown(shares.reset_index(names="value")))
    report = "\n".join(text)
    print(report)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.md").write_text(report, encoding="utf-8")
    payload = {
        "settings": {"n": args.n, "seed": args.seed, "holdout_split": SPLIT, "rules": args.rules.name},
        "versions": {"python": platform.python_version(),
                     **{p: version(p) for p in ("synthpop-py", "pandas", "scikit-learn", "numpy")}},
        "results": {r["label"]: {"rows_with_violation": r["rows_with_violation"],
                                 "violations": {x["rule"]: x["violations"] for x in r["rules"]},
                                 "spmse": r["spmse"]} for r in results},
        "holdout_spmse_mean": holdout,
        "details": infos,
        "tvd": tvd.round(4).to_dict(),
    }
    (args.out / "comparison.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str),
                                              encoding="utf-8")
    print(f"Written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
