"""How many redraw rounds does the engine need? Sweep ``max_attempts`` of the Fast engine.

    python benchmarks/rounds_sweep.py --challenge ../onegov3-synthpop-py
    python benchmarks/rounds_sweep.py --challenge ../onegov3-synthpop-py --rounds 0 10 100

For every value of ``max_attempts`` (the maximum number of redraws from the CART leaf for a row that
breaks a rule, see :class:`synthpop_constraints.methods.ConstrainedMethod`) the Fast engine generates
50,000 rows with seed 2834727. A row that still breaks a rule after the last round gets the fallback
(an observed value of the column that is valid for that row). Reported per setting: rows that needed
the fallback, infeasible rows (no valid value at all), the rounds actually used, violations
(DUO's rulecheck), S_pMSE and the time.

The engine's default stays ``max_attempts=100``; this script only passes other values to
``constrained_synthesiser`` for the comparison. The fallback draws from the column's marginal, so
fewer rounds mean more values that ignore the other columns: this sweep shows what that costs.
Output: results/rounds/sweep.md and sweep.json.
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

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthpop_constraints import RuleSet, constrained_synthesiser, enforcement_report  # noqa: E402

ROUNDS = [0, 1, 10, 50, 100, 500]


def run(orig: pd.DataFrame, rules: RuleSet, rounds: int, n: int, seed: int, evaluate) -> dict:
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        synth = constrained_synthesiser(rules, orig, random_seed=seed, max_attempts=rounds,
                                        on_infeasible="warn").fit(orig)
        syn = synth.generate(n)[list(orig.columns)]
    seconds = time.perf_counter() - t0
    report = enforcement_report(synth)
    result = evaluate(orig, syn, label=f"rounds={rounds}")
    return {
        "max_attempts": rounds,
        "seconds": round(seconds, 1),
        "invalid_first_draw": int(report["invalid_first_draw"].sum()),
        "fixed_by_resampling": int(report["fixed_by_resampling"].sum()),
        "fallback_rows": int(report["fixed_by_fallback"].sum()),
        "infeasible": int(report["infeasible"].sum()),
        "rounds_used": int(report["redraw_rounds"].max()),
        "rows_with_violation": result["rows_with_violation"],
        "spmse_mean": result["spmse"]["mean"],
        "spmse_median": result["spmse"]["median"],
        "spmse_max": result["spmse"]["max"],
        "per_column": report.to_dict("records"),
    }


def to_markdown(runs: list[dict], n: int, seed: int) -> str:
    lines = [
        "# Redraw rounds: what the fallback costs\n",
        f"Fast engine, DUO's data, {n:,} rows, seed {seed}. Violations and S_pMSE from DUO's rulecheck "
        "(`rulecheck.evaluate`). Written by `benchmarks/rounds_sweep.py`. The engine's default is 100.\n",
        "| Max redraw rounds | Invalid at first draw | Fixed by redraws | Fixed by fallback | Infeasible "
        "| Rounds used | Violating rows | S_pMSE mean | S_pMSE median | S_pMSE max | Seconds |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        lines.append(
            f"| {r['max_attempts']} | {r['invalid_first_draw']:,} | {r['fixed_by_resampling']:,} | "
            f"{r['fallback_rows']:,} | {r['infeasible']} | {r['rounds_used']} | {r['rows_with_violation']} | "
            f"{r['spmse_mean']:.2f} | {r['spmse_median']:.2f} | {r['spmse_max']:.2f} | {r['seconds']:.1f} |")
    lines.append("\nCounts are added up over the columns where a rule is enforced; a row can be counted at more "
                 "than one column. Times include fitting and are from one run on one machine.\n")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--challenge", type=Path, default=ROOT.parent / "onegov3-synthpop-py")
    parser.add_argument("--rules", type=Path, default=ROOT / "examples" / "homicide" / "rules.toml")
    parser.add_argument("--rounds", type=int, nargs="+", default=ROUNDS)
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=2834727)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "rounds")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(args.challenge / "src"))
    from rulecheck.evaluate import evaluate

    orig = pd.read_csv(args.challenge / "data" / "Synthetic_Homicide.csv")
    rules = RuleSet.from_file(args.rules)
    runs = []
    for rounds in args.rounds:
        runs.append(run(orig, rules, rounds, args.n, args.seed, evaluate))
        print(f"max_attempts={rounds}: fallback {runs[-1]['fallback_rows']}, S_pMSE {runs[-1]['spmse_mean']}, "
              f"{runs[-1]['seconds']} s", flush=True)
    text = to_markdown(runs, args.n, args.seed)
    print(text)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sweep.md").write_text(text, encoding="utf-8")
    payload = {"settings": {"n": args.n, "seed": args.seed, "rules": args.rules.name},
               "versions": {"python": platform.python_version(),
                            **{p: version(p) for p in ("synthpop-py", "pandas", "scikit-learn", "numpy")}},
               "runs": runs}
    (args.out / "sweep.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
