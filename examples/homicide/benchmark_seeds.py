"""Is a difference in S_pMSE real or seed noise? Repeat the main approaches over several seeds.

Usage (from the repository root):

    python examples/homicide/benchmark_seeds.py --seeds 5

Each seed is used for both fitting and generating, as in the baseline. The first seed is
always the official one (2834727); the others are fixed, so the run is reproducible.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import warnings
from pathlib import Path

import pandas as pd
from synthpop import Synthesiser

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthpop_constraints import RuleSet, RuleWarning, constrained_synthesiser, synthesis_plan  # noqa: E402
from synthpop_constraints.diagnostics import to_markdown  # noqa: E402

SEEDS = [2834727, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--challenge", type=Path, default=ROOT.parent / "onegov3-synthpop-py")
    parser.add_argument("--rules", type=Path, default=HERE / "rules.toml")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(args.challenge / "src"))
    from rulecheck.evaluate import evaluate

    orig = pd.read_csv(args.challenge / "data" / "Synthetic_Homicide.csv")
    rules = RuleSet.from_file(args.rules)
    country = rules.aliases["birthcountry_perp"]
    rules_country = rules.replace(constraints=[
        dataclasses.replace(c, target=country) if c.id == "1" else c for c in rules.constraints])

    approaches = {
        "baseline": lambda seed: Synthesiser(random_seed=seed),
        "order_only": lambda seed: Synthesiser(
            random_seed=seed, column_order=synthesis_plan(rules, list(orig.columns))["column_order"]),
        "enforce": lambda seed: constrained_synthesiser(rules, orig, random_seed=seed),
        "enforce_rule1_country": lambda seed: constrained_synthesiser(rules_country, orig, random_seed=seed),
        "enforce_no_features": lambda seed: constrained_synthesiser(rules, orig, random_seed=seed,
                                                                    rule_features=False),
    }
    rows = []
    for seed in SEEDS[: args.seeds]:
        for name, make in approaches.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuleWarning)
                syn = make(seed).fit(orig).generate(args.n)[list(orig.columns)]
            r = evaluate(orig, syn, name)
            rows.append({"seed": seed, "approach": name, "violating_rows": r["rows_with_violation"],
                         **{f"spmse_{k}": v for k, v in r["spmse"].items() if k != "pairs"}})
            print(rows[-1])
    df = pd.DataFrame(rows)
    summary = df.groupby("approach", sort=False).agg(
        violating_rows_max=("violating_rows", "max"),
        spmse_mean=("spmse_mean", "mean"), spmse_mean_sd=("spmse_mean", "std"),
        spmse_median=("spmse_median", "mean"), spmse_max=("spmse_max", "mean"),
    ).round(2)
    # paired difference with the baseline, seed by seed
    base = df[df.approach == "baseline"].set_index("seed")["spmse_mean"]
    diffs = {name: (g.set_index("seed")["spmse_mean"] - base) for name, g in df.groupby("approach", sort=False)}
    summary["delta_vs_baseline"] = [round(diffs[a].mean(), 2) for a in summary.index]
    summary["delta_sd"] = [round(diffs[a].std(), 2) for a in summary.index]

    text = (f"S_pMSE over {args.seeds} seeds ({args.n:,} rows each; seeds {SEEDS[: args.seeds]}).\n"
            "spmse_* are averages over seeds; delta = paired difference in mean S_pMSE with the baseline.\n\n"
            + to_markdown(summary.reset_index(), digits=2) + "\n")
    print(text)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "seeds.md").write_text(text, encoding="utf-8")
    (args.out / "seeds.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
