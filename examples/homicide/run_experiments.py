"""Compare ways to make synthpop-py follow DUO's business rules, at the official settings.

Usage (from the repository root, with onegov3-synthpop-py installed for rulecheck):

    python examples/homicide/run_experiments.py --challenge ../onegov3-synthpop-py

Approaches (all with 50,000 rows and seed 2834727 unless overridden):

baseline            synthpop-py defaults (CART, CSV column order), as scripts/baseline.py
discard             baseline, generate extra rows and drop every row that breaks a rule
order_only          CART with our planned column order, no rules: isolates the effect of the order
enforce             our approach: planned order + derived age difference + ConstrainedMethod
enforce_split       default CSV order; rule 6.4 split into parts that act on columns 15-19,
                    rule 1 steers the country (the city comes first in this order)
enforce_no_derive   as enforce, but the age difference is synthesised and only constrained
enforce_no_features as enforce, without the rule features (ablation)

Writes CSVs, the official comparison table (rulecheck.evaluate), the enforcement reports and
per-column distribution shifts to --out.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from synthpop import Synthesiser

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthpop_constraints import (  # noqa: E402
    Constraint,
    RuleSet,
    RuleWarning,
    constrained_synthesiser,
    enforcement_report,
    synthesis_plan,
)
from synthpop_constraints.diagnostics import category_shares, marginal_distance  # noqa: E402

SEED = 2834727
N = 50_000


def split_rule_6_4(rules: RuleSet, columns: list[str]) -> RuleSet:
    """Rule 6.4 for the default order: decide 'confession' at the evidence column using the
    columns known then, and require the later columns to be filled in when there is a confession.
    Built with the Python API, to show that rules can be composed without touching the engine."""
    original = next(c for c in rules.constraints if c.id == "6.4")
    required = list(original.then.columns)
    evidence = rules.aliases["evidence"]
    before = [c for c in required if columns.index(c) < columns.index(evidence)]
    after = [c for c in required if columns.index(c) > columns.index(evidence)]
    quoted = ", ".join(f"`{c}`" for c in before)
    parts = [Constraint("6.4a", then=rules.expression(f"all_notna({quoted})"), when=original.when,
                        target=evidence, description="Confession only if the earlier columns are complete")]
    for i, col in enumerate(after):
        parts.append(Constraint(f"6.4{chr(ord('b') + i)}", then=rules.expression(f"notna(`{col}`)"),
                                when=original.when, target=col, description=f"Confession requires {col}"))
    # In the default order the city comes before the country, so rule 1 steers the country.
    country = rules.aliases["birthcountry_perp"]
    others = [dataclasses.replace(c, target=country) if c.id == "1" else c
              for c in rules.constraints if c.id != "6.4"]
    return rules.replace(constraints=others + parts)


def run(name: str, make, orig: pd.DataFrame, n: int, seed: int) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuleWarning)
        syn, info = make(orig, n, seed)
    info["seconds"] = round(time.time() - t0, 1)
    info["rule_warnings"] = [str(w.message) for w in caught if issubclass(w.category, RuleWarning)]
    print(f"  {name}: {info['seconds']} s")
    return syn[list(orig.columns)], info


def make_baseline(orig, n, seed):
    return Synthesiser(random_seed=seed).fit(orig).generate(n), {}


def make_discard(rules):
    def _make(orig, n, seed):
        synth = Synthesiser(random_seed=seed).fit(orig)
        draws, kept = 0, []
        size = 4 * n
        rows = 0
        attempt = 0
        while rows < n:
            batch = synth.generate(size, random_seed=seed + attempt)
            draws += size
            ok = ~rules.violations(batch).any(axis=1)
            kept.append(batch[ok])
            rows += int(ok.sum())
            attempt += 1
        syn = pd.concat(kept, ignore_index=True).iloc[:n]
        return syn, {"rows_generated": draws, "rows_kept": n, "share_discarded": round(1 - rows / draws, 4)}
    return _make


def make_enforce(rules, **kwargs):
    def _make(orig, n, seed):
        synth = constrained_synthesiser(rules, orig, random_seed=seed, **kwargs).fit(orig)
        syn = synth.generate(n)
        report = enforcement_report(synth)
        return syn, {"plan": synthesis_plan(rules, list(orig.columns), kwargs.get("column_order")),
                     "enforcement": report.to_dict(orient="records")}
    return _make


def make_order_only(rules):
    def _make(orig, n, seed):
        order = synthesis_plan(rules, list(orig.columns))["column_order"]
        return Synthesiser(random_seed=seed, column_order=order).fit(orig).generate(n), {"column_order": order}
    return _make


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--challenge", type=Path, default=ROOT.parent / "onegov3-synthpop-py",
                        help="path to the onegov3-synthpop-py repository (data and rulecheck)")
    parser.add_argument("--rules", type=Path, default=HERE / "rules.toml")
    parser.add_argument("--n", type=int, default=N)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--only", nargs="+", help="run only these approaches")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(args.challenge / "src"))
    from rulecheck.evaluate import biggest_changes, evaluate, frame_to_markdown, markdown_table, to_json

    orig = pd.read_csv(args.challenge / "data" / "Synthetic_Homicide.csv")
    rules = RuleSet.from_file(args.rules)
    columns = list(orig.columns)

    approaches = {
        "baseline": make_baseline,
        "discard": make_discard(rules),
        "order_only": make_order_only(rules),
        "enforce": make_enforce(rules),
        "enforce_split": make_enforce(split_rule_6_4(rules, columns), column_order=columns),
        "enforce_no_derive": make_enforce(rules.replace(derivations=())),
        "enforce_no_features": make_enforce(rules, rule_features=False),
    }
    if args.only:
        approaches = {k: v for k, v in approaches.items() if k in args.only or k == "baseline"}

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Synthesising {args.n} rows, seed {args.seed}")
    datasets, infos = {}, {}
    for name, make in approaches.items():
        syn, info = run(name, make, orig, args.n, args.seed)
        syn.to_csv(args.out / f"{name}_n{args.n}_seed{args.seed}.csv", index=False)
        datasets[name], infos[name] = syn, info

    print("Evaluating (rulecheck + pairwise S_pMSE)")
    results = [evaluate(orig, syn, label=name) for name, syn in datasets.items()]
    text = [markdown_table(results)]
    for other in results[1:]:
        text.append(f"\nColumn pairs whose S_pMSE increased most from baseline to {other['label']}:\n")
        text.append(frame_to_markdown(biggest_changes(results[0], other, top=5)))
    tvd = marginal_distance(orig, datasets)
    text.append("\nPer-column distance to the original distribution (total variation distance, lower is better):\n")
    text.append(frame_to_markdown(tvd.reset_index(names="column")))
    text.append("\nShare of each 'Main evidence type' (%):\n")
    shares = category_shares("Main evidence type", {"original": orig, **datasets})
    text.append(frame_to_markdown(shares.reset_index(names="value")))
    report = "\n".join(text)
    print(report)

    (args.out / "comparison.md").write_text(report, encoding="utf-8")
    payload = {
        "settings": {"n": args.n, "seed": args.seed, "rules": str(args.rules.name)},
        "versions": {"python": platform.python_version(),
                     **{p: version(p) for p in ("synthpop-py", "pandas", "scikit-learn", "numpy")}},
        "results": [to_json(r) for r in results],
        "details": infos,
        "tvd": tvd.round(4).to_dict(),
    }
    (args.out / "comparison.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str),
                                              encoding="utf-8")
    print(f"Written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
