"""Generate the selected benchmark CSV locally and validate it before writing."""

import argparse
import json
from pathlib import Path

import pandas as pd
from optimize_quality import DATA, OUT, RULES, RuleSet, any_violation, build, digest, pairwise_quality, rule_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    best = json.loads((OUT / "best_config.json").read_text())
    if best["status"] != "valid" or digest(DATA) != best["data"] or rule_digest() != best["rules"]:
        raise ValueError("Check reference version and selected configuration")
    x = pd.read_csv(DATA)
    rules = RuleSet.from_file(RULES)
    y = build(x, rules, best["seed"], **best["config"]).fit(x).generate(best["n"])
    if y.shape != (best["n"], len(x.columns)) or sorted(y) != sorted(x):
        raise ValueError("Unexpected output schema")
    y = y[list(x)]
    if not y.dtypes.equals(x.dtypes) or any_violation(y).any() or rules.violations(y).any().any():
        raise ValueError("Output failed schema or rule validation")
    pairs = pairwise_quality(x, y)
    print(
        "S_pMSE", pairs.S_pMSE.astype(float).mean(), "rows", len(y), "exact matches", len(y.merge(x.drop_duplicates()))
    )
    y.to_csv(args.destination, index=False, mode="x")
    print("SHA256", digest(args.destination))


if __name__ == "__main__":
    main()
