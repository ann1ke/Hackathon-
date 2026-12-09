"""C3: candidate rules that hold in DUO's original data but are not in the rule set.

    python examples/homicide/suggest_rules.py

Prints candidates with their evidence and how often synthetic data breaks them. A candidate is
a question for the data owner, not a rule: it is never applied automatically.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthpop_constraints import RuleSet  # noqa: E402
from synthpop_constraints.diagnostics import to_markdown  # noqa: E402
from synthpop_constraints.suggest import as_ruleset, suggest_rules  # noqa: E402


def main() -> int:
    orig = pd.read_csv(ROOT.parent / "onegov3-synthpop-py" / "data" / "Synthetic_Homicide.csv")
    known = RuleSet.from_file(HERE / "rules.toml")
    cand = suggest_rules(orig)
    # label candidates whose columns all belong to one known rule: probably a consequence of that rule
    cand["known rule on same columns"] = [
        ", ".join(c.id for c in known.constraints if set(cols) <= set(c.columns)) or "-- new --"
        for cols in cand["columns"]
    ]
    check = as_ruleset(cand)
    results = {}
    for name in ("baseline", "enforce"):
        path = ROOT / "results" / f"{name}_n50000_seed2834727.csv"
        if path.exists():
            results[name] = check.violations(pd.read_csv(path)).sum().to_numpy()
    for name, counts in results.items():
        cand[f"broken in {name}"] = counts
    cand["p_chance"] = cand["p_chance"].map(lambda p: f"{p:.1e}")
    cand = cand.drop(columns="columns")
    text = ("Candidate rules (no exception in the original data; p_chance = probability of no exception "
            f"by chance). Known rules: {len(known.constraints)}.\n\n" + to_markdown(cand))
    print(text)
    (ROOT / "results" / "candidate_rules.md").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
