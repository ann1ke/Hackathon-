"""Second example (S1): the same engine on another dataset, with rules only in configuration.

    python examples/students/run_example.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd
from synthpop import Synthesiser
from synthpop.utility_metrics import pairwise_spmse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

from make_data import make_pupils  # noqa: E402

from synthpop_constraints import RuleSet, constrained_synthesiser, enforcement_report, synthesis_plan  # noqa: E402


def main(n: int = 20_000, seed: int = 7) -> int:
    data = make_pupils()
    rules = RuleSet.from_file(HERE / "rules.toml")
    assert not rules.violations(data).any().any(), "the artificial data should follow its rules"

    plan = synthesis_plan(rules, list(data.columns))
    print("Column order:", plan["column_order"])
    print("Moved:", plan["moved_columns"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plain = Synthesiser(random_seed=seed).fit(data).generate(n)
        synth = constrained_synthesiser(rules, data, random_seed=seed).fit(data)
        ruled = synth.generate(n)[list(data.columns)]
        quality = {name: pairwise_spmse(data, df)["S_pMSE"].astype(float) for name, df in
                   [("synthpop-py defaults", plain), ("with rules", ruled)]}

    table = pd.concat({"synthpop-py defaults": rules.check(plain).set_index("rule")["violations"],
                       "with rules": rules.check(ruled).set_index("rule")["violations"]}, axis=1)
    print(f"\nViolations in {n:,} synthetic rows:\n{table}")
    print("\nS_pMSE (mean / max):", {k: (round(v.mean(), 2), round(v.max(), 2)) for k, v in quality.items()})
    print("\nWhat the rule-aware columns did:\n", enforcement_report(synth).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
