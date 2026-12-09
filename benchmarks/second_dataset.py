"""The modes on the second example dataset (examples/students): a check that nothing is dataset-specific.

    python benchmarks/second_dataset.py        # writes results/modes/students.json

20,000 rows, seed 7, through the shared ``synthesise()``; ``baseline`` is synthpop-py's defaults (no rules,
copies not removed). One run per mode: a check, not a benchmark.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples" / "students")]


def main() -> int:
    from make_data import make_pupils
    from synthpop import Synthesiser

    from synthpop_constraints.api import available_modes, evaluate, load_rules, synthesise

    warnings.simplefilter("ignore")
    data = make_pupils()
    rules = load_rules(ROOT / "examples" / "students" / "rules.toml")
    n, seed = 20_000, 7
    plain = Synthesiser(random_seed=seed).fit(data).generate(n)[list(data.columns)]
    reports = {"baseline": evaluate(data, plain, rules)}
    for mode in available_modes():
        reports[mode] = synthesise(data, rules, mode=mode, n=n, seed=seed)[1]
    out = {name: {"spmse_mean": r["quality"]["mean"], "rows_with_violation": r["rows_with_violation"],
                  "seconds": r.get("seconds"), **r["privacy"]} for name, r in reports.items()}
    out["_settings"] = {"rows": n, "seed": seed, "original_rows": len(data), "columns": len(data.columns)}
    (ROOT / "results" / "modes" / "students.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
