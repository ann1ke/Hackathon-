"""PyCharm entry point. Set ONEGOV3_REPO to the official starter checkout."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "src")]
from optimize_quality import DATA, RULES
from trial import trial

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--rules", type=Path, default=RULES)
    p.add_argument("--model", choices=["fast", "original", "guarded", "paired", "candidate"], default="guarded")
    p.add_argument("--n", type=int, default=50000)
    p.add_argument("--seed", type=int, default=2834727)
    p.add_argument("--split", type=int)
    p.add_argument("--sample", type=int, default=2000)
    p.add_argument("--out", type=Path, default=ROOT / "output" / "guarded-run")
    p.add_argument("--config", type=json.loads)
    p.add_argument("--preset", choices=["mixed", "weak", "cache"])
    args = p.parse_args()
    if args.n < 1 or args.sample < 1 or (args.config and args.model != "candidate"):
        p.error("Check sizes and model")
    preset = vars(args).pop("preset")
    if preset:
        if args.model != "candidate" or args.config is not None:
            p.error("Presets require candidate mode and no explicit config")
        from reproduce_advanced import NEXT

        args.config = NEXT[preset]
    trial(**vars(args))
