"""Paired DUO experiment. Usage: python benchmarks/hybrid_pool.py SEED SPLIT_OR_full."""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rulecheck.evaluate import evaluate

from synthpop_constraints import RuleSet
from synthpop_constraints.api import register_mode, synthesise
from synthpop_constraints.modes import run_profile, with_settings
from synthpop_constraints.privacy import exact_matches, privacy_summary


def main():
    seed = int(sys.argv[1])
    split = sys.argv[2]
    data = pd.read_csv("challenge/data/Synthetic_Homicide.csv")
    rules = RuleSet.from_file("examples/homicide/rules.toml")
    train, test = data, None
    if split != "full":
        order = np.random.default_rng(int(split)).permutation(len(data))
        train, test = (data.iloc[idx].reset_index(drop=True) for idx in np.array_split(order, [len(data) // 2]))
    for percent in (0, 10, 25):
        mode = "max_fidelity"
        if percent:
            mode = f"experiment_{percent}"
            profile = with_settings("max_fidelity", bastian_percent=percent)
            def generate(data, rules, n, seed, settings=profile):
                return run_profile(data, rules, n, seed, settings)
            register_mode(mode, generate)
        start = time.monotonic()
        out, report = synthesise(train, rules, mode=mode, n=50000, seed=seed)
        assert report["details"]["pool_rows"] == 400000
        out = pd.read_csv(io.StringIO(out.to_csv(index=False)))
        assert len(out) == 50000 and list(out) == list(train)
        score = evaluate(train, out, label=mode)
        row = dict(seed=seed, split=split, percent=percent, full_or_train=score["spmse"]["mean"],
                   holdout=evaluate(test, out, label=mode)["spmse"]["mean"] if test is not None else None,
                   copies=int(exact_matches(out, train)), violations=int(score["rows_with_violation"]),
                   holdout_matches=int(exact_matches(out, test)) if test is not None else None,
                   near_rate=privacy_summary(out, train, sample=20000)["near_copy_rate_train"],
                   seconds=round(time.monotonic()-start,1))
        print("HYBRID_RESULT", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
