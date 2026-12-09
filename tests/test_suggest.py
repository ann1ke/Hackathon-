import numpy as np
import pandas as pd

from synthpop_constraints.suggest import as_ruleset, suggest_rules


def test_finds_planted_patterns_and_ignores_chance():
    rng = np.random.default_rng(0)
    n = 500
    a = rng.normal(size=n)
    df = pd.DataFrame({
        "start": a,
        "end": a + rng.uniform(0.1, 1, n),             # planted order: start <= end
        "kind": rng.choice(["x", "y"], n),
        "noise": rng.normal(size=n),
    })
    df.loc[df["kind"] == "x", "end"] = np.nan           # planted: kind x => end missing
    df.loc[rng.random(n) < 0.01, "noise"] = np.nan      # rare missingness: no chance pattern may be reported
    cand = suggest_rules(df)
    found = set(zip(cand["if"], cand["then"], strict=True))
    assert ("`kind` == 'x'", "isna(`end`)") in found
    assert ("notna(`start`) and notna(`end`)", "`start` <= `end`") in found
    assert not any("noise" in t for t in cand["then"])
    assert not as_ruleset(cand).violations(df).any().any()
