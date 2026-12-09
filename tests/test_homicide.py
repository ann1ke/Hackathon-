"""The challenge rules as configuration must match the official definition (rulecheck) exactly,
and synthesis with them must give zero violations.

Needs the onegov3-synthpop-py repository (data + rulecheck). Set ONEGOV3_REPO if it is not
next to this repository.
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthpop_constraints import RuleSet, constrained_synthesiser, enforcement_report

ROOT = Path(__file__).resolve().parents[1]
CHALLENGE = Path(os.environ.get("ONEGOV3_REPO", ROOT.parent / "onegov3-synthpop-py"))
DATA = CHALLENGE / "data" / "Synthetic_Homicide.csv"
if not DATA.exists():
    pytest.skip(f"challenge repository not found at {CHALLENGE}", allow_module_level=True)
sys.path.insert(0, str(CHALLENGE / "src"))
rulecheck = pytest.importorskip("rulecheck")

RULES = ROOT / "examples" / "homicide" / "rules.toml"


@pytest.fixture(scope="module")
def orig():
    return pd.read_csv(DATA)


@pytest.fixture(scope="module")
def rules():
    return RuleSet.from_file(RULES)


def _as_rulecheck_ids(v: pd.DataFrame) -> pd.DataFrame:
    v = v.copy()
    v["4"] = v.pop("4a") | v.pop("4b")
    return v


def _assert_same(df, rules):
    ours = _as_rulecheck_ids(rules.violations(df))
    ref = rulecheck.violations(df)
    for rule_id, expected in ref.items():
        diff = (ours[rule_id] != expected)
        assert not diff.any(), f"rule {rule_id}: {int(diff.sum())} rows differ, e.g. {df[diff].head(2).to_dict()}"


def test_original_follows_rules(orig, rules):
    assert not rules.violations(orig).any().any()
    _assert_same(orig, rules)


@pytest.mark.parametrize("seed", range(5))
def test_parity_on_shuffled_data(orig, rules, seed):
    """Shuffle every column independently: many violations of every kind, incl. missing values."""
    rng = np.random.default_rng(seed)
    shuffled = pd.DataFrame({c: orig[c].sample(frac=1, random_state=int(rng.integers(1e9))).to_numpy()
                             for c in orig.columns})
    shuffled = shuffled.astype(orig.dtypes.to_dict())
    assert rulecheck.any_violation(shuffled).sum() > 100
    _assert_same(shuffled, rules)


def test_parity_on_edge_cases(orig, rules):
    base = orig.iloc[:40].copy().reset_index(drop=True)
    edits = [
        ("Birthcountry of main perpetrator", np.nan), ("Birthcity of main perpetrator", "Zurich"),
        ("Age of victim", np.nan), ("Age difference", 0.0), ("Solved vs unsolved homicide", np.nan),
        ("Type of weapon used", np.nan), ("Main evidence type", "bullets"), ("Main evidence type", "confession"),
        ("Years prison sentence main perpetrator", 10.0), ("Years prison sentence main perpetrator", 10.1),
        ("Age of main perpetrator", 12.0), ("Age of main perpetrator", 17.0),
        ("Victim-perpetrator relationship", np.nan), ("Date of current crime", 1_800_000_000),
    ]
    frames = [base]
    for col, value in edits:
        f = base.copy()
        f[col] = pd.Series([value] * len(f), dtype=orig[col].dtype)
        frames.append(f)
    _assert_same(pd.concat(frames, ignore_index=True), rules)


def test_synthesis_has_zero_violations(orig, rules):
    synth = constrained_synthesiser(rules, orig, random_seed=2834727)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        syn = synth.fit(orig).generate(5000)[list(orig.columns)]
    assert int(rulecheck.any_violation(syn).sum()) == 0
    assert enforcement_report(synth)["infeasible"].sum() == 0
    for col in orig.columns:
        assert syn[col].dtype == orig[col].dtype, col
