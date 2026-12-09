"""benchmarks/rounds_sweep.py: more redraw rounds never need more fallback, and the default is unchanged."""

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd

from synthpop_constraints import RuleSet, constrained_synthesiser

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rounds_sweep", ROOT / "benchmarks" / "rounds_sweep.py")
rounds_sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rounds_sweep)


def _data():
    rng = np.random.default_rng(0)
    n = 300
    kind = rng.choice(["A", "B"], size=n)
    level = np.where(kind == "A", rng.integers(1, 4, n), rng.integers(1, 7, n)).astype(float)
    return pd.DataFrame({"kind": pd.Series(kind, dtype="str"), "x": rng.normal(size=n), "level": level})


RULES = {"rules": [{"id": "level", "if": "kind == 'A'", "then": "level <= 3", "target": "level"}]}


def _evaluate(orig, syn, label):
    return {"rows_with_violation": 0, "spmse": {"mean": 0.0, "median": 0.0, "max": 0.0}}


def test_sweep_reports_fallback_and_rounds():
    data, rules = _data(), RuleSet.from_dict(RULES)
    runs = [rounds_sweep.run(data, rules, k, 2000, 1, _evaluate) for k in (0, 5, 50)]
    assert runs[0]["fixed_by_resampling"] == 0
    assert runs[0]["fallback_rows"] == runs[0]["invalid_first_draw"]
    assert [r["fallback_rows"] for r in runs] == sorted((r["fallback_rows"] for r in runs), reverse=True)
    assert all(r["infeasible"] == 0 for r in runs)
    assert all(r["rounds_used"] <= r["max_attempts"] for r in runs)
    text = rounds_sweep.to_markdown(runs, 2000, 1)
    assert "| 50 |" in text


def test_engine_default_stays_100_rounds():
    assert inspect.signature(constrained_synthesiser).parameters["max_attempts"].default == 100
