"""One entry point for synthesis with business rules, used by the app and by scripts.

    from synthpop_constraints.api import synthesise, available_modes

    synthetic, report = synthesise(data, "examples/students/rules.toml", mode="fast", n=5_000, seed=7)

``rules`` may be a :class:`RuleSet`, a rule spec (dict, as in TOML/JSON), a path to a ``.toml``
/ ``.json`` file, TOML text, or ``None`` (no rules: plain synthpop-py).

Modes
-----
A mode is a function ``run(data, rules, n, seed) -> (synthetic_df, details_dict)`` registered with
:func:`register_mode`. ``synthesise`` validates the input, calls the mode, and builds the same report
for every mode (rule violations, quality, timing), so the app shows any new mode without changes:

    from synthpop_constraints.api import register_mode

    def _balanced(data, rules, n, seed):
        ...
        return synthetic, {"enforcement": [...]}          # details are free-form, JSON-serialisable

    register_mode("balanced", _balanced, label="Balanced", description="...")

``"fast"`` is defined here (rules enforced during synthesis with CART, see :mod:`.synthesis`);
``"balanced"`` and ``"high_fidelity"`` are registered by :mod:`.modes` (see docs/modes.md).
"""

from __future__ import annotations

import json
import time
import tomllib
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .calibration import PoolTooSmallError
from .expressions import ExpressionError
from .methods import InfeasibleRowsError
from .ordering import OrderingError
from .privacy import disclosive_rows, privacy_report
from .rules import RuleSet
from .synthesis import constrained_synthesiser, enforcement_report, merge_enforcement, synthesis_plan

ModeRun = Callable[[pd.DataFrame, RuleSet, int, "int | None"], "tuple[pd.DataFrame, dict[str, Any]]"]


class SynthesisInputError(ValueError):
    """The data, the rules or the settings cannot be used; the message says why and what to do."""


@dataclass(frozen=True)
class Mode:
    name: str
    run: ModeRun
    label: str
    description: str


_MODES: dict[str, Mode] = {}


def register_mode(name: str, run: ModeRun, *, label: str | None = None, description: str = "") -> None:
    """Make a synthesis mode available to :func:`synthesise` (and so to the app)."""
    _MODES[name] = Mode(name, run, label or name.replace("_", " ").capitalize(), description)


def available_modes() -> dict[str, Mode]:
    """The registered modes, in registration order (the first is the default)."""
    return dict(_MODES)


# --- input handling ---------------------------------------------------------------------------------

def load_rules(rules: RuleSet | Mapping[str, Any] | str | Path | None) -> RuleSet:
    """Turn any accepted rule input into a :class:`RuleSet`, with a clear error if it is invalid."""
    if rules is None:
        return RuleSet()
    if isinstance(rules, RuleSet):
        return rules
    try:
        if isinstance(rules, Mapping):
            return RuleSet.from_dict(rules)
        if isinstance(rules, Path) or (isinstance(rules, str) and "\n" not in rules
                                       and rules.strip().lower().endswith((".toml", ".json"))):
            path = Path(rules)
            if not path.exists():
                raise SynthesisInputError(f"rule file not found: {path}")
            return RuleSet.from_file(path)
        if isinstance(rules, str):
            text = rules.strip()
            if text.startswith("{"):
                return RuleSet.from_dict(json.loads(text))
            return RuleSet.from_dict(tomllib.loads(text))
    except SynthesisInputError:
        raise
    except tomllib.TOMLDecodeError as exc:
        raise SynthesisInputError(f"the rules are not valid TOML: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SynthesisInputError(f"the rules are not valid JSON: {exc}") from exc
    except (ExpressionError, KeyError, TypeError, ValueError) as exc:
        raise SynthesisInputError(f"invalid rule: {exc}") from exc
    raise SynthesisInputError(f"cannot read rules from a {type(rules).__name__}")


def _check_inputs(data: Any, rules: RuleSet, mode: str, n: int | None) -> int:
    if not isinstance(data, pd.DataFrame):
        raise SynthesisInputError(f"data must be a pandas DataFrame, not {type(data).__name__}")
    if data.empty or len(data.columns) == 0:
        raise SynthesisInputError("the data is empty")
    if len(data) < 10:
        raise SynthesisInputError(f"the data has only {len(data)} rows; at least 10 are needed to fit a model")
    if data.columns.duplicated().any():
        raise SynthesisInputError(f"duplicate column names: {sorted(set(data.columns[data.columns.duplicated()]))}")
    missing = [c for c in rules.columns if c not in set(data.columns)]
    if missing:
        raise SynthesisInputError(f"the rules refer to columns that are not in the data: {missing}")
    if mode not in _MODES:
        raise SynthesisInputError(f"unknown mode {mode!r}; available: {list(_MODES)}")
    n = len(data) if n is None else n
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise SynthesisInputError(f"n must be a positive whole number, not {n!r}")
    return int(n)


# --- evaluation (the same for every mode) -----------------------------------------------------------

def quality(original: pd.DataFrame, synthetic: pd.DataFrame, worst: int = 5) -> dict[str, Any]:
    """Pairwise S_pMSE (as DUO's evaluate script): lower is better."""
    from synthpop.utility_metrics import pairwise_spmse

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = pairwise_spmse(original, synthetic[list(original.columns)])
    values = table["S_pMSE"].astype(float)
    top = table.assign(S_pMSE=values).sort_values("S_pMSE", ascending=False).head(worst)
    return {
        "pairs": int(len(values)),
        "mean": round(float(values.mean()), 3),
        "median": round(float(values.median()), 3),
        "p90": round(float(values.quantile(0.9)), 3),
        "max": round(float(values.max()), 3),
        "worst_pairs": [{"column1": r.column1, "column2": r.column2, "S_pMSE": round(float(r.S_pMSE), 3)}
                        for r in top.itertuples()],
    }


def evaluate(original: pd.DataFrame, synthetic: pd.DataFrame, rules: RuleSet) -> dict[str, Any]:
    """Rule violations per rule, derived columns checked against their formulas, S_pMSE and privacy signals.

    ``rows_with_violation`` counts rows that break a rule or hold a derived value that is not the
    one its formula gives.
    """
    n = len(synthetic)
    check = rules.check(synthetic) if rules.constraints else pd.DataFrame(
        columns=["rule", "description", "violations", "percentage"])
    any_row = int(rules.broken_rows(synthetic).sum())   # a broken rule or a wrong derived value
    return {
        "rows": n,
        "violations": check.to_dict("records"),
        "derivations": rules.check_derivations(synthetic).to_dict("records"),
        "rows_with_violation": any_row,
        "percentage_rows_with_violation": round(100 * any_row / n, 2) if n else 0.0,
        "quality": quality(original, synthetic),
        "privacy": privacy_report(synthetic[list(original.columns)], original),
    }


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# --- no exact copies (the same for every mode) ------------------------------------------------------

def remove_exact_copies(data: pd.DataFrame, synthetic: pd.DataFrame, generate: Callable[[int, int], pd.DataFrame],
                        max_rounds: int = 25) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace every synthetic row that equals a real record by a freshly generated row that does not.

    Near-copies (one column differs from a real record) are replaced too when they are rare, see
    :func:`synthpop_constraints.privacy.disclosive_rows`.

    :param generate: ``generate(rows, round) -> DataFrame`` gives new rows from the same mode.
    :raises SynthesisInputError: if the mode keeps producing copies (data with very few distinct rows).
    """
    columns = list(data.columns)
    synthetic = synthetic[columns].reset_index(drop=True)
    exact, near, exclude_near = disclosive_rows(synthetic, data)
    mask = exact | near
    removed, rounds = int(mask.sum()), 0
    info = {"exact_copies_removed": int(exact.sum()), "near_copies_removed": int(near.sum()),
            "near_copies_excluded": exclude_near, "replacement_rounds": 0}
    if not removed:
        return synthetic, info
    kept, need, rate = synthetic[~mask], removed, removed / len(synthetic)
    fresh: list[pd.DataFrame] = []
    while need > 0:
        rounds += 1
        if rounds > max_rounds:
            raise SynthesisInputError(
                "could not generate enough rows that are not copies of a real record; the data has too few "
                "distinct rows for a synthetic dataset without exact copies")   # near-copies never cause this
        extra = generate(int(need / max(1 - rate, 0.05) * 1.5) + 50, rounds)[columns].reset_index(drop=True)
        bad_exact, bad_near, _ = disclosive_rows(extra, data, exclude_near=exclude_near)
        extra = extra[~(bad_exact | bad_near)].head(need)
        fresh.append(extra)
        need -= len(extra)
    # replacements go where the copies were, so the other rows keep their position
    new = pd.concat(fresh, ignore_index=True).set_axis(synthetic.index[mask])
    out = pd.concat([kept, new]).sort_index()
    return out, info | {"replacement_rounds": rounds}


# --- the entry point --------------------------------------------------------------------------------

def synthesise(data: pd.DataFrame, rules: RuleSet | Mapping[str, Any] | str | Path | None,
               mode: str = "fast", n: int | None = None, seed: int | None = None
               ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Synthesise ``n`` rows (default: as many as ``data``) that follow ``rules``.

    No returned row is an exact copy of a row in ``data``: whatever the mode, copies are replaced by
    newly generated rows of the same mode (``report["privacy"]["exact_copies_removed"]`` says how many).

    :returns: ``(synthetic_df, report)``. The report is JSON-serialisable: mode, rows, seed, seconds,
        violations per rule (in the synthetic and in the original data), quality (S_pMSE), privacy
        (exact copies, near-copies, distance to the closest real record), warnings raised during
        synthesis, mode-specific ``details`` (its enforcement counts cover the first batch of rows), and
        ``replacement``: the rows generated to replace copies, with their own enforcement counts.
    :raises SynthesisInputError: with a message for people (missing column, invalid rule, bad setting).
    """
    ruleset = load_rules(rules)
    n = _check_inputs(data, ruleset, mode, n)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            synthetic, details = _MODES[mode].run(data, ruleset, n, seed)
            rng = np.random.default_rng(seed)   # seeds for replacement rows: reproducible with the same seed
            batches: list[dict[str, Any]] = []   # replacement batches keep their own counters

            def regenerate(rows: int, _: int) -> pd.DataFrame:
                extra, extra_details = _MODES[mode].run(data, ruleset, rows, int(rng.integers(2**31)))
                batches.append({"rows": len(extra), "enforcement": extra_details.get("enforcement", [])})
                return extra

            synthetic, replaced = remove_exact_copies(data, synthetic, regenerate)
            # details["enforcement"] counts the first batch; rows generated to replace copies are counted here
            replacement = {"batches": len(batches), "rows_generated": sum(b["rows"] for b in batches),
                           "enforcement": merge_enforcement([b["enforcement"] for b in batches])}
        except OrderingError as exc:
            raise SynthesisInputError(f"the rules cannot be applied in any column order: {exc}") from exc
        except PoolTooSmallError as exc:
            raise SynthesisInputError(
                f"mode {mode!r} could not select {n} rows: too many of the generated rows are copies of a real "
                "record (the data has few distinct rows). Use mode 'fast' or ask for fewer rows.") from exc
        except InfeasibleRowsError as exc:
            raise SynthesisInputError(
                f"no data was generated, because the rules cannot be satisfied for every row: {exc} "
                "Check that the rule is possible with the values in the data, or give the rule a 'target' "
                "column so that it is synthesised after the rule's other columns.") from exc
    seconds = time.perf_counter() - start
    synthetic = synthetic[list(data.columns)].reset_index(drop=True)
    messages = list(dict.fromkeys(f"{w.category.__name__}: {w.message}" for w in caught
                                  if not issubclass(w.category, (DeprecationWarning, FutureWarning))))
    report = {
        "mode": mode,
        "mode_label": _MODES[mode].label,
        "seed": seed,
        "original_rows": len(data),
        "seconds": round(seconds, 2),
        "rules": {"constraints": [c.id for c in ruleset.constraints],
                  "derived_columns": [d.column for d in ruleset.derivations]},
        "violations_in_original": ruleset.check(data).to_dict("records") if ruleset.constraints else [],
        "derivations_in_original": ruleset.check_derivations(data).to_dict("records"),
        **evaluate(data, synthetic, ruleset),
        "warnings": messages,
        "details": details,
        "replacement": replacement,
    }
    report["privacy"] |= replaced
    return synthetic, _jsonable(report)


# --- built-in modes ---------------------------------------------------------------------------------

def _fast(data: pd.DataFrame, rules: RuleSet, n: int, seed: int | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rules enforced during synthesis: CART per column, rejection sampling + fallback (see README).

    Like every mode, it refuses to return rows for which no valid value exists (``InfeasibleRowsError``).
    """
    synth = constrained_synthesiser(rules, data, random_seed=seed, on_infeasible="raise").fit(data)
    synthetic = synth.generate(n)
    plan = synthesis_plan(rules, list(data.columns))
    return synthetic, {
        "column_order": plan["column_order"],
        "moved_columns": plan["moved_columns"],
        "constraints_at": plan["constraints_at"],
        "enforcement": enforcement_report(synth).to_dict("records"),
    }


register_mode("fast", _fast, label="Fast",
              description="Rules enforced during synthesis (CART + redraw of rule-breaking values). Seconds.")

from . import modes as _modes  # noqa: E402, F401  (registers "balanced" and "high_fidelity")
