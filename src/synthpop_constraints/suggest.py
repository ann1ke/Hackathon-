"""Suggest candidate rules that hold in the original data without exception.

These are *candidates for a domain expert*, never applied automatically: a pattern that holds
in a sample can be a coincidence. Each candidate is returned as a ready-to-use rule expression
with its evidence (how many rows it applies to). Checking whether synthetic data breaks a
candidate shows which ones matter for synthesis.

Patterns searched (all pairwise, so the search stays cheap and explainable):

* missingness: "if A is missing, B is missing";
* order: "A <= B" for numeric columns, where both are known;
* categorical implication: "if A == a, then B is missing / not missing".

Only candidates that are unlikely to hold by chance are kept: ``p_chance`` is the
probability of seeing no exception if the condition and B were independent
(for orders: the share of randomly paired values that satisfy the order, to the power
of the support). Order candidates must not follow from the value ranges alone.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .rules import Constraint, RuleSet


def _q(col: str) -> str:
    return f"`{col}`"


def suggest_rules(df: pd.DataFrame, min_support: int = 30, max_categories: int = 20,
                  max_p_chance: float = 1e-3, seed: int = 0) -> pd.DataFrame:
    """Candidate rules with no exception in ``df``, at least ``min_support`` rows where they apply,
    and a chance probability of at most ``max_p_chance``.

    :return: a DataFrame with columns ``kind``, ``if``, ``then``, ``support`` (rows where the
        condition holds), ``p_chance`` and ``columns``, most convincing first.
    """
    out: list[dict] = []
    cols = list(df.columns)
    na = df.isna()
    p_na = na.mean()
    rng = np.random.default_rng(seed)

    for a, b in itertools.permutations(cols, 2):
        cond = na[a]
        if na[b].any() and not na[b].all() and cond.sum() >= min_support and na.loc[cond, b].all():
            out.append({"kind": "missingness", "if": f"isna({_q(a)})", "then": f"isna({_q(b)})",
                        "support": int(cond.sum()), "p_chance": float(p_na[b] ** cond.sum()), "columns": (a, b)})

    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    for a, b in itertools.permutations(numeric, 2):
        both = df[a].notna() & df[b].notna()
        x, y = df.loc[both, a].to_numpy(), df.loc[both, b].to_numpy()
        if len(x) >= min_support and (x <= y).all() and (x < y).any():
            # share of random (a, b) pairs that also satisfy a <= b: near 1 means the ranges imply it
            share = float((rng.permutation(x) <= y).mean())
            out.append({"kind": "order", "if": f"notna({_q(a)}) and notna({_q(b)})", "then": f"{_q(a)} <= {_q(b)}",
                        "support": len(x), "p_chance": share ** len(x), "columns": (a, b)})

    categorical = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])
                   and df[c].nunique() <= max_categories]
    for a in categorical:
        for value, rows in df.groupby(a, dropna=True).groups.items():
            if len(rows) < min_support:
                continue
            for b in cols:
                if b == a:
                    continue
                sub = na.loc[rows, b]
                cond = f"{_q(a)} == {value!r}"
                if sub.all() and not na[b].all():
                    out.append({"kind": "implication", "if": cond, "then": f"isna({_q(b)})",
                                "support": len(rows), "p_chance": float(p_na[b] ** len(rows)), "columns": (a, b)})
                elif not sub.any() and na[b].any():
                    out.append({"kind": "implication", "if": cond, "then": f"notna({_q(b)})",
                                "support": len(rows), "p_chance": float((1 - p_na[b]) ** len(rows)),
                                "columns": (a, b)})
    result = pd.DataFrame(out, columns=["kind", "if", "then", "support", "p_chance", "columns"])
    return result[result["p_chance"] <= max_p_chance].sort_values("p_chance").reset_index(drop=True)


def as_ruleset(candidates: pd.DataFrame, prefix: str = "candidate") -> RuleSet:
    """Turn suggestions into a RuleSet (e.g. to count how often synthetic data breaks them)."""
    base = RuleSet()
    return RuleSet(tuple(
        Constraint(f"{prefix}{i + 1}", then=base.expression(r["then"]), when=base.expression(r["if"]))
        for i, r in enumerate(candidates.to_dict(orient="records"))
    ))
