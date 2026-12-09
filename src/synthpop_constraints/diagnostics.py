"""Diagnostics to make the cost of rule enforcement visible.

* :func:`marginal_distance`: per column, the total variation distance (TVD) between the
  original and the synthetic distribution (missing values are their own category;
  numeric columns are binned on the original's quantiles). 0 means identical, 1 disjoint.
* :func:`category_shares`: the share of every value of one column in several datasets,
  e.g. to see whether enforcing a rule made a value rarer.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

MISSING = "<missing>"


def _binned(orig: pd.Series, other: pd.Series, bins: int) -> tuple[pd.Series, pd.Series]:
    if pd.api.types.is_numeric_dtype(orig) and orig.nunique(dropna=True) > bins:
        edges = np.unique(np.nanquantile(orig.to_numpy(dtype=float), np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf

        def cut(s: pd.Series) -> pd.Series:
            return pd.cut(s.astype(float), edges, include_lowest=True).astype(str).where(s.notna(), MISSING)

        return cut(orig), cut(other)
    return orig.astype(object).where(orig.notna(), MISSING), other.astype(object).where(other.notna(), MISSING)


def tvd(orig: pd.Series, other: pd.Series, bins: int = 20) -> float:
    """Total variation distance between two columns' distributions."""
    a, b = _binned(orig, other, bins)
    p = a.value_counts(normalize=True)
    q = b.value_counts(normalize=True)
    p, q = p.align(q, fill_value=0.0)
    return float(0.5 * (p - q).abs().sum())


def marginal_distance(orig: pd.DataFrame, datasets: Mapping[str, pd.DataFrame], bins: int = 20) -> pd.DataFrame:
    """TVD per column (rows) for every synthetic dataset (columns)."""
    return pd.DataFrame({
        label: {col: tvd(orig[col], syn[col], bins) for col in orig.columns}
        for label, syn in datasets.items()
    })


def category_shares(column: str, datasets: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Share (in %) of each value of ``column`` per dataset; missing is shown as ``<missing>``."""
    out = {}
    for label, df in datasets.items():
        s = df[column].astype(object).where(df[column].notna(), MISSING)
        out[label] = s.value_counts(normalize=True) * 100
    return pd.DataFrame(out).fillna(0.0).round(2)


def to_markdown(df: pd.DataFrame, digits: int = 3) -> str:
    """A Markdown table without extra dependencies (pandas' to_markdown needs tabulate)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
