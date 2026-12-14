"""Distribution and imbalance metrics for dataset-balance reports."""

from __future__ import annotations

import numpy as np
import pandas as pd


def distribution(counts: pd.Series | dict, categories: list[str] | None = None) -> pd.DataFrame:
    s = pd.Series(counts, dtype=float)
    if categories is not None:
        s = s.reindex(categories, fill_value=0.0)
    total = s.sum()
    return pd.DataFrame({"count": s.astype(int), "share": (s / total).round(4) if total else s})


def imbalance_metrics(counts: pd.Series | dict, categories: list[str] | None = None) -> dict:
    """Imbalance of a categorical distribution.

    * ``imbalance_ratio``: largest / smallest non-zero count.
    * ``normalized_entropy`` (Pielou evenness): H / ln(K) over the K listed categories (1 = uniform).
    * ``effective_categories``: exp(H), the number of equally common categories with the same entropy.
    * ``gini_impurity``: 1 - sum(p^2).
    * ``empty_categories``: listed categories with no samples.
    """
    s = pd.Series(counts, dtype=float)
    if categories is not None:
        s = s.reindex(categories, fill_value=0.0)
    k = len(s)
    total = s.sum()
    if total == 0 or k == 0:
        return {"n": 0, "k": k}
    p = (s / total).to_numpy()
    nz = p[p > 0]
    h = float(-(nz * np.log(nz)).sum())
    pos = s[s > 0]
    return {
        "n": int(total),
        "k": k,
        "imbalance_ratio": round(float(pos.max() / pos.min()), 2),
        "majority_share": round(float(p.max()), 4),
        "normalized_entropy": round(h / np.log(k), 4) if k > 1 else 1.0,
        "effective_categories": round(float(np.exp(h)), 2),
        "gini_impurity": round(float(1 - (p ** 2).sum()), 4),
        "empty_categories": [str(c) for c in s.index[s == 0]],
    }


def js_divergence(a: pd.Series | dict, b: pd.Series | dict) -> float:
    """Jensen-Shannon divergence (base 2, 0..1) between two count distributions over the union of keys."""
    sa, sb = pd.Series(a, dtype=float), pd.Series(b, dtype=float)
    idx = sa.index.union(sb.index)
    p = sa.reindex(idx, fill_value=0).to_numpy()
    q = sb.reindex(idx, fill_value=0).to_numpy()
    if p.sum() == 0 or q.sum() == 0:
        return float("nan")
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(x, y):
        mask = x > 0
        return float((x[mask] * np.log2(x[mask] / y[mask])).sum())

    return round(0.5 * kl(p, m) + 0.5 * kl(q, m), 4)


def md_table(df: pd.DataFrame, index: bool = True) -> str:
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in d.itertuples(index=False):
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(lines)
