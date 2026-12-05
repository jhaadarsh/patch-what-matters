"""Pure, unit-tested functions for scoring prioritisation policies."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def budget_k(n: int, fraction: float) -> int:
    """Number of CVEs a team can patch: a fixed fraction of the open backlog."""
    return max(1, math.ceil(n * fraction)) if n else 0


def top_k_hits(order_keys: list[np.ndarray], labels: np.ndarray, k: int) -> int:
    """True positives among the k best items.

    `order_keys` are sort keys (best first, ascending), applied with np.lexsort
    semantics: the LAST key is the primary one. Ties must be broken by the
    caller with a deterministic pseudo-random key so no policy gets a free
    advantage from row order.
    """
    idx = np.lexsort(order_keys)[:k]
    return int(labels[idx].sum())


def expected_random_hits(n: int, positives: int, k: int) -> float:
    """Expected hits of a uniformly random policy: k * base rate."""
    return k * positives / n if n else 0.0


def oracle_hits(positives: int, k: int) -> int:
    return min(positives, k)


def pooled(df: pd.DataFrame, hits: str) -> dict:
    """Pool monthly results: coverage (recall) and efficiency (precision)."""
    tp, pos, k = df[hits].sum(), df["positives"].sum(), df["k"].sum()
    return {"recall": tp / pos if pos else float("nan"),
            "precision": tp / k if k else float("nan")}


def block_bootstrap(df: pd.DataFrame, stat, n_boot: int = 2000, seed: int = 7) -> tuple[float, float, float]:
    """Resample whole months (the unit of decision) with replacement.

    Returns (point estimate, 2.5th pct, 97.5th pct). Resampling months rather
    than CVEs respects the within-month dependence between candidates.
    """
    rng = np.random.default_rng(seed)
    point = stat(df)
    months = df["t"].unique()
    groups = {m: g for m, g in df.groupby("t")}
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(months, size=len(months), replace=True)
        boots.append(stat(pd.concat([groups[m] for m in pick])))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def kaplan_meier(duration: np.ndarray, event: np.ndarray, times: list[int]) -> pd.DataFrame:
    """Kaplan-Meier estimate with Greenwood 95% CI, evaluated at `times`.

    Returns cumulative incidence (1 - S(t)). Implemented directly so the
    project has no dependency on lifelines (which needs a C toolchain).
    """
    order = np.argsort(duration)
    d, e = np.asarray(duration)[order], np.asarray(event)[order].astype(int)
    uniq = np.unique(d[e == 1])
    surv, gw, rows = 1.0, 0.0, []
    at_risk_total = len(d)
    # precompute counts per unique event time
    ev_counts = {t: int(((d == t) & (e == 1)).sum()) for t in uniq}
    idx = 0
    s_at, v_at = {}, {}
    for t in uniq:
        n_i = int((d >= t).sum())
        d_i = ev_counts[t]
        surv *= 1 - d_i / n_i
        if n_i > d_i:
            gw += d_i / (n_i * (n_i - d_i))
        s_at[t], v_at[t] = surv, gw
    keys = np.array(sorted(s_at))
    for t in times:
        j = np.searchsorted(keys, t, side="right") - 1
        s, g = (s_at[keys[j]], v_at[keys[j]]) if j >= 0 else (1.0, 0.0)
        se = s * math.sqrt(g)
        rows.append({"day": t, "cum_incidence": 1 - s,
                     "lo": max(0.0, 1 - s - 1.96 * se), "hi": min(1.0, 1 - s + 1.96 * se),
                     "n": at_risk_total})
    return pd.DataFrame(rows)


def signflip_pvalue(diff: np.ndarray, n_perm: int = 20000, seed: int = 11) -> float:
    """Two-sided paired permutation test on per-month hit differences.

    Under H0 (the two policies are exchangeable) the sign of each month's
    difference is arbitrary, so we randomly flip signs and compare the pooled
    sum. Months are the unit, matching the bootstrap.
    """
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    obs = abs(diff.sum())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    perm = np.abs(signs @ diff)
    return float((1 + (perm >= obs - 1e-12).sum()) / (n_perm + 1))


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj
