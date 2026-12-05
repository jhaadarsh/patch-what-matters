"""Rolling monthly backtest of patch-prioritisation policies.

Every month t a team looks at the open backlog (CVEs published in the prior
BACKLOG_DAYS that CISA has not yet listed as exploited) and may patch a fixed
fraction of it. Policies rank the backlog using ONLY information available on
day t. Outcome: the CVE is added to CISA KEV within HORIZON_DAYS after t.
"""
from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import config as C
from .metrics import (block_bootstrap, budget_k, expected_random_hits,
                      oracle_hits, pooled, top_k_hits)

EVAL_START = pd.Timestamp("2022-06-01")   # after KEV's 2021-22 back-fill settles
FEATURES = ["epss", "percentile", "cvss", "cvss_missing", "av_network", "pr_none",
            "ui_none", "age_days", "vendor_kev_n", "vendor_missing"]
BUDGETS = [0.01, 0.02, 0.05, 0.10, 0.20]
POLICIES = ["random", "cvss", "epss", "model", "oracle"]


def build_decisions() -> pd.DataFrame:
    """One row per (decision month, open CVE) with leak-free features + label."""
    con = duckdb.connect()
    P = C.PROCESSED
    con.execute(f"CREATE VIEW cves AS SELECT * FROM '{P/'cves.parquet'}'")
    con.execute(f"CREATE VIEW kev AS SELECT * FROM '{P/'kev.parquet'}'")
    con.execute(f"CREATE VIEW epss AS SELECT * FROM '{P/'epss.parquet'}'")
    return con.execute(f"""
        WITH dates AS (SELECT DISTINCT snapshot_date AS t FROM epss
                       WHERE day(snapshot_date) = 1 AND snapshot_date >= DATE '2021-12-01'),
        vendor_n AS (  -- exploited CVEs per vendor that CISA had listed BEFORE t
            SELECT d.t, k.vendor, count(*) AS n FROM dates d
            JOIN kev k ON k.date_added < d.t AND k.vendor IS NOT NULL GROUP BY 1, 2)
        SELECT d.t, c.cve_id, c.cvss, c.av_network, c.pr_none, c.ui_none,
               e.epss, e.percentile,
               date_diff('day', c.published, d.t) AS age_days,
               coalesce(v.n, 0) AS vendor_kev_n,
               (c.vendor IS NULL) AS vendor_missing,
               (k.date_added IS NOT NULL AND k.date_added < d.t + INTERVAL {C.HORIZON_DAYS} DAY) AS label
        FROM dates d
        JOIN cves c ON c.published >= d.t - INTERVAL {C.BACKLOG_DAYS} DAY AND c.published < d.t
        LEFT JOIN kev k ON k.cve_id = c.cve_id
        LEFT JOIN epss e ON e.snapshot_date = d.t AND e.cve_id = c.cve_id
        LEFT JOIN vendor_n v ON v.t = d.t AND v.vendor = c.vendor
        WHERE k.date_added IS NULL OR k.date_added >= d.t   -- already-known exploited are not a decision
        ORDER BY d.t, c.cve_id
    """).df().assign(
        t=lambda x: pd.to_datetime(x["t"]),
        cvss_missing=lambda x: x["cvss"].isna(),
        epss=lambda x: x["epss"].fillna(0.0),
        percentile=lambda x: x["percentile"].fillna(0.0),
    )


def _fit(train: pd.DataFrame, features: list[str] = FEATURES) -> HistGradientBoostingClassifier:
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
                                       l2_regularization=1.0, random_state=0)
    return m.fit(train[features].astype(float), train["label"])


def add_model_scores(df: pd.DataFrame, refit_every: int = 3, features: list[str] = FEATURES,
                     verbose: bool = True) -> pd.DataFrame:
    """Walk-forward model: refit quarterly on decisions whose outcomes were
    fully observed by the refit date (t_train + horizon <= t_refit)."""
    df = df.copy()
    df["model"] = np.nan
    dates = sorted(df["t"].unique())
    model, last_fit = None, None
    for i, t in enumerate(dates):
        if t < EVAL_START:
            continue
        if model is None or (i - last_fit) >= refit_every:
            cutoff = t - pd.Timedelta(days=C.HORIZON_DAYS)
            train = df[df["t"] <= cutoff]
            if train["label"].sum() < 30:
                continue
            model, last_fit = _fit(train, features), i
            if verbose: print(f"  refit at {t.date()} on {len(train):,} rows / {int(train.label.sum())} positives")
        m = df["t"] == t
        df.loc[m, "model"] = model.predict_proba(df.loc[m, features].astype(float))[:, 1]
    return df


def evaluate(df: pd.DataFrame, fraction: float) -> pd.DataFrame:
    rows = []
    for t, g in df[df["t"] >= EVAL_START].groupby("t"):
        if g["model"].isna().all():
            continue
        # outcomes must be fully observed
        if t + pd.Timedelta(days=C.HORIZON_DAYS) > pd.Timestamp(json.loads((C.RAW/'kev.json').read_text())["dateReleased"][:10]):
            continue
        y = g["label"].to_numpy(dtype=int)
        n, pos = len(g), int(y.sum())
        k = budget_k(n, fraction)
        tb = (pd.util.hash_pandas_object(g["cve_id"], index=False).to_numpy() % 1_000_003) / 1_000_003
        cvss = -g["cvss"].fillna(-1).to_numpy()          # high CVSS first, missing last
        rows.append({
            "t": t, "n": n, "positives": pos, "k": k,
            "hits_random": expected_random_hits(n, pos, k),
            "hits_cvss": top_k_hits([tb, cvss], y, k),
            "hits_epss": top_k_hits([tb, -g["epss"].to_numpy()], y, k),
            "hits_model": top_k_hits([tb, -g["model"].to_numpy()], y, k),
            "hits_oracle": oracle_hits(pos, k),
        })
    return pd.DataFrame(rows)


def operating_points(df: pd.DataFrame) -> pd.DataFrame:
    """Classic fixed-threshold rules: what do they cover, at what effort?"""
    d = df[(df["t"] >= EVAL_START) & df["model"].notna()]
    rules = {"CVSS >= 9.0": d.cvss >= 9, "CVSS >= 7.0": d.cvss >= 7,
             "EPSS >= 0.01": d.epss >= 0.01, "EPSS >= 0.10": d.epss >= 0.10,
             "EPSS >= 0.50": d.epss >= 0.50}
    pos = d["label"].sum()
    out = []
    for name, mask in rules.items():
        tp = int((mask & d["label"]).sum())
        out.append({"rule": name, "effort_pct_of_backlog": 100 * mask.mean(),
                    "coverage_pct_of_exploited": 100 * tp / pos,
                    "efficiency_pct": 100 * tp / max(1, int(mask.sum()))})
    return pd.DataFrame(out)


def main() -> None:
    C.RESULTS.mkdir(exist_ok=True)
    df = build_decisions()
    print(f"decisions: {len(df):,} rows, {df.t.nunique()} months, base rate "
          f"{df[df.t>=EVAL_START].label.mean():.3%}")
    df = add_model_scores(df)
    summary = {"budgets": {}}
    curve = []
    for frac in BUDGETS:
        res = evaluate(df, frac)
        res.to_csv(C.RESULTS / f"monthly_budget_{int(frac*100):02d}pct.csv", index=False)
        for pol in POLICIES:
            est, lo, hi = block_bootstrap(res, lambda x: pooled(x, f"hits_{pol}")["recall"])
            prec = pooled(res, f"hits_{pol}")["precision"]
            curve.append({"budget": frac, "policy": pol, "recall": est, "lo": lo, "hi": hi, "precision": prec})
        # paired: how many times more exploited CVEs does policy X catch than CVSS?
        for pol in ("epss", "model"):
            r, lo, hi = block_bootstrap(res, lambda x, p=pol: x[f"hits_{p}"].sum() / max(1, x["hits_cvss"].sum()))
            summary["budgets"].setdefault(f"{frac:.2f}", {})[f"{pol}_vs_cvss_ratio"] = {"est": r, "lo": lo, "hi": hi}
        summary["budgets"][f"{frac:.2f}"]["months"] = int(len(res))
    pd.DataFrame(curve).to_csv(C.RESULTS / "recall_by_budget.csv", index=False)
    operating_points(df).to_csv(C.RESULTS / "operating_points.csv", index=False)
    summary["eval_window"] = [str(df[df.t >= EVAL_START].t.min().date()), str(res.t.max().date())]
    summary["base_rate"] = float(df[df.t >= EVAL_START].label.mean())
    (C.RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    df.to_parquet(C.PROCESSED / "decisions_scored.parquet")
    print(pd.DataFrame(curve).query("budget==0.05").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
