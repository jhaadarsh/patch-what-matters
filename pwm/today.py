"""Score today's open backlog with a model trained on every resolved decision."""
from __future__ import annotations

import json

import duckdb
import pandas as pd

from . import config as C
from .backtest import FEATURES, _fit


def top_cves(n: int = 20) -> tuple[pd.DataFrame, str]:
    dec = pd.read_parquet(C.PROCESSED / "decisions_scored.parquet")
    asof = pd.Timestamp(json.loads((C.RAW / "kev.json").read_text())["dateReleased"][:10])
    train = dec[dec["t"] <= asof - pd.Timedelta(days=C.HORIZON_DAYS)]
    model = _fit(train)

    latest = sorted((C.RAW / "epss").glob("*.csv.gz"))[-1]
    snap = latest.name.removesuffix(".csv.gz")
    con = duckdb.connect()
    P = C.PROCESSED
    cur = con.execute(f"""
        WITH v AS (SELECT vendor, count(*) n FROM '{P/'kev.parquet'}' WHERE vendor IS NOT NULL GROUP BY 1)
        SELECT c.cve_id, c.vendor, c.product, c.cwe, c.published, c.cvss, c.av_network, c.pr_none, c.ui_none,
               coalesce(e.epss, 0) AS epss, coalesce(e.percentile, 0) AS percentile,
               date_diff('day', c.published, DATE '{asof.date()}') AS age_days,
               coalesce(v.n, 0) AS vendor_kev_n, (c.vendor IS NULL) AS vendor_missing
        FROM '{P/'cves.parquet'}' c
        LEFT JOIN read_csv('{latest}', skip=1, header=true,
             columns={{'cve':'VARCHAR','epss':'DOUBLE','percentile':'DOUBLE'}}) e ON e.cve = c.cve_id
        LEFT JOIN v ON v.vendor = c.vendor
        WHERE c.published >= DATE '{asof.date()}' - INTERVAL {C.BACKLOG_DAYS} DAY
          AND c.cve_id NOT IN (SELECT cve_id FROM '{P/'kev.parquet'}')
    """).df()
    cur["cvss_missing"] = cur["cvss"].isna()
    cur["risk"] = model.predict_proba(cur[FEATURES].astype(float))[:, 1]
    top = cur.sort_values("risk", ascending=False).head(n)
    return top[["cve_id", "vendor", "product", "cvss", "epss", "risk", "published"]], snap
