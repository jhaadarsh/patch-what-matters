"""Time from CVE publication to CISA KEV listing (Kaplan-Meier, right-censored).

Cohort: CVEs published on/after the KEV catalogue launch (2021-11-03). Earlier
CVEs were added in one bulk back-fill, which would fake "instant" exploitation.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .metrics import kaplan_meier

KEV_LAUNCH = pd.Timestamp("2021-11-03")
TIMES = [7, 30, 90, 180, 365, 730]


def cohort() -> pd.DataFrame:
    cves = pd.read_parquet(C.PROCESSED / "cves.parquet")
    kev = pd.read_parquet(C.PROCESSED / "kev.parquet")[["cve_id", "date_added", "ransomware"]]
    asof = pd.Timestamp(json.loads((C.RAW / "kev.json").read_text())["dateReleased"][:10])
    d = cves[cves.published >= KEV_LAUNCH].merge(kev, on="cve_id", how="left")
    d["event"] = d["date_added"].notna()
    end = d["date_added"].fillna(asof)
    d["days"] = (end - d["published"]).dt.days.clip(lower=0)
    d["band"] = pd.cut(d["cvss"], [-1, 6.999, 8.999, 10], labels=["<7", "7-8.9", ">=9"]).astype(object)
    d.loc[d["cvss"].isna(), "band"] = "unscored"
    return d


def run() -> pd.DataFrame:
    d = cohort()
    out = []
    groups = {"all": d, **{f"CVSS {b}": g for b, g in d.groupby("band")}}
    for name, g in groups.items():
        km = kaplan_meier(g["days"].to_numpy(), g["event"].to_numpy(), TIMES)
        km.insert(0, "group", name)
        km["events"] = int(g["event"].sum())
        out.append(km)
    res = pd.concat(out)
    res.to_csv(C.RESULTS / "survival.csv", index=False)
    return res


if __name__ == "__main__":
    C.RESULTS.mkdir(exist_ok=True)
    r = run()
    print(r[r.day.isin([30, 365])].round(4).to_string(index=False))
