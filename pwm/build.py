"""Turn raw downloads into clean, typed Parquet tables (cves, kev, epss)."""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import duckdb
import pandas as pd

from . import config as C


def _norm(s: str | None) -> str | None:
    """Normalise vendor names so KEV ('Microsoft') matches CPE ('microsoft')."""
    if not s:
        return None
    return re.sub(r"[^a-z0-9]", "", s.lower()) or None


def _pick_cvss(metrics: dict) -> dict:
    """Prefer the NVD-primary CVSS v3.1 score, then v3.0, then v4.0."""
    for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV40"):
        entries = metrics.get(key) or []
        if not entries:
            continue
        entries = sorted(entries, key=lambda e: e.get("type") != "Primary")
        d = entries[0]["cvssData"]
        vec = d.get("vectorString", "")
        parts = dict(p.split(":") for p in vec.split("/")[1:] if ":" in p)
        return {
            "cvss": d.get("baseScore"),
            "av_network": parts.get("AV") == "N",
            "pr_none": parts.get("PR") == "N",
            "ui_none": parts.get("UI") == "N",
        }
    return {"cvss": None, "av_network": None, "pr_none": None, "ui_none": None}


def _vendor(cve: dict) -> tuple[str | None, str | None]:
    for conf in cve.get("configurations") or []:
        for node in conf.get("nodes", []):
            for m in node.get("cpeMatch", []):
                p = m["criteria"].split(":")
                if len(p) > 4:
                    return _norm(p[3]), p[4]
    for a in cve.get("affected") or []:
        for ad in a.get("affectedData", []):
            return _norm(ad.get("vendor")), ad.get("product")
    return None, None


def build_cves() -> pd.DataFrame:
    rows = []
    for f in sorted((C.RAW / "nvd").glob("*.json.gz")):
        with gzip.open(f, "rt") as fh:
            for item in json.load(fh):
                cve = item["cve"]
                if cve.get("vulnStatus") == "Rejected":
                    continue
                vendor, product = _vendor(cve)
                cwes = [d["value"] for w in cve.get("weaknesses", []) for d in w["description"]]
                rows.append({
                    "cve_id": cve["id"],
                    "published": cve["published"][:10],
                    **_pick_cvss(cve.get("metrics", {})),
                    "vendor": vendor, "product": product,
                    "cwe": next((c for c in cwes if c.startswith("CWE-")), None),
                })
    df = pd.DataFrame(rows).drop_duplicates("cve_id")
    df["published"] = pd.to_datetime(df["published"])
    return df


def build_kev() -> pd.DataFrame:
    data = json.loads((C.RAW / "kev.json").read_text())["vulnerabilities"]
    df = pd.DataFrame(data)
    out = pd.DataFrame({
        "cve_id": df["cveID"],
        "date_added": pd.to_datetime(df["dateAdded"]),
        "vendor": df["vendorProject"].map(_norm),
        "ransomware": df["knownRansomwareCampaignUse"].eq("Known"),
    })
    return out.drop_duplicates("cve_id")


def _read_epss(f: Path) -> pd.DataFrame:
    """EPSS file formats changed over time: early files have no comment line and
    no percentile column; later ones start with a '#model_version' line."""
    df = pd.read_csv(f, comment="#")
    df.columns = [c.strip().lower() for c in df.columns]
    if "percentile" not in df:
        df["percentile"] = df["epss"].rank(pct=True)
    return df[["cve", "epss", "percentile"]].dropna()


def build_epss(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("CREATE OR REPLACE TABLE epss (snapshot_date DATE, cve_id VARCHAR, epss DOUBLE, percentile DOUBLE)")
    for f in sorted((C.RAW / "epss").glob("*.csv.gz")):
        d = f.name.removesuffix(".csv.gz")
        df = _read_epss(f).rename(columns={"cve": "cve_id"})
        df.insert(0, "snapshot_date", pd.Timestamp(d).date())
        con.register("snap", df)
        con.execute("INSERT INTO epss SELECT * FROM snap")
        con.unregister("snap")


def main() -> None:
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    cves, kev = build_cves(), build_kev()
    cves.to_parquet(C.PROCESSED / "cves.parquet")
    kev.to_parquet(C.PROCESSED / "kev.parquet")
    build_epss(con)
    con.execute(f"COPY epss TO '{C.PROCESSED / 'epss.parquet'}' (FORMAT PARQUET)")
    print(f"cves={len(cves):,} (cvss coverage {cves.cvss.notna().mean():.1%}, "
          f"vendor coverage {cves.vendor.notna().mean():.1%}) kev={len(kev):,} "
          f"epss_rows={con.execute('select count(*) from epss').fetchone()[0]:,}")


if __name__ == "__main__":
    main()
