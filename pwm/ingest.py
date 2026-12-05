"""Download raw data. Every step is resumable and idempotent."""
from __future__ import annotations

import gzip
import json
import sys
import time
from datetime import date, datetime, timedelta

import requests

from . import config as C

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "patch-what-matters/0.1 (research project)"


def _get(url: str, *, params=None, retries: int = 6, timeout: int = 120) -> requests.Response:
    for attempt in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code in (403, 429, 503):  # NVD rate limiting
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}")


def fetch_kev() -> None:
    C.RAW.mkdir(parents=True, exist_ok=True)
    last = None
    for url in C.KEV_URLS:
        try:
            data = _get(url).json()
            (C.RAW / "kev.json").write_text(json.dumps(data))
            print(f"KEV: {data['count']} entries from {url}")
            return
        except Exception as e:  # try mirror
            last = e
    raise RuntimeError(f"all KEV sources failed: {last}")


def month_starts(first: date, last: date):
    d = date(first.year, first.month, 1)
    while d <= last:
        yield d
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def fetch_epss_snapshots() -> None:
    """One snapshot on the 1st of every month (plus the latest) is enough for a
    monthly decision backtest and keeps the download to ~100 MB."""
    out = C.RAW / "epss"
    out.mkdir(parents=True, exist_ok=True)
    today = date.today()
    days = [C.EPSS_FIRST_SNAPSHOT] + [d for d in month_starts(C.EPSS_FIRST_SNAPSHOT, today) if d > C.EPSS_FIRST_SNAPSHOT]
    days = [d for d in days if d < today]
    for d in days + [today]:
        path = out / f"{d.isoformat()}.csv.gz"
        if path.exists() and d != today:
            continue
        try:
            r = _get(C.EPSS_URL.format(d=d.isoformat()))
        except Exception as e:
            print(f"EPSS {d}: skipped ({e})", file=sys.stderr)
            continue
        path.write_bytes(r.content)
        print(f"EPSS {d}: {len(r.content)/1e6:.1f} MB")


def _windows(start: date, end: date, step: int = 110):
    d = start
    while d <= end:
        e = min(d + timedelta(days=step - 1), end)
        yield d, e
        d = e + timedelta(days=1)


def fetch_nvd() -> None:
    out = C.RAW / "nvd"
    out.mkdir(parents=True, exist_ok=True)
    today = date.today()
    for s, e in _windows(C.NVD_START, today):
        path = out / f"{s:%Y%m%d}_{e:%Y%m%d}.json.gz"
        # closed windows are immutable enough; always refresh the open one
        if path.exists() and e < today - timedelta(days=30):
            continue
        items, idx = [], 0
        while True:
            r = _get(C.NVD_URL, params={
                "pubStartDate": f"{s:%Y-%m-%d}T00:00:00.000",
                "pubEndDate": f"{e:%Y-%m-%d}T23:59:59.999",
                "resultsPerPage": 2000, "startIndex": idx,
            })
            j = r.json()
            items += j["vulnerabilities"]
            idx += j["resultsPerPage"]
            time.sleep(6.5)  # 5 requests / 30 s without an API key
            if idx >= j["totalResults"] or not j["vulnerabilities"]:
                break
        with gzip.open(path, "wt") as f:
            json.dump(items, f)
        print(f"NVD {s}..{e}: {len(items)} CVEs", flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["kev", "epss", "nvd"]
    if "kev" in which: fetch_kev()
    if "epss" in which: fetch_epss_snapshots()
    if "nvd" in which: fetch_nvd()
