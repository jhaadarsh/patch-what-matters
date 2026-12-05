from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

# EPSS history starts 2021-04-14; NVD window starts at 2021-01-01 so the
# first backtest backlog (CVEs published in the prior 365 days) is populated.
NVD_START = date(2020, 4, 1)
EPSS_FIRST_SNAPSHOT = date(2021, 4, 14)

KEV_URLS = [
    "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json",
    "https://raw.githubusercontent.com/cisagov/kev-data/develop/known_exploited_vulnerabilities.json",
]
EPSS_URL = "https://epss.empiricalsecurity.com/epss_scores-{d}.csv.gz"
NVD_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"

# Backtest design
BACKLOG_DAYS = 365      # a CVE stays "open" for a year after publication
HORIZON_DAYS = 90       # outcome: added to KEV within this many days
BUDGET_FRACTION = 0.05  # team can patch 5% of the open backlog per month
