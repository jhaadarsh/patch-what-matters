# Patch What Matters

**Sorting vulnerabilities by severity score is a poor way to decide what to patch. This project measures how poor, and what works better, by backtesting prioritisation policies against what actually got exploited.**

![Recall by patching budget](docs/recall_by_budget.png)

## Headline result

Backtest of monthly patching decisions, **June 2022 → September 2026** (51 decision months, ~2.3 M CVE-month rows). Each month a team can fix 5% of its open backlog. How many of the CVEs that CISA *later* lists as exploited (within 90 days) does each ranking catch?

| Policy (5% budget) | Exploited CVEs caught | 95% CI |
|---|---|---|
| Random | 5.0% | – |
| **CVSS severity** (the common default) | **20.7%** | 17.8–23.8 |
| EPSS, as published that day | 40.9% | 37.0–44.7 |
| Walk-forward gradient-boosted model | 45.4% | 41.4–49.3 |
| Perfect foresight (upper bound) | 100% | – |

- EPSS catches **~2× as many** exploited CVEs as CVSS for the same effort, and this is **statistically significant** at budgets up to 10% (paired month-level permutation test, Holm-corrected p < 0.001; at 20% it is borderline, p = 0.07). The gap is widest when budgets are tight: **3.7× at a 1% budget**.
- The model's edge over EPSS is **not statistically significant at small budgets** (5%: +4.5 pp, 95% CI −0.7 to +9.2, adjusted p = 0.30). It becomes significant only at a 20% budget (+14.7 pp, p < 0.001). Treat "EPSS ≈ model" as the honest summary for tight budgets.
- Fixed rules tell the same story: patching everything with CVSS ≥ 9 means fixing **13.9% of the backlog to cover 43% of exploited CVEs**; EPSS ≥ 0.01 covers 37% while fixing only **6.8%**.
- Exploitation is rare: **0.03%** of backlog CVEs are listed within 90 days. Only 1.3% of CVSS ≥ 9 CVEs are listed within two years of publication (Kaplan-Meier, `results/survival.csv`).

The advantage is **not constant**: in the monthly view CVSS briefly wins in late 2022, and every policy is noisy month to month. [Full interactive report](https://jhaadarsh.github.io/patch-what-matters/).

## What the model actually learns (ablation)

Walk-forward model retrained with one feature group removed, 5% budget, 95% CI from a month-level bootstrap (`results/ablation.csv`):

| Variant | Recall | Change vs full |
|---|---|---|
| Full model | 45.4% | baseline |
| − EPSS | 36.8% | **−8.5 pp** [−13.3, −3.7] |
| − CVE age | 38.2% | **−7.1 pp** [−10.2, −3.9] |
| − Vendor KEV history | 42.1% | −3.3 pp [−7.1, +0.8] |
| − CVSS score | 45.7% | +0.3 pp [−2.4, +3.4] |
| − CVSS vector (AV/PR/UI) | 46.6% | +1.2 pp [−0.8, +3.5] |

**CVSS adds nothing once EPSS, age and vendor history are known:** removing it leaves recall unchanged. Exploit signals and recency carry the information; severity does not.

**Caveat on the model itself:** an EPSS-only model (34.7%) scores *below* ranking by raw EPSS (40.9%). Boosted trees emit coarse probability plateaus, which discard resolution at the top of the ranking. So the model is an imperfect learner and its lead over EPSS should be read as a floor, not a ceiling.

## Method (what makes the comparison fair)

- **Decision, not prediction.** Month *t*: backlog = CVEs published in the prior 365 days, not yet in CISA KEV. Policy ranks it, top 5% are "patched". Outcome = added to KEV within 90 days after *t*.
- **No look-ahead.** EPSS uses the snapshot dated *t* (not today's score). Vendor history counts only KEV entries added before *t*. The model refits quarterly on decisions whose 90-day outcome was already fully observed at refit time.
- **No free ties.** Tied scores (CVSS has huge ties at 9.8) are broken by a deterministic pseudo-random key, so row order never helps a policy. Random and perfect-foresight baselines are analytic and sit exactly at 5.0% / 100%, a built-in sanity check.
- **Honest uncertainty.** Confidence intervals come from a block bootstrap over *months*, the unit of decision, not over CVEs. Differences between policies use a paired sign-flip permutation test over months with Holm correction across all 15 comparisons (`pwm/inference.py`).
- **Survival cohort starts at KEV's launch (2021-11-03)** so the catalogue's bulk back-fill of old CVEs can't masquerade as fast exploitation.

## Limitations

- **KEV is a proxy for exploitation.** It skews towards widely deployed enterprise software and US-government concerns, and lags real attacks. Results say "what CISA lists", not "what attackers use".
- **CVSS is today's value**, not the value on day *t* (NVD scores often arrive late). This slightly *favours* CVSS, so the gap is if anything understated.
- **EPSS changed model version** (v1 → v4) inside the window; I use each snapshot as published.
- **A fixed-fraction budget ignores asset exposure and business criticality**, which no public dataset captures. These results show where to start; they are not a substitute for asset context.
- Only 51 monthly decisions and ~13 positives per month: intervals are wide enough that small differences (model vs EPSS at small budgets) should not be over-read, which is why they are tested rather than eyeballed.

## Reproduce

```bash
pip install -e ".[dev]"
make data        # NVD + CISA KEV + EPSS monthly snapshots (NVD pull ≈ 25 min, no API key needed)
make build       # raw → Parquet (DuckDB)
make backtest    # → results/*.csv, summary.json
make survival    # → results/survival.csv
make inference   # → results/significance.csv, ablation.csv (≈ 10 min)
make report      # → docs/index.html, results/top20_today.csv
make test
```

A weekly GitHub Action (`.github/workflows/refresh.yml`) re-runs the whole pipeline and commits refreshed results; CI runs the unit tests (metrics, tie-breaking, Kaplan-Meier against hand-computed values) on every push.

## Layout

```
pwm/ingest.py    resumable downloads        pwm/metrics.py   pure, unit-tested scoring + bootstrap + KM
pwm/build.py     raw → typed Parquet        pwm/backtest.py  leak-free walk-forward backtest
pwm/survival.py  time-to-exploitation       pwm/report.py    figures + self-contained HTML report
pwm/today.py     score today's backlog      pwm/inference.py significance tests + feature ablation
tests/           synthetic-data unit tests
```

Data: [NVD](https://nvd.nist.gov/developers), [CISA KEV](https://www.cisa.gov/known-exploited-vulnerabilities-catalog), [FIRST EPSS](https://www.first.org/epss/).
