"""Figures + a self-contained HTML report (docs/index.html, GitHub-Pages ready)."""
from __future__ import annotations

import base64
import html
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from . import survival, today
from .metrics import kaplan_meier

COL = {"random": "#9aa0a6", "cvss": "#d93025", "epss": "#1a73e8", "model": "#188038", "oracle": "#000000"}
LABEL = {"random": "Random", "cvss": "CVSS severity", "epss": "EPSS (as of that day)",
         "model": "Model (walk-forward)", "oracle": "Perfect foresight"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 140})


def _png(fig) -> str:
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight"); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def fig_budget(curve: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for pol in ["random", "cvss", "epss", "model", "oracle"]:
        d = curve[curve.policy == pol]
        ax.plot(d.budget * 100, d.recall * 100, "-o", ms=4, color=COL[pol], label=LABEL[pol])
        if pol in ("cvss", "epss", "model"):
            ax.fill_between(d.budget * 100, d.lo * 100, d.hi * 100, color=COL[pol], alpha=.15)
    ax.set_xlabel("Patching budget (% of open backlog fixed each month)")
    ax.set_ylabel("Exploited CVEs caught (%)")
    ax.set_title("Same effort, very different protection")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    return _png(fig)


def fig_monthly(res: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for pol in ("cvss", "epss", "model"):
        r = (res[f"hits_{pol}"].rolling(3, min_periods=1).sum() / res["positives"].rolling(3, min_periods=1).sum()) * 100
        ax.plot(res["t"], r, color=COL[pol], label=LABEL[pol])
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    ax.set_ylabel("Recall at 5% budget (%), 3-mo rolling")
    ax.set_title("Is the advantage stable over time?")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    return _png(fig)


def fig_survival() -> str:
    d = survival.cohort()
    days = list(range(0, 731, 5))
    fig, ax = plt.subplots(figsize=(7, 4))
    palette = {">=9": "#d93025", "7-8.9": "#f9ab00", "<7": "#1a73e8", "unscored": "#9aa0a6"}
    for band, g in d[d.band != "unscored"].groupby("band"):  # unscored: 0 events, undefined on log axis
        km = kaplan_meier(g["days"].to_numpy(), g["event"].to_numpy(), days)
        ax.plot(km.day, km.cum_incidence * 100, color=palette[band], label=f"CVSS {band} (n={len(g):,})")
        ax.fill_between(km.day, km.lo * 100, km.hi * 100, color=palette[band], alpha=.15)
    ax.set_yscale("log"); ax.set_ylim(0.01, 10)
    ax.set_xlabel("Days since CVE publication"); ax.set_ylabel("Share added to CISA KEV (%) — log scale")
    ax.set_title("How likely, and how fast, is exploitation?")
    ax.legend(frameon=False)
    return _png(fig)


def fig_og(curve: pd.DataFrame) -> str:
    """Dark 1200x630 preview image for link cards (LinkedIn etc.)."""
    fg, bg = "#e7e9ec", "#0b0d12"
    cols = {"random": "#6b7280", "cvss": "#ff6b6b", "epss": "#60a5fa", "model": "#7ee0a0"}
    with plt.rc_context({"figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg,
                         "text.color": fg, "axes.labelcolor": fg, "axes.edgecolor": "#3a3f48",
                         "xtick.color": fg, "ytick.color": fg, "grid.color": "#ffffff", "font.size": 12}):
        fig, ax = plt.subplots(figsize=(7.5, 3.94))
        for pol in ["random", "cvss", "epss", "model"]:
            d = curve[curve.policy == pol]
            ax.plot(d.budget * 100, d.recall * 100, lw=2.6, color=cols[pol], label=LABEL[pol])
        ax.set_xlabel("Patching budget (% of backlog fixed each month)")
        ax.set_ylabel("Exploited CVEs caught (%)")
        ax.set_title("Patch What Matters", loc="left", fontsize=17, fontweight="bold")
        ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=10)
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=160); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()

def table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(
        f"<td>{html.escape(fmt.get(c, str)(v))}</td>" for c, v in r.items()) + "</tr>" for r in df.to_dict("records"))
    return f"<div class=glass><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def main() -> None:
    curve = pd.read_csv(C.RESULTS / "recall_by_budget.csv")
    res5 = pd.read_csv(C.RESULTS / "monthly_budget_05pct.csv", parse_dates=["t"])
    ops = pd.read_csv(C.RESULTS / "operating_points.csv")
    summ = json.loads((C.RESULTS / "summary.json").read_text())
    sig = pd.read_csv(C.RESULTS / "significance.csv")
    abl = pd.read_csv(C.RESULTS / "ablation.csv")
    top, snap = today.top_cves(20)
    c5 = curve[curve.budget == 0.05].set_index("policy")
    r5 = summ["budgets"]["0.05"]
    def pct(x): return f"{100*x:.1f}%"
    headline = (f"At a 5% monthly patching budget, ranking by CVSS severity catches "
                f"<b>{pct(c5.loc['cvss','recall'])}</b> of the CVEs CISA later lists as exploited; "
                f"ranking by EPSS catches <b>{pct(c5.loc['epss','recall'])}</b>; "
                f"a walk-forward model catches <b>{pct(c5.loc['model','recall'])}</b>. "
                f"That is {r5['model_vs_cvss_ratio']['est']:.1f}× CVSS "
                f"(95% CI {r5['model_vs_cvss_ratio']['lo']:.1f}–{r5['model_vs_cvss_ratio']['hi']:.1f}).")
    ops = ops.rename(columns={"rule": "Rule", "effort_pct_of_backlog": "Effort: % of backlog patched",
                              "coverage_pct_of_exploited": "Coverage: % of exploited CVEs caught",
                              "efficiency_pct": "Efficiency: % of patches that mattered"})
    ops_t = table(ops, {c: (lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)) for c in ops.columns})
    top_t = table(top.assign(published=top.published.dt.date.astype(str)),
                  {"cvss": lambda v: "n/a" if pd.isna(v) else f"{v:.1f}", "epss": lambda v: f"{v:.3f}",
                   "risk": lambda v: f"{100*v:.1f}%"})
    sig5 = sig.assign(
        Budget=(100 * sig.budget).round(0).astype(int).astype(str) + "%",
        Comparison=sig.comparison,
        Difference=sig.apply(lambda r: f"{r.recall_diff_pp:+.1f} pp  [{r.lo_pp:+.1f}, {r.hi_pp:+.1f}]", axis=1),
        p=sig.p_holm.map(lambda v: "<0.001" if v < 0.001 else f"{v:.3f}"),
        Significant=sig.significant_5pct.map({True: "yes", False: "no"}),
    )[["Budget", "Comparison", "Difference", "p", "Significant"]].rename(columns={"p": "p (Holm-adj.)"})
    a5 = abl[abl.budget == 0.05].assign(
        Variant=lambda d: d.variant, Features=lambda d: d.n_features.astype(str),
        Recall=lambda d: d.apply(lambda r: f"{100*r.recall:.1f}%  [{100*r.lo:.1f}, {100*r.hi:.1f}]", axis=1),
        Change=lambda d: d.apply(lambda r: "baseline" if r.variant == "Full model" else
                                  f"{r.delta_vs_full_pp:+.1f} pp  [{r.delta_lo_pp:+.1f}, {r.delta_hi_pp:+.1f}]", axis=1),
    )[["Variant", "Features", "Recall", "Change"]].rename(columns={"Change": "Change vs full model"})
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Patch What Matters</title>
<meta name=description content="A backtest of patch-prioritisation policies on NVD, CISA KEV and EPSS.">
<meta property="og:type" content="website"><meta property="og:title" content="Patch What Matters">
<meta property="og:description" content="Which vulnerabilities actually get exploited, and what should a team patch first? A backtest of patching policies on NVD, CISA KEV and EPSS data.">
<meta property="og:image" content="https://jhaadarsh.github.io/patch-what-matters/og.png">
<meta name=twitter:card content=summary_large_image>
<style>:root{{--fg:#eceef2;--mut:#9aa1ab;--acc:#7ee0a0}}
html{{color-scheme:dark;background:#07080c}}
body{{font:16px/1.65 "TF Mighu Slab","Helvetica Neue",Helvetica,Arial,sans-serif;max-width:800px;margin:0 auto;padding:4rem 1.25rem 5rem;color:var(--fg);-webkit-font-smoothing:antialiased}}
body::before{{content:"";position:fixed;inset:0;z-index:-1;background:radial-gradient(42vmax 42vmax at 10% 6%,rgba(99,102,241,.38),transparent 62%),radial-gradient(36vmax 36vmax at 92% 24%,rgba(20,184,166,.28),transparent 62%),radial-gradient(46vmax 46vmax at 62% 98%,rgba(236,72,153,.2),transparent 62%)}}
.glass,.stat,.lim,.pill{{background:linear-gradient(135deg,rgba(255,255,255,.10),rgba(255,255,255,.03));-webkit-backdrop-filter:blur(24px) saturate(170%);backdrop-filter:blur(24px) saturate(170%);border:1px solid rgba(255,255,255,.13);box-shadow:inset 0 1px 0 rgba(255,255,255,.22),inset 0 -1px 0 rgba(255,255,255,.04),0 24px 60px -24px rgba(0,0,0,.7);border-radius:22px}}
header{{margin-bottom:3.5rem}}
.pill{{display:inline-block;border-radius:99px;padding:.3rem .85rem;font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;color:var(--mut);margin:0 0 1.4rem}}
h1{{font-size:clamp(2.4rem,7vw,3.6rem);line-height:1.05;margin:0 0 1rem;letter-spacing:-.03em;font-weight:700}}
.sub{{color:var(--mut);font-size:1.15rem;margin:0 0 2.2rem;max-width:34rem}}
.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:.75rem}}
.stat{{padding:1.2rem 1.3rem}}
.stat b{{display:block;font-size:2rem;letter-spacing:-.02em;font-weight:650;line-height:1.1}}
.stat span{{display:block;color:var(--mut);font-size:.85rem;margin-top:.35rem}}
.stat.hi{{background:linear-gradient(135deg,rgba(126,224,160,.2),rgba(126,224,160,.04));border-color:rgba(126,224,160,.4)}}.stat.hi b{{color:var(--acc)}}
.cap{{color:var(--mut);font-size:.9rem;margin:1rem 0 0}}
.links{{display:flex;flex-wrap:wrap;gap:.75rem;align-items:center;margin:1.6rem 0 0;font-size:.9rem;color:var(--mut)}}
.btn{{display:inline-flex;align-items:center;padding:.7rem 1.3rem;border-radius:999px;color:var(--fg);text-decoration:none;font-weight:500;font-size:.92rem;background:linear-gradient(180deg,rgba(255,255,255,.22),rgba(255,255,255,.06));-webkit-backdrop-filter:blur(18px) saturate(190%);backdrop-filter:blur(18px) saturate(190%);border:1px solid rgba(255,255,255,.22);box-shadow:inset 0 1.5px 0 rgba(255,255,255,.55),inset 0 -1px 1px rgba(255,255,255,.08),inset 0 0 18px rgba(255,255,255,.06),0 10px 30px -10px rgba(0,0,0,.6);transition:transform .25s cubic-bezier(.2,.8,.2,1),background .25s}}
.btn:hover{{transform:translateY(-1px) scale(1.03);background:linear-gradient(180deg,rgba(255,255,255,.3),rgba(255,255,255,.1))}}
.btn:active{{transform:scale(.97)}}
.btn.pri{{background:linear-gradient(180deg,rgba(126,224,160,.5),rgba(126,224,160,.16));border-color:rgba(126,224,160,.5)}}
h2{{font-size:1.25rem;letter-spacing:-.01em;margin:3.2rem 0 1rem;font-weight:650}}
.glass{{padding:.6rem;margin:1rem 0;overflow:hidden}}
.glass:has(table){{padding:.4rem 1.2rem}}
img{{display:block;width:100%;height:auto;border-radius:16px;filter:invert(1) hue-rotate(180deg);mix-blend-mode:screen}}
table{{display:block;overflow-x:auto;border-collapse:collapse;font-size:.85rem;width:100%}}
th{{color:var(--mut);font-weight:500;white-space:nowrap}}
th,td{{border-bottom:1px solid rgba(255,255,255,.08);padding:.6rem .8rem .6rem 0;text-align:left}}
tr:last-child td{{border-bottom:0}}
tbody tr:hover td{{background:rgba(255,255,255,.04)}}
small,.lim{{color:var(--mut)}}
.lim{{padding:1.2rem 1.5rem 1.2rem 2.6rem;margin:1rem 0}}.lim li{{margin:.6rem 0}}.lim b{{color:var(--fg);font-weight:600}}
@media(max-width:560px){{.stats{{grid-template-columns:1fr}}}}</style></head><body>
<header><span class=pill>Vulnerability patching · backtest</span><h1>Patch What Matters</h1><p class=sub>Which vulnerabilities actually get exploited, and what should a team patch first?</p>
<div class=stats><div class=stat><b>{pct(c5.loc['cvss','recall'])}</b><span>Ranked by CVSS severity</span></div><div class=stat><b>{pct(c5.loc['epss','recall'])}</b><span>Ranked by EPSS</span></div><div class='stat hi'><b>{pct(c5.loc['model','recall'])}</b><span>Walk-forward model</span></div></div>
<p class=cap>Share of later-exploited CVEs caught at a 5% monthly patching budget. The model catches {r5['model_vs_cvss_ratio']['est']:.1f}× what CVSS does (95% CI {r5['model_vs_cvss_ratio']['lo']:.1f}–{r5['model_vs_cvss_ratio']['hi']:.1f}).</p><p class=links><a class="btn pri" href="https://github.com/jhaadarsh/patch-what-matters">View the code ↗</a><a class=btn href="https://github.com/jhaadarsh/patch-what-matters#readme">Methodology</a><span>Refreshed weekly</span></p></header>
<h2>1. Policies compared on identical effort</h2>
<div class=glass><img src="data:image/png;base64,{fig_budget(curve)}"></div>
<p><small>{summ['eval_window'][0]} → {summ['eval_window'][1]}, monthly decisions. Bands: 95% CI from a month-level block bootstrap. Base rate of exploitation in the backlog: {100*summ['base_rate']:.2f}%.</small></p>
<div class=glass><img src="data:image/png;base64,{fig_monthly(res5)}"></div>
<h2>2. Fixed-threshold rules: coverage vs effort</h2>{ops_t}
<h2>3. Time to exploitation</h2><div class=glass><img src="data:image/png;base64,{fig_survival()}"></div>
<h2>4. Today's top 20 (EPSS snapshot {snap})</h2>{top_t}
<h2>5. Is the difference real? Paired month-level tests</h2>
<p><small>Difference in pooled recall, with 95% block-bootstrap CI; p from a sign-flip permutation test over months, Holm-corrected across all 15 comparisons.</small></p>{table(sig5)}
<h2>6. What does the model actually use? Ablation at a 5% budget</h2>
<p><small>Walk-forward model retrained with one feature group removed. Change is paired against the full model, 95% CI by month bootstrap.</small></p>{table(a5)}
<h2>Limitations — read before quoting any number</h2><ul class=lim>
<li><b>KEV is a proxy.</b> "Exploited" means CISA listed it. KEV skews to widely deployed enterprise software and to U.S. government concerns, and lags real-world exploitation.</li>
<li><b>NVD enrichment lag.</b> CVSS scores often arrive days to weeks after publication; here CVSS is today's value, which is slightly <i>favourable</i> to CVSS. Unscored CVEs rank last.</li>
<li><b>EPSS model versions changed</b> over the window (v2→v3→v4). Monthly snapshots are used exactly as published on that day, so each decision sees what a team would have seen.</li>
<li><b>Fixed-fraction budget</b> is a simplification; real teams also weigh asset exposure and business criticality, which no public dataset captures.</li>
<li><b>The model is a weak learner at the top of the ranking.</b> An EPSS-only model scores <i>below</i> raw EPSS ranking, because boosted trees emit coarse plateaus. Its lead over EPSS is therefore a floor, and is not statistically significant at small budgets.</li>
<li><b>Survival cohort</b> starts at KEV's launch (2021-11-03) to avoid the bulk back-fill artefact.</li></ul>
<p><small>Data: NVD, CISA KEV, FIRST EPSS. Code and methods: see the repository README.</small></p></body></html>"""
    (C.ROOT / "docs").mkdir(exist_ok=True)
    (C.ROOT / "docs" / "index.html").write_text(page)
    top.to_csv(C.RESULTS / "top20_today.csv", index=False)
    (C.ROOT / "docs" / "og.png").write_bytes(base64.b64decode(fig_og(curve)))
    print("wrote docs/index.html")


if __name__ == "__main__":
    main()
