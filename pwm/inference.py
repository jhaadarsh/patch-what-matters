"""Statistical inference on the backtest: significance tests and a feature ablation."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from . import config as C
from .backtest import BUDGETS, FEATURES, add_model_scores, evaluate
from .metrics import block_bootstrap, holm, signflip_pvalue

COMPARISONS = [("epss", "cvss"), ("model", "cvss"), ("model", "epss")]

ABLATIONS = {
    "Full model": FEATURES,
    "− EPSS (score + percentile)": [f for f in FEATURES if f not in ("epss", "percentile")],
    "− CVSS score": [f for f in FEATURES if f not in ("cvss", "cvss_missing")],
    "− CVSS vector (AV/PR/UI)": [f for f in FEATURES if f not in ("av_network", "pr_none", "ui_none")],
    "− Vendor KEV history": [f for f in FEATURES if f not in ("vendor_kev_n", "vendor_missing")],
    "− CVE age": [f for f in FEATURES if f != "age_days"],
    "EPSS only (score + percentile)": ["epss", "percentile"],
}
ABLATION_BUDGETS = [0.01, 0.05, 0.20]


def _recall_diff(a: str, b: str):
    return lambda x: (x[f"hits_{a}"].sum() - x[f"hits_{b}"].sum()) / x["positives"].sum()


def significance(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for frac, (a, b) in itertools.product(BUDGETS, COMPARISONS):
        res = evaluate(df, frac)
        est, lo, hi = block_bootstrap(res, _recall_diff(a, b), n_boot=3000)
        p = signflip_pvalue((res[f"hits_{a}"] - res[f"hits_{b}"]).to_numpy())
        rows.append({"budget": frac, "comparison": f"{a} − {b}", "recall_diff_pp": 100 * est,
                     "lo_pp": 100 * lo, "hi_pp": 100 * hi, "p_raw": p, "months": len(res)})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_raw"].tolist())        # family = all 15 tests
    out["significant_5pct"] = out["p_holm"] < 0.05
    return out


def ablation(df: pd.DataFrame) -> pd.DataFrame:
    scored, rows = {}, []
    for name, feats in ABLATIONS.items():
        print(f"ablation: {name} ({len(feats)} features)", flush=True)
        scored[name] = add_model_scores(df, features=feats, verbose=False)
    for frac in ABLATION_BUDGETS:
        base = evaluate(scored["Full model"], frac)
        for name, d in scored.items():
            res = evaluate(d, frac)
            est, lo, hi = block_bootstrap(res, lambda x: x["hits_model"].sum() / x["positives"].sum(), n_boot=3000)
            if name == "Full model":
                dest, dlo, dhi = 0.0, 0.0, 0.0
            else:
                pair = res.merge(base[["t", "hits_model"]], on="t", suffixes=("", "_full"))
                dest, dlo, dhi = block_bootstrap(
                    pair, lambda x: (x["hits_model"].sum() - x["hits_model_full"].sum()) / x["positives"].sum(), n_boot=3000)
            rows.append({"budget": frac, "variant": name, "n_features": len(ABLATIONS[name]),
                         "recall": est, "lo": lo, "hi": hi,
                         "delta_vs_full_pp": 100 * dest, "delta_lo_pp": 100 * dlo, "delta_hi_pp": 100 * dhi})
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(C.PROCESSED / "decisions_scored.parquet")
    sig = significance(df)
    sig.to_csv(C.RESULTS / "significance.csv", index=False)
    print(sig.round(4).to_string(index=False))
    abl = ablation(df)
    abl.to_csv(C.RESULTS / "ablation.csv", index=False)
    print(abl[abl.budget == 0.05].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
