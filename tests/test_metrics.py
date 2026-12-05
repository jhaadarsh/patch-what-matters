import numpy as np
import pandas as pd
import pytest

from pwm.metrics import (block_bootstrap, budget_k, expected_random_hits,
                         kaplan_meier, oracle_hits, pooled, top_k_hits)


def test_budget_k_rounds_up_and_floors_at_one():
    assert budget_k(100, 0.05) == 5
    assert budget_k(101, 0.05) == 6
    assert budget_k(3, 0.01) == 1
    assert budget_k(0, 0.05) == 0


def test_top_k_hits_perfect_and_worst_ranking():
    y = np.array([1, 1, 0, 0, 0])
    tb = np.zeros(5)
    assert top_k_hits([tb, -np.array([.9, .8, .1, .2, .3])], y, 2) == 2
    assert top_k_hits([tb, np.array([.9, .8, .1, .2, .3])], y, 2) == 0


def test_tiebreak_key_decides_ties_not_row_order():
    y = np.array([1, 0, 0, 0])
    same = np.zeros(4)
    best_first = np.array([0.0, 0.3, 0.2, 0.1])  # tiebreak puts item 0 first
    assert top_k_hits([best_first, same], y, 1) == 1
    worst_first = np.array([0.9, 0.3, 0.2, 0.1])
    assert top_k_hits([worst_first, same], y, 1) == 0


def test_random_and_oracle_bounds():
    assert expected_random_hits(1000, 10, 50) == pytest.approx(0.5)
    assert oracle_hits(10, 50) == 10
    assert oracle_hits(100, 50) == 50


def test_policy_ordering_on_synthetic_signal():
    rng = np.random.default_rng(0)
    n = 5000
    signal = rng.random(n)
    y = (rng.random(n) < signal ** 6 * 0.3).astype(int)
    k = 250
    tb = rng.random(n)
    informed = top_k_hits([tb, -signal], y, k)
    assert informed > expected_random_hits(n, int(y.sum()), k) * 2
    assert informed <= oracle_hits(int(y.sum()), k)


def test_pooled_recall_precision():
    df = pd.DataFrame({"hits_x": [2, 3], "positives": [4, 6], "k": [5, 5]})
    p = pooled(df, "hits_x")
    assert p["recall"] == pytest.approx(0.5) and p["precision"] == pytest.approx(0.5)


def test_block_bootstrap_ci_contains_point():
    df = pd.DataFrame({"t": pd.date_range("2022-06-01", periods=24, freq="MS"),
                       "hits_x": np.arange(24) % 5 + 1, "positives": 10, "k": 8})
    est, lo, hi = block_bootstrap(df, lambda x: pooled(x, "hits_x")["recall"], n_boot=300)
    assert lo <= est <= hi


def test_kaplan_meier_matches_hand_computation():
    # durations 1,2,3 all events, nobody censored -> S(1)=2/3, S(2)=1/3, S(3)=0
    km = kaplan_meier(np.array([1, 2, 3]), np.array([1, 1, 1]), [0, 1, 2, 3])
    assert km["cum_incidence"].round(4).tolist() == [0.0, 0.3333, 0.6667, 1.0]


def test_kaplan_meier_handles_censoring():
    # 1 event at t=1 (n=4), then 3 censored: S=0.75 thereafter
    km = kaplan_meier(np.array([1, 5, 5, 5]), np.array([1, 0, 0, 0]), [10])
    assert km["cum_incidence"].iloc[0] == pytest.approx(0.25)
    assert km["lo"].iloc[0] <= 0.25 <= km["hi"].iloc[0]


def test_signflip_detects_consistent_difference_and_not_noise():
    from pwm.metrics import signflip_pvalue
    assert signflip_pvalue(np.full(30, 2.0)) < 0.001
    rng = np.random.default_rng(1)
    assert signflip_pvalue(rng.choice([-1.0, 1.0], 40)) > 0.05


def test_holm_is_monotone_and_never_below_raw():
    from pwm.metrics import holm
    raw = [0.01, 0.04, 0.03]
    adj = holm(raw)
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    assert all(a >= r for a, r in zip(adj, raw))
