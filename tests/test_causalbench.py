"""
tests/test_causalbench.py — sanity checks.

Run: python -m pytest tests/
"""

import pytest
from data_prep import load_data, build_benchmark, build_observational, true_experimental_ate
from psm import estimate_propensity, nearest_neighbor_match, balance_table


@pytest.fixture(scope="module")
def data():
    nsw, cps = load_data()
    bench = build_benchmark(nsw)
    obs = build_observational(nsw, cps).reset_index(drop=True)
    return nsw, cps, bench, obs


def test_nsw_shape(data):
    nsw, cps, bench, obs = data
    assert nsw.shape[0] == 445
    assert (nsw["treat"] == 1).sum() == 185
    assert (nsw["treat"] == 0).sum() == 260


def test_cps_all_untreated(data):
    nsw, cps, bench, obs = data
    assert (cps["treat"] == 0).all()


def test_observational_set_size(data):
    nsw, cps, bench, obs = data
    assert obs.shape[0] == 185 + cps.shape[0]
    assert (obs["treat"] == 1).sum() == 185


def test_benchmark_is_positive(data):
    # The real experimental result: job training raised earnings.
    nsw, cps, bench, obs = data
    ate = true_experimental_ate(bench)
    assert ate > 0


def test_naive_comparison_is_severely_biased(data):
    # This is the core motivating fact for the whole project: naive
    # comparison against CPS should show a large NEGATIVE effect,
    # the opposite sign of the true benchmark.
    nsw, cps, bench, obs = data
    naive = obs[obs["treat"] == 1]["re78"].mean() - obs[obs["treat"] == 0]["re78"].mean()
    assert naive < 0


def test_propensity_scores_in_range(data):
    nsw, cps, bench, obs = data
    pscore = estimate_propensity(obs)
    assert pscore.min() >= 0
    assert pscore.max() <= 1


def test_matching_improves_balance(data):
    nsw, cps, bench, obs = data
    pscore = estimate_propensity(obs)
    result = nearest_neighbor_match(obs, pscore, caliper=0.05)
    before = balance_table(obs)
    after = balance_table(obs, matched_control_idx=result["matched_control_idx"])
    assert after["balanced"].sum() > before["balanced"].sum()


def test_matching_moves_estimate_toward_benchmark(data):
    nsw, cps, bench, obs = data
    ate = true_experimental_ate(bench)
    naive = obs[obs["treat"] == 1]["re78"].mean() - obs[obs["treat"] == 0]["re78"].mean()
    pscore = estimate_propensity(obs)
    result = nearest_neighbor_match(obs, pscore, caliper=0.05)
    assert abs(result["att"] - ate) < abs(naive - ate)


def test_new_estimators_recover_a_planted_effect():
    """Unit check on generated data with a known +1,000 effect and confounding on re75.
    (Generated data is used only here, to test the math; all reported results use NSW/CPS.)"""
    import numpy as np
    import pandas as pd
    import estimators

    rng = np.random.default_rng(0)
    n = 6000
    df = pd.DataFrame({
        "age": rng.integers(18, 55, n), "educ": rng.integers(6, 17, n),
        "black": rng.integers(0, 2, n), "hisp": rng.integers(0, 2, n), "marr": rng.integers(0, 2, n),
        "nodegree": rng.integers(0, 2, n), "re74": rng.gamma(2, 3000, n), "re75": rng.gamma(2, 3000, n),
    })
    p = 1 / (1 + np.exp(-(-1.0 - df["re75"] / 6000 + 0.5 * df["black"])))
    df["treat"] = (rng.random(n) < p).astype(int)
    df["re78"] = 2000 + 0.8 * df["re75"] + 300 * df["educ"] + 1000 * df["treat"] + rng.normal(0, 1500, n)
    est = estimators.att_estimates(df)
    for k in ("regression_adjustment", "ipw", "doubly_robust"):
        assert abs(est[k] - 1000) < 250, (k, est[k])


def test_doubly_robust_is_reported_against_truth(data):
    import estimators
    nsw, cps, bench, obs = data
    out = estimators.run(obs, true_experimental_ate(bench))
    assert out["common_support"]["treated"] == 185
    for k in ("regression_adjustment", "ipw", "doubly_robust"):
        lo, hi = out[k]["ci95"]
        assert lo < out[k]["estimate"] < hi
