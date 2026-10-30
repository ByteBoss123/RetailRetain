"""
run_all.py — reproduce the full CausalBench analysis end to end.

    python run_all.py

Runs in well under a minute on CPU. Produces:
    propensity_overlap.png
    balance_love_plot.png
    method_comparison.png
"""

from data_prep import (
    load_data, build_benchmark, build_observational,
    true_experimental_ate, naive_ate,
)
from psm import estimate_propensity, nearest_neighbor_match, balance_table, bootstrap_ci
from did import parallel_trends_check, did_estimate
from plots import overlap_plot, balance_love_plot, method_comparison_plot
import estimators
import json
import os

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    print("Loading NSW (experimental) and CPS (observational) data...")
    nsw, cps = load_data()
    bench = build_benchmark(nsw)
    obs = build_observational(nsw, cps).reset_index(drop=True)

    benchmark_ate = true_experimental_ate(bench)
    naive = naive_ate(obs)

    print(f"\n{'='*60}")
    print(f"TRUE EXPERIMENTAL BENCHMARK: ${benchmark_ate:,.2f}")
    print(f"NAIVE OBSERVATIONAL (unadjusted): ${naive:,.2f}  (bias: ${naive - benchmark_ate:,.2f})")
    print(f"{'='*60}\n")

    print("Estimating propensity scores and matching...")
    pscore = estimate_propensity(obs)
    match_result = nearest_neighbor_match(obs, pscore, caliper=0.05)
    print(f"Matched {match_result['n_matched']}/185 treated units "
          f"({match_result['n_dropped']} dropped, no match within caliper)")
    print(f"PSM ATT: ${match_result['att']:,.2f}  "
          f"(bias vs benchmark: ${match_result['att'] - benchmark_ate:,.2f})")

    print("\nBootstrapping PSM confidence interval (200 resamples)...")
    boot = bootstrap_ci(obs, caliper=0.05, n_boot=200)
    print(f"PSM 95% CI: [${boot['ci_lower']:,.2f}, ${boot['ci_upper']:,.2f}]  "
          f"({boot['n_valid_boots']}/200 valid bootstrap resamples)")

    print("\nCovariate balance:")
    before = balance_table(obs)
    after = balance_table(obs, matched_control_idx=match_result["matched_control_idx"])
    n_balanced_before = before["balanced"].sum()
    n_balanced_after = after["balanced"].sum()
    print(f"  Before matching: {n_balanced_before}/8 covariates balanced (|SMD|<0.1)")
    print(f"  After matching:  {n_balanced_after}/8 covariates balanced (|SMD|<0.1)")

    print("\nDifference-in-differences (1975 -> 1978)...")
    pretrend = parallel_trends_check(obs)
    print(f"  Pre-trend gap (1974->1975, both pre-treatment): ${pretrend['pre_trend_gap']:,.2f}")
    did = did_estimate(obs)
    print(f"  DiD estimate: ${did['did']:,.2f}  (bias vs benchmark: ${did['did'] - benchmark_ate:,.2f})")

    print("\nRegression adjustment, IPW and doubly robust (common support, 500 bootstraps)...")
    extra = estimators.run(obs, benchmark_ate)
    for k in ("regression_adjustment", "ipw", "doubly_robust"):
        print(f"  {k}: ${extra[k]['estimate']:,.2f}  (error ${extra[k]['error_vs_truth']:,.2f})")

    print("\nGenerating plots...")
    overlap_plot(obs, pscore)
    balance_love_plot(before, after)

    method_results = {
        "Naive (unadjusted)": (naive, None, None),
        "Difference-in-Differences": (did["did"], None, None),
        "Propensity Score Matching": (match_result["att"], boot["ci_lower"], boot["ci_upper"]),
        "Regression adjustment": (extra["regression_adjustment"]["estimate"], *extra["regression_adjustment"]["ci95"]),
        "IPW (odds weights)": (extra["ipw"]["estimate"], *extra["ipw"]["ci95"]),
        "Doubly robust": (extra["doubly_robust"]["estimate"], *extra["doubly_robust"]["ci95"]),
    }
    method_comparison_plot(method_results, benchmark_ate)

    os.makedirs(RESULTS, exist_ok=True)
    summary = {
        "n_nsw": int(len(nsw)), "n_nsw_treated": int((nsw["treat"] == 1).sum()), "n_cps": int(len(cps)),
        "benchmark_ate": round(benchmark_ate, 2),
        "naive": round(naive, 2), "naive_bias": round(naive - benchmark_ate, 2),
        "psm_att": round(match_result["att"], 2), "psm_bias": round(match_result["att"] - benchmark_ate, 2),
        "psm_n_matched": match_result["n_matched"], "psm_unique_controls": len(set(match_result["matched_control_idx"])),
        "psm_bootstrap_ci95": [round(boot["ci_lower"], 2), round(boot["ci_upper"], 2)], "psm_bootstrap_n": boot["n_valid_boots"],
        "balanced_before_of_8": int(n_balanced_before), "balanced_after_of_8": int(n_balanced_after),
        "did": round(did["did"], 2), "did_bias": round(did["did"] - benchmark_ate, 2),
        "pre_trend_gap_1974_1975": round(pretrend["pre_trend_gap"], 2),
        "weighting_and_outcome_models": extra,
    }
    with open(os.path.join(RESULTS, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nDone. Results and plots are in results/.")


if __name__ == "__main__":
    main()
