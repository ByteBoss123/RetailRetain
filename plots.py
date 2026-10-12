"""
plots.py — propensity overlap, covariate balance ("love plot"), and a
method comparison chart against the true experimental benchmark.
"""

import os

import numpy as np
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)


def overlap_plot(obs, pscore, out_path=os.path.join(RESULTS, "propensity_overlap.png")):
    treated_p = pscore[obs["treat"].values == 1]
    control_p = pscore[obs["treat"].values == 0]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(control_p, bins=50, alpha=0.5, density=True, label=f"CPS controls (n={len(control_p):,})", color="#d62728")
    ax.hist(treated_p, bins=30, alpha=0.6, density=True, label=f"NSW treated (n={len(treated_p)})", color="#1f77b4")
    ax.set_xlabel("Estimated propensity score")
    ax.set_ylabel("Density")
    ax.set_title("Propensity Score Overlap\n(most CPS mass sits at scores the treated group never reaches)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def balance_love_plot(balance_before, balance_after, out_path=os.path.join(RESULTS, "balance_love_plot.png")):
    covs = balance_before["covariate"].tolist()
    y = np.arange(len(covs))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(balance_before["smd"], y, color="#d62728", label="Before matching", zorder=3, s=60)
    ax.scatter(balance_after["smd"], y, color="#1f77b4", label="After matching", zorder=3, s=60)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.axvline(0.1, color="gray", linestyle="--", linewidth=1)
    ax.axvline(-0.1, color="gray", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(covs)
    ax.set_xlabel("Standardized mean difference (treated - control)")
    ax.set_title("Covariate Balance Before vs. After Matching\n(dashed lines = conventional |SMD| < 0.1 'balanced' threshold)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def method_comparison_plot(results: dict, benchmark: float, out_path=os.path.join(RESULTS, "method_comparison.png")):
    """
    results: dict of {method_name: (estimate, ci_lower_or_None, ci_upper_or_None)}
    """
    methods = list(results.keys())
    estimates = [results[m][0] for m in methods]
    errors_low = [
        (results[m][0] - results[m][1]) if results[m][1] is not None else 0 for m in methods
    ]
    errors_high = [
        (results[m][2] - results[m][0]) if results[m][2] is not None else 0 for m in methods
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(methods))
    colors = ["#d62728" if e < 0 else "#1f77b4" for e in estimates]
    ax.barh(y, estimates, xerr=[errors_low, errors_high], color=colors, capsize=5, height=0.5)
    ax.axvline(benchmark, color="black", linestyle="--", linewidth=1.5,
               label=f"True experimental benchmark (${benchmark:,.0f})")
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("Estimated treatment effect on 1978 earnings ($)")
    ax.set_title("Does the Method Recover the True Causal Effect?\n(bars are point estimates, error bars are 95% CI where computed)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
