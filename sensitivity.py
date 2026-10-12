"""
sensitivity.py — how much does the PSM answer depend on analyst choices?

Varies the propensity-model specification and the caliper and records the ATT and
its distance from the experimental benchmark. Writes results/sensitivity.csv.

Specifications
  linear       the 8 raw covariates (the main analysis in run_all.py)
  dehejia      Dehejia & Wahba (1999): adds age^2, age^3, educ^2, zero-earnings
               indicators u74/u75 and educ x re74
Each is fit with sklearn's default L2 penalty (C=1) and unpenalized.
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data_prep import COVARIATES, load_data, build_benchmark, build_observational, true_experimental_ate
from psm import nearest_neighbor_match, balance_table

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def design(df, spec):
    X = df[COVARIATES].copy()
    if spec == "dehejia":
        X["age2"], X["age3"] = df["age"] ** 2, df["age"] ** 3
        X["educ2"] = df["educ"] ** 2
        X["u74"], X["u75"] = (df["re74"] == 0).astype(int), (df["re75"] == 0).astype(int)
        X["educ_re74"] = df["educ"] * df["re74"]
    return StandardScaler().fit_transform(X.values)


def pscore(df, spec, penalized):
    model = LogisticRegression(max_iter=10000, C=1.0) if penalized else LogisticRegression(max_iter=10000, C=np.inf)
    X = design(df, spec)
    model.fit(X, df["treat"].values)
    return model.predict_proba(X)[:, 1]


def main():
    nsw, cps = load_data()
    bench = true_experimental_ate(build_benchmark(nsw))
    obs = build_observational(nsw, cps).reset_index(drop=True)
    rows = []
    for spec in ("linear", "dehejia"):
        for penalized in (True, False):
            ps = pscore(obs, spec, penalized)
            for caliper in (0.001, 0.005, 0.01, 0.05, 0.1):
                r = nearest_neighbor_match(obs, ps, caliper=caliper)
                bal = balance_table(obs, r["matched_control_idx"]) if r["n_matched"] else None
                rows.append({
                    "spec": spec, "penalized": penalized, "caliper": caliper,
                    "n_matched": r["n_matched"], "n_unique_controls": len(set(r["matched_control_idx"])),
                    "att": round(r["att"], 2) if r["n_matched"] else np.nan,
                    "bias_vs_benchmark": round(r["att"] - bench, 2) if r["n_matched"] else np.nan,
                    "covariates_balanced_of_8": int(bal["balanced"].sum()) if bal is not None else 0,
                })
    out = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "sensitivity.csv"), index=False)
    print(f"Benchmark ${bench:,.2f}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
