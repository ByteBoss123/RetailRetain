"""
estimators.py — three more estimators of the effect on the treated (ATT), scored against the
same experimental truth as matching:

  regression adjustment   OLS of earnings on treatment + covariates, fit on controls,
                          averaged over the treated (outcome model only)
  IPW (odds weights)      reweight controls by p/(1-p) so they resemble the treated
                          (propensity model only)
  doubly robust (DR)      outcome model plus a weighted correction for its errors; consistent if
                          EITHER the outcome model or the propensity model is right

All three are run on the common-support sample (controls with propensity inside the treated
range), with a bootstrap 95% CI that refits both models in every draw.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

from data_prep import COVARIATES

OUTCOME = "re78"


def _design(df: pd.DataFrame) -> np.ndarray:
    X = df[COVARIATES].astype(float).copy()
    X["age2"] = X["age"] ** 2
    X["educ2"] = X["educ"] ** 2
    X["u74"] = (X["re74"] == 0).astype(float)
    X["u75"] = (X["re75"] == 0).astype(float)
    return X.to_numpy()


def _propensity(df: pd.DataFrame) -> np.ndarray:
    X = StandardScaler().fit_transform(_design(df))
    m = LogisticRegression(C=1.0, max_iter=5000).fit(X, df["treat"])
    return m.predict_proba(X)[:, 1]


def common_support(df: pd.DataFrame) -> pd.DataFrame:
    p = _propensity(df)
    t = df["treat"].to_numpy() == 1
    lo, hi = p[t].min(), p[t].max()
    keep = t | ((p >= lo) & (p <= hi))
    return df.loc[keep].reset_index(drop=True)


def att_estimates(df: pd.DataFrame) -> dict:
    t = df["treat"].to_numpy() == 1
    y = df[OUTCOME].to_numpy(dtype=float)
    X = _design(df)
    p = np.clip(_propensity(df), 1e-4, 1 - 1e-4)

    mu0 = LinearRegression().fit(X[~t], y[~t]).predict(X)        # outcome model for "no program"
    reg = float(np.mean(y[t] - mu0[t]))

    w = p[~t] / (1 - p[~t])                                         # odds weights on controls
    ipw = float(y[t].mean() - np.sum(w * y[~t]) / w.sum())

    resid_c = y[~t] - mu0[~t]
    dr = float(np.mean(y[t] - mu0[t]) - np.sum(w * resid_c) / w.sum())
    return {"regression_adjustment": reg, "ipw": ipw, "doubly_robust": dr,
            "max_control_weight_share": float(w.max() / w.sum())}


def bootstrap(df: pd.DataFrame, n_boot: int = 500, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    tr = df[df["treat"] == 1].reset_index(drop=True)
    co = df[df["treat"] == 0].reset_index(drop=True)
    draws = {k: [] for k in ("regression_adjustment", "ipw", "doubly_robust")}
    for _ in range(n_boot):
        b = pd.concat([tr.iloc[rng.integers(0, len(tr), len(tr))],
                       co.iloc[rng.integers(0, len(co), len(co))]], ignore_index=True)
        est = att_estimates(b)
        for k in draws:
            draws[k].append(est[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


def run(obs: pd.DataFrame, truth: float) -> dict:
    cs = common_support(obs)
    est = att_estimates(cs)
    ci = bootstrap(cs)
    out = {"common_support": {"treated": int(cs["treat"].sum()),
                              "controls_kept": int((cs["treat"] == 0).sum()),
                              "controls_total": int((obs["treat"] == 0).sum())},
           "max_control_weight_share": round(est["max_control_weight_share"], 4)}
    for k in ("regression_adjustment", "ipw", "doubly_robust"):
        out[k] = {"estimate": round(est[k], 2), "error_vs_truth": round(est[k] - truth, 2),
                  "ci95": [round(ci[k][0], 2), round(ci[k][1], 2)],
                  "ci_covers_truth": bool(ci[k][0] <= truth <= ci[k][1])}
    return out


if __name__ == "__main__":
    import json
    from data_prep import build_observational, load_data, true_experimental_ate
    nsw, cps = load_data()
    truth = true_experimental_ate(nsw)
    print(json.dumps(run(build_observational(nsw, cps), truth), indent=2))
