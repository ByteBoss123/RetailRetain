"""
psm.py — propensity score estimation, nearest-neighbor matching with a
caliper, and covariate balance diagnostics.

The point of this module is to answer honestly: does matching on
observed covariates recover something close to the true experimental
effect, or does it just look plausible while remaining biased on
unobserved confounders? Balance diagnostics are reported either way.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from data_prep import COVARIATES


def estimate_propensity(df: pd.DataFrame) -> np.ndarray:
    from sklearn.preprocessing import StandardScaler

    X = df[COVARIATES].values
    X_scaled = StandardScaler().fit_transform(X)
    y = df["treat"].values
    model = LogisticRegression(max_iter=2000)
    model.fit(X_scaled, y)
    return model.predict_proba(X_scaled)[:, 1]


def standardized_mean_diff(x_treat, x_control) -> float:
    pooled_sd = np.sqrt((x_treat.var(ddof=1) + x_control.var(ddof=1)) / 2)
    if pooled_sd == 0:
        return 0.0
    return float((x_treat.mean() - x_control.mean()) / pooled_sd)


def balance_table(df: pd.DataFrame, matched_control_idx=None) -> pd.DataFrame:
    """
    Standardized mean difference (SMD) for each covariate, treated vs.
    control. |SMD| < 0.1 is the conventional "well balanced" threshold.
    If matched_control_idx is given, computes balance on the matched
    sample instead of the full sample.
    """
    treated = df[df["treat"] == 1]
    if matched_control_idx is not None:
        control = df.iloc[matched_control_idx]
    else:
        control = df[df["treat"] == 0]

    rows = []
    for cov in COVARIATES:
        smd = standardized_mean_diff(treated[cov].values, control[cov].values)
        rows.append({"covariate": cov, "smd": smd, "balanced": abs(smd) < 0.1})
    return pd.DataFrame(rows)


def nearest_neighbor_match(df: pd.DataFrame, propensity: np.ndarray, caliper: float = 0.05):
    """
    1:1 nearest-neighbor matching on the propensity score, with
    replacement, within a caliper (max allowed propensity-score
    distance). Returns the ATT, the matched control row indices used,
    and the number of treated units dropped for lack of a close match.
    """
    df = df.reset_index(drop=True).copy()
    df["_pscore"] = propensity

    treated_idx = df.index[df["treat"] == 1].to_numpy()
    control_idx = df.index[df["treat"] == 0].to_numpy()

    control_pscores = df.loc[control_idx, "_pscore"].values.reshape(-1, 1)
    nn = NearestNeighbors(n_neighbors=1).fit(control_pscores)

    treated_pscores = df.loc[treated_idx, "_pscore"].values.reshape(-1, 1)
    distances, neighbor_pos = nn.kneighbors(treated_pscores)

    matched_control_idx = []
    matched_treated_idx = []
    dropped = 0
    for t_idx, dist, pos in zip(treated_idx, distances.ravel(), neighbor_pos.ravel()):
        if dist <= caliper:
            matched_control_idx.append(control_idx[pos])
            matched_treated_idx.append(t_idx)
        else:
            dropped += 1

    matched_treated_outcome = df.loc[matched_treated_idx, "re78"].values
    matched_control_outcome = df.loc[matched_control_idx, "re78"].values
    att = float(matched_treated_outcome.mean() - matched_control_outcome.mean())

    return {
        "att": att,
        "matched_control_idx": matched_control_idx,
        "matched_treated_idx": matched_treated_idx,
        "n_dropped": dropped,
        "n_matched": len(matched_treated_idx),
    }


def bootstrap_ci(df: pd.DataFrame, caliper: float = 0.05, n_boot: int = 500, seed: int = 42):
    """Bootstrap CI for the matched ATT by resampling treated units with replacement."""
    rng = np.random.default_rng(seed)
    treated_df = df[df["treat"] == 1].reset_index(drop=True)
    control_df = df[df["treat"] == 0].reset_index(drop=True)
    n_treated = len(treated_df)

    boot_atts = []
    for _ in range(n_boot):
        sample_idx = rng.integers(0, n_treated, size=n_treated)
        boot_treated = treated_df.iloc[sample_idx].reset_index(drop=True)
        boot_df = pd.concat([boot_treated, control_df], ignore_index=True)
        pscore = estimate_propensity(boot_df)
        result = nearest_neighbor_match(boot_df, pscore, caliper=caliper)
        if result["n_matched"] > 0:
            boot_atts.append(result["att"])

    boot_atts = np.array(boot_atts)
    return {
        "mean": float(boot_atts.mean()),
        "ci_lower": float(np.percentile(boot_atts, 2.5)),
        "ci_upper": float(np.percentile(boot_atts, 97.5)),
        "n_valid_boots": len(boot_atts),
    }
