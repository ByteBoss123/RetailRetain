"""
data_prep.py — load the real NSW experimental data and CPS observational
comparison group (Dehejia & Wahba's re-sample of LaLonde 1986), and
construct the two analysis datasets:

  benchmark:    NSW treated vs. NSW's own randomized control.
                This is the REAL experimental effect -- ground truth,
                because random assignment means no confounding.

  observational: NSW treated vs. CPS as the "control" group.
                This mimics what an analyst would do without access to
                a randomized control: compare a treated group to some
                available comparison population. CPS is NOT randomized
                against the treated group, so this comparison is
                confounded by design -- exactly the situation PSM/DiD
                exist to address.
"""

import pandas as pd
from causaldata import nsw_mixtape, cps_mixtape

COVARIATES = ["age", "educ", "black", "hisp", "marr", "nodegree", "re74", "re75"]


def load_data():
    nsw = nsw_mixtape.load_pandas().data
    cps = cps_mixtape.load_pandas().data
    return nsw, cps


def build_benchmark(nsw: pd.DataFrame) -> pd.DataFrame:
    """The real experimental comparison: randomized treat vs. randomized control."""
    return nsw.copy()


def build_observational(nsw: pd.DataFrame, cps: pd.DataFrame) -> pd.DataFrame:
    """The confounded comparison an analyst without an RCT would actually make."""
    treated = nsw[nsw["treat"] == 1].copy()
    obs = pd.concat([treated, cps.copy()], ignore_index=True)
    return obs


def true_experimental_ate(nsw: pd.DataFrame) -> float:
    treated = nsw[nsw["treat"] == 1]["re78"]
    control = nsw[nsw["treat"] == 0]["re78"]
    return float(treated.mean() - control.mean())


def naive_ate(obs: pd.DataFrame) -> float:
    treated = obs[obs["treat"] == 1]["re78"]
    control = obs[obs["treat"] == 0]["re78"]
    return float(treated.mean() - control.mean())


if __name__ == "__main__":
    nsw, cps = load_data()
    bench = build_benchmark(nsw)
    obs = build_observational(nsw, cps)

    print(f"NSW (experimental): {bench.shape[0]} subjects "
          f"({(bench['treat']==1).sum()} treated, {(bench['treat']==0).sum()} randomized control)")
    print(f"CPS (observational pool): {cps.shape[0]} subjects, all untreated")
    print(f"Observational comparison set: {obs.shape[0]} subjects "
          f"({(obs['treat']==1).sum()} treated, {(obs['treat']==0).sum()} CPS 'controls')")
    print()
    print(f"TRUE experimental ATE:  ${true_experimental_ate(bench):,.2f}")
    print(f"NAIVE observational ATE: ${naive_ate(obs):,.2f}")
    print(f"Naive bias:             ${naive_ate(obs) - true_experimental_ate(bench):,.2f}")
