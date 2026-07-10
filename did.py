"""
did.py — difference-in-differences estimate using the two pre-treatment
earnings years (1974, 1975) and the post-treatment year (1978), plus a
pre-trend check using the two pre-treatment years against each other.
"""


def parallel_trends_check(obs) -> dict:
    treated = obs[obs["treat"] == 1]
    control = obs[obs["treat"] == 0]

    pre_trend_treated = float(treated["re75"].mean() - treated["re74"].mean())
    pre_trend_control = float(control["re75"].mean() - control["re74"].mean())

    return {
        "pre_trend_treated": pre_trend_treated,
        "pre_trend_control": pre_trend_control,
        "pre_trend_gap": pre_trend_treated - pre_trend_control,
    }


def did_estimate(obs) -> dict:
    treated = obs[obs["treat"] == 1]
    control = obs[obs["treat"] == 0]

    change_treated = float(treated["re78"].mean() - treated["re75"].mean())
    change_control = float(control["re78"].mean() - control["re75"].mean())

    return {
        "change_treated": change_treated,
        "change_control": change_control,
        "did": change_treated - change_control,
    }
