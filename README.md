# CausalBench: Does Propensity Score Matching Recover a Known Causal Effect?

**Question.** Without a randomized control group, analysts compare treated people with whoever else is
available and adjust statistically. Does that adjustment get the right answer, and how much does the answer depend
on the analyst's choices?

**Why this data.** The NSW job-training program was a real randomized experiment, so its true effect is known.
Replacing its randomized controls with 15,992 people from the Current Population Survey recreates the
observational setting, and every method can be scored against the truth (LaLonde 1986; Dehejia & Wahba 1999).
Data comes from the `causaldata` package (`nsw_mixtape`, `cps_mixtape`): 445 NSW participants (185 treated).

## Results (`results/results.json`, `results/sensitivity.csv`)

| Method | Estimate (1978 earnings) | Error vs truth |
|---|---|---|
| **Randomized experiment (truth)** | **$1,794** | — |
| Naive comparison, NSW treated vs CPS | -$8,498 | -$10,292, **wrong sign** |
| Difference-in-differences, 1975 to 1978 | $3,621 | +$1,827 (about 2x) |
| Propensity score matching (main spec) | $1,839, bootstrap 95% CI -$88 to $2,981 | +$45 |

**The headline is not "PSM works."** Across 20 reasonable versions of the same analysis (two propensity
specifications, with and without regularization, five calipers), the matched estimate ranges from **$376 to
$2,194**. Every version fixes the naive estimate's wrong sign, but the main spec's $45 error is one favorable draw,
not a property of the method. Its confidence interval also includes zero.

| Propensity model | Caliper 0.001 | Caliper 0.01 to 0.1 |
|---|---|---|
| 8 covariates, L2-penalized (main) | $2,194 | $1,839 |
| 8 covariates, unpenalized | $1,165 | $1,574 |
| Dehejia-Wahba terms, L2-penalized | $376 | $901 to $948 |
| Dehejia-Wahba terms, unpenalized | $1,468 | $1,232 |

Other checks: matching balanced 5 of 8 covariates (1 of 8 before); the 185 treated units reuse 131 distinct
controls. DiD overshoots because NSW participants' earnings dipped right before the program, which breaks the
parallel-trends assumption.

![method comparison](results/method_comparison.png)

## Run

```
pip install -r requirements.txt   # versions pinned; the estimate moves across scikit-learn versions
python run_all.py                 # main analysis and plots, under a minute
python sensitivity.py             # the 20-version table
python -m pytest -q tests         # 8 tests
```

## Limitations

- The bootstrap interval resamples treated units and refits the matching. Abadie and Imbens (2008) show the
  bootstrap is not formally valid for nearest-neighbor matching with replacement, so read it as approximate.
- An earlier version of this README reported $1,663 (error -$131) with a CI excluding zero. Rerunning the same code
  with current libraries gives the numbers above; the change is itself evidence of how fragile the estimate is.
- One famous dataset. It shows how methods behave when the truth is known; it does not certify any method for a
  different problem.
