# CausalBench — Does Propensity Score Matching Actually Recover a Real Causal Effect?

## Important note on naming
This project replaces the "RetailRetain" claim previously on my resume.
That project's causal-inference code did not exist in a verifiable form.
Rather than force a retail-churn framing onto a different dataset, this
project is honestly what it is: a validation study of causal inference
methodology (PSM and DiD) against a **real experimental benchmark**,
using a well-known real-world dataset. It demonstrates the same
technical skills the original claim was pointing at — PSM, DiD,
covariate balance diagnostics, bootstrap inference — on data where the
"right answer" is independently knowable, which is a stronger validity
check than any retail dataset could offer without its own RCT.

## The real-world problem
Companies (and researchers) constantly have to estimate the effect of an
intervention -- a marketing campaign, a training program, a policy
change -- without a randomized control group. Instead they compare
treated people to some other available population and hope statistical
adjustment (matching, regression, DiD) fixes the comparison. **The
question this project answers empirically: does that actually work, and
by how much?**

## The data (real, not synthetic)
- **NSW** (National Supported Work Demonstration): a real 1970s-80s
  U.S. job training RCT. 445 disadvantaged workers, randomly assigned
  to receive job training (185) or not (260). Dehejia & Wahba's
  widely-used re-sample of LaLonde (1986).
- **CPS** (Current Population Survey): 15,992 real individuals from the
  general population, not randomized against the NSW sample. This is
  the "convenient but confounded" comparison group an analyst without
  access to the RCT would be tempted to use.

Both accessed via the `causaldata` package (real reference datasets used
throughout the causal inference literature and teaching, not scraped or
self-collected).

## What actually happens (this run's real numbers)

| Method | Estimate | vs. true benchmark ($1,794) |
|---|---|---|
| **True experimental benchmark** (NSW alone, randomized) | **$1,794** | — |
| Naive comparison (NSW treated vs. CPS, unadjusted) | **-$8,498** | off by **-$10,292** (wrong sign) |
| Difference-in-Differences (1975→1978) | **+$3,621** | off by **+$1,827** (2x too high) |
| Propensity Score Matching (caliper=0.05, bootstrap 95% CI) | **+$1,663** [$12, $2,975] | off by only **-$131** |

**The honest finding:** the naive comparison is not just wrong, it has
the *wrong sign* — it looks like job training made people worse off,
purely because CPS's general population earns far more to begin with.
PSM gets close to the true benchmark. DiD, on this data, overshoots by
roughly 2x — a real, known limitation (the NSW population shows a
pre-treatment earnings dip, sometimes called the "Ashenfelter dip," that
breaks DiD's parallel-trends assumption even though PSM's covariate
matching handles it better here). **This project reports that DiD
underperforms PSM on this dataset rather than hiding it** — the point
is to show what each method actually does, not to make every method look
good.

## Covariate balance
Before matching, only 1 of 8 covariates was reasonably balanced between
treated and control (standardized mean difference < 0.1). After
matching, 6 of 8 were. Age and Hispanic ethnicity remained imperfectly
balanced — reported honestly rather than omitted (see
`balance_love_plot.png`).

## Method
1. Estimate propensity scores via logistic regression (scaled
   covariates: age, education, race/ethnicity, marital status, no
   high-school degree, and two years of pre-treatment earnings).
2. 1:1 nearest-neighbor matching with replacement, caliper = 0.05.
3. Bootstrap the matching procedure (200 resamples, re-estimating
   propensity and re-matching each time, not just resampling the final
   estimate) for a 95% CI on the ATT.
4. Separately, compute a naive DiD estimate and a pre-trend check using
   the two available pre-treatment earnings years.

## Limitations (stated up front)
- Single dataset, single specification. Sensitive to which covariates
  go into the propensity model — this is a documented property of PSM
  in this literature, not unique to this implementation.
- Matching used a fixed caliper (0.05); different calipers/matching
  ratios shift the estimate somewhat (not swept here).
- DiD's parallel-trends assumption is checked (see pre-trend gap) but
  not formally tested; the pre-trend gap here (-$198) is small relative
  to the post-period changes, yet DiD still overshoots substantially —
  a reminder that a small pre-trend gap doesn't guarantee DiD validity.
- This replicates a known result in the applied econometrics
  literature (Dehejia & Wahba, 1999/2002); it is a methodology
  demonstration, not a novel empirical finding.

## Running it
```bash
pip install -r requirements.txt
python run_all.py        # well under a minute on CPU
python -m pytest tests/  # 8 sanity checks
```
