# CausalBench: Can You Trust a Program Evaluation Without a Control Group?

**The problem.** A company launches a program (training, a retention offer, a loyalty perk) to everyone who
signs up, with no randomized control group. Months later, leadership asks: did it work, and by how much?
The analyst has to compare participants with non-participants who differ in many ways. Which methods give an
answer close to the truth, and which give a confident wrong answer?

**How this answers it.** Use a real program whose true effect is known. The NSW job-training program was a
randomized experiment, so its effect on 1978 earnings is measured cleanly: **$1,794**. Replace its randomized
control group with 15,992 non-participants from the Current Population Survey (CPS). That recreates the
analyst's situation, and every method can be scored against the known answer (LaLonde 1986; Dehejia & Wahba 1999).

**Data:** `causaldata` package (`nsw_mixtape`, `cps_mixtape`): 445 NSW participants (185 treated) and
15,992 CPS adults. **Stack:** Python, pandas, scikit-learn, matplotlib, pytest.

## Results (`results/results.json`, `results/sensitivity.csv`)

| Method | Estimate | Error vs truth | 95% CI covers truth? |
|---|---|---|---|
| **Randomized experiment (truth)** | **$1,794** | | |
| Naive comparison, participants vs CPS | -$8,498 | -$10,292, **wrong sign** | |
| Difference-in-differences, 1975 to 1978 | $3,621 | +$1,827 (about 2x) | |
| Propensity score matching (main spec) | $1,839 (CI -$88 to $2,981) | +$45 | Yes, but also covers $0 |
| Regression adjustment | $1,548 (CI $347 to $2,787) | -$246 | Yes |
| Inverse probability weighting | $1,295 (CI $51 to $2,585) | -$500 | Yes |
| **Doubly robust** | **$1,639 (CI $334 to $2,907)** | **-$156** | **Yes, and excludes $0** |

![method comparison](results/method_comparison.png)

**What this shows:**
- **The naive comparison is dangerous.** It says the program cost participants $8,498 in earnings, the wrong
  sign. Participants were much poorer than the general population before the program.
- **Difference-in-differences doubles the effect.** Participants' earnings dipped right before they joined,
  which breaks the parallel-trends assumption.
- **Matching got lucky.** Its $45 error looks best, but across 20 reasonable versions of the same analysis
  (table below) it ranges from **$376 to $2,194**, and its main interval includes zero.
- **Doubly robust is the most dependable here.** It combines an outcome model with propensity weights, is
  correct if either model is right, lands within $156 of the truth, and is the only adjusted estimate whose
  interval excludes zero.

**Matching's sensitivity to analyst choices:**

| Propensity model | Caliper 0.001 | Caliper 0.01 to 0.1 |
|---|---|---|
| 8 covariates, L2-penalized (main) | $2,194 | $1,839 |
| 8 covariates, unpenalized | $1,165 | $1,574 |
| Dehejia-Wahba terms, L2-penalized | $376 | $901 to $948 |
| Dehejia-Wahba terms, unpenalized | $1,468 | $1,232 |

**Diagnostics:** matching balanced 5 of 8 covariates (1 of 8 before), and the 185 treated units reuse 131
distinct controls. Regression, IPW and doubly robust run on the common-support sample (5,212 of 15,992 controls
fall inside the treated propensity range); no single control carries more than 1.7% of the total weight.

## A checklist for the analyst with no control group

1. Never report the raw participant vs non-participant gap. Here it had the wrong sign.
2. Check pre-program trends before using difference-in-differences.
3. Restrict to common support, then report a doubly robust estimate with its interval.
4. Rerun under several reasonable specifications and report the range, not the best-looking number.

## Run

```
pip install -r requirements.txt   # versions pinned; estimates move across scikit-learn versions
python run_all.py                 # all methods and plots, about a minute on CPU
python sensitivity.py             # the 20-version matching table
python -m pytest -q tests         # 10 tests, including a planted-effect check of the new estimators
```

## Limitations

- Bootstrap intervals refit the models in every draw. For nearest-neighbor matching with replacement, Abadie
  and Imbens (2008) show the bootstrap is not formally valid, so read the matching interval as approximate.
- One famous dataset with a known answer. It shows how methods behave when the truth is checkable; it does not
  certify any method for a different program.
- An earlier version reported a matching estimate of $1,663 with an interval excluding zero. Rerunning the same
  code with current libraries gives the numbers above, more evidence of how fragile matching is.
