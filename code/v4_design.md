# v4 design: tuning the honesty fraction in causal forests

Status: **proposal for review** (2026-11-27). Builds on the v4 pilot (`causal_tree_sim_v4_pilot/`)
and the literature check (`v4_literature_check.md`).

## 1. What the pilot established (and what it did not)

The pilot used grf causal forests, n = 1,000, 3 shapes × 5 SNR levels × p ∈ {2, 10}, and 100 replicates.

- **The MSE-optimal `honesty.fraction` ranges from 0.2 to 0.9.** It is below 0.5 at low SNR with p = 2
  (up to −32% MSE vs the default 0.5) and 0.7–0.9 with 8 noise covariates (up to −22%).
- **grf's tuner rarely leaves 0.5** (median chosen 0.501), and its search range of 0.5–0.8 excludes
  the low-SNR optimum.
- **The fraction controls coverage of τ(x).** At the default 0.5, coverage is 68–95% with noise
  covariates, and 0.8–0.9 is needed for 95%. The MSE-optimal small fractions under-cover in low dimension.
- **A naive OOB R-loss argmin** points in the right direction but is noisy (correlation with the oracle
  0.43 / 0.04), and it costs MSE where 0.5 is already near-optimal.

**Open questions:**
- Do these patterns survive larger n, more covariates, observational data and other leaf sizes?
- *Why* does coverage fail (bias vs. under-estimated variance)?
- Can a better rule pick the fraction, and is inference valid after it does?

## 2. Research questions

| | question | answered by |
|---|---|---|
| RQ1 | How does the MSE-optimal honesty fraction depend on SNR, dimension, n and effect shape? | Block A |
| RQ2 | How does the fraction affect pointwise coverage, interval width, ATE inference and heterogeneity detection, and **why** (bias vs variance)? | Blocks A–C, probe points |
| RQ3 | Can a data-driven rule choose the fraction (for accuracy, and separately for inference) better than the default 0.5 and grf's tuner? | selectors in every block |
| RQ4 | Are the findings robust to confounding, correlated covariates and forest hyperparameters (`min.node.size`), including adaptive forests with a tuned leaf size (the Hou & Fernández-Loría comparison)? | Blocks B, C |

## 3. Data-generating processes

**Base (as v3 and the pilot).**
- Y = m(X) + W·τ(X) + ε, ε ~ N(0, 1), τ = δ·g(X), so SNR = δ².
- X ~ U(0,1)^p, and τ depends only on X1 (and X2).
- Shapes g: **threshold** (tree-shaped), **linear**, **smooth interaction** (Wager & Athey 2018), each
  standardised to mean 0 and variance 1.
- Randomized: W ~ Bernoulli(0.5), with W.hat = 0.5 supplied to grf.

**Observational (Block B).**
- m(X) = X1 + X2 + 2·X3 and e(X) = 0.2 + 0.6·X3, so X3 confounds (overlap 0.2–0.8) but does not
  modify τ.
- grf estimates both W.hat and Y.hat (out-of-bag regression forests).
- Optionally correlated covariates: a Gaussian copula with correlation 0.5^|j−k|, mapped back to U(0,1)
  margins, so τ and the SNR are unchanged.

## 4. Study blocks

| block | factors | cells | reps | purpose |
|---|---|---|---|---|
| **A core** (randomized, default grf) | 3 shapes × SNR {0.0625, 0.25, 1, 9} × p {2, 10, 30} × n {1,000, 4,000} | 72 | 100 | RQ1–RQ3 |
| **B observational** | 3 shapes × SNR {0.25, 1} × covariates {independent, correlated} × p = 10, n = 2,000 | 12 | 100 | RQ4: confounding, correlation |
| **C leaf size** | 3 shapes × SNR {0.25, 1} × `min.node.size` {1, 5, 20, 50} × p = 10, n = 1,000 | 24 | 100 | RQ4: is the coverage effect really leaf size? adaptive vs honest at matched leaf size |

All other grf settings are default: 2,000 trees, `sample.fraction` 0.5, `mtry` default,
`honesty.prune.leaves` TRUE.

**Lean option:** drop p = 30 at n = 4,000 from Block A (60 cells instead of 72).

## 5. Fits per replicate (same data, same forest seed, shared nuisance estimates)

| method | description |
|---|---|
| `honest_f0.1` … `honest_f0.9` | fixed `honesty.fraction` |
| `adaptive` | `honesty = FALSE` |
| `grf_tuned` | grf tuner over `honesty.fraction` and `honesty.prune.leaves` (range 0.5–0.8) |

**Selectors**, computed inside the replicate from per-observation OOB R-loss contributions, so no
extra forests are needed:

| selector | rule | goal |
|---|---|---|
| `sel_argmin` | smallest OOB R-loss over 0.1–0.9 (as in the pilot) | accuracy |
| `sel_smooth` | argmin of a quadratic fit of R-loss vs fraction | accuracy, less noise |
| `sel_1se_default` | the fraction closest to 0.5 whose R-loss is within 1 SE of the minimum (SE of the paired per-observation difference) | accuracy; avoid moving from 0.5 without evidence |
| `sel_1se_large` | the **largest** fraction within 1 SE of the minimum | inference: buy coverage at a statistically negligible MSE cost |
| `sel_grfrange` | `sel_argmin` restricted to 0.5–0.8 | separate the effect of the range from the effect of the tuner |
| `oracle` | lowest test MSE (aggregation only) | benchmark |

Cross-fitted (K-fold) R-loss is deferred: OOB predictions are already out-of-sample for each tree,
and K-fold refits would multiply the cost by K.

## 6. Measures

| measure | on | for |
|---|---|---|
| CATE MSE; approximation not separable for forests → MSE only | 2,000 random test points | RQ1, RQ3 |
| coverage and width of grf's 95% intervals for τ(x) | same test points | RQ2 |
| **probe points:** bias, Monte-Carlo SD and mean estimated SE of τ̂(x) at 100 **fixed** points per cell (same points in every replicate); fits 0.2 / 0.5 / 0.8 / adaptive | 100 fixed points | RQ2 mechanism: coverage fails because of bias (bias/SE large) or because of SE under-estimation (SD/SE > 1)? |
| ATE: `average_treatment_effect()` (AIPW) estimate, SE, coverage | sample | RQ2: is the effect local only? |
| heterogeneity detection: `test_calibration()` differential-prediction coefficient and p-value | sample | RQ2: power vs fraction |
| chosen fraction (tuner, selectors) and fit time | — | RQ3 |

## 7. Compute budget (from pilot timings)

The pilot took about 27 s per replicate at p = 2 and about 49 s at p = 10, for all 11 forests at
n = 1,000. Assumed: about 90 s at p = 30, ×5 at n = 4,000, +10% for probe points, ATE and
calibration, and ×2.2 at n = 2,000.

| block | CPU-hours (approx.) |
|---|---|
| A full / lean | ≈ 330 / ≈ 190 |
| B | ≈ 45 |
| C | ≈ 35 (larger leaves are faster; `min.node.size` 1 is slower) |
| **total** | **≈ 410 (full) / ≈ 270 (lean)** |

As before: one array task = one cell × 10 replicates, at most 100 tasks at once, so a few hours of
wall time. Phase 1 below measures the real time per task before the full submission.

## 8. Phases

1. **Code** (R, same layout as the pilot): `config` with the block definitions, simulation, aggregation,
   `--test` mode. Analysis in Python locally (no R needed here).
2. **Timing run:** 1 task per block, especially n = 4,000 / p = 30, to set time limits.
3. **Full run** on Fir, Blocks A → C → B.
4. **Analysis:** figures planned below, then a findings write-up; decide on the paper.

## 9. Planned figures

| fig | content |
|---|---|
| F1 | MSE ratio vs fraction (as the pilot figure), panels by p × n, lines by SNR |
| F2 | MSE-optimal fraction as a function of SNR, by p and n (the "map" of where 0.5 is wrong) |
| F3 | coverage and width vs fraction, panels by p × n |
| F4 | mechanism: bias/SE and SD/SE at the probe points vs fraction |
| F5 | selectors and grf tuner: MSE relative to the default and to the oracle; chosen-fraction distributions |
| F6 | coverage after selection (`sel_1se_large` vs `sel_argmin` vs default) |
| F7 | robustness: Blocks B and C (confounding, correlation, leaf size; adaptive with tuned leaf size) |
| F8 | ATE coverage and heterogeneity-test power vs fraction |

## 10. What would make this a paper

- **Expected:** "the default and grf's tuner leave accuracy and coverage on the table" (F1–F3, F5),
  with a mechanism (F4).
- **Needed:** at least one selector that reliably beats the default, and a clear rule for inference
  (e.g. use a larger fraction for intervals than for point prediction).
- **If no selector works,** the paper becomes a cautionary simulation study plus the coverage finding.
  That is still publishable in a simulation-focused journal, but weaker.
- **Not covered here:** a real-data illustration (ACIC 2016 semi-synthetic data or a public RCT), to
  add after the main results.
