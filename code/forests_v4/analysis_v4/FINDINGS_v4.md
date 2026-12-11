# v4 findings: tuning the honesty fraction in grf causal forests

**Study:** grf causal forests (2,000 trees) in 108 scenario cells, with 100 replicates each, about 390 CPU-hours.

| block | what varies | cells |
|---|---|---|
| A (core, randomized) | 3 effect shapes × SNR {0.0625, 0.25, 1, 9} × p {2, 10, 30} × n {1,000, 4,000} | 72 |
| B (observational) | confounder X3, estimated propensity, independent or correlated covariates; p = 10, n = 2,000 | 12 |
| C (leaf size) | `min.node.size` {1, 5, 20, 50}; p = 10, n = 1,000 | 24 |

Each replicate fits:
- 9 fixed honesty fractions, 0.1 to 0.9 (the share of each subsample used for **splitting**)
- an adaptive forest (`honesty = FALSE`)
- grf's tuner
- five data-driven selectors built from the out-of-bag R-loss

Design: `../../v4_design.md`. Figures: `figures/`. Tables: `tables_v4.md` and `tables/`.

**Checks.** All cells have 100 replicates and no missing values. Block C at `min.node.size` 5 reproduces the matching
block A cells exactly, because they use the same data seeds and forest seeds.

---

## Headline

1. **grf's default honesty fraction of 0.5 is usually not MSE-optimal.**
   - Some other fixed fraction beats it significantly in **60 of 72** core cells.
   - Median MSE reduction: 8%. Up to 63%.
   - Which direction depends mainly on **dimension and sample size**:
     - no irrelevant covariates → spend *less* on splitting (0.1–0.4)
     - many irrelevant covariates and small n → spend *more* (0.7–0.9)
2. **grf's built-in tuner cannot reach the low-fraction optimum.** Its search range is 0.5–0.8. At p = 2 it
   stays near 0.50 (mean chosen 0.51) and gains nothing (median MSE ratio 1.00).
3. **A cheap, safe selector exists.** The "1-SE rule toward 0.5" chooses among the 9 fixed-fraction forests using their
   OOB R-loss.
   - Beats 0.5 significantly in 43/72 cells; worse in 11/72.
   - Never more than **2.3%** worse.
   - Gains up to 45% (median 23% at p = 2, n = 4,000).
   - It captures about half the gain available from the best fixed fraction.
4. **Under-coverage of τ(x) intervals is a bias problem, and the fraction controls it.**
   - At the default 0.5, coverage of nominal 95% intervals has median 89% and falls to **48%** with 28 noise
     covariates. It is below 90% in 37 of 72 cells.
   - At fixed probe points, |bias|/SE is large (up to 1.2 at 0.5; 2.7 at 0.2). grf's SE is *not* too small: the
     Monte-Carlo SD is ≤ the SE.
   - Larger fractions cut the bias. Choosing "the largest fraction within 1 SE" gives median coverage 94% (min 87%).
5. **Fixed tuning parameters set honest vs adaptive, not just honesty itself.**
   - With grf's default leaves, adaptive forests have 3.2× the MSE of the default honest forest (median).
   - Their intervals cover ~100% only because they are ~4× wider: grf's variance estimate is conservative without
     honesty.
   - With large leaves (`min.node.size` 50) at low SNR, adaptive forests have the **lowest MSE of any fit**. This
     matches Hou & Fernández-Loría (2025).

**Answer to the project question.** In forests, honesty is a continuous dial, not on/off. The best setting depends on
how hard it is to find the right splits (irrelevant covariates relative to n) vs how noisy leaf estimates are.
For **inference**, more data for splitting is better, and the default under-covers. For **prediction**, the default is
wrong in both directions, depending on p and n.

---

## RQ1. Where is 0.5 wrong? (F1, F2, T1)

| setting | MSE-optimal fraction | MSE vs 0.5 (median, range) |
|---|---|---|
| p = 2, n = 1,000 | 0.2–0.4 (0.6–0.9 at SNR 9) | −6% (−34% to 0%) |
| p = 2, n = 4,000 | **0.1–0.3** | **−36%** (−63% to 0%) |
| p = 10, n = 1,000 | **0.7–0.9** | −6% (−21% to −2%) |
| p = 10, n = 4,000 | ≈ 0.5 | 0% (the default is fine) |
| p = 30, n = 1,000 | **0.8–0.9** | −13% (−35% to −4%) |
| p = 30, n = 4,000 | 0.6–0.9 | −5% (−26% to 0%) |

**What drives the optimum.**
- **Irrelevant covariates.** With p = 2, every split is on a relevant covariate, so leaf-estimation noise dominates.
  Moving data to estimation (a small fraction) pays off, more so at low SNR and large n.
- **Sample size.** With 8–28 noise covariates, splits on noise are the main error, so more data for splitting pays.
  This need shrinks as n grows: at p = 10 the optimum returns to 0.5 at n = 4,000.
- **SNR** is a secondary factor. It mainly shifts the optimum at p = 2: lower SNR → smaller fraction.
- **Exception:** a tree-shaped threshold effect at SNR 9 prefers 0.9 even at p = 2 (n = 1,000), because locating the
  jump precisely matters most there.
- **Grid edges:** 18 of 72 optima are at 0.1 or 0.9, so the true optimum may lie outside the grid.

## RQ2. Coverage, intervals, ATE, heterogeneity test (F3, F3b, F4, F8, T3, T6)

**Coverage rises with the fraction in every setting.**

| fraction | median coverage over cells | range |
|---|---|---|
| 0.5 | 0.89 | 0.48–0.98 |
| 0.9 | 0.98 | 0.92–1.00 |

The default is worst with many noise covariates and small n (p = 30, n = 1,000: 0.48–0.93).

- **Mechanism (F4, T3).** At 100 fixed probe points:
  - Mean |bias|/SE falls steeply with the fraction: 2.0 → 0.82 → 0.39 at fractions 0.2 / 0.5 / 0.8, for p = 10,
    n = 1,000.
  - Monte-Carlo SD / mean SE stays ≤ 1 (0.97 / 0.88 / 0.66).
  - So grf's variance estimate is accurate or conservative. Intervals miss because the forest is *biased* when too
    little data goes into choosing splits.
- **Width trade-off (F3b).** Larger fractions widen intervals: mean width is 0.61 at 0.5 and 1.15 at 0.9. At
  p = 2 that also costs MSE (+33% at 0.9).
- **The MSE-optimal fraction is not the coverage-optimal fraction.** At the MSE-optimal fraction, 26/72 cells still
  cover below 90%.
- **ATE (T6).** In randomized designs with known propensity 0.5, grf's AIPW ATE does not depend on τ̂ at all: the τ̂
  terms cancel exactly. So the fraction cannot matter there, and ATE coverage is 95% for every fit. In the
  observational block, ATE coverage is 93% for every fraction. **The fraction is a CATE question, not an ATE question.**
- **Heterogeneity test (F8).** `test_calibration()` has power ≈ 1 for SNR ≥ 0.25. At SNR 0.0625:
  - with noise covariates, small fractions lose power (p = 30, n = 1,000: 0.13 at 0.1 vs 0.39 at 0.5 vs 0.43 at 0.9)
  - at p = 2, small fractions gain a little (0.79 at 0.1 vs 0.74 at 0.5)

## RQ3. Can the fraction be chosen from the data? (F5, F5b, F6, T2)

Results in block A (72 cells). "Gain" is the mean MSE reduction vs 0.5.

| rule | median MSE vs 0.5 | better / worse (of 72) | worst cell | mean gain | median coverage |
|---|---|---|---|---|---|
| grf tuner (0.5–0.8) | 0.988 | 33 / 16 | +2.9% | 4.0% | 0.92 |
| R-loss argmin | 0.948 | 43 / 18 | +11.7% | 9.0% | 0.90 |
| R-loss quadratic fit | 0.952 | 45 / 15 | +16.3% | 8.0% | 0.89 |
| **1-SE rule, toward 0.5** | 0.973 | 43 / **11** | **+2.3%** | 6.7% | 0.89 |
| **1-SE rule, largest fraction** | 0.958 | 41 / 26 | +22.3% | 4.8% | **0.94** |
| best fixed fraction (needs the truth) | 0.919 | 60 / 0 | 0% | 13.7% | 0.91 |
| oracle per replicate (needs the truth) | 0.876 | 72 / 0 | — | 16.8% | 0.92 |

- **Every R-loss rule moves in the right direction (F5b).** Correlation of the mean chosen fraction with the
  MSE-optimal fraction across cells: 0.96 for argmin and 0.93 for the 1-SE rule. The loss comes from replicate-level
  noise, not from a wrong direction.
- **The argmin rules win big where gains are big:** median −30% at p = 2, n = 4,000. But they lose up to 12–16% at
  p = 2, n = 1,000, where 0.5 is already near-optimal.
- **The 1-SE rule toward 0.5 is the safe choice for point estimates.** It moves only when the data say so, and it
  costs at most 2.3% anywhere. It needs the 9 fits (about 1.2× the time of one grf-tuned forest, T7) and no
  extra cross-fitting.
- **The 1-SE rule with the largest fraction is the choice for intervals.** Median coverage 94%, min 87%. It costs MSE
  at p = 2, n = 1,000 (+15%), so use it for intervals, not points.
- **Practical recipe: decouple points and intervals.** Report τ̂(x) from the 1-SE-toward-0.5 forest. Report
  intervals from the largest-fraction-within-1-SE forest, or simply from fraction ≥ 0.8.
- **Coverage after selection is not adjusted** for the selection step (F6). It nonetheless tracks the coverage of
  the chosen fixed fraction.

## RQ4. Robustness (F7, F7b, T4, T5)

- **Observational data (block B).** With p = 10 and n = 2,000, the optimum is mostly 0.6 (0.7–0.9 at SNR 0.25 with independent covariates) and gains are small
  (best fixed: median −2%; up to −17% for smooth interaction at SNR 0.25).
  - The selectors are roughly neutral (1-SE toward 0.5: median 1.00, 2 better / 2 worse of 12). The quadratic-fit
    selector does best here (10/12 better, none worse).
  - Correlated covariates change little.
  - Default coverage is 80–95% (lowest for smooth interaction); the largest-fraction 1-SE rule gives 88–98%.
- **Leaf size (block C).** At p = 10, n = 1,000, mean over shapes:

  | `min.node.size` | 1 | 5 | 20 | 50 |
  |---|---|---|---|---|
  | adaptive MSE, SNR 0.25 | 0.178 | 0.119 | 0.060 | **0.037** |
  | best honest, SNR 0.25 | — | — | **0.043** (fraction 0.9) | — |
  | adaptive MSE, SNR 1 | 0.202 | 0.135 | 0.066 | 0.066 |
  | best honest, SNR 1 | — | — | **0.055** (fraction 0.9) | — |

  - So **adaptive forests with large leaves beat every honest forest at low SNR** (0.037 vs 0.043), but not at
    SNR 1.
  - Their coverage at `min.node.size` 50 is 98% / 91%, with width about 1.0 (vs 2.9 at the default leaf size).
  - The default honest forest (fraction 0.5) degrades sharply with large leaves: coverage 0.54 / 0.36 at
    `min.node.size` 50. Larger fractions repair most of this.
  - The "honest vs adaptive" verdict therefore depends on leaf size. Comparisons at grf defaults overstate honesty's
    advantage.

---

## Caveats

- **Grid.** The grid is 0.1–0.9 in steps of 0.1. 18 optima sit on an edge.
- **Selector design.** OOB (not cross-fitted) R-loss, with nuisance estimates shared across fits. Intervals after
  selection have no selection adjustment.
- **Not varied:** `sample.fraction` (0.5), `mtry` (default), and the number of trees. `min.node.size` only in block C.
- **Design coverage.** One (p, n) for blocks B and C. Three effect shapes (step, linear, smooth interaction);
  τ depends on X1 (and X2) only. All noise is Gaussian.
- **No real-data illustration yet.**

## Is it a paper?

**Stronger than v1–v3.** The binary honest-vs-adaptive question is already covered (Hou & Fernández-Loría 2025).
v4 adds four things, and to our knowledge none is in the literature:
1. a map of where grf's default fraction and tuning range are wrong
2. a mechanism for interval under-coverage (bias, not variance)
3. a cheap selector with a worst-case loss of 2.3%
4. a decoupled points / intervals recommendation

**To be competitive, add:**
1. a real or semi-synthetic data illustration (e.g. ACIC 2016)
2. a finer grid (0.05–0.95) and one more n, to pin the "noise covariates vs n" boundary
3. a cross-fitted selector check
4. ideally, a heuristic or theory for why the optimum scales with (p − relevant)/n

**Likely venues:**
- a simulation- or computation-focused statistics journal, or *Journal of Causal Inference* / *Observational
  Studies* with the data example
- as a course project it is already complete

## Figure guide (for slides)

| fig | use it to show |
|---|---|
| F1 `fig01_mse_vs_fraction` | the main result: MSE vs fraction bends opposite ways at p = 2 and p ≥ 10 |
| F2 `fig02_best_fraction_map` | one-glance map of where 0.5 is wrong (blue = less splitting data, red = more) |
| F3 `fig03_coverage_vs_fraction` | coverage rises with the fraction; the default under-covers with noise covariates |
| F4 `fig04_bias_variance_mechanism` | why: bias, not under-estimated SE |
| F5 `fig05_selectors_mse` | selectors vs grf tuner vs default; the 1-SE rule is safe |
| F5b `fig05b_chosen_vs_best_fraction` | selectors move toward the optimum; grf's tuner is stuck at ≥ 0.5 |
| F6 `fig06_coverage_after_selection` | the "largest fraction within 1 SE" rule for intervals |
| F7 `fig07_leaf_size` | adaptive with large leaves competes: the honest-vs-adaptive verdict depends on leaf size |
| F7b `fig07b_observational_selectors` | observational robustness: small gains, selectors neutral |
| F8 `fig08_calibration_power_vs_fraction` | heterogeneity-test power only matters at very low SNR |
| F3b `fig03b_width_vs_fraction` | (appendix) the price of coverage: wider intervals |
