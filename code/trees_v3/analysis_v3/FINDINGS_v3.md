# Findings (v3): when does honesty help or hurt causal-tree estimation?

All numbers come from the v3 simulation (`tables_v3.md`, `tables/T01–T12.csv`); figures are in
`figures/` (PNG for slides, PDF for LaTeX). 300 datasets per scenario, n = 1,000 unless stated;
every method is fit to the same datasets, so comparisons are **paired** ("z" = paired difference / its
Monte-Carlo SE; "clear" = |z| > 2, used descriptively).

**Design.** Y = X1 + X2 + W·τ(X) + ε, X_j ~ U(0,1), W ~ Bernoulli(.5), ε ~ N(0, σ²), τ = δ·g(X), with
five standardised shapes g: two **tree-shaped** (threshold at X1 = .5; interaction of X1, X2 at .5) and
three **continuous** (smooth step tanh(10(X1 − .5)); linear in X1; the Wager & Athey (2018) smooth
interaction). Methods: adaptive (all data), honest with splitting fraction q ∈ {.1, …, .9}, no split.
Default tree: depth ≤ 3, ≥ 10 treated and controls per child, each child ≥ 10% of its parent.
v3 reproduces every v1 and v2 number exactly (same datasets), so it supersedes both.

## Bottom line

1. **H1 (accuracy) — honesty wins when the signal is weak relative to noise, adaptive wins when it is
   strong.** The crossover depends on *interaction structure*, not on whether τ is a tree: adaptive
   overtakes the best honest tree at SNR ≈ 0.34 (interaction), 0.46 (smooth interaction), 1.0 (linear),
   1.4 (smooth step), 2.3 (threshold).
2. **The best splitting fraction rises with SNR**, from q ≈ 0.1 at SNR 0.06 to q ≈ 0.4–0.7 at SNR 9,
   for every shape. q = 0.75 is never better than adaptive without noise covariates.
3. **The honest-vs-adaptive verdict depends on tree depth.** Comparing the best of q = .25/.50/.75 with
   adaptive over 20 scenarios: depth 2 → adaptive clearly better in 14, honest in 5; depth 3 → 8 vs 8;
   depth 4 → honest 14 vs 5; depth 5 → honest 15 vs 5. From depth 2 to 5, adaptive MSE grows 1.7–4.6×
   in 17 of 20 scenarios, while honest q = 0.25 changes by −38% to +31%. Much of honesty's accuracy
   benefit is robustness to over-grown trees.
4. **H2 (inference) — strongly supported for every shape.** Honest leaf intervals cover their leaf
   target at 94–96% in all 24 scenarios and all q; adaptive intervals cover 64–87% (mean 77%), and do
   not improve with n. The costs: width (+6–34% at q = .25, +34–55% at q = .50, +58–98% at q = .75) and,
   for q = .75, only ≈ 80% of the population gets an interval. **New:** when τ is continuous a valid
   interval for the *leaf average* is not a valid interval for an *individual's* τ(x) (65–90% coverage).
5. **H3 (restrictions) — supported, and the v1 conclusion largely survives continuous effects.**
   Size/balance rules cut adaptive tail errors by about 30–55% under high noise (less for honest trees,
   and hardly at all for continuous shapes at low noise); the minimum per arm does more than the minimum
   share of the parent, especially for honest trees; approximation error barely changes, so the
   approximation-bias penalty is small over the tested range (a few exceptions, below).

## H1: accuracy

### Main grid (fig01, fig02, fig05, fig06; T01, T02, T05)

| Setting (δ, σ, SNR) | Result |
|---|---|
| No heterogeneity (δ = 0) | No split best (MSE 0.002 / 0.016 at σ = .5 / 2); honest q = .25 next (0.009 / 0.123); adaptive 0.040 / 0.522 (T04, fig04). |
| Weak (0.5, 2, 0.06) | Honest clearly better for all 5 shapes; best q = 0.1, paired z −40 to −47. |
| Moderate (1.5, 2, 0.56) | Honest better for threshold, smooth step, linear (best q .25–.4, z −9 to −14); adaptive better for interaction (z 3.0); tie for smooth interaction. |
| Clean (0.5, 0.5, 1) | Ties for threshold / smooth step; honest slightly better for linear (z −2.6); adaptive better for both interaction shapes (z ≈ 7.5). |
| Strong (1.5, 0.5, 9) | Adaptive clearly better for all 5 shapes (z 8.8–10.9). |

* **MSE decomposition (fig02, T02).** MSE = approximation error (the tree's partition cannot represent τ)
  + estimation error (noisy leaf means). Small q → coarse trees → approximation error dominates
  (interaction, q = .25: 78% of MSE); large q → few observations per leaf → estimation error dominates.
  Adaptive trees have the lowest approximation error but overfitted leaf means (estimation error is
  51–80% of their MSE). For continuous shapes approximation error never reaches 0.
* **Where honest trees lose (fig05).** For tree-shaped interaction the loss concentrates at points
  beside the true boundary (σ = 2: boundary error 1.66 at q = .25 vs 0.71 adaptive, 42% of it squared
  bias from misplaced cuts). For continuous shapes errors are almost pure variance everywhere.
* **Root-split recovery (fig06, T05; tree-shaped truths only).** Adaptive ≥ honest everywhere; recovery
  rises with q (interaction, δ = 1.5, σ = 2: adaptive 94%, honest 59 / 83 / 89% at q = .25 / .5 / .75). At
  the weakest signal even adaptive finds the true root split only 61% (threshold) / 45% (interaction)
  of the time. With continuous τ there is no true split, which is why CATE MSE is the primary measure.

### Signal-to-noise grid (fig07, fig08; T06, T07)
σ = 1, δ from 0.25 to 3 (SNR 0.06–9).
* Crossover SNR for the best honest q (above it adaptive wins): interaction 0.34, smooth interaction 0.46,
  linear 1.0, smooth step 1.4, threshold 2.3. For fixed q = .25 / .50: 0.27 / 0.34 (interaction),
  0.40 / 0.39 (smooth interaction), 1.0 / 0.76 (linear), 1.2 / 1.2 (smooth step), 1.2 / 1.8 (threshold).
* Best q by SNR (T07): 0.1 at SNR 0.06 for every shape, then 0.2–0.6 at SNR 0.25–1, and 0.4–0.7 at SNR 9.
  Interaction shapes need larger q (more data to learn the partition).

### Tree depth (fig11, fig12; T10, T11)
* Adaptive estimation error rises steeply with depth (more leaves, each fit to noise on the same data);
  honest q = .25 is nearly flat in depth. Approximation error falls slowly with depth for continuous shapes
  and is flat for tree shapes (fig12).
* Best (method, depth) per scenario (T11): depth 2 in 16 of 20 scenarios; deeper trees only pay off for
  strong, clean, smooth signals (linear depth 4, smooth interaction depth 5, at SNR 9).
* Honest vs adaptive: see bottom line 3. **Report the depth: the H1 verdict is conditional on it.**

## H2: leaf-interval inference (fig03, fig04; T03, T04)

| | Adaptive | Honest .25 | Honest .50 | Honest .75 | No split |
|---|---|---|---|---|---|
| Coverage of τ_L given availability (24 scenarios) | 64–87% (mean 77%) | 94–96% | 94–96% | 94–96% | 92–97% |
| Population with an interval | 100% | 100% | 96–97% | 78–80% | 100% |
| Width vs adaptive | 1 | 1.06–1.34 | 1.34–1.55 | 1.58–1.98 | – |
| Coverage of individual τ(x), continuous shapes (δ > 0) | 59–72% | 65–79% | 75–85% | 82–90% | 5–15% |

* Adaptive undercoverage is worst with no heterogeneity (65% / 71% at σ = .5 / 2) and does not shrink
  with n (78% → 79% → 80% for n = 500 → 1,000 → 2,000); 5 noise covariates push it to 69%.
* Honest coverage of τ_L stays at nominal for every shape, n and design. Coverage of τ(x) rises with q
  (smaller leaves → τ varies less within a leaf) but availability falls (fig03).

## H3: size / balance restrictions (fig09, fig10; T08, T09)
3 × 3 grid: min treated and control per child ∈ {1, 10, 20} × min child share of parent ∈ {0, 10, 20%},
for the null and all 5 shapes at δ = 1.5, σ ∈ {.5, 2}. v1 "none" = 1/0%, "main" = 10/10%, "strict" = 20/20%.
* **Tail error (p99 of |τ̂ − τ|), change from no restriction to strict:** adaptive −32 to −55% at σ = 2
  (all shapes and the null), but only 0 to −10% for continuous shapes at σ = .5; honest q = .5: −8 to
  −34% at σ = 2 (null −52%) and about 0 for continuous shapes at σ = .5. Worst single replicate under
  the null (adaptive): 13.3 → 4.3 (main) → 2.7 (strict).
* **One factor at a time (T09):** for adaptive trees at σ = 2, a per-arm minimum of 20 alone gives
  −31 to −55% and a 20% share rule alone −30 to −51%; at the milder level (10 per arm vs 10% share) the
  per-arm rule is stronger (e.g. null −36% vs −20%). For honest q = .5 the per-arm rule is clearly
  stronger (20 per arm: −8 to −54%; 20% share: −8 to −25%).
* **Approximation penalty:** honest q = .5 approximation error changes by < 0.05 across the grid (fig10),
  and MSE falls under restrictions in most cells. Exceptions for honest q = .5: interaction at σ = .5
  (+5 to +7% MSE under every rule), smooth step / smooth interaction at σ = .5 under per-arm 20
  (+6 to +13%), and the share rule alone under the null (+27 to +29%) and threshold at σ = 2 (+7 to +8%).

## Extensions (fig13; T12)
* **Sample size:** absolute honest advantage shrinks with n (all errors fall); ratio MSE(honest .5)/MSE(adaptive)
  moves towards 1 (e.g. linear 0.74 → 0.78 → 0.92; smooth interaction 0.83 → 0.90 → 1.02 for n = 500 → 1,000 → 2,000).
  q = .75 interval availability: 44% → 80% → 94%.
* **5 extra noise covariates:** adaptive gets worse for every shape (coverage 79% → 69%); the honest/adaptive
  MSE ratio falls for every shape (fig13d), and q = .75 becomes competitive (honest better in 1–2 of 4 scenarios per shape).

## What changed relative to v1 / v2
* v1's step-shape numbers are unchanged; they are now one case among five shapes.
* "Structure recovery" is no longer a main measure (no true structure when τ is continuous); CATE MSE and
  its decomposition are.
* New: crossover SNRs, best q as a function of SNR, the depth dependence of H1, τ(x) coverage, and H3
  with the two restrictions separated and continuous shapes included.

## Caveats
* One DGP family: randomized 50/50 treatment, independent uniform covariates, τ depends on X1 (and X2).
* Trees are greedy, fixed-depth and unpruned with a simplified criterion (no cross-validation, no
  honest-criterion variance penalty as in Athey & Imbens 2016); results describe this procedure.
* "Best q" is a minimum over 11 grid values (slightly optimistic); |z| > 2 is descriptive, with no
  multiplicity adjustment.
* Coverage targets the leaf average τ_L = E[τ(X) | X ∈ L] (primary measure, conditional on availability);
  τ(x) coverage is reported as a secondary, individual-level measure.

## Which figure supports which claim

| Claim | Figure | Table |
|---|---|---|
| H1 by scenario, best q | fig01 | T01 |
| approximation vs estimation error | fig02, fig12 | T02, T10 |
| null scenarios | fig04 | T04 |
| mechanism (bias / variance, boundary) | fig05 | – |
| structure recovery (tree shapes) | fig06 | T05 |
| crossover SNR, best q vs SNR | fig07, fig08 | T06, T07 |
| tree depth | fig11, fig12 | T10, T11 |
| H2 coverage, availability, width, τ(x) coverage | fig03 | T03 |
| H3 restrictions | fig09 (σ = 2 and σ = .5), fig10 | T08, T09 |
| sample size, noise covariates | fig13 | T12 |
