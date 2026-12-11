# Honest vs. adaptive causal trees — simulation code, v3

*"When Does Honesty Help or Hurt Causal-Tree Estimation?"* (STA2112H, Group 3).
Python/NumPy, run as SLURM job arrays on Fir (Alliance): one array task → one checkpoint
file → skip-if-done → separate aggregation job.

**v3 = one unified run of everything.** It re-runs the v1 studies (core, H3, extensions) and the
v2 studies (continuous effects, fine q grid) for **all five effect shapes**, and adds the
follow-ups suggested by the v1/v2 findings (finer SNR grid, full H3 restriction grid, tree depth).
Seeds depend only on the scenario and the replicate, so the step-effect datasets, and all
adaptive / honest q = .25/.50/.75 / no-split numbers, are **identical to v1 and v2**.

## Design

Y = X1 + X2 + W·τ(X) + ε, X_j ~ U(0,1), W ~ Bernoulli(.5), ε ~ N(0, σ²), τ = δ·g(X), n = 1,000 unless stated.

| effect shape g (mean 0, var 1) | tree-shaped? |
|---|---|
| `threshold` u1, u_j = 2I(X_j > .5) − 1 | yes (v1) |
| `interaction` (u1 + u1u2)/√2 | yes (v1) |
| `smooth_step` tanh(10(X1 − .5))/sd | no |
| `linear` √3(2X1 − 1) | no |
| `smooth_interaction` standardised ς(X1)ς(X2), ς(x) = 1 + 1/(1+e^(−20(x−1/3))) (Wager & Athey 2018) | no |

Procedures (all fit to the same dataset): adaptive (all n obs), honest with splitting fraction
q ∈ {.1, .2, .25, .3, .4, .5, .6, .7, .75, .8, .9}, and no split. Default tree rule
("main"): depth ≤ 3, ≥ 10 treated and ≥ 10 control per child, each child ≥ 10% of its parent.

| study | cells | procedures | what it answers | tasks* |
|---|---|---|---|---|
| `main` | 5 shapes × v1 (δ, σ) grid = 24 (step shapes incl. δ = 0) | 13 | H1 / H2, q curves, MSE decomposition, τ(x) coverage | 72 |
| `snr` | 5 shapes × δ ∈ {.25 … 3}, σ = 1 (SNR .06–9) = 40 | 13 | where honest stops winning; best q vs SNR | 120 |
| `h3` | (null + 5 shapes × σ ∈ {.5, 2}, δ = 1.5) × 3×3 rules = 99 | 4 | H3 with min-per-arm {1,10,20} and min-share {0,10,20%} varied separately | 297 |
| `depth` | 5 shapes × 4 (δ, σ) × depth {2,3,4,5} = 80 | 4 | tree size / approximation vs estimation | 240 |
| `ext_n500`, `ext_n2000`, `ext_noise` | the 24 `main` cells at n = 500 / 2,000 / +5 noise covariates | 13 | v1 extensions for all shapes | 72 each |
| `pilot` | `main` cells × 10 reps | 13 | runtime check | 24 |

\*300 replicates per cell, 100 replicates per array task. Measured locally: ≈ 2 CPU-hours for
all studies together (0.04–0.16 s per replicate).

Per replicate the code records CATE MSE on 10,000 fresh test points, its split into
**approximation error** E[(τ_L(X) − τ(X))²] and **estimation error** E[(τ̂_L(X) − τ_L(X))²],
tail errors, coverage of Welch leaf intervals for the leaf target τ_L and for the individual
effect τ(x), interval availability (≥ 10 treated and control estimation obs), bias/variance at
8 fixed points, and root-split recovery (tree-shaped truths only).

## Files

| file | role |
|---|---|
| `config.py` | **all design choices** (shapes, q grid, rules, studies). Stdlib only. |
| `sim_lib.py` | DGP, greedy tree, honest splitting, leaf estimates, Welch intervals, leaf targets, per-replicate driver |
| `run_sim.py` | runs one array task |
| `aggregate.py` | merges task files → `results/<study>_summary/summary_*.csv` with Monte-Carlo SEs |
| `analyze_v3.py` | all figures (fig01–fig13) and tables (T01–T12) → `analysis_v3/` |
| `plot_style.py` | shared plotting style |
| `test_sim.py` | 24 deterministic tests (run first) |
| `slurm/submit.sh <study>` | array job + dependent aggregation job for one study |
| `slurm/submit_all.sh` | submits every study |

## Running on Fir

```bash
# upload this folder (e.g. Globus) to ~/scratch/CausalTree/causal_tree_sim_v3, then
cd ~/scratch/CausalTree/causal_tree_sim_v3
module load python scipy-stack
python test_sim.py                       # all 24 must PASS
bash slurm/submit_all.sh                 # every study (or: bash slurm/submit.sh main)
squeue -u $USER
tail -n 2 logs/ctsim_agg_*.out           # "... (300-300 replicates per cell)" for each study
```
Re-running a submit command is safe (finished tasks are skipped). Results land in
`results/<study>/` (raw, ~150 MB) and `results/<study>_summary/` (download these).

Then, locally or on Fir:
```bash
python analyze_v3.py                     # reads results/, writes analysis_v3/
python analyze_v3.py --only main snr     # if some studies are not finished yet
```

## Figures and tables (`analysis_v3/`)

| | content | study |
|---|---|---|
| fig01 / T01 | ΔMSE honest(q) − adaptive vs q, best q, paired z | main |
| fig02 / T02 | MSE = approximation + estimation error | main |
| fig03 / T03 | coverage of τ_L and τ(x) vs q; availability; width | main |
| fig04 / T04 | null scenarios (δ = 0) | main |
| fig05 | squared bias / variance, interior vs boundary points | main |
| fig06 / T05 | root-split recovery vs q (tree-shaped truths) | main |
| fig07 / T06 | ΔMSE vs SNR; crossover SNR per shape and q | snr |
| fig08 / T07 | heat map over (SNR, q); best q per SNR | snr |
| fig09 / T08–T09 | H3: p99 error over the 3×3 restriction grid (σ = 2 and σ = .5); one-factor effects | h3 |
| fig10 | H3: MSE decomposition over the grid | h3 |
| fig11 / T10–T11 | MSE vs depth; best depth | depth |
| fig12 | approximation / estimation error vs depth | depth |
| fig13 / T12 | n = 500 / 1,000 / 2,000 and noise covariates | ext_* + main |

## Design decisions (change in `config.py`)

1. Depth D = at most D successive splits (≤ 2^D leaves); root has depth 0.
2. Gain = (n_L τ̂_L² + n_R τ̂_R²)/n_P − τ̂_P² on the splitting sample; terminal if gain ≤ 1e-10.
3. Honest split = random split, permutation shared across q (nested splitting sets).
4. Honest leaf without treated or control estimation units: estimate falls back to the nearest
   ancestor with both arms; its interval stays unavailable.
5. τ_L for continuous shapes by 48×48 Gauss–Legendre quadrature (exact formula for step shapes).
6. δ = 0 is run only for the two step-shape data streams (τ ≡ 0 is the same for every shape).
7. Root-split recovery = X1 with |cut − .5| ≤ .05; NaN for continuous shapes.

## Reproducibility

Each (scenario, replicate) has its own RNG stream `SeedSequence([BASE_SEED, crc32(data_key), rep])`;
results do not depend on chunking or task order. Every study that shares a scenario (e.g. the
H3 and depth rules) sees the same datasets. v1 → v3: `main` reproduces all 18,000 v1 `core`
rows exactly; `h3` reproduces the v1 H3 rows exactly under the names `d3_a1_f00` (v1 `none`),
`d3_a10_f10` (`main`) and `d3_a20_f20` (`strict`) — both checked on a local pilot.
