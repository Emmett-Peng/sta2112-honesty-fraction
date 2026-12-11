# v4: tuning the honesty fraction in grf causal forests (R, SLURM)

Full study from `../v4_design.md` (full option, about 410 CPU-hours). It follows the pilot in
`../causal_tree_sim_v4_pilot/`, and the effect shapes and DGP are the same as v3.

## Design in one table
| block | scenarios | cells | array tasks | per-task limit |
|---|---|---|---|---|
| A core | 3 shapes × SNR {0.0625, 0.25, 1, 9} × p {2, 10, 30} × n {1,000, 4,000}; randomized | 72 | 720 | 4 h, 8 GB |
| B observational | 3 shapes × SNR {0.25, 1} × covariates {independent, correlated 0.5^\|j−k\|}; p = 10, n = 2,000; confounder X3 (e = 0.2 + 0.6·X3) | 12 | 120 | 2 h, 6 GB |
| C leaf size | 3 shapes × SNR {0.25, 1} × `min.node.size` {1, 5, 20, 50}; p = 10, n = 1,000 | 24 | 240 | 2 h, 4 GB |

**Software:** R 4.6.1 with grf 2.6.1 on the Alliance Fir cluster (StdEnv/2023), loaded via `slurm/r_env.sh`; versions confirmed 2026-12-03.

100 replicates per cell, 10 per array task. Cells that differ only in the forest settings share
datasets (seeded by the data key), so block C and the matching block A cells are paired.

**Per replicate** (same data, same forest seed, shared nuisance estimates; 2,000 trees):
- `honest_f0.1` … `honest_f0.9`, `adaptive` (`honesty = FALSE`), and `grf_tuned` (grf's tuner, which
  searches 0.5–0.8)
- **selectors** built from the per-observation OOB R-loss, with no extra forests:

  | selector | rule |
  |---|---|
  | `sel_argmin` | smallest R-loss |
  | `sel_smooth` | minimum of a quadratic fit of R-loss vs fraction |
  | `sel_1se_default` | the fraction closest to 0.5 within 1 SE of the best |
  | `sel_1se_large` | the largest fraction within 1 SE of the best (for inference) |
  | `sel_grfrange` | `sel_argmin` restricted to 0.5–0.8 |

- `oracle` (lowest test MSE) is added in aggregation, as a benchmark only.

**Measures:**
- CATE MSE, coverage and width of 95% intervals for τ(x) (2,000 test points)
- AIPW ATE and its coverage
- `test_calibration()` heterogeneity p-value
- estimates and SEs at **100 fixed probe points** (fits 0.2 / 0.5 / 0.8 / adaptive), for bias vs
  variance across replicates

## Files
| file | role |
|---|---|
| `config_v4.R` | design: blocks, cells, seeds, DGP, effect shapes |
| `sim_v4.R` | simulation; `--test`, `--count`, `--list`, `--slowest`, `--task` |
| `aggregate_v4.R` | per block → `results/<block>_summary/{summary,best_fraction,probe_points,probe_summary}.csv`, `reps_all.csv.gz` |
| `slurm/submit_v4.sh <block>` | array plus dependent aggregation, with block-specific time and memory |
| `slurm/r_env.sh`, `slurm/setup_r.sh` | the same R setup as the pilot (grf is already installed if the pilot ran) |

## Run on Fir
```bash
# upload this folder to ~/scratch/CausalTree/causal_tree_sim_v4, then
cd ~/scratch/CausalTree/causal_tree_sim_v4
source slurm/r_env.sh
Rscript sim_v4.R --test                   # ~1-3 min: shape/copula checks + one small replicate per block

# 1) timing run: the heaviest cell of block A (n = 4,000, p = 30), 10 replicates
bash slurm/submit_v4.sh A --tasks $(Rscript sim_v4.R --block A --slowest)
#    when it ends:  grep "done in" logs/v4_A_*.out     (must be well under 4 h = 14,400 s)

# 2) full run (finished tasks are skipped)
bash slurm/submit_v4.sh A
bash slurm/submit_v4.sh C
bash slurm/submit_v4.sh B
squeue -u $USER
```
- **If the timing run approaches 4 h**, add more time: `bash slurm/submit_v4.sh A -- --time=08:00:00`.
- **If a task fails or times out**, re-run the same submit command after the array ends.
- **If the scheduler rejects 720 array tasks** (MaxArraySize), submit in pieces with
  `--tasks 1-360`, then `--tasks 361-720`.
- **Download** the three `results/<block>_summary/` folders (tens of MB; `reps_all.csv.gz` is the
  largest). The raw `results/<block>/` task files are not needed.
