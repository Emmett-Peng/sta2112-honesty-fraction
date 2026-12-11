# How Much Honesty? The Splitting Fraction in Causal Trees and Forests — code and saved outputs

STA2112H final project: Yiming (Emmett) Peng, Zongzheng (Felix) He, Yan Cui.

This repository is the reproducibility package for the report, which is submitted separately. It
contains the simulation code for both studies, the saved outputs, and scripts that regenerate every
figure, table and quoted number in the report. **Start with step 1 below**: after cloning, it
regenerates the report's figures and numbers from the saved outputs in a few minutes, without
re-running any simulation. The submitted version is the release tagged `submission-2026-12-11`.

## Repository layout

```
README.md                  this file
code/
  trees_v3/                single causal trees (Python), study "v3"
    config.py, sim_lib.py, run_sim.py, aggregate.py, analyze_v3.py, plot_style.py, test_sim.py, slurm/
    results/<study>_summary/   saved per-setting summaries (input to analyze_v3.py)
    analysis_v3/               saved figures, tables (T01-T12) and FINDINGS_v3.md
  forests_v4/              causal forests (R, grf), study "v4"
    config_v4.R, sim_v4.R, aggregate_v4.R, analyze_v4.py, slurm/
    A_summary/, B_summary/, C_summary/   saved per-setting summaries for blocks A (core), B (observational), C (node size)
    analysis_v4/               saved figures, tables (T1-T7) and FINDINGS_v4.md
  report_figures/
    render_forest_figures.py   forest figures as they appear in the report (no slide titles) -> output/
    check_report_numbers.py    recomputes the numbers quoted in the report that are not in a saved table
  v4_design.md             design document for the forest study
```

The saved summaries contain everything the figures, tables and quoted numbers use. Two further sets of
outputs are not in the repository:

- **Replicate-level results** (`reps_all.csv.gz`, one per study or block; 62 MB) are attached to the
  release as `replicate_level_files.zip`. Unzip it in the repository root and each file lands in its
  `<study>_summary/` folder. No script in step 1 needs them.
- **Raw per-task files** (about 360 MB for the trees) are not distributed; step 3 regenerates them.

Earlier versions of the tree study (v1, v2) are superseded: v3 reuses the same seeds and reproduces
every v1/v2 number exactly.

## Software

| part | software | versions used |
|---|---|---|
| single-tree simulation | Python with NumPy, SciPy, pandas | Alliance Fir cluster, `module load python scipy-stack` |
| forest simulation | R, `grf` | R 4.6.1, grf 2.6.1 (Alliance Fir, StdEnv/2023) |
| figures and tables | Python with NumPy, pandas, Matplotlib | Python 3.12.10, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2 |

## 1. Regenerate the report's figures and numbers from the saved outputs (minutes, any computer)

Install Python with NumPy, pandas and Matplotlib (`pip install numpy pandas matplotlib`). Then, from
the repository root:

```bash
cd code/trees_v3 && python analyze_v3.py && cd ../..          # single-tree figures and tables -> analysis_v3/
cd code/report_figures
python render_forest_figures.py                               # forest figures and tables -> output/
python check_report_numbers.py                                # prints the derived numbers quoted in the text
```

`code/forests_v4/analyze_v4.py` can also be run directly; it writes the presentation versions of the
forest figures (with titles) to `analysis_v4/`. `render_forest_figures.py` runs the same script with
the titles removed and the output redirected to `output/`, and changes nothing else.

## 2. Where each result in the report comes from

| report item | content | produced by | saved output |
|---|---|---|---|
| Table 1 | simulation designs | `trees_v3/config.py`, `forests_v4/config_v4.R` | — |
| Figure 1 | trees: MSE vs splitting fraction and SNR | `trees_v3/analyze_v3.py` (fig08), study `snr` | `analysis_v3/tables/T06`, `T07` |
| Figure 2 | forests: relative MSE vs fraction | `render_forest_figures.py` (fig01), block A | `analysis_v4/tables/T1` |
| Figure 3 | forests: best fraction by setting | `render_forest_figures.py` (fig02), block A | `T1` |
| Figure 4 | trees: interval coverage and availability | `analyze_v3.py` (fig03), study `main` | `T03` |
| Figure 5 | forests: pointwise coverage vs fraction | `render_forest_figures.py` (fig03), block A | `T2` |
| Figure 6 | forests: bias and SE diagnostics | `render_forest_figures.py` (fig04), block A probes | `T3` |
| Figure 7 | forests: choosing the fraction | `render_forest_figures.py` (fig05, fig06), block A | `T2` |
| Table 2 | forests: selection rules | `analyze_v4.py`; median coverage from `check_report_numbers.py` | `T2` |
| Figure A1 | forests: minimum node size | `render_forest_figures.py` (fig07), block C | `T5` |
| Section 3.1 text | trees: best fraction vs SNR, depth, n, irrelevant covariates | `analyze_v3.py`; depth counts from `check_report_numbers.py` | `T01`, `T06`, `T07`, `T12` |
| Section 3.2 text | trees: leaf coverage, availability, width | `check_report_numbers.py` | `results/main_summary/summary_coverage.csv`, `T03` |
| Section 3.3 text | forests: observational block | `analyze_v4.py`; coverage ranges from `check_report_numbers.py` | `T4`, `B_summary/summary.csv` |

Tables `T01`–`T12` are in `code/trees_v3/analysis_v3/tables/`; tables `T1`–`T7` are in
`code/forests_v4/analysis_v4/tables/` (`render_forest_figures.py` writes identical copies to `output/tables/`).

## 3. Re-run the simulations (optional; cluster recommended)

Both studies were run as SLURM job arrays on the Alliance Fir cluster. Before submitting, replace
`<your-allocation>` in the `#SBATCH --account=` line of each `slurm/*.sbatch` file with your own
allocation. Each array task writes its own output file and is skipped if that file already exists, so
a failed or timed-out array can simply be resubmitted. Results do not depend on how tasks are split or
ordered.

**Single trees** (`code/trees_v3/`; about 2 CPU-hours for all studies, 300 replicates per setting;
also needs SciPy, `pip install scipy`):

```bash
python test_sim.py                 # 24 deterministic tests; all must pass
bash slurm/submit_all.sh           # main, snr, h3, depth, ext_n500, ext_n2000, ext_noise (+ aggregation)
python analyze_v3.py
```

Without SLURM, run each task and aggregate, for example for the `main` study:

```bash
for i in $(seq 1 $(python run_sim.py --study main --count)); do python run_sim.py --study main --task-id $i; done
python aggregate.py --study main
```

**Causal forests** (`code/forests_v4/`; about 400 CPU-hours, 100 replicates per setting):

```bash
source slurm/r_env.sh
Rscript sim_v4.R --test            # quick checks and one small replicate per block
bash slurm/submit_v4.sh A          # then C and B; aggregation runs automatically after each array
```

`analyze_v4.py` reads `<block>_summary/` or `results/<block>_summary/`, so the new summaries are
picked up directly. See `code/forests_v4/README.md` for timing runs and resubmission.

## Seeds

- **Trees:** each (setting, replicate) uses `SeedSequence([20261116, crc32(data key), replicate])`
  (`config.py`), so every study that shares a setting uses the same datasets.
- **Forests:** each (setting, replicate) uses a seed derived from `BASE_SEED = 20261128`, the data key
  and the replicate (`config_v4.R`, `rep_seed`). Settings that differ only in forest options share
  datasets, so block C at minimum node size 5 reproduces the matching block A settings exactly.

## Contributions and AI assistance

Y. E. Peng led the project; all three authors contributed to every stage. Claude (Anthropic) was used
to draft and debug the simulation and analysis code and to combine and refine the report; the authors
reviewed all AI-assisted code, text and results. See the "Code Availability, Contributions and Use of
AI Tools" section of the report.
