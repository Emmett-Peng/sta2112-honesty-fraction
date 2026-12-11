"""
Study definitions for "When Does Honesty Help or Hurt Causal-Tree Estimation?"  -- v3

v3 = one unified design that re-runs everything (v1 core / H3 / extensions and the v2
continuous-effect + fine-q-grid studies) for ALL five effect shapes, and adds the
follow-up studies suggested by the v1/v2 findings:
  * main       5 shapes, the v1 (delta, sigma) grid, fine q grid      (= v1 core + v2, exactly)
  * snr        5 shapes x 8 signal strengths at sigma = 1             (locate the crossover)
  * h3         5 shapes + null x 3x3 restriction grid                  (min_per_arm, min_frac separately)
  * depth      5 shapes x max_depth in {2,3,4,5}                       (tree size)
  * ext_n500 / ext_n2000 / ext_noise   the v1 extensions, now for all shapes and the q grid

Seeds depend only on (effect, delta, sigma, n, p_noise, replicate), so every study that
shares a scenario uses the *same* datasets (paired across studies), and the step-effect
datasets are identical to v1/v2.

This file is deliberately standard-library only, so `run_sim.py --count` can be
called on a login node (to size the SLURM array) without loading numpy/scipy.

EDIT HERE to change the design. Everything else reads from this file.
A *cell* is one data-generating scenario (+ tree-growing rule).
A *study* is a list of cells x a list of procedures x a number of replicates.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

# --------------------------------------------------------------------------
# Global constants
# --------------------------------------------------------------------------
BASE_SEED = 20261116        # change => entirely new set of datasets
N_TEST = 10_000             # independent covariate draws for CATE MSE (per replicate)
CI_MIN_ARM = 10             # leaf interval available iff >= this many treated AND control
                            # *estimation* observations in the leaf
ROOT_CUT_TOL = 0.05         # root split "recovered" iff X1 with |cut - 0.5| <= this
REPS_PER_TASK = 100         # default replicates per SLURM array task (v1/v2 used 25)

# Selected covariate points (X1, X2) for repeated-sample squared bias / variance.
# Four quadrant centres + four points straddling 0.5 (the true cutpoint of the step shapes).
# (Any noise covariates are held at 0.5 at these points.)
SELECTED_POINTS = [
    (0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75),   # quadrant centres
    (0.45, 0.75), (0.55, 0.75), (0.75, 0.45), (0.75, 0.55),   # just either side of 0.5
]

# --------------------------------------------------------------------------
# Procedures compared (all fit to the same replicate => paired comparisons)
# --------------------------------------------------------------------------
PROC_ADAPTIVE = "adaptive"
PROC_NOSPLIT = "nosplit"
HONEST_QS = (0.25, 0.50, 0.75)                     # the three v1 splitting fractions
HONEST_QS_GRID = (0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.90)


def honest_name(q: float) -> str:
    return f"honest_q{q:.2f}"


PROCS_ALL = [PROC_ADAPTIVE, *[honest_name(q) for q in HONEST_QS], PROC_NOSPLIT]       # v1 set
PROCS_NO_NOSPLIT = PROCS_ALL[:-1]                                                     # adaptive + 3 q
PROCS_QGRID = [PROC_ADAPTIVE, *[honest_name(q) for q in HONEST_QS_GRID], PROC_NOSPLIT]  # 13 procedures
# Because the honest permutation is nested across q, adding q values never changes the
# results of the others: honest q = .25/.50/.75 rows are identical in every procedure set.

# --------------------------------------------------------------------------
# Effect shapes (definitions in sim_lib.g_fun; all standardised to mean 0, var 1)
#   step       : the true tau(x) is itself a tree (v1 design)
#   continuous : the true tau(x) is NOT a tree (instructor feedback) -- trees can only
#                approximate it, so CATE MSE is the main accuracy measure and
#                root-split recovery is undefined
# --------------------------------------------------------------------------
STEP_EFFECTS = ("threshold", "interaction")
CONTINUOUS_EFFECTS = ("linear", "smooth_step", "smooth_interaction")
ALL_EFFECTS = STEP_EFFECTS + CONTINUOUS_EFFECTS
SMOOTH_STEP_K = 10.0        # steepness of smooth_step = tanh(k (X1 - .5)); k -> inf gives threshold
# short codes used in cell keys / seeds (must be unique; v1 used effect[:3])
EFFECT_ABBR = {"threshold": "thr", "interaction": "int",
               "linear": "lin", "smooth_step": "sst", "smooth_interaction": "sin"}

# --------------------------------------------------------------------------
# Tree-growing rules
#   max_depth   : root has depth 0; depth D => at most 2^D leaves
#   min_per_arm : min treated AND min control *splitting* obs in each child
#   min_frac    : each child must hold >= this fraction of the parent's splitting obs
# Named  d{depth}_a{min_per_arm}_f{100*min_frac}.  The three v1 rules keep their names:
#   main = d3_a10_f10 (proposal's main rule), strict = d3_a20_f20, none = d3_a1_f00
#   ("no restriction": just >= 1 per arm so a child effect is defined).
# --------------------------------------------------------------------------
DEPTHS = (2, 3, 4, 5)
H3_MIN_PER_ARM = (1, 10, 20)
H3_MIN_FRAC = (0.0, 0.10, 0.20)


def rule_name(depth: int, min_per_arm: int, min_frac: float) -> str:
    return f"d{depth}_a{min_per_arm}_f{round(100 * min_frac):02d}"


RESTRICTIONS = {rule_name(d, a, f): dict(max_depth=d, min_per_arm=a, min_frac=f)
                for d in DEPTHS for a in H3_MIN_PER_ARM for f in H3_MIN_FRAC}
RESTRICTIONS["main"] = RESTRICTIONS[rule_name(3, 10, 0.10)]
RESTRICTIONS["strict"] = RESTRICTIONS[rule_name(3, 20, 0.20)]
RESTRICTIONS["none"] = RESTRICTIONS[rule_name(3, 1, 0.0)]


# --------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Cell:
    effect: str            # one of ALL_EFFECTS
    delta: float
    sigma: float
    n: int = 1000
    p_noise: int = 0       # extra pure-noise covariates (extension)
    restriction: str = "main"

    @property
    def data_key(self) -> str:
        """Identifies the *dataset stream*. The tree rule is excluded on purpose so that
        H3 / depth comparisons run on identical datasets and honest splits.
        The step-effect abbreviations are the v1 ones, so v1 datasets are reproduced exactly."""
        return f"{EFFECT_ABBR[self.effect]}_d{self.delta:g}_s{self.sigma:g}_n{self.n}_pn{self.p_noise}"

    @property
    def key(self) -> str:
        return f"{self.data_key}_{self.restriction}"

    @property
    def seed_id(self) -> int:
        return zlib.crc32(self.data_key.encode()) & 0x7FFFFFFF


DELTAS = (0.0, 0.5, 1.5)
SIGMAS = (0.5, 2.0)


def main_cells(n: int = 1000, p_noise: int = 0) -> list[Cell]:
    """24 scenarios.  Step shapes: delta in {0,.5,1.5} x sigma in {.5,2} (the v1 grid, incl.
    the two delta = 0 null streams).  Continuous shapes: delta in {.5,1.5} x sigma in {.5,2}
    (delta = 0 is the same null tau == 0 for every shape, already covered)."""
    return ([Cell(e, d, s, n=n, p_noise=p_noise) for e in STEP_EFFECTS for d in DELTAS for s in SIGMAS]
            + [Cell(e, d, s, n=n, p_noise=p_noise) for e in CONTINUOUS_EFFECTS
               for d in DELTAS if d > 0 for s in SIGMAS])


# SNR study: sigma = 1, so SNR = Var(tau) / sigma^2 = delta^2 runs from 0.06 to 9.
SNR_DELTAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
SNR_SIGMA = 1.0


def snr_cells() -> list[Cell]:
    return [Cell(e, d, SNR_SIGMA) for e in ALL_EFFECTS for d in SNR_DELTAS]


# H3: every shape at delta = 1.5 and both noise levels, plus the v1 constant-effect null
# (threshold stream, delta = 0, sigma = 2); full 3 x 3 grid of the two restrictions, depth 3.
H3_SCENARIOS = [("threshold", 0.0, 2.0)] + [(e, 1.5, s) for e in ALL_EFFECTS for s in SIGMAS]


def h3_cells() -> list[Cell]:
    return [Cell(e, d, s, restriction=rule_name(3, a, f))
            for e, d, s in H3_SCENARIOS for a in H3_MIN_PER_ARM for f in H3_MIN_FRAC]


# depth: every shape, the four non-null (delta, sigma) settings, main size/balance rule
def depth_cells() -> list[Cell]:
    return [Cell(e, d, s, restriction=rule_name(D, 10, 0.10))
            for e in ALL_EFFECTS for d in DELTAS if d > 0 for s in SIGMAS for D in DEPTHS]


# --------------------------------------------------------------------------
# Studies. reps = default number of replicates per cell (override with --reps).
# --------------------------------------------------------------------------
N_NOISE_EXT = 5   # number of added noise covariates in the "ext_noise" study

STUDIES = {
    # quick runtime / availability check: main grid, few replicates
    "pilot":     dict(cells=main_cells(), procs=PROCS_QGRID, reps=10),
    # H1 / H2 main study: 24 scenarios x 13 procedures (= v1 core + v2 qgrid/continuous)
    "main":      dict(cells=main_cells(), procs=PROCS_QGRID, reps=300),
    # H1: finer signal-to-noise grid, 40 scenarios x 13 procedures
    "snr":       dict(cells=snr_cells(), procs=PROCS_QGRID, reps=300),
    # H3: restriction grid, 11 scenarios x 9 rules x 4 procedures
    "h3":        dict(cells=h3_cells(), procs=PROCS_NO_NOSPLIT, reps=300),
    # tree depth, 20 scenarios x 4 depths x 4 procedures
    "depth":     dict(cells=depth_cells(), procs=PROCS_NO_NOSPLIT, reps=300),
    # extensions (as v1, now all shapes and the q grid)
    "ext_n500":  dict(cells=main_cells(n=500), procs=PROCS_QGRID, reps=300),
    "ext_n2000": dict(cells=main_cells(n=2000), procs=PROCS_QGRID, reps=300),
    "ext_noise": dict(cells=main_cells(p_noise=N_NOISE_EXT), procs=PROCS_QGRID, reps=300),
}
STUDY_ORDER = ["main", "snr", "h3", "depth", "ext_n500", "ext_n2000", "ext_noise"]


def build_tasks(study: str, reps: int | None = None, reps_per_task: int = REPS_PER_TASK):
    """Deterministic task list: [(cell_index, rep_start, rep_stop), ...] (rep_stop exclusive).
    SLURM_ARRAY_TASK_ID k (1-based) -> tasks[k-1]."""
    spec = STUDIES[study]
    R = reps if reps is not None else spec["reps"]
    tasks = []
    for ci in range(len(spec["cells"])):
        for start in range(0, R, reps_per_task):
            tasks.append((ci, start, min(start + reps_per_task, R)))
    return tasks
