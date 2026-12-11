#!/bin/bash
#SBATCH --job-name=ctsim
#SBATCH --account=<your-allocation>
#SBATCH --cpus-per-task=1          # each task is single-threaded NumPy; parallelism = array tasks
#SBATCH --mem=2G
#SBATCH --time=00:30:00            # a 100-replicate chunk takes seconds to ~1 min; huge safety margin
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# One array task = one (scenario cell, chunk of replicates). Don't call this directly;
# use   bash slurm/submit.sh <study>   which sizes the array for you.
#
# Environment read here (exported by submit.sh):  STUDY (required), REPS (optional),
# REPS_PER_TASK, OUT_DIR.  Finished tasks are skipped, so resubmitting is always safe.

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

: "${STUDY:?STUDY must be set (use slurm/submit.sh)}"

module load python scipy-stack     # run `module spider scipy-stack` if the default fails

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # no hidden threading

python -c "import numpy, scipy, pandas" || { echo "ERROR: numpy/scipy/pandas not importable after module load" >&2; exit 1; }

python run_sim.py --study "$STUDY" ${REPS:+--reps "$REPS"}
