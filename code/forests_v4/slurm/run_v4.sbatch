#!/bin/bash
#SBATCH --account=<your-allocation>
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Time and memory are set per block by submit_v4.sh. Do not submit this directly.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/r_env.sh
: "${BLOCK:?BLOCK must be set (use slurm/submit_v4.sh)}"
Rscript sim_v4.R --block "$BLOCK"
