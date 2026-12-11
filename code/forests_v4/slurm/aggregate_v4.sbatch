#!/bin/bash
#SBATCH --account=<your-allocation>
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/r_env.sh
Rscript aggregate_v4.R "${BLOCK:-}"
