#!/bin/bash
#SBATCH --job-name=ctsim_agg
#SBATCH --account=<your-allocation>
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Combines all task files of a study into summary CSVs. Submitted automatically (with
# --dependency=afterany) by submit.sh. If it warns that some tasks are missing, rerun
#   bash slurm/submit.sh <study>     (finished tasks are skipped)

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${STUDY:?STUDY must be set}"

module load python scipy-stack
python aggregate.py --study "$STUDY" ${REPS:+--reps "$REPS"}
