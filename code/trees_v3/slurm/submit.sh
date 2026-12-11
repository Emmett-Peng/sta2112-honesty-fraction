#!/bin/bash
# Submit a study as a SLURM job array, plus a dependent aggregation job.
#
#   bash slurm/submit.sh <study> [--reps R] [--reps-per-task K] [--max-concurrent M] [-- <extra sbatch args>]
#
# Studies (see config.py):  pilot | main | snr | h3 | depth | ext_n500 | ext_n2000 | ext_noise
#
# Examples
#   bash slurm/submit.sh pilot                       # 24 cells x 10 reps: runtime + availability check
#   bash slurm/submit.sh main                        # 24 x 300 reps
#   bash slurm/submit.sh main --reps 150             # fewer replicates
#   bash slurm/submit.sh ext_n2000 -- --time=01:00:00
#
# Run from the project directory (ideally under /scratch, not /home).

set -eo pipefail

STUDY="${1:?usage: bash slurm/submit.sh <study> [options]}"; shift

REPS_PER_TASK="${REPS_PER_TASK:-100}"
OUT_DIR="${OUT_DIR:-results}"
MAXC=100
REPS=""
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --reps)            REPS="$2"; shift 2 ;;
    --reps-per-task)   REPS_PER_TASK="$2"; shift 2 ;;
    --max-concurrent)  MAXC="$2"; shift 2 ;;
    --)                shift; EXTRA=("$@"); break ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

module load python >/dev/null 2>&1 || true
mkdir -p logs "$OUT_DIR"

N=$(python run_sim.py --study "$STUDY" --count --reps-per-task "$REPS_PER_TASK" ${REPS:+--reps "$REPS"})
echo "study=$STUDY  tasks=$N  reps_per_task=$REPS_PER_TASK  reps=${REPS:-default}  out=$OUT_DIR"

export STUDY REPS REPS_PER_TASK OUT_DIR   # inherited by the jobs (sbatch exports ALL by default)

JID=$(sbatch --parsable --job-name="ct_${STUDY}" --array="1-${N}%${MAXC}" "${EXTRA[@]}" slurm/run_array.sbatch)
echo "submitted array job $JID"
AID=$(sbatch --parsable --job-name="ct_${STUDY}_agg" --dependency="afterany:${JID}" slurm/aggregate.sbatch)
echo "submitted aggregation job $AID (runs when the array ends)"
echo "monitor:  squeue -u \$USER     |  results: ${OUT_DIR}/${STUDY}_summary/"
