#!/bin/bash
# Submit one block as a job array (+ a dependent aggregation job).
#
#   bash slurm/submit_v4.sh A                        # whole block
#   bash slurm/submit_v4.sh A --tasks 711            # only some tasks (e.g. the timing run)
#   bash slurm/submit_v4.sh A -- --time=06:00:00     # extra sbatch options (override the defaults)
#
# Re-running is safe: finished tasks are skipped, aggregation is redone.
set -eo pipefail
BLOCK="${1:?usage: bash slurm/submit_v4.sh <A|B|C> [--tasks LIST] [-- sbatch options]}"; shift
TASKS=""; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --tasks) TASKS="$2"; shift 2 ;;
    --)      shift; EXTRA=("$@"); break ;;
    *)       echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$BLOCK" in
  A) TIME=04:00:00; MEM=8G ;;      # heaviest cell: n = 4,000, p = 30
  B) TIME=02:00:00; MEM=6G ;;
  C) TIME=02:00:00; MEM=4G ;;
  *) echo "block must be A, B or C" >&2; exit 2 ;;
esac
source slurm/r_env.sh
mkdir -p logs
export BLOCK OUT_DIR="${OUT_DIR:-results}"
N=$(Rscript sim_v4.R --block "$BLOCK" --count | tr -d '[:space:]')
SPEC="${TASKS:-1-$N}"
echo "block $BLOCK: $N tasks in total; submitting $SPEC (time $TIME, mem $MEM)"
JID=$(sbatch --parsable --job-name="v4_$BLOCK" --time="$TIME" --mem="$MEM" --array="${SPEC}%100" \
      "${EXTRA[@]}" slurm/run_v4.sbatch)
echo "array job $JID"
AID=$(sbatch --parsable --job-name="v4_${BLOCK}_agg" --dependency="afterany:${JID}" slurm/aggregate_v4.sbatch)
echo "aggregation job $AID  ->  $OUT_DIR/${BLOCK}_summary/"
