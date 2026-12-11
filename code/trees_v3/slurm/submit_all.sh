#!/bin/bash
# Submit every v3 study (each = one job array + one dependent aggregation job).
#
#   bash slurm/submit_all.sh            # all studies in config.STUDY_ORDER
#   bash slurm/submit_all.sh main snr   # only the named ones
#
# Safe to re-run: finished array tasks are skipped, aggregation is redone.
set -eo pipefail
STUDIES=("$@")
if [ ${#STUDIES[@]} -eq 0 ]; then
  module load python >/dev/null 2>&1 || true
  read -r -a STUDIES <<< "$(python -c 'import config; print(" ".join(config.STUDY_ORDER))')"
fi
for s in "${STUDIES[@]}"; do
  echo "=== $s"
  bash slurm/submit.sh "$s"
done
