#!/bin/bash
# One-time: install grf into your personal R library (run on a LOGIN node, which has internet).
#   bash slurm/setup_r.sh
set -eo pipefail
source "$(dirname "$0")/r_env.sh"
echo "R: $(which R)   library: $R_LIBS"
Rscript -e 'if (!requireNamespace("grf", quietly = TRUE)) install.packages("grf", repos = "https://cloud.r-project.org"); cat("grf", as.character(packageVersion("grf")), "\n")'
