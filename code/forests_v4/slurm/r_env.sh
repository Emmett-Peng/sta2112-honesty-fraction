# Sourced by every script: load R and point R at a personal package library.
# If you already have an R setup on Fir (modules + library with grf), edit these lines to match it.
module load StdEnv/2023 gcc r >/dev/null 2>&1 || module load gcc r
export R_LIBS="${R_LIBS:-$HOME/.local/R/${EBVERSIONR:-default}}"
mkdir -p "$R_LIBS"
