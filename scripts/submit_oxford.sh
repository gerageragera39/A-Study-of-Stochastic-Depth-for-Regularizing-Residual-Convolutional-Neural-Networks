#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/submit_oxford.sh --dry-run 20917
#   bash scripts/submit_oxford.sh 20917
#   bash scripts/submit_oxford.sh 20917 565473 75025

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi

if (( $# == 0 )); then
    SEEDS=(20917 723421 901344)
else
    SEEDS=("$@")
fi
CONDA_ENV="${NHR_CONDA_ENV:-/home/hpc/b192aa/b192aa41/conda_envs/my_venv_312}"

if [[ -z "${WORK:-}" ]]; then
    echo "ERROR: WORK is not set on the login node." >&2
    echo "Set ACTIVE_RESULTS_ROOT explicitly, for example:" >&2
    echo "  export ACTIVE_RESULTS_ROOT=/path/to/persistent/work/thesis_results" >&2
    exit 2
fi
ACTIVE_ROOT="${ACTIVE_RESULTS_ROOT:-$WORK/thesis_results}"

ARCHIVE_ARGS=()
if [[ -n "${ARCHIVE_RESULTS_ROOT:-}" ]]; then
    ARCHIVE_ARGS=(--archive-results-root "$ARCHIVE_RESULTS_ROOT")
elif [[ -n "${HPCVAULT:-}" ]]; then
    ARCHIVE_ARGS=(--archive-results-root "$HPCVAULT/thesis_results")
fi

if [[ ! -d "$CONDA_ENV" ]]; then
    echo "ERROR: Conda environment not found: $CONDA_ENV" >&2
    exit 2
fi
if [[ ! -d data/processed/oxford102 && ! -f data/archives/oxford102.tar ]]; then
    echo "ERROR: neither data/processed/oxford102 nor data/archives/oxford102.tar exists." >&2
    exit 2
fi
if [[ ! -d data/splits/oxford102 ]]; then
    echo "ERROR: data/splits/oxford102 does not exist." >&2
    exit 2
fi

mkdir -p slurm_logs "$ACTIVE_ROOT"

CMD=(
    "$CONDA_ENV/bin/python" scripts/submit_experiment.py
    --dataset oxford102
    --batch-size 256
    --conditions no_sd sd_per_batch sd_per_sample dropout
    --seeds "${SEEDS[@]}"
    --precision fp32
    --epochs 300
    --time 6:00:00
    --active-results-root "$ACTIVE_ROOT"
    --conda-env "$CONDA_ENV"
)
CMD+=("${ARCHIVE_ARGS[@]}")
(( DRY_RUN == 1 )) && CMD+=(--dry-run)

printf 'Running:'
printf ' %q' "${CMD[@]}"
printf '\n'
"${CMD[@]}"
