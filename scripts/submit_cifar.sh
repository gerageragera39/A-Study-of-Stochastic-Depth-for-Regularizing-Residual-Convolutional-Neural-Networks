#!/usr/bin/env bash
set -euo pipefail

# Easy CIFAR-100 launcher for FAU NHR.
#
# Default:
#   - all four conditions
#   - one seed: 20917
#   - batch size 256
#   - 300 epochs
#   - FP32
#
# Examples:
#   bash scripts/submit_cifar.sh --dry-run 20917
#   bash scripts/submit_cifar.sh 20917
#   bash scripts/submit_cifar.sh 20917 565473 75025
#   bash scripts/submit_cifar.sh --condition no_sd 20917
#   bash scripts/submit_cifar.sh --batch-size 512 20917

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

DRY_RUN=0
BATCH_SIZE=256
PRECISION="fp32"
EPOCHS=300
TIME_LIMIT="20:00:00"
SELECTED_CONDITION="all"
SEEDS=()

while (( $# > 0 )); do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --batch-size)
            BATCH_SIZE="${2:?missing value after --batch-size}"
            shift 2
            ;;
        --precision)
            PRECISION="${2:?missing value after --precision}"
            shift 2
            ;;
        --epochs)
            EPOCHS="${2:?missing value after --epochs}"
            shift 2
            ;;
        --time)
            TIME_LIMIT="${2:?missing value after --time}"
            shift 2
            ;;
        --condition)
            SELECTED_CONDITION="${2:?missing value after --condition}"
            shift 2
            ;;
        --help|-h)
            cat <<'EOF'
Usage:
  bash scripts/submit_cifar.sh [options] [SEED ...]

Options:
  --dry-run
  --batch-size N
  --precision fp32|bf16|fp16
  --epochs N
  --time HH:MM:SS
  --condition all|no_sd|sd_per_batch|sd_per_sample|dropout

Examples:
  bash scripts/submit_cifar.sh --dry-run 20917
  bash scripts/submit_cifar.sh 20917
  bash scripts/submit_cifar.sh 20917 565473 75025
  bash scripts/submit_cifar.sh --condition no_sd 20917
EOF
            exit 0
            ;;
        --*)
            echo "ERROR: unknown option: $1" >&2
            exit 2
            ;;
        *)
            SEEDS+=("$1")
            shift
            ;;
    esac
done

if (( ${#SEEDS[@]} == 0 )); then
    SEEDS=(20917)
fi

case "$SELECTED_CONDITION" in
    all|no_sd|sd_per_batch|sd_per_sample|dropout) ;;
    *)
        echo "ERROR: invalid --condition value: $SELECTED_CONDITION" >&2
        exit 2
        ;;
esac

case "$PRECISION" in
    fp32|bf16|fp16) ;;
    *)
        echo "ERROR: invalid precision: $PRECISION" >&2
        exit 2
        ;;
esac

CONDA_ENV="${NHR_CONDA_ENV:-/home/hpc/b192aa/b192aa41/conda_envs/my_venv_312}"
if [[ ! -d "$CONDA_ENV" ]]; then
    echo "ERROR: Conda environment not found: $CONDA_ENV" >&2
    exit 2
fi

if [[ -z "${WORK:-}" && -z "${ACTIVE_RESULTS_ROOT:-}" ]]; then
    echo "ERROR: neither WORK nor ACTIVE_RESULTS_ROOT is set." >&2
    echo "Example:" >&2
    echo "  export ACTIVE_RESULTS_ROOT=/home/atuin/b192aa/b192aa41/thesis_results" >&2
    exit 2
fi

ACTIVE_ROOT="${ACTIVE_RESULTS_ROOT:-$WORK/thesis_results}"

ARCHIVE_ARGS=()
if [[ -n "${ARCHIVE_RESULTS_ROOT:-}" ]]; then
    ARCHIVE_ARGS=(--archive-results-root "$ARCHIVE_RESULTS_ROOT")
elif [[ -n "${HPCVAULT:-}" ]]; then
    ARCHIVE_ARGS=(--archive-results-root "$HPCVAULT/thesis_results")
fi

if [[ ! -d data/processed/cifar100 \
   && ! -f data/archives/cifar100.tar ]]; then
    echo "ERROR: neither data/processed/cifar100 nor data/archives/cifar100.tar exists." >&2
    exit 2
fi

if [[ ! -f data/splits/cifar100/train_indices.npy \
   || ! -f data/splits/cifar100/val_indices.npy ]]; then
    echo "ERROR: CIFAR split indices are missing in data/splits/cifar100." >&2
    exit 2
fi

mkdir -p slurm_logs "$ACTIVE_ROOT"

# The submission helper imports NumPy and pandas before it calls sbatch.
# Use the environment's Python directly, so activating Conda in the current
# shell is optional.
module load python/3.12-base
PYTHON="$CONDA_ENV/bin/python"

"$PYTHON" - <<'PY'
import numpy
import pandas
print("Submission environment OK")
PY

if [[ "$SELECTED_CONDITION" == "all" ]]; then
    CONDITION_ARGS=(
        --conditions
        no_sd
        sd_per_batch
        sd_per_sample
        dropout
    )
else
    CONDITION_ARGS=(--condition "$SELECTED_CONDITION")
fi

CMD=(
    "$PYTHON"
    scripts/submit_experiment.py
    --dataset cifar100
    --batch-size "$BATCH_SIZE"
    "${CONDITION_ARGS[@]}"
    --seeds "${SEEDS[@]}"
    --precision "$PRECISION"
    --epochs "$EPOCHS"
    --time "$TIME_LIMIT"
    --active-results-root "$ACTIVE_ROOT"
    --conda-env "$CONDA_ENV"
)

CMD+=("${ARCHIVE_ARGS[@]}")
(( DRY_RUN == 1 )) && CMD+=(--dry-run)

printf 'Running:'
printf ' %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"
