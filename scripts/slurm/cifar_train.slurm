#!/bin/bash -l
#SBATCH --job-name=cifar_train
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err
#SBATCH --clusters=alex
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --time=20:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV
set -euo pipefail

# Positional arguments are supplied by scripts/submit_experiment.py.
DATASET="${1:?dataset argument is required}"
BATCH_SIZE="${2:?batch-size argument is required}"
CONDITION="${3:?condition argument is required}"
SEEDS_CSV="${4:?comma-separated seeds argument is required}"
PRECISION="${5:?precision argument is required}"
ACTIVE_RESULTS_ROOT="${6:?active results root argument is required}"
ARCHIVE_RESULTS_ROOT="${7:-}"
DATA_ROOT_ARG="${8:-}"
NHR_CONDA_ENV_ARG="${9:-/home/hpc/b192aa/b192aa41/conda_envs/my_venv_312}"
EPOCHS="${10:-300}"
P_L="${11:-0.5}"
LR="${12:-}"
LR_MILESTONES="${13:-}"
LR_GAMMA="${14:-}"
NUM_WORKERS_ARG="${15:-}"
CHECKPOINT_EVERY="${16:-10}"
PERFORMANCE_MODE="${17:-0}"
DETERMINISTIC="${18:-0}"
COMPILE_ENABLED="${19:-0}"
RESUME_ENABLED="${20:-1}"
BENCHMARK_EPOCHS="${21:-}"

if [[ "$DATASET" != "cifar100" ]]; then
    echo "ERROR: cifar_train.slurm supports only cifar100, got $DATASET" >&2
    exit 2
fi

case "$CONDITION" in
    no_sd|sd_per_batch|sd_per_sample|dropout) ;;
    *)
        echo "ERROR: invalid condition: $CONDITION" >&2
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

# submit_experiment.py invokes sbatch from the repository root and also sets
# --chdir to that directory. Do not derive the project path from BASH_SOURCE:
# Slurm may execute a temporary copy of this script from /var/tmp.
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
PROJECT_ROOT="$(cd "$PROJECT_ROOT" && pwd)"

# Fallback to the actual job working directory when --chdir was supplied.
if [[ ! -f "$PROJECT_ROOT/scripts/submit_experiment.py" ]] \
   && [[ -f "$PWD/scripts/submit_experiment.py" ]]; then
    PROJECT_ROOT="$(cd "$PWD" && pwd)"
fi

if [[ ! -f "$PROJECT_ROOT/scripts/submit_experiment.py" ]]; then
    echo "ERROR: could not resolve repository root." >&2
    echo "SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-<unset>}" >&2
    echo "PWD=$PWD" >&2
    exit 2
fi

IFS=',' read -r -a SEEDS <<< "$SEEDS_CSV"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( TASK_ID < 0 || TASK_ID >= ${#SEEDS[@]} )); then
    echo "ERROR: SLURM_ARRAY_TASK_ID=$TASK_ID outside seed list length ${#SEEDS[@]}" >&2
    exit 2
fi

SEED="${SEEDS[$TASK_ID]}"
RUN_DIR="$ACTIVE_RESULTS_ROOT/cifar/$DATASET/resnet110/batch_${BATCH_SIZE}/${CONDITION}/seed_${SEED}"

: "${TMPDIR:?TMPDIR is not set by Slurm}"

if [[ -z "$ACTIVE_RESULTS_ROOT" || "$ACTIVE_RESULTS_ROOT" == "$TMPDIR"* ]]; then
    echo "ERROR: ACTIVE_RESULTS_ROOT must be persistent storage, not TMPDIR." >&2
    exit 2
fi

if [[ ! -d "$NHR_CONDA_ENV_ARG" ]]; then
    echo "ERROR: Conda environment does not exist: $NHR_CONDA_ENV_ARG" >&2
    exit 2
fi

mkdir -p "$RUN_DIR"

if [[ ! -w "$RUN_DIR" ]]; then
    echo "ERROR: run directory is not writable: $RUN_DIR" >&2
    exit 2
fi

module load python/3.12-base
conda activate "$NHR_CONDA_ENV_ARG"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
NUM_WORKERS="${NUM_WORKERS_ARG:-${SLURM_CPUS_PER_TASK:-16}}"

# CIFAR-100 is stored in torchvision's compact Python-batch format.
# If an archive exists, stage it in node-local TMPDIR. Otherwise read the
# persistent prepared directory directly.
DATA_ROOT=""
if [[ -n "$DATA_ROOT_ARG" ]]; then
    DATA_ROOT="$DATA_ROOT_ARG"
else
    CIFAR_ARCHIVE="$PROJECT_ROOT/data/archives/cifar100.tar"
    PERSISTENT_DATA_ROOT="$PROJECT_ROOT/data/processed/cifar100"

    if [[ -f "$CIFAR_ARCHIVE" ]]; then
        STAGE_DIR="$TMPDIR/datasets/cifar100_stage"
        rm -rf "$STAGE_DIR"
        mkdir -p "$STAGE_DIR"

        echo "Extracting CIFAR archive:"
        echo "  source=$CIFAR_ARCHIVE"
        echo "  destination=$STAGE_DIR"
        tar -xf "$CIFAR_ARCHIVE" -C "$STAGE_DIR"

        for candidate in \
            "$STAGE_DIR/cifar100" \
            "$STAGE_DIR/data/processed/cifar100" \
            "$STAGE_DIR"
        do
            if [[ -d "$candidate/cifar-100-python" ]]; then
                DATA_ROOT="$candidate"
                break
            fi
        done

        if [[ -z "$DATA_ROOT" ]]; then
            echo "ERROR: archive was extracted, but cifar-100-python was not found." >&2
            echo "Archive top-level contents:" >&2
            find "$STAGE_DIR" -maxdepth 3 -mindepth 1 -type d | head -50 >&2
            exit 2
        fi
    else
        DATA_ROOT="$PERSISTENT_DATA_ROOT"
        echo "CIFAR archive not found; reading persistent dataset:"
        echo "  data_root=$DATA_ROOT"
    fi
fi

if [[ ! -d "$DATA_ROOT/cifar-100-python" ]]; then
    echo "ERROR: CIFAR data directory is invalid: $DATA_ROOT" >&2
    echo "Expected: $DATA_ROOT/cifar-100-python" >&2
    exit 2
fi

SPLIT_DIR="$PROJECT_ROOT/data/splits/cifar100"
if [[ ! -f "$SPLIT_DIR/train_indices.npy" \
   || ! -f "$SPLIT_DIR/val_indices.npy" ]]; then
    echo "ERROR: CIFAR split indices are missing in $SPLIT_DIR" >&2
    exit 2
fi

cd "$PROJECT_ROOT"

echo "--- FAU NHR job diagnostics ---"
echo "hostname=$(hostname)"
date
echo "project_root=$PROJECT_ROOT"
echo "git_commit=$(git rev-parse HEAD 2>/dev/null || true)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "SLURM_ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID:-}"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:-}"
echo "dataset=$DATASET"
echo "condition=$CONDITION"
echo "seed=$SEED"
echo "batch_size=$BATCH_SIZE"
echo "precision=$PRECISION"
echo "data_root=$DATA_ROOT"
echo "split_dir=$SPLIT_DIR"
echo "run_dir=$RUN_DIR"

nvidia-smi || true
python --version

python - <<'PY'
import torch
import torchvision

print(f"torch={torch.__version__}")
print(f"torchvision={torchvision.__version__}")
print(f"cuda_build={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")

if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available inside the GPU job")

print(f"gpu={torch.cuda.get_device_name(0)}")
PY

TRAIN_ARGS=(
    -m cifar_model.train
    --dataset "$DATASET"
    --condition "$CONDITION"
    --epochs "$EPOCHS"
    --batch-size "$BATCH_SIZE"
    --seed "$SEED"
    --pL "$P_L"
    --num-workers "$NUM_WORKERS"
    --precision "$PRECISION"
    --output-dir "$RUN_DIR"
    --active-results-root "$ACTIVE_RESULTS_ROOT"
    --checkpoint-every "$CHECKPOINT_EVERY"
    --data-dir "$DATA_ROOT"
    --split-dir "$SPLIT_DIR"
)

[[ -n "$ARCHIVE_RESULTS_ROOT" ]] \
    && TRAIN_ARGS+=(--archive-results-root "$ARCHIVE_RESULTS_ROOT")
[[ -n "$LR" ]] && TRAIN_ARGS+=(--lr "$LR")
[[ -n "$LR_MILESTONES" ]] \
    && TRAIN_ARGS+=(--lr-milestones "$LR_MILESTONES")
[[ -n "$LR_GAMMA" ]] && TRAIN_ARGS+=(--lr-gamma "$LR_GAMMA")
[[ -n "$BENCHMARK_EPOCHS" ]] \
    && TRAIN_ARGS+=(--benchmark-epochs "$BENCHMARK_EPOCHS")
[[ "$PERFORMANCE_MODE" == "1" ]] && TRAIN_ARGS+=(--performance-mode)
[[ "$DETERMINISTIC" == "1" ]] && TRAIN_ARGS+=(--deterministic)
[[ "$COMPILE_ENABLED" == "1" ]] && TRAIN_ARGS+=(--compile)

if [[ "$RESUME_ENABLED" == "1" && -f "$RUN_DIR/last_model.pth" ]]; then
    echo "Resuming from $RUN_DIR/last_model.pth"
    TRAIN_ARGS+=(--resume)
else
    echo "Starting a fresh run"
fi

srun python -u "${TRAIN_ARGS[@]}"
