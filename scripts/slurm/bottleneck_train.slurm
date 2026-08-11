#!/bin/bash -l
#SBATCH --job-name=bottleneck_train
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

case "$DATASET" in
    caltech256|google4|oxford102|stanford120) ;;
    *) echo "ERROR: unsupported bottleneck dataset: $DATASET" >&2; exit 2 ;;
esac
case "$CONDITION" in
    no_sd|sd_per_batch|sd_per_sample|dropout) ;;
    *) echo "ERROR: invalid condition: $CONDITION" >&2; exit 2 ;;
esac
case "$PRECISION" in
    fp32|bf16|fp16) ;;
    *) echo "ERROR: invalid precision: $PRECISION" >&2; exit 2 ;;
esac

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}"
PROJECT_ROOT="$(cd "$PROJECT_ROOT" && pwd)"

IFS=',' read -r -a SEEDS <<< "$SEEDS_CSV"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( TASK_ID < 0 || TASK_ID >= ${#SEEDS[@]} )); then
    echo "ERROR: SLURM_ARRAY_TASK_ID=$TASK_ID outside seed list length ${#SEEDS[@]}" >&2
    exit 2
fi
SEED="${SEEDS[$TASK_ID]}"
RUN_DIR="$ACTIVE_RESULTS_ROOT/bottleneck/$DATASET/resnet101/batch_${BATCH_SIZE}/${CONDITION}/seed_${SEED}"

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

# Prefer a prepared tar archive and stage it on node-local storage.
DATA_ROOT="$DATA_ROOT_ARG"
ARCHIVE="$PROJECT_ROOT/data/archives/${DATASET}.tar"
if [[ -z "$DATA_ROOT" ]]; then
    if [[ -f "$ARCHIVE" ]]; then
        STAGE_DIR="$TMPDIR/datasets/${DATASET}"
        mkdir -p "$STAGE_DIR"
        echo "Extracting $ARCHIVE to $STAGE_DIR"
        tar xf "$ARCHIVE" -C "$STAGE_DIR"
        if [[ -d "$STAGE_DIR/$DATASET" ]]; then
            DATA_ROOT="$STAGE_DIR/$DATASET"
        elif [[ -d "$STAGE_DIR/data/processed/$DATASET" ]]; then
            DATA_ROOT="$STAGE_DIR/data/processed/$DATASET"
        else
            echo "ERROR: archive extracted, but prepared dataset root was not found." >&2
            find "$STAGE_DIR" -maxdepth 3 -type d | head -50 >&2 || true
            exit 2
        fi
    else
        DATA_ROOT="$PROJECT_ROOT/data/processed/$DATASET"
        echo "WARNING: $ARCHIVE not found; reading persistent dataset at $DATA_ROOT" >&2
    fi
fi
if [[ ! -d "$DATA_ROOT" ]]; then
    echo "ERROR: prepared dataset root does not exist: $DATA_ROOT" >&2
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
echo "dataset=$DATASET condition=$CONDITION seed=$SEED batch_size=$BATCH_SIZE precision=$PRECISION"
echo "data_root=$DATA_ROOT"
echo "run_dir=$RUN_DIR"
nvidia-smi || true
python --version
python - <<'PY'
import torch, torchvision
print(f"torch={torch.__version__}")
print(f"torchvision={torchvision.__version__}")
print(f"cuda_build={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available inside the GPU job")
print(f"gpu={torch.cuda.get_device_name(0)}")
PY

SPLIT_DIR="$PROJECT_ROOT/data/splits/$DATASET"
if [[ ! -d "$SPLIT_DIR" ]]; then
    echo "ERROR: split metadata directory not found: $SPLIT_DIR" >&2
    exit 2
fi

TRAIN_ARGS=(
    -m bottleneck_resnet_model.train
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
    --data-root "$DATA_ROOT"
)
[[ -n "$ARCHIVE_RESULTS_ROOT" ]] && TRAIN_ARGS+=(--archive-results-root "$ARCHIVE_RESULTS_ROOT")
[[ -n "$LR" ]] && TRAIN_ARGS+=(--lr "$LR")
[[ -n "$LR_MILESTONES" ]] && TRAIN_ARGS+=(--lr-milestones "$LR_MILESTONES")
[[ -n "$LR_GAMMA" ]] && TRAIN_ARGS+=(--lr-gamma "$LR_GAMMA")
[[ -n "$BENCHMARK_EPOCHS" ]] && TRAIN_ARGS+=(--benchmark-epochs "$BENCHMARK_EPOCHS")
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
