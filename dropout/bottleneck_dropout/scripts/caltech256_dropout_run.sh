#!/bin/bash -l
#SBATCH --job-name=caltech256_dropout
#SBATCH --output=/home/vault/b192aa/b192aa41/logs/%x_%j.out
#SBATCH --error=/home/vault/b192aa/b192aa41/logs/%x_%j.err
#SBATCH --clusters=alex
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=6:00:00
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV
set -euo pipefail

# -------------------------------
# Modules and environment
# -------------------------------
module load python/3.12-base
conda activate /home/hpc/b192aa/b192aa41/conda_envs/my_venv_312/


DEPTH=101  # Can be 50 or 101
EPOCHS=200
BATCH_SIZE=256  # Reduced batch size for deeper networks
P_L=0.5
SEEDS=129143,363801,548357


# -------------------------------
# Validate required environment variables
# -------------------------------
: "${WORK:?WORK is not set}"
: "${TMPDIR:?TMPDIR is not set}"

# -------------------------------
# Paths
# -------------------------------
PROJECT_DIR="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"
DATA_ARCHIVE="/home/vault/b192aa/b192aa41/datasets/Caltech256_resized.tar" # pre-downloaded Caltech-256 archive
RESULTS_DIR="/home/vault/b192aa/b192aa41/results/caltech256_dropout/job_${SLURM_JOB_ID}_depth${DEPTH}_epochs${EPOCHS}_batch${BATCH_SIZE}_pL${P_L}"
TMP_DATA="$TMPDIR/datasets/caltech256"
TMP_RESULTS="$TMPDIR/results/caltech256_dropout"

# -------------------------------
# Create directories
# -------------------------------
mkdir -p logs "$TMP_DATA" "$TMP_RESULTS" "$RESULTS_DIR"

if [ ! -f "/home/vault/b192aa/b192aa41/datasets/Caltech256_resized.tar" ]; then
    echo "ERROR: Caltech256 archive not found in /home/vault/b192aa/b192aa41/datasets"
    exit 1
fi

# -------------------------------
# Extract Caltech-256
# -------------------------------
echo "Extracting data into $TMP_DATA..."
tar xf "$DATA_ARCHIVE" -C "$TMP_DATA"

# Locate the extracted data directory containing train/valid splits
if [ ! -d "$TMP_DATA/data" ]; then
    echo "ERROR: Data folder not found after extraction"
    exit 1
fi

DATA_ROOT="$TMP_DATA/data"

echo "Data directory: $DATA_ROOT"

# -------------------------------
# Launch training
# -------------------------------
echo "Launching run_bottleneck_dropout_experiment.py..."
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

srun python -u "$PROJECT_DIR/run_bottleneck_dropout_experiment.py" \
    --dataset caltech256 \
    --depth $DEPTH \
    --epochs $EPOCHS \
    --batch $BATCH_SIZE \
    --pL $P_L \
    --data-dir "$DATA_ROOT" \
    --out "$TMP_RESULTS" \
    --seeds "$SEEDS"

# -------------------------------
# Copy results to persistent storage
# -------------------------------
echo "Copying results to $RESULTS_DIR..."
mkdir -p "$RESULTS_DIR"
cp -r "$TMP_RESULTS" "$RESULTS_DIR/"

echo "--- Job finished ---"
echo "Results saved in $RESULTS_DIR"

