#!/bin/bash -l
#SBATCH --job-name=places365_train_bottleneck
#SBATCH --output=/home/vault/b192aa/b192aa41/logs/%x_%j.out
#SBATCH --error=/home/vault/b192aa/b192aa41/logs/%x_%j.err
#SBATCH --clusters=alex
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=3:00:00
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV
set -euo pipefail

# -------------------------------
# Modules and environment
# -------------------------------
module load python/3.12-conda
source /apps/python/3.12-conda/etc/profile.d/conda.sh
conda activate /home/hpc/b192aa/b192aa41/conda_envs/my_venv_312/

DEPTH=101  # Can be 50 or 101
EPOCHS=3
BATCH_SIZE=256
P_L=0.5
NUM_SEEDS=1


# -------------------------------
# Validate required environment variables
# -------------------------------
: "${WORK:?WORK is not set}"
: "${TMPDIR:?TMPDIR is not set}"

# -------------------------------
# Paths
# -------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"  # directory containing the experiment entry points and modules
DATA_ARCHIVE="$WORK/datasets/Places365_resized_lmbd.tar" # pre-downloaded Places365 archive
RESULTS_DIR="$WORK/results/places365_bottleneck/job_${SLURM_JOB_ID}_depth${DEPTH}_epochs${EPOCHS}_batch${BATCH_SIZE}_pL${P_L}"
TMP_DATA="$TMPDIR/datasets/places365"
TMP_RESULTS="$TMPDIR/results/places365"

# -------------------------------
# Create directories
# -------------------------------
mkdir -p logs "$TMP_DATA" "$TMP_RESULTS" "$RESULTS_DIR"

if [ ! -f "$WORK/datasets/Places365_resized_lmbd.tar" ]; then
    echo "ERROR: Places365 archive not found in $WORK/datasets"
    exit 1
fi

# -------------------------------
# Extract Places365
# -------------------------------
echo "Extracting data into $TMP_DATA..."
tar xf "$DATA_ARCHIVE" -C "$TMP_DATA"

# Locate the extracted data directory containing train/valid splits
if [ ! -d "$TMP_DATA/Places365_resized_lmbd" ]; then
    echo "ERROR: Data folder not found after extraction"
    exit 1
fi

DATA_ROOT="$TMP_DATA/Places365_resized_lmbd"

echo "Data directory: $DATA_ROOT"

# -------------------------------
# Launch training
# -------------------------------
echo "Launching run_bottleneck_experiment.py..."
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK


# Use -u for unbuffered logging
srun python -u "$PROJECT_DIR/run_bottleneck_experiment.py" \
    --depth $DEPTH \
    --epochs $EPOCHS \
    --batch $BATCH_SIZE \
    --pL $P_L \
    --data-dir "$DATA_ROOT" \
    --out "$TMP_RESULTS" \
    --num-seeds $NUM_SEEDS

# -------------------------------
# Copy results to persistent storage
# -------------------------------
echo "Copying results to $RESULTS_DIR..."
mkdir -p "$RESULTS_DIR"
cp -r "$TMP_RESULTS" "$RESULTS_DIR/"

echo "--- Job finished ---"
echo "Results saved in $RESULTS_DIR"
