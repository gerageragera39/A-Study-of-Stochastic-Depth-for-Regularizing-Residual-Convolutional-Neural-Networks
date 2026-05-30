#!/bin/bash -l
#SBATCH --job-name=cifar100_bias_variance
#SBATCH --output=/home/vault/b192aa/b192aa41/logs/%x_%j.out
#SBATCH --error=/home/vault/b192aa/b192aa41/logs/%x_%j.err
#SBATCH --clusters=alex
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=20:00:00
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV
set -euo pipefail

module load python/3.12-base
conda activate /home/hpc/b192aa/b192aa41/conda_envs/my_venv_312/

DEPTH=110
EPOCHS=300
BATCH_SIZE=256
P_L=0.5
SEEDS="1, 2, 3, 4, 5"

: "${TMPDIR:?TMPDIR is not set}"

PROJECT_DIR="/home/atuin/b192aa/b192aa41/projects/cifar_bias_variance_experiment"
DATA_ARCHIVE="/home/atuin/b192aa/b192aa41/datasets/cifar-100-python.tar"
RESULTS_DIR="/home/vault/b192aa/b192aa41/results/cifar100_bias_variance/job_${SLURM_JOB_ID}_depth${DEPTH}_epochs${EPOCHS}_batch${BATCH_SIZE}_pL${P_L}"
TMP_DATA="$TMPDIR/datasets/cifar-100-python"
TMP_RESULTS="$TMPDIR/results/cifar100_bias_variance"

mkdir -p "$TMP_DATA" "$TMP_RESULTS" "$RESULTS_DIR"

if [ ! -f "$DATA_ARCHIVE" ]; then
    echo "ERROR: CIFAR100 archive not found: $DATA_ARCHIVE"
    exit 1
fi

echo "Extracting data into $TMP_DATA..."
tar xf "$DATA_ARCHIVE" -C "$TMP_DATA"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "Launching bias-variance experiment..."
srun python -u "$PROJECT_DIR/run_bias_variance_experiment.py" \
    --depth "$DEPTH" \
    --epochs "$EPOCHS" \
    --batch "$BATCH_SIZE" \
    --pL "$P_L" \
    --data-dir "$TMP_DATA" \
    --out "$TMP_RESULTS" \
    --seeds "$SEEDS" \
    --eval-every 1 \
    --save-probs-every 1 \
    --gradient-log-every 100 \
    --conditions no_sd,sd_per_sample \
    --disable-compile

echo "Copying results to $RESULTS_DIR..."
mkdir -p "$RESULTS_DIR"
cp -r "$TMP_RESULTS"/* "$RESULTS_DIR"/

echo "--- Job finished ---"
echo "Results saved in $RESULTS_DIR"
