#!/bin/bash -l
#SBATCH --job-name=cifar100_train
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

module load python/3.12-conda
source /apps/python/3.12-conda/etc/profile.d/conda.sh
conda activate /home/hpc/b192aa/b192aa41/conda_envs/my_venv_312/


DEPTH=110  
EPOCHS=300
BATCH_SIZE=512  
P_L=0.5


: "${WORK:?WORK is not set}"
: "${TMPDIR:?TMPDIR is not set}"


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_ARCHIVE="/home/atuin/b192aa/b192aa41/datasets/cifar-100-python.tar" 
RESULTS_DIR="/home/vault/b192aa/b192aa41/results/cifar-100-python/job_${SLURM_JOB_ID}_depth${DEPTH}_epochs${EPOCHS}_batch${BATCH_SIZE}_pL${P_L}"
TMP_DATA="$TMPDIR/datasets/cifar-100-python"
TMP_RESULTS="$TMPDIR/results/cifar-100-python"


mkdir -p "$TMP_DATA" "$TMP_RESULTS" "$RESULTS_DIR"

if [ ! -f "/home/atuin/b192aa/b192aa41/datasets/cifar-100-python.tar" ]; then
    echo "ERROR: CIFAR100 archive not found in /home/atuin/b192aa/b192aa41/datasets"
    exit 1
fi


echo "Extracting data into $TMP_DATA..."
tar xf "$DATA_ARCHIVE" -C "$TMP_DATA"

if [ ! -d "$TMP_DATA" ]; then
    echo "ERROR: Data folder not found after extraction"
    exit 1
fi

DATA_ROOT="$TMP_DATA"

echo "Data directory: $DATA_ROOT"

echo "Launching run_cifar_experiment.py..."
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

srun python -u "$PROJECT_DIR/run_cifar_experiment.py" \
    --depth $DEPTH \
    --epochs $EPOCHS \
    --batch $BATCH_SIZE \
    --pL $P_L \
    --data-dir "$DATA_ROOT" \
    --out "$TMP_RESULTS"

echo "Copying results to $RESULTS_DIR..."
mkdir -p "$RESULTS_DIR"
cp -r "$TMP_RESULTS" "$RESULTS_DIR/"

echo "--- Job finished ---"
echo "Results saved in $RESULTS_DIR"

