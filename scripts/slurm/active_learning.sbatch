#!/bin/bash
#SBATCH --job-name=mfip-al
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-21%4
#SBATCH --output=logs/al_%A_%a.out
#SBATCH --error=logs/al_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${MFIP_PYTHON:-python}" scripts/training/run_active_learning.py --task-index "${SLURM_ARRAY_TASK_ID}"
