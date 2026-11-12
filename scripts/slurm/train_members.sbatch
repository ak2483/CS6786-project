#!/bin/bash
#SBATCH --job-name=mfip-member
#SBATCH --account=crl199
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=${MFIP_PYTHON:-/home/dxz2019/software/miniconda3/envs/cs6786/bin/python}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
hostname
nvidia-smi
"$PY" scripts/training/train_array.py member --run-dir "$1" --index "$SLURM_ARRAY_TASK_ID"
