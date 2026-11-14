#!/bin/bash
#SBATCH --job-name=mfip-seed
#SBATCH --account=crl199
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=outputs/setup/seed-training-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=${MFIP_PYTHON:-/home/dxz2019/software/miniconda3/envs/cs6786/bin/python}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
hostname
nvidia-smi
RUN="outputs/initial_ensemble_gpu_${SLURM_JOB_ID}"
"$PY" scripts/training/train_ensemble.py --config configs/seed_training_gpu.yaml --output "$RUN"
"$PY" scripts/training/evaluate.py --checkpoint "$RUN" --device cuda --threads 4 --output "$RUN/validation_metrics.json"
