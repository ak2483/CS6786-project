#!/bin/bash
# Run from anywhere. Each array task trains one independent model on one GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${MFIP_PYTHON:-/home/dxz2019/software/miniconda3/envs/cs6786/bin/python}
RUN="$PWD/outputs/ensemble_500_$(date +%Y%m%d_%H%M%S)_$$"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" scripts/training/train_array.py prepare --run-dir "$RUN" --epochs 500 "$@"
COUNT=$("$PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["member_seeds"]))' "$RUN/settings.json")
JOB=$(sbatch --parsable --array="0-$((COUNT-1))%3" \
  --output="$RUN/logs/member-%A_%a.log" scripts/slurm/train_members.sbatch "$RUN")
printf 'Array job: %s\nRun directory: %s\n' "$JOB" "$RUN"
printf 'After ALL members finish successfully:\n%s scripts/training/train_array.py finalize --run-dir "%s"\n' "$PY" "$RUN"
