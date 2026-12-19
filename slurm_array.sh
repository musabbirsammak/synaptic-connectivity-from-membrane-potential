#!/bin/bash
# Cluster sweep: one array task per shard.  Results are written one file per job, so
# re-submitting resumes.   sbatch --array=0-49 slurm_array.sh configs/03_pilot_benchmark.yaml
#SBATCH --job-name=synconn
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
CONFIG=$1
NSHARDS=${SLURM_ARRAY_TASK_COUNT:-50}
source infer/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/run_benchmark.py "$CONFIG" --shard ${SLURM_ARRAY_TASK_ID}/${NSHARDS}
