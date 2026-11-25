#!/bin/bash
#SBATCH --job-name=r1c
#SBATCH --partition=spot-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --gres=gpu:Tesla_V100-PCIE-32GB:1
#SBATCH --time=2-00:00:00
#SBATCH --output=r1c_%A_%a.out
#SBATCH --error=r1c_%A_%a.err
# GSE R1 core matrix as a job array over a queue file (one run.json per line, priority order).
# Usage: sbatch --array=0-(N-1)%2 run_r1_v100_array.slurm <queue.txt> [formal]
# A task whose run directory already holds a final checkpoint exits without training (safe resubmission).
set -eo pipefail
source /etc/profile
module purge
module load slurm
set -u
PY="${PINN_R1_PY:-$HOME/conda/envs/py311/bin/python}"
ROOT="${PINN_R1_ROOT:-$HOME/PINNnew2/gse_r1_pinn}"
CODE="${PINN_R1_CODE:-$ROOT/code}"          # pin the frozen code tree at submission (sbatch --export=ALL,PINN_R1_CODE=...)
CFG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
[[ -n "$CFG" ]] || { echo "no config for task $SLURM_ARRAY_TASK_ID"; exit 1; }
RD=$(dirname "$CFG")
if ls "$RD"/model_*_final.pt >/dev/null 2>&1; then echo "SKIP $RD (final checkpoint exists)"; exit 0; fi
exec > >(tee -a "$RD/slurm_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log") 2>&1
export PINN_R1_CONFIG="$CFG"
export PINN_RUN_KIND="${2:-formal}"
export PINN_R1_DATA_ROOT="${PINN_R1_DATA_ROOT:-$ROOT/data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
echo "JobID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} Host: $(hostname) Start: $(date) Config: $CFG Kind: $PINN_RUN_KIND"
echo "$SLURM_ARRAY_JOB_ID $SLURM_ARRAY_TASK_ID" > "$RD/jobid.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "Code: $(readlink -f "$CODE")"
sha256sum "$CODE"/code/R1/*.py "$CFG"
srun "$PY" -u "$CODE/code/R1/pinn_gse_r1.py"
echo "End: $(date)"
