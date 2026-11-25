#!/bin/bash
#SBATCH --job-name=r1_pinn
#SBATCH --partition=spot-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --gres=gpu:Tesla_V100-PCIE-32GB:1
#SBATCH --time=2-00:00:00
#SBATCH --output=r1_%x.%j.out
#SBATCH --error=r1_%x.%j.err
# GSE R1 PINN run on one V100 (the archived H/K runtime).  Usage: sbatch run_r1_v100.slurm <run_config.json> [smoke|formal]
set -eo pipefail
source /etc/profile
module purge
module load slurm
set -u
PY="${PINN_R1_PY:-$HOME/conda/envs/py311/bin/python}"
ROOT="${PINN_R1_ROOT:-$HOME/PINNnew2/gse_r1_pinn}"
export PINN_R1_CONFIG="$1"
export PINN_RUN_KIND="${2:-formal}"
export PINN_R1_DATA_ROOT="${PINN_R1_DATA_ROOT:-$ROOT/data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
echo "JobID: ${SLURM_JOB_ID:-none} Host: $(hostname) Start: $(date) Config: $PINN_R1_CONFIG Kind: $PINN_RUN_KIND"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
sha256sum "$ROOT"/code/code/R1/*.py "$PINN_R1_CONFIG"
srun "$PY" -u "$ROOT/code/code/R1/pinn_gse_r1.py"
echo "End: $(date)"
