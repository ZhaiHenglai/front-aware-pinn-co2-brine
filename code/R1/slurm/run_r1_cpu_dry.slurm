#!/bin/bash
#SBATCH --job-name=r1_dry
#SBATCH --partition=uoa-compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=0-03:00:00
#SBATCH --output=r1_%x.%j.out
#SBATCH --error=r1_%x.%j.err
# Setup-only run on a CPU node: builds the per-dataset caches (SHA-256, point ids, partitions) and the label records,
# so that GPU jobs start training within minutes.  Usage: sbatch run_r1_cpu_dry.slurm <run_config.json>
set -eo pipefail
source /etc/profile
module purge
module load slurm
set -u
PY="${PINN_R1_PY:-$HOME/conda/envs/py311/bin/python}"
ROOT="${PINN_R1_ROOT:-$HOME/PINNnew2/gse_r1_pinn}"
export PINN_R1_CONFIG="$1" PINN_R1_DRYRUN=1 PINN_RUN_KIND=smoke CUDA_VISIBLE_DEVICES=""
export PINN_R1_DATA_ROOT="${PINN_R1_DATA_ROOT:-$ROOT/data}"
echo "JobID: ${SLURM_JOB_ID:-none} Host: $(hostname) Start: $(date) Config: $PINN_R1_CONFIG (dry run)"
srun "$PY" -u "$ROOT/code/code/R1/pinn_gse_r1.py"
echo "End: $(date)"
