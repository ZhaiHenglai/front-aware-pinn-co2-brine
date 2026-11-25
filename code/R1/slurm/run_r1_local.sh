#!/bin/bash
# GSE R1 PINN run on a workstation GPU (no Slurm).  Usage: bash run_r1_local.sh <run_config.json> [smoke|formal|dryrun]
set -eo pipefail
PY="${PINN_R1_PY:-python}"
ROOT="${PINN_R1_ROOT:?set PINN_R1_ROOT (folder holding code/ and data/)}"
export PINN_R1_CONFIG="$1"
KIND="${2:-smoke}"
if [[ "$KIND" == dryrun ]]; then export PINN_R1_DRYRUN=1 PINN_RUN_KIND=smoke; else export PINN_RUN_KIND="$KIND"; fi
export PINN_R1_DATA_ROOT="${PINN_R1_DATA_ROOT:-$ROOT/data}"
echo "Host: $(hostname) Start: $(date) Config: $PINN_R1_CONFIG Kind: $KIND"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
exec "$PY" -u "$ROOT/code/code/R1/pinn_gse_r1.py"
