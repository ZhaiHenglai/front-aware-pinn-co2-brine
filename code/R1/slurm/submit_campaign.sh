#!/bin/bash
# Submit a list of R1 run configs to the V100 queue, each after an optional CPU dry-run dependency.
# Usage: bash submit_campaign.sh <kind smoke|formal> <dependency jobid or none> <run.json> [<run.json> ...]
# Writes <run_dir>/jobid.txt; never resubmits a run that already has jobid.txt.
set -eo pipefail
source /etc/profile >/dev/null 2>&1; module load slurm >/dev/null 2>&1
set -u
ROOT="${PINN_R1_ROOT:-$HOME/PINNnew2/gse_r1_pinn}"
KIND="$1"; DEP="$2"; shift 2
for cfg in "$@"; do
  d=$(dirname "$cfg"); name=$(basename "$d")
  if [[ -e "$d/jobid.txt" ]]; then echo "SKIP $name (jobid.txt exists)"; continue; fi
  extra=(); [[ "$DEP" != none ]] && extra=(--dependency=afterok:$DEP)
  id=$(cd "$d" && sbatch --parsable "${extra[@]}" --job-name="r1_$name" "$ROOT/code/code/R1/slurm/run_r1_v100.slurm" "$cfg" "$KIND")
  echo "$id" > "$d/jobid.txt"; echo "$name $id"
done
