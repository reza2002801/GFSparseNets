#!/bin/bash
#SBATCH --job-name=gfsn-tau-bag
#SBATCH --array=0-17%6
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --partition=long-cpu
#SBATCH --output=logs/tau_fulltraj_bag_%A_%a.out
#SBATCH --error=logs/tau_fulltraj_bag_%A_%a.err

# Fixed-tau sweep: GFSparseNet (full trajectory) on Bag
#   6 tau x 3 seeds = 18 jobs
# Submit from repo root: sbatch scripts/submit_tau_sweep_fulltraj_bag.slurm

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
[[ -f "${ROOT}/env_local.sh" ]] && source "${ROOT}/env_local.sh"

PY="${GFN_BAG_PYTHON:-${PYTHON:-python3}}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/results/bag_tau_sweep}"

mkdir -p "${OUT_ROOT}" "${ROOT}/logs"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} $(date)"
"${PY}" scripts/run_tau_sweep_fulltraj_bag_job.py \
  --task-id "${SLURM_ARRAY_TASK_ID}" \
  --out-root "${OUT_ROOT}" \
  --resume
echo "finished task ${SLURM_ARRAY_TASK_ID} $(date)"
