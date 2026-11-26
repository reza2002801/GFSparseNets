#!/bin/bash
#SBATCH --job-name=bag-alpha
#SBATCH --array=0-9%4
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --partition=long-cpu
#SBATCH --output=logs/bag_alpha_%A_%a.out
#SBATCH --error=logs/bag_alpha_%A_%a.err

# Reward-sharpened GFN with alpha in {2,4} x seeds 0-4 = 10 jobs
# Submit from repo root: sbatch scripts/submit_gfn_alpha_bag.slurm

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
[[ -f "${ROOT}/env_local.sh" ]] && source "${ROOT}/env_local.sh"

PY="${GFN_BAG_PYTHON:-${PYTHON:-python3}}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/results/bag_gfn_alpha}"
mkdir -p "${OUT_ROOT}" "${ROOT}/logs"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} $(date)"
"${PY}" scripts/run_gfn_alpha_bag_job.py \
  --task-id "${SLURM_ARRAY_TASK_ID}" --out-root "${OUT_ROOT}" --resume
echo "done $(date)"
