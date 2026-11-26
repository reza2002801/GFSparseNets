#!/bin/bash
#SBATCH --job-name=hg-alpha
#SBATCH --array=0-49%16
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --partition=long
#SBATCH --output=logs/hg_alpha_%A_%a.out
#SBATCH --error=logs/hg_alpha_%A_%a.err

# Reward-sharpened GFN with alpha in {2,4} x seeds 0-4 x dims 2-6 = 50 jobs
# Submit from repo root: sbatch scripts/submit_gfn_alpha_hypergrid.slurm

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
[[ -f "${ROOT}/env_local.sh" ]] && source "${ROOT}/env_local.sh"

PY="${GFNX_PYTHON:-${PYTHON:-python3}}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/results/hypergrid_gfn_alpha}"
mkdir -p "${OUT_ROOT}" "${ROOT}/logs"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 XLA_PYTHON_CLIENT_PREALLOCATE=false

source "${ROOT}/scripts/gpu_wait.sh"
wait_for_gpu 600 "${PY}"

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} $(date)"
"${PY}" scripts/run_gfn_alpha_hypergrid_job.py \
  --task-id "${SLURM_ARRAY_TASK_ID}" --out-root "${OUT_ROOT}" --resume
echo "done $(date)"
