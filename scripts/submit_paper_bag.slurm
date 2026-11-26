#!/bin/bash
#SBATCH --job-name=paper-bag
#SBATCH --array=0-9%8
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --partition=long
#SBATCH --output=logs/paper_bag_%A_%a.out
#SBATCH --error=logs/paper_bag_%A_%a.err

# Paper main comparison — Bag (GFN + GFSparseNet)
# Submit from the repository root: sbatch scripts/submit_paper_bag.slurm

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
[[ -f "${ROOT}/env_local.sh" ]] && source "${ROOT}/env_local.sh"

PY="${GFN_BAG_PYTHON:-${PYTHON:-python3}}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/results/paper/bag}"

mkdir -p "${OUT_ROOT}" "${ROOT}/logs"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4

source "${ROOT}/scripts/gpu_wait.sh"
wait_for_torch_gpu 600 "${PY}"

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} $(date)"
"${PY}" scripts/run_paper_job.py \
  --benchmark bag \
  --task-id "${SLURM_ARRAY_TASK_ID}" \
  --out-root "${OUT_ROOT}" \
  --resume
echo "done $(date)"
