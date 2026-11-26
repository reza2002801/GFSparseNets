#!/bin/bash
#SBATCH --job-name=paper-hg
#SBATCH --array=0-49%16
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --partition=long
#SBATCH --output=logs/paper_hg_%A_%a.out
#SBATCH --error=logs/paper_hg_%A_%a.err

# Paper main comparison — HyperGrid (GFN + GFSparseNet)
# Submit from the repository root: GFN_FIXED_PB=1 sbatch scripts/submit_paper_hypergrid.slurm

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
[[ -f "${ROOT}/env_local.sh" ]] && source "${ROOT}/env_local.sh"

PY="${GFNX_PYTHON:-${PYTHON:-python3}}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/results/paper/hypergrid}"
GFN_PB_FLAG=()
if [[ "${GFN_FIXED_PB:-0}" == "1" ]]; then
  GFN_PB_FLAG=(--gfn-fixed-pb)
fi

mkdir -p "${OUT_ROOT}" "${ROOT}/logs"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 XLA_PYTHON_CLIENT_PREALLOCATE=false

source "${ROOT}/scripts/gpu_wait.sh"
wait_for_gpu 600 "${PY}"

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} gfn_fixed_pb=${GFN_FIXED_PB:-0} $(date)"
"${PY}" scripts/run_paper_job.py \
  --benchmark hypergrid \
  --task-id "${SLURM_ARRAY_TASK_ID}" \
  --out-root "${OUT_ROOT}" \
  "${GFN_PB_FLAG[@]}" \
  --resume
echo "done $(date)"
