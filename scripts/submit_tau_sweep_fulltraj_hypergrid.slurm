#!/bin/bash
#SBATCH --job-name=gfsn-tau-hg
#SBATCH --array=0-89%12
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --partition=long-cpu
#SBATCH --output=logs/tau_fulltraj_hg_%A_%a.out
#SBATCH --error=logs/tau_fulltraj_hg_%A_%a.err

# Fixed-tau sweep: GFSparseNet (full trajectory)
#   tau in {0.05, 0.1, 0.2, 0.3, 0.5, 1.0} x d=2..6 x 3 seeds = 90 jobs
# Submit from repo root: sbatch scripts/submit_tau_sweep_fulltraj_hypergrid.slurm

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
[[ -f "${ROOT}/env_local.sh" ]] && source "${ROOT}/env_local.sh"

PY="${GFNX_PYTHON:-${PYTHON:-python3}}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/results/hypergrid_tau_sweep}"
N_STEPS="${N_STEPS:-62500}"

mkdir -p "${OUT_ROOT}" "${ROOT}/logs"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} $(date)"
"${PY}" scripts/run_tau_sweep_fulltraj_hypergrid_job.py \
  --task-id "${SLURM_ARRAY_TASK_ID}" \
  --out-root "${OUT_ROOT}" \
  --n-steps "${N_STEPS}" \
  --resume
echo "finished task ${SLURM_ARRAY_TASK_ID} $(date)"
