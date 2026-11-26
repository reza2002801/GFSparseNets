#!/bin/bash
#SBATCH --job-name=repro-match
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --partition=long
#SBATCH --output=logs/repro_match_%A_%a.out
#SBATCH --error=logs/repro_match_%A_%a.err
#SBATCH --array=0-3

# Re-train the four seed-0 paper configs with the CURRENT trainers, so the
# outputs can be checked against the paper via scripts/compare_repro_match.py.
# 0=HG GFSN d2, 1=HG GFN d2 fixed P_B, 2=Bag GFSN, 3=Bag GFN
# Submit from the repository root: sbatch scripts/submit_repro_match.slurm

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
[[ -f "${ROOT}/env_local.sh" ]] && source "${ROOT}/env_local.sh"

PY_HG="${GFNX_PYTHON:-python3}"
PY_BAG="${GFN_BAG_PYTHON:-python3}"
OUT="${ROOT}/results/repro_match"
mkdir -p "${OUT}" "${ROOT}/logs"

export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 XLA_PYTHON_CLIENT_PREALLOCATE=false
source "${ROOT}/scripts/gpu_wait.sh"

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    wait_for_gpu 600 "${PY_HG}"
    echo "=== HyperGrid GFSN d=2 seed=0 ==="
    "${PY_HG}" run_hypergrid.py --method gfsn --seed 0 --dim 2 \
      --n-steps 62500 --tau 0.3 --beta 0.1 --epsilon 0.1 \
      --out-dir "${OUT}/hg_gfsn_d2_s0"
    ;;
  1)
    wait_for_gpu 600 "${PY_HG}"
    echo "=== HyperGrid GFN d=2 seed=0 fixed P_B ==="
    "${PY_HG}" run_hypergrid.py --method gfn --seed 0 --dim 2 \
      --n-steps 62500 --epsilon 0.1 \
      --no-use-linear-reward --no-train-backward \
      --out-dir "${OUT}/hg_gfn_d2_s0"
    ;;
  2)
    wait_for_torch_gpu 600 "${PY_BAG}"
    echo "=== Bag GFSN seed=0 ==="
    "${PY_BAG}" run_bag.py --method gfsn --seed 0 \
      --n-steps 40000 --tau 0.3 --beta 0.3 --epsilon 0.1 \
      --device cuda --out-dir "${OUT}/bag_gfsn_s0"
    ;;
  3)
    wait_for_torch_gpu 600 "${PY_BAG}"
    echo "=== Bag GFN seed=0 ==="
    "${PY_BAG}" run_bag.py --method gfn --seed 0 \
      --n-steps 40000 --epsilon 0.1 \
      --no-use-linear-reward --device cuda \
      --out-dir "${OUT}/bag_gfn_s0"
    ;;
esac
echo "done task ${SLURM_ARRAY_TASK_ID} $(date)"
