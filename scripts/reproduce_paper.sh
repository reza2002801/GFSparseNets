#!/usr/bin/env bash
# Reproduce paper experiments (HyperGrid + Bag).

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"

# Optional personal overrides (gitignored). Outsiders skip this.
if [[ -f "${ROOT}/env_local.sh" ]]; then
  # shellcheck disable=SC1091
  source "${ROOT}/env_local.sh"
fi

PY_HG="${GFNX_PYTHON:-${PYTHON:-python3}}"
PY_BAG="${GFN_BAG_PYTHON:-${PYTHON:-python3}}"
MODE="${1:-help}"

smoke() {
  echo "=== Smoke: HyperGrid GFN d=2 seed=0 ==="
  "${PY_HG}" run_hypergrid.py \
    --method gfn --seed 0 --dim 2 \
    --out-dir results/smoke/hg_gfn_d2_s0 \
    --no-use-linear-reward --no-train-backward --dry-run

  echo "=== Smoke: HyperGrid GFSparseNet d=2 seed=0 ==="
  "${PY_HG}" run_hypergrid.py \
    --method gfsn --seed 0 --dim 2 \
    --out-dir results/smoke/hg_gfsn_d2_s0 \
    --dry-run

  echo "=== Smoke: Bag GFN seed=0 ==="
  "${PY_BAG}" run_bag.py \
    --method gfn --seed 0 \
    --out-dir results/smoke/bag_gfn_s0 --dry-run

  echo "=== Smoke: paper manifest (50 HG + 10 Bag jobs) ==="
  "${PY_HG}" scripts/paper_manifest.py
  echo "OK (dry-run only)"
}

figures() {
  "${PY_HG}" scripts/generate_main_tables.py
  "${PY_HG}" scripts/generate_main_figures.py
  "${PY_HG}" scripts/generate_tau_fixed_fulltraj_tables.py
  echo "Figures/tables written to figures/"
}

check() {
  "${PY_HG}" scripts/check_setup.py
}

slurm() {
  echo "Main comparison:"
  echo "  GFN_FIXED_PB=1 sbatch scripts/submit_paper_hypergrid.slurm"
  echo "  sbatch scripts/submit_paper_bag.slurm"
  echo "Appendix sweeps:"
  echo "  sbatch scripts/submit_tau_sweep_fulltraj_hypergrid.slurm"
  echo "  sbatch scripts/submit_tau_sweep_fulltraj_bag.slurm"
  echo "  sbatch scripts/submit_gfn_alpha_hypergrid.slurm"
  echo "  sbatch scripts/submit_gfn_alpha_bag.slurm"
}

case "${MODE}" in
  smoke) smoke ;;
  figures) figures ;;
  check) check ;;
  slurm) slurm ;;
  *)
    cat <<'EOF'
Usage: reproduce_paper.sh {check|smoke|figures|slurm}

  check   — verify vendors + Python imports
  smoke   — verify env + dry-run commands
  figures — regenerate main paper PDFs and LaTeX tables (needs results/)
  slurm   — print sbatch commands for all paper sweeps

Paper results land in results/paper/{hypergrid,bag}/.
Run HyperGrid with GFN_FIXED_PB=1 so GFN uses fixed uniform P_B.
EOF
    ;;
esac
