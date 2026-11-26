#!/usr/bin/env bash
# Clone pinned third-party codebases used by the paper experiments.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TP="${ROOT}/third_party"
mkdir -p "${TP}"

GFNX_URL="${GFNX_URL:-https://github.com/d-tiapkin/gfnx.git}"
GFNX_COMMIT="${GFNX_COMMIT:-24a5e43e0531f49d203545140685804727c30002}"
BAG_URL="${BAG_URL:-https://github.com/maxwshen/gflownet.git}"
BAG_COMMIT="${BAG_COMMIT:-4203ec0478ff791c2447d4f7b792e5c3dc02851d}"

clone_pin() {
  local url="$1" dest="$2" commit="$3"
  if [[ -d "${dest}/.git" ]]; then
    echo "Updating existing checkout: ${dest}"
    git -C "${dest}" fetch --depth 1 origin "${commit}" 2>/dev/null \
      || git -C "${dest}" fetch origin "${commit}"
    git -C "${dest}" checkout --force "${commit}"
  elif [[ -e "${dest}" ]]; then
    echo "Keeping existing path (symlink or non-git): ${dest}"
  else
    echo "Cloning ${url} @ ${commit}"
    git clone "${url}" "${dest}"
    git -C "${dest}" checkout --force "${commit}"
  fi
}

clone_pin "${GFNX_URL}" "${TP}/gfnx" "${GFNX_COMMIT}"
clone_pin "${BAG_URL}" "${TP}/maxwshen_gflownet" "${BAG_COMMIT}"

echo
echo "Vendors ready under ${TP}/"
echo "Next:"
echo "  python -m venv .venv && source .venv/bin/activate"
echo "  pip install -U pip"
echo "  pip install -r requirements-hypergrid.txt"
echo "  pip install -e third_party/gfnx[baselines]"
echo "  # optional separate env for Bag:"
echo "  pip install -r requirements-bag.txt"
