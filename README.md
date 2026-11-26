# Generative Flow Sparse Networks (GFSparseNet)

Code for **Generative Flow Sparse Networks**, Reza Alvandi, Borna Sayedana, Pierre-Luc Bacon.
NeurIPS 2026 Workshop on Generative Models.

Reproduces the **HyperGrid** and **Bag** experiments comparing **GFN**
(trajectory-balance GFlowNet) and **GFSparseNet**, using the published
[`gfnx`](https://github.com/d-tiapkin/gfnx) and
[`maxwshen/gflownet`](https://github.com/maxwshen/gflownet) codebases.

> **Note on β.** The same `beta` is used in the policy/value head (`beta_reg`) and in the
> trajectory residual (`residual_beta`). The effective Tsallis regularization coefficient in
> reward units is therefore β² (0.01 on HyperGrid, 0.09 on Bag); see Appendix E of the paper.

## Setup (anyone)

```bash
git clone https://github.com/reza2002801/GFSparseNets.git && cd GFSparseNets
chmod +x scripts/setup_vendors.sh scripts/reproduce_paper.sh
./scripts/setup_vendors.sh

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements-hypergrid.txt
pip install -e "third_party/gfnx[baselines]"
# Bag also needs PyTorch:
pip install -r requirements-bag.txt

./scripts/reproduce_paper.sh check
./scripts/reproduce_paper.sh smoke
```

On a machine without a GPU, set `JAX_PLATFORMS=cpu` for HyperGrid runs.

Pinned vendor commits are set in `scripts/setup_vendors.sh`.

### Optional personal overrides

If your Python or vendor trees live elsewhere, copy
`env_local.sh.example` → `env_local.sh` (gitignored) and export paths there.
All scripts source `env_local.sh` when present.

## Layout

| Path | Purpose |
|------|---------|
| `hypergrid/` | JAX HyperGrid trainers |
| `bag/` | PyTorch Bag trainers |
| `third_party/` | Cloned `gfnx` + `maxwshen/gflownet` (via setup script) |
| `scripts/` | SLURM sweeps, figures, `reproduce_paper.sh` |
| `run_hypergrid.py`, `run_bag.py` | Single-run entry points |
| `results/` | Raw outputs (gitignored; produced by training) |
| `figures/` | Regenerated tables and plots (gitignored) |

## Methods

| Paper name | Table label | CLI |
|------------|-------------|-----|
| GFN | GFN | `--method gfn` |
| GFSparseNet | GFSN | `--method gfsn` |

### Hyperparameters (main comparison)

| | HyperGrid | Bag |
|---|-----------|-----|
| Updates | 62,500 | 40,000 |
| `β` | 0.1 | 0.3 |
| `τ` (GFSparseNet) | 0.3 | 0.3 |
| Exploration `ε` | 0.1 | 0.10 |

For the HyperGrid main comparison, set `GFN_FIXED_PB=1` so GFN uses a fixed
uniform backward policy (matches the paper).

## Single runs

```bash
python run_hypergrid.py --method gfsn --seed 0 --dim 2 \
  --out-dir results/smoke/hg_gfsn_d2_s0

python run_hypergrid.py --method gfn --seed 0 --dim 2 \
  --out-dir results/smoke/hg_gfn_d2_s0 \
  --no-use-linear-reward --no-train-backward

python run_bag.py --method gfn --seed 0 --out-dir results/smoke/bag_gfn_s0
python run_bag.py --method gfsn --seed 0 --out-dir results/smoke/bag_gfsn_s0
```

## Full paper sweeps (SLURM)

Submit **from the repository root** (log paths are relative). The `--partition`
and `--time` directives are site-specific; override them on the command line
(`sbatch --partition=<your-partition> ...`) or edit the headers.

```bash
mkdir -p logs
GFN_FIXED_PB=1 sbatch scripts/submit_paper_hypergrid.slurm
sbatch scripts/submit_paper_bag.slurm
sbatch scripts/submit_tau_sweep_fulltraj_hypergrid.slurm
sbatch scripts/submit_tau_sweep_fulltraj_bag.slurm
sbatch scripts/submit_gfn_alpha_hypergrid.slurm
sbatch scripts/submit_gfn_alpha_bag.slurm
```

Results land in `results/paper/{hypergrid,bag}/` (and appendix dirs).
After runs finish:

```bash
./scripts/reproduce_paper.sh figures
```

Appendix sweeps: fixed GFSparseNet `τ`, reward-sharpened GFN (`α ∈ {2,4}`).

## Checking a retrain against the paper

To confirm the trainers still reproduce the reported seed-0 numbers:

```bash
sbatch scripts/submit_repro_match.slurm      # or run the 4 commands directly
python scripts/compare_repro_match.py        # prints MATCH / MISMATCH per config
```

## License

Code in this repository is MIT licensed (see `LICENSE`). The vendored
`gfnx` and `maxwshen/gflownet` checkouts remain under their upstream licenses.

## Citation

```bibtex
@inproceedings{alvandi2026gfsparsenet,
  title     = {Generative Flow Sparse Networks},
  author    = {Alvandi, Reza and Sayedana, Borna and Bacon, Pierre-Luc},
  booktitle = {NeurIPS 2026 Workshop on Generative Models},
  year      = {2026}
}
```
