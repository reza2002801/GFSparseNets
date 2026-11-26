#!/usr/bin/env python3
"""Bag benchmark runner: GFN vs GFSparseNet (maxwshen/gflownet)."""

from __future__ import annotations

import argparse
import collections
import collections.abc
import datetime
import json
import sys
import time
import traceback
from pathlib import Path

for _name in ("Mapping", "MutableMapping", "Sequence"):
    if not hasattr(collections, _name):
        setattr(collections, _name, getattr(collections.abc, _name))

HERE = Path(__file__).resolve().parent
ROOT = HERE
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common_defaults import (  # noqa: E402
    BAG_BATCH_SIZE,
    BAG_BETA,
    BAG_EPSILON,
    BAG_LR,
    BAG_N_STEPS,
    couple_betas,
)
from method_registry import (  # noqa: E402
    METHOD_GFN,
    METHOD_GFSN,
    expand_method_choices,
    is_gfn_method,
    normalize_method,
)
from paths import BAG_VENDOR, require_vendors  # noqa: E402

PAPER_METHODS = (METHOD_GFN, METHOD_GFSN)


def build_args(seed: int, device: str) -> argparse.Namespace:
    return argparse.Namespace(
        device=device,
        seed=seed,
        bag_alphabet="ABCDEFG",
        bag_substruct_size=7,
        bag_force_stop=13,
        sa_hid_dim=16,
        sa_n_layers=2,
        sa_or_ssr="sa",
        num_guide_workers=1,
        lr_z=1.0e-2,
        lr_policy=1.0e-4,
        clip_grad_norm=10.0,
        clip_policy_logit_min=-50.0,
        clip_policy_logit_max=50.0,
        target_mix_backpolicy_weight=0.5,
    )


def _append_curve_row(curve_path: Path, step: int, metrics: dict) -> None:
    import csv

    row = {"step": step, **{k: float(v) for k, v in metrics.items()}}
    write_header = not curve_path.exists()
    with open(curve_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)


def parse_cli() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=expand_method_choices(PAPER_METHODS), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-steps", type=int, default=BAG_N_STEPS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=BAG_BATCH_SIZE)
    p.add_argument("--print-every", type=int, default=500)
    p.add_argument("--epsilon", type=float, default=BAG_EPSILON)
    p.add_argument("--beta", type=float, default=BAG_BETA)
    p.add_argument("--beta-reg", type=float, default=None)
    p.add_argument("--residual-beta", type=float, default=None)
    p.add_argument("--use-linear-reward", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tau", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=BAG_LR)
    p.add_argument("--tag", default="")
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--eval-samples", type=int, default=2000)
    p.add_argument("--reward-alpha", type=float, default=1.0)
    p.add_argument("--dry-run", action="store_true")
    args_cli = p.parse_args()
    args_cli.method = normalize_method(args_cli.method)
    if args_cli.method not in PAPER_METHODS:
        raise SystemExit(f"unknown method {args_cli.method!r}")
    return args_cli


def main() -> None:
    args_cli = parse_cli()
    beta_reg, residual_beta = couple_betas(args_cli.beta_reg, args_cli.residual_beta, args_cli.beta)
    args_cli.out_dir.mkdir(parents=True, exist_ok=True)
    if args_cli.dry_run:
        print(
            f"run_bag.py --method {args_cli.method} --seed {args_cli.seed} "
            f"--out-dir {args_cli.out_dir} (dry-run)",
            flush=True,
        )
        return

    require_vendors()
    vendor_root = BAG_VENDOR
    args_cli.out_dir = args_cli.out_dir.resolve()
    for p in (str(vendor_root), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch  # noqa: WPS433
    from exps.bag.bag import BagMDP as LitBagMDP  # noqa: WPS433
    from gflownet.MDPs.bagmdp import BagActor  # noqa: WPS433
    from gflownet.GFNs.models import MaxEntGFN  # noqa: WPS433
    from gflownet.GFNs.basegfn import accumulate_by_traj, unroll_trajs  # noqa: WPS433
    from bag.algo import GFSparseNetBagTrainer  # noqa: WPS433
    from bag.metrics import summarize_samples  # noqa: WPS433

    class SharpenedMaxEntGFN(MaxEntGFN):
        def __init__(self, args, mdp, actor, reward_alpha: float = 1.0):
            super().__init__(args, mdp, actor)
            self.reward_alpha = float(reward_alpha)

        def batch_traj_back_logp(self, batch):
            trajs = [exp.traj for exp in batch]
            fwd_states, back_states, unroll_idxs = unroll_trajs(trajs)
            states_to_logps = self.back_logps_unique(back_states)
            back_logp_chosen = [s2lp[p] for s2lp, p in zip(states_to_logps, fwd_states)]
            back_chain = torch.stack([exp.logr * self.reward_alpha for exp in batch])
            return accumulate_by_traj(back_chain, back_logp_chosen, unroll_idxs)

    def run_gfn(
        mdp, actor, args, n_steps, batch_size, epsilon, print_every, log_path,
        eval_every: int = 0, eval_samples: int = 2000, curve_path: Path | None = None,
        reward_alpha: float = 1.0,
    ):
        model = (
            SharpenedMaxEntGFN(args, mdp, actor, reward_alpha=reward_alpha)
            if reward_alpha != 1.0
            else MaxEntGFN(args, mdp, actor)
        )
        log_f = open(log_path, "a")
        last_info = {}
        curve: list[dict] = []
        for it in range(n_steps):
            with torch.no_grad():
                batch = model.batch_fwd_sample(batch_size, epsilon=epsilon)
            do_log = (it % print_every == 0) or (it == n_steps - 1)
            model.train_tb(batch, log=False)
            if do_log:
                rewards = [exp.r for exp in batch]
                with torch.no_grad():
                    fwd_chain = model.batch_traj_fwd_logp(batch)
                    back_chain = model.batch_traj_back_logp(batch)
                    loss_t = torch.mean(torch.square(fwd_chain - back_chain)).item()
                last_info = {
                    "loss": loss_t,
                    "sampled_reward_avg": float(sum(rewards) / len(rewards)),
                    "logZ": float(model.logZ.detach().cpu().item()),
                }
                line = f"iteration {it} :" + " ".join(f"{k}:{v:.6g}" for k, v in last_info.items())
                print(line, flush=True)
                log_f.write(line + "\n")
                log_f.flush()
            if eval_every > 0 and (it + 1) % eval_every == 0:
                with torch.no_grad():
                    ev = model.batch_fwd_sample(eval_samples, epsilon=0.0)
                mets = summarize_samples(mdp, [e.x for e in ev], [e.r for e in ev])
                curve.append({"step": it + 1, **mets})
                if curve_path is not None:
                    _append_curve_row(curve_path, it + 1, mets)
        log_f.close()
        with torch.no_grad():
            final_batch = model.batch_fwd_sample(eval_samples, epsilon=0.0)
        return last_info, [exp.x for exp in final_batch], [exp.r for exp in final_batch], curve

    def run_gfsn(
        mdp, actor, n_steps, batch_size, epsilon, beta_reg, residual_beta, tau,
        print_every, log_path, device, lr, use_linear_reward,
        eval_every: int = 0, eval_samples: int = 2000, curve_path: Path | None = None,
    ):
        trainer = GFSparseNetBagTrainer(
            mdp=mdp,
            actor=actor,
            beta_reg=beta_reg,
            residual_beta=residual_beta,
            tau=tau,
            device=device,
            epsilon=epsilon,
            lr=lr,
            use_linear_reward=use_linear_reward,
        )
        log_f = open(log_path, "a")
        last_info = {}
        curve: list[dict] = []
        for it in range(n_steps):
            info, _leaf, _rewards = trainer.train_step(batch_size)
            last_info = info
            if it % print_every == 0 or it == n_steps - 1:
                line = f"iteration {it} :" + " ".join(f"{k}:{v:.6g}" for k, v in info.items())
                print(line, flush=True)
                log_f.write(line + "\n")
                log_f.flush()
            if eval_every > 0 and (it + 1) % eval_every == 0:
                saved_eps = trainer.epsilon
                trainer.epsilon = 0.0
                with torch.no_grad():
                    _loss, _info, leaf_states, rewards = trainer.sample_and_loss(eval_samples)
                trainer.epsilon = saved_eps
                mets = summarize_samples(mdp, leaf_states, [float(r) for r in rewards.tolist()])
                curve.append({"step": it + 1, **mets})
                if curve_path is not None:
                    _append_curve_row(curve_path, it + 1, mets)
        log_f.close()
        trainer.epsilon = 0.0
        with torch.no_grad():
            _loss, _info, leaf_states, rewards = trainer.sample_and_loss(eval_samples)
        return last_info, leaf_states, [float(r) for r in rewards.tolist()], curve

    if args_cli.device.startswith("cuda") and not torch.cuda.is_available():
        args_cli.device = "cpu"

    torch.manual_seed(args_cli.seed)
    import random

    random.seed(args_cli.seed)

    lit_args = build_args(args_cli.seed, args_cli.device)
    import os

    os.chdir(vendor_root)

    t0 = time.perf_counter()
    mdp = LitBagMDP(lit_args)
    actor = BagActor(lit_args, mdp)
    log_path = args_cli.out_dir / "train.log"
    curve_path = args_cli.out_dir / "modes_curve.csv"

    summary = {
        "method": args_cli.method,
        "seed": args_cli.seed,
        "n_steps": args_cli.n_steps,
        "batch_size": args_cli.batch_size,
        "epsilon": args_cli.epsilon,
        "beta_reg": beta_reg,
        "residual_beta": residual_beta,
        "use_linear_reward": args_cli.use_linear_reward,
        "tau": args_cli.tau,
        "tag": args_cli.tag,
        "out_dir": str(args_cli.out_dir),
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "expected_reward_train": mdp.expr_full,
        "num_modes_in_universe": len(mdp.modes),
        "lr": args_cli.lr,
        "reward_alpha": args_cli.reward_alpha if is_gfn_method(args_cli.method) else None,
    }
    status = "ok"
    try:
        if args_cli.method == METHOD_GFN:
            last_info, leaf_states, rewards, curve = run_gfn(
                mdp, actor, lit_args, args_cli.n_steps, args_cli.batch_size,
                args_cli.epsilon, args_cli.print_every, log_path,
                eval_every=args_cli.eval_every, eval_samples=args_cli.eval_samples,
                reward_alpha=args_cli.reward_alpha,
                curve_path=curve_path if args_cli.eval_every > 0 else None,
            )
        else:
            last_info, leaf_states, rewards, curve = run_gfsn(
                mdp, actor, args_cli.n_steps, args_cli.batch_size, args_cli.epsilon,
                beta_reg, residual_beta, args_cli.tau, args_cli.print_every, log_path,
                args_cli.device, args_cli.lr, args_cli.use_linear_reward,
                eval_every=args_cli.eval_every, eval_samples=args_cli.eval_samples,
                curve_path=curve_path if args_cli.eval_every > 0 else None,
            )
        summary["final_train_info"] = last_info
        final_metrics = summarize_samples(mdp, leaf_states, rewards)
        summary["metrics"] = {"final": final_metrics}
        if curve:
            _append_curve_row(curve_path, args_cli.n_steps, final_metrics)
            summary["metrics"]["curve"] = curve + [{"step": args_cli.n_steps, **final_metrics}]
    except Exception:
        status = "failed"
        summary["traceback"] = traceback.format_exc()
        print(summary["traceback"], flush=True)

    summary["status"] = status
    summary["elapsed_sec"] = time.perf_counter() - t0
    (args_cli.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{datetime.datetime.now()}] {status}; wrote {args_cli.out_dir/'summary.json'}", flush=True)
    if status != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
