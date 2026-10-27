"""Relative-muP coordinate check for the P5E cells (GPU).

For S (base), M, L builds the Sonata model under SP (config as generated,
base_lr forced to the S-tuned value) and under relative muP (the *-mup
configs), trains a few steps on synthetic batches with the REAL optimizer
groups (build_optimizer + config param_dicts) and prints the RMS of each
encoder stage's output and of the head embedding at the first and last
step. Under muP these should be roughly width-independent; under SP at the
S-tuned lr they should grow with width.

    python tools/mup_relative_check.py --steps 8
"""
import argparse, copy, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from pointcept.utils.config import Config
from pointcept.models import build_model
from pointcept.utils.optimizer import build_optimizer
from pointcept.utils.logger import get_root_logger
from mup_coord_check import make_synthetic_batch

CFGS = {
    "S": ("configs/lartpc/p05/pretrain-sonata-p5e-s9-mc-lm-416k-c4-lr16.py", None),
    "M": ("configs/lartpc/p05/pretrain-sonata-p5e-m3-mc-lm-416k-c4.py",
          "configs/lartpc/p05/pretrain-sonata-p5e-m4-mc-lm-416k-c4-mup.py"),
    "L": ("configs/lartpc/p05/pretrain-sonata-p5e-l1-mc-lm-416k-c4.py",
          "configs/lartpc/p05/pretrain-sonata-p5e-l2-mc-lm-416k-c4-mup.py"),
    # XL (2026-10-27): no SP twin exists; muP only (m = 6 from the S base).
    "XL": (None, "configs/lartpc/p05/pretrain-sonata-p5e-xlc1-lr16-mc-lm-416k-mup.py"),  # lr16 = the same base rate as the M/L muP configs
}


def sp_at_lr(cfg, lr):
    """Rescale an SP config's lr structure to base_lr=lr (keeps layer decay)."""
    cfg = copy.deepcopy(cfg)
    f = lr / cfg.base_lr
    cfg.base_lr = lr
    cfg.optimizer.lr = lr
    for g in cfg.param_dicts:
        g.lr = g.lr * f
    cfg.scheduler.max_lr = [x * f for x in cfg.scheduler.max_lr]
    return cfg


def run(cfg, steps, seed=0):
    torch.manual_seed(seed)
    model = build_model(cfg.model).cuda().train()
    stats = {}
    hooks = []
    for s in range(5):
        stage = getattr(model.student.backbone.enc, f"enc{s}")
        def mk(name):
            def h(mod, inp, out):
                feat = out.feat if hasattr(out, "feat") else out
                stats.setdefault(name, []).append(feat.detach().float().pow(2).mean().sqrt().item())
            return h
        hooks.append(stage.register_forward_hook(mk(f"enc{s}")))
    def hh(mod, inp, out):
        stats.setdefault("head_embed", []).append(out.detach().float().pow(2).mean().sqrt().item())
    hooks.append(model.student.mask_head.mlp.register_forward_hook(hh))
    opt = build_optimizer(cfg.optimizer, model, cfg.param_dicts)
    in_ch = cfg.model.backbone.in_channels
    gs = cfg.get("scaled_grid_size", 0.0003)
    for step in range(steps):
        torch.manual_seed(1000 + step)  # same data for every model
        batch = make_synthetic_batch(num_global_views=2, num_local_views=6,
                                     points_per_view=1024, in_channels=in_ch, grid_size=gs)
        out = model(batch)
        out["loss"].backward()
        opt.step(); opt.zero_grad()
    first = {k: v[0] for k, v in stats.items()}
    last = {k: v[-1] for k, v in stats.items()}
    for h in hooks:
        h.remove()
    del model, opt
    torch.cuda.empty_cache()
    return first, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.6e-3)
    ap.add_argument("--widths", default="S,M,L", help="subset of S,M,L,XL separated by ',' or '+' (use '+' through sbatch --export)")
    args = ap.parse_args()
    get_root_logger(log_file=None)
    rows = []
    for w, (sp_path, mup_path) in CFGS.items():
        if w not in args.widths.replace("+", ",").split(","):
            continue
        if sp_path:
            sp = sp_at_lr(Config.fromfile(sp_path), args.lr)
            rows.append((w, "SP", *run(sp, args.steps)))
        if mup_path:
            rows.append((w, "muP", *run(Config.fromfile(mup_path), args.steps)))
    keys = ["enc0", "enc1", "enc2", "enc3", "enc4", "head_embed"]
    for when, idx in (("step 0 (init)", 2), (f"step {args.steps-1}", 3)):
        print(f"\n=== activation RMS at {when}, lr={args.lr} ===")
        print("width param " + " ".join(f"{k:>10}" for k in keys))
        for r in rows:
            print(f"{r[0]:>5} {r[1]:>5} " + " ".join(f"{r[idx].get(k, float('nan')):10.3f}" for k in keys))


if __name__ == "__main__":
    main()
