#!/usr/bin/env python3
"""Gradient-norm ratio of the Gram-anchoring term to the distillation terms (2026-11-20, sizing gram_loss_weight).

Loads one checkpoint, runs the TRAINING forward (train mode: masking, drop path, Gram teacher = a copy of the
loaded EMA teacher) on N batches and back-propagates each loss term separately onto the student backbone:
  ||grad gram_loss|| / ||grad (0.25 mask + 0.25 roll + 0.5 unmask)||  (per batch, mean +- sd)
so that gram_loss_weight x ratio = the anchor's gradient share. No trainer: schedulers are stubbed at their base
values and the model's step counter at 1 (gram_start_iter 0).
usage: gram_grad_ratio.py --run-dir <run> --weight model/epoch_5.pth [--n-batches 6] [--batch-size 48]
"""
import argparse, copy, functools, json, os, sys, time, types
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretext_val_loss import load_checkpoint, VAL_LIST  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--list", default=VAL_LIST)
    ap.add_argument("--n-batches", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def grad_norm(params):
    return float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in params if p.grad is not None)).item())


def main():
    args = parse()
    sys.path.insert(0, os.getcwd())
    from pointcept.utils.config import Config
    from pointcept.utils.env import set_seed
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.engines.defaults import worker_init_fn

    run_dir = os.path.abspath(args.run_dir.rstrip("/"))
    w = args.weight if os.path.isabs(args.weight) else os.path.join(run_dir, args.weight)
    cfg = Config.fromfile(os.path.join(run_dir, "config.py"))
    model = build_model(cfg.model).cuda()
    ep, it = load_checkpoint(model, w)
    print(f"loaded {os.path.relpath(w, run_dir)} (epoch {ep}, iter {it}); student_input {model.student_input} "
          f"target_mode {model.target_mode}", flush=True)
    model.train()
    model.mask_size, model.mask_ratio, model.teacher_temp = model.mask_size_base, model.mask_ratio_base, model.teacher_temp_base
    model.momentum_scheduler = types.SimpleNamespace(iter=1)   # step 0 -> gram active (gram_start_iter 0)
    model.gram_loss_weight, model.gram_start_iter, model.gram_teacher_refresh_iters = 1.0, 0, None
    params = [p for p in model.student.backbone.parameters() if p.requires_grad]
    dcfg = copy.deepcopy(cfg.data.train)
    dcfg.data_list_file, dcfg.loop = args.list, 1
    ds = build_dataset(dcfg)
    idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), args.n_batches * args.batch_size, replace=False))
    init_fn = functools.partial(worker_init_fn, num_workers=args.num_workers, rank=0, seed=args.seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=functools.partial(point_collate_fn, mix_prob=0), worker_init_fn=init_fn, drop_last=True)
    set_seed(args.seed)
    terms = ["mask_loss", "roll_mask_loss", "unmask_loss", "gram_loss"]
    weights = dict(mask_loss=model.mask_loss_weight, roll_mask_loss=model.roll_mask_loss_weight,
                   unmask_loss=model.unmask_loss_weight)
    rec = dict(values={t: [] for t in terms}, grad_norms={t: [] for t in terms}, distill_grad_norm=[], ratio=[])
    t0 = time.time()
    for bi, d in enumerate(loader):
        for k, v in d.items():
            if isinstance(v, torch.Tensor):
                d[k] = v.cuda(non_blocking=True)
        out = model(d)
        for t in terms:
            rec["values"][t].append(float(out[t].item()))
        for t in terms:
            model.zero_grad(set_to_none=True)
            out[t].backward(retain_graph=True)
            rec["grad_norms"][t].append(grad_norm(params))
        model.zero_grad(set_to_none=True)
        distill = sum(weights[t] * out[t] for t in terms[:-1])
        distill.backward()
        g_d = grad_norm(params)
        rec["distill_grad_norm"].append(g_d)
        rec["ratio"].append(rec["grad_norms"]["gram_loss"][-1] / g_d)
        model.zero_grad(set_to_none=True)
        print(f"batch {bi}: " + "  ".join(f"{t} {rec['values'][t][-1]:.4f} |g| {rec['grad_norms'][t][-1]:.3e}" for t in terms)
              + f"  |g distill| {g_d:.3e}  ratio gram/distill {rec['ratio'][-1]:.3e}  {time.time() - t0:.0f}s", flush=True)
    r = np.array(rec["ratio"])
    summ = dict(ratio_mean=float(r.mean()), ratio_sd=float(r.std()),
                gram_value_mean=float(np.mean(rec["values"]["gram_loss"])),
                weight_for_share={str(s): float(s / r.mean()) for s in (0.1, 0.3, 1.0)})
    print("\nratio ||grad gram|| / ||grad distill|| = %.3e +- %.1e; gram value %.4f" % (r.mean(), r.std(), summ["gram_value_mean"]))
    print("gram_loss_weight for a gradient share of 0.1 / 0.3 / 1.0 of the distillation gradient:",
          {k: f"{v:.1f}" for k, v in summ["weight_for_share"].items()})
    outp = args.out or os.path.join(run_dir, f"gram_grad_ratio_{os.path.basename(w).split('.')[0]}.json")
    json.dump(dict(run_dir=run_dir, weight=w, batch_size=args.batch_size, summary=summ, per_batch=rec), open(outp, "w"), indent=1)
    print("wrote", outp)


if __name__ == "__main__":
    main()
