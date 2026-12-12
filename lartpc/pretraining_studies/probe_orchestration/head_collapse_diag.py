#!/usr/bin/env python3
"""Where does a Sonata run that sits at loss = ln(4096) actually live? (2026-11-08, tt03s021 / tt02s014 LR tests)

loss == ln K to 1e-4 means the student's prototype posterior p is uniform for every point; with
L2-normalised head features and unit-norm prototypes that is only possible if the head MLP output
is numerically zero (normalize() then returns x/eps ~ 0 -> all logits 0).  The prototypes of the
collapsed checkpoints are at their init values (proto_geom check), so this script runs a few
batches through a checkpoint and records, for the student and teacher mask/unmask heads:
  * backbone feature norm entering the head           (hook: head input)
  * hidden pre-GELU activations: fraction > 0, mean   (hook: head.mlp[0] output)
  * head MLP output norm before normalisation         (hook: head.mlp output)
  * logit std per point at the student temperature and the mean entropy of softmax(sim / student_temp)
plus the module's own loss terms.  Usage:
    head_collapse_diag.py <run-dir> <weight> [<run-dir> <weight> ...] [--max-batches 2] [--n-events 96]
"""
import argparse, copy, functools, math, os, sys
import numpy as np
import torch


def load(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    return ck.get("epoch"), ck.get("iter"), missing, unexpected


class Rec:
    def __init__(self, model):
        self.h, self.stats = [], {}
        for side in ("student", "teacher"):
            for hn in ("mask_head", "unmask_head"):
                head = getattr(getattr(model, side), hn, None)
                if head is None:
                    continue
                tag = f"{side}.{hn}"
                self.h.append(head.register_forward_hook(functools.partial(self._head, tag)))
                self.h.append(head.mlp[0].register_forward_hook(functools.partial(self._hidden, tag)))
                self.h.append(head.mlp.register_forward_hook(functools.partial(self._mlp_out, tag)))

    def _acc(self, tag, key, val):
        self.stats.setdefault(tag, {}).setdefault(key, []).append(float(val))

    def _head(self, tag, mod, inp, out):
        f = inp[0].detach().float()
        self._acc(tag, "in_norm_mean", f.norm(dim=-1).mean()); self._acc(tag, "in_norm_min", f.norm(dim=-1).min())
        self._acc(tag, "in_std_across_points", f.std(dim=0).mean())   # 0 if every point has the same feature
        s = out.detach().float()                                         # cosine similarities (n, K)
        self._acc(tag, "cos_std_per_point", s.std(dim=-1).mean()); self._acc(tag, "cos_absmax", s.abs().max())
        self.sims[tag] = s

    def _hidden(self, tag, mod, inp, out):
        h = out.detach().float()
        self._acc(tag, "hidden_frac_pos", (h > 0).float().mean()); self._acc(tag, "hidden_mean", h.mean()); self._acc(tag, "hidden_std", h.std())

    def _mlp_out(self, tag, mod, inp, out):
        x = out.detach().float().norm(dim=-1)
        self._acc(tag, "mlp_out_norm_mean", x.mean()); self._acc(tag, "mlp_out_norm_min", x.min()); self._acc(tag, "mlp_out_norm_max", x.max())

    def reset(self):
        self.sims = {}

    def close(self):
        for h in self.h:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="run-dir weight run-dir weight ...")
    ap.add_argument("--max-batches", type=int, default=2)
    ap.add_argument("--n-events", type=int, default=96)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()
    assert len(args.pairs) % 2 == 0
    sys.path.insert(0, os.getcwd())
    from pointcept.utils.config import Config
    from pointcept.utils.env import set_seed
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.engines.defaults import worker_init_fn
    for run_dir, weight in zip(args.pairs[::2], args.pairs[1::2]):
        run_dir = os.path.abspath(run_dir.rstrip("/"))
        weight = weight if os.path.isabs(weight) else os.path.join(run_dir, weight)
        cfg = Config.fromfile(os.path.join(run_dir, "config.py"))
        model = build_model(cfg.model).cuda()
        ep, it, missing, unexpected = load(model, weight)
        model.mask_size, model.mask_ratio, model.teacher_temp = model.mask_size_base, model.mask_ratio_base, model.teacher_temp_base
        model.eval()
        print(f"\n==== {os.path.basename(run_dir)}  {os.path.relpath(weight, run_dir)}  epoch {ep} iter {it}  "
              f"teacher_temp {model.teacher_temp} student_temp {model.student_temp}  missing {len(missing)} unexpected {len(unexpected)}", flush=True)
        if missing or unexpected:
            print("   missing:", missing[:5], " unexpected:", unexpected[:5])
        dcfg = copy.deepcopy(cfg.data.train); dcfg.loop = 1
        ds = build_dataset(dcfg)
        idx = np.sort(np.random.RandomState(12345).choice(len(ds), min(args.n_events, len(ds)), replace=False))
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=48, shuffle=False,
                                             num_workers=args.num_workers, collate_fn=functools.partial(point_collate_fn, mix_prob=0),
                                             worker_init_fn=functools.partial(worker_init_fn, num_workers=args.num_workers, rank=0, seed=0), drop_last=False)
        set_seed(0)
        rec = Rec(model)
        K = int(cfg.model.head_num_prototypes); ts = float(model.student_temp)
        losses = {}
        for bi, d in enumerate(loader):
            if bi >= args.max_batches:
                break
            d = {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
            rec.reset()
            with torch.no_grad():
                od = model(d)
            for k, v in od.items():
                losses.setdefault(k, []).append(float(v))
            for tag, s in rec.sims.items():
                z = s / ts
                p = torch.softmax(z, dim=-1)
                H = -(p * torch.log(p + 1e-12)).sum(-1)
                rec._acc(tag, "logit_std_per_point", z.std(dim=-1).mean()); rec._acc(tag, "H(p)_student_temp", H.mean())
        rec.close()
        print("   loss terms:", " ".join(f"{k} {np.mean(v):.4f}" for k, v in losses.items()), f"  ln K = {math.log(K):.4f}")
        for tag, st in rec.stats.items():
            print(f"   {tag:22s} " + "  ".join(f"{k} {np.mean(v):.4g}" for k, v in st.items()), flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
