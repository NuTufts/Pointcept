#!/usr/bin/env python3
"""Non-linear readouts of a frozen Sonata backbone (PI question 2026-11-20: is the late probe loss a loss of
INFORMATION or of LINEAR readability?). Same frozen backbone + up_cast features + val pipeline as feature_stats.py
(probe config in <probe-dir>/config.py, seeded identically), fit on the even val batches, scored on the odd ones:

  linear   softmax regression trained with the same loop as the MLP (the in-sample linear reference)
  knn      DINO-style weighted k-NN on L2-normalised features (k neighbours, votes exp(cos/tau))
  mlp      2-layer MLP (hidden H, GELU, dropout) trained with AdamW + cosine LR

The fit set is capped per class (--fit-per-class) so muon / ghost do not swamp the neighbour pool; the test set is a
deterministic uniform subsample (--test-points). Reports accuracy, per-class IoU and mIoU for each readout.
    nonlinear_probe.py --probe-dir exp/probes/<run>/img<N> [--out <json>]
"""
import argparse, functools, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feature_stats import load_backbone  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--fit-per-class", type=int, default=150_000, help="cap of fit points per class (reservoir, seeded)")
    ap.add_argument("--test-points", type=int, default=1_000_000, help="uniform deterministic subsample of the odd batches")
    ap.add_argument("--knn-k", type=int, default=20); ap.add_argument("--knn-tau", type=float, default=0.07)
    ap.add_argument("--mlp-hidden", type=int, default=1024); ap.add_argument("--mlp-dropout", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--train-batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--max-batches", type=int, default=None, help="debug")
    ap.add_argument("--out", default=None, help="default <probe-dir>/nonlinear_probe_seed<seed>.json")
    return ap.parse_args()


def iou_table(pred, y, K):
    conf = torch.bincount(y * K + pred, minlength=K * K).view(K, K).double()
    inter = conf.diag(); union = conf.sum(0) + conf.sum(1) - inter
    iou = (inter / union.clamp(min=1)).cpu().numpy()
    return dict(accuracy=float(inter.sum() / conf.sum()), miou=float(iou.mean()), per_class_iou=iou)


def train_head(head, Xf, yf, Xt, K, args, dev, log):
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    n = Xf.shape[0]; t0 = time.time()
    head.train()
    for step in range(args.steps):
        idx = torch.randint(0, n, (args.train_batch,), generator=g).to(dev)
        loss = F.cross_entropy(head(Xf[idx].float()), yf[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 1000 == 0 or step == args.steps - 1:
            log(f"    {head.__class__.__name__} step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    head.eval(); preds = []
    with torch.no_grad():
        for i in range(0, Xt.shape[0], 65536):
            preds.append(head(Xt[i:i + 65536].float()).argmax(1))
    return torch.cat(preds)


class Linear(nn.Module):
    def __init__(self, D, K):
        super().__init__(); self.norm = nn.BatchNorm1d(D, affine=False); self.fc = nn.Linear(D, K)

    def forward(self, x):
        return self.fc(self.norm(x))


class MLP(nn.Module):
    def __init__(self, D, K, H, p):
        super().__init__(); self.norm = nn.BatchNorm1d(D, affine=False)
        self.net = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Dropout(p), nn.Linear(H, H), nn.GELU(), nn.Dropout(p), nn.Linear(H, K))

    def forward(self, x):
        return self.net(self.norm(x))


def knn_predict(Xf, yf, Xt, K, k, tau, dev):
    Xf = F.normalize(Xf.float(), dim=1).half(); preds = []
    for i in range(0, Xt.shape[0], 1024):
        q = F.normalize(Xt[i:i + 1024].float(), dim=1).half()
        sim = q @ Xf.T  # (b, Nf)
        top, idx = sim.topk(k, dim=1)
        w = torch.exp(top.float() / tau)
        votes = torch.zeros(q.shape[0], K, device=dev).scatter_add_(1, yf[idx], w)
        preds.append(votes.argmax(1))
    return torch.cat(preds)


def main():
    args = parse()
    sys.path.insert(0, os.getcwd())
    from pointcept.utils.config import Config
    from pointcept.utils.env import set_seed
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, collate_fn
    from pointcept.engines.defaults import worker_init_fn

    probe_dir = os.path.abspath(args.probe_dir.rstrip("/")); img = os.path.basename(probe_dir); run = os.path.basename(os.path.dirname(probe_dir))
    cfg = Config.fromfile(os.path.join(probe_dir, "config.py"))
    K, names = cfg.data.num_classes, list(cfg.data.names); D = cfg.model.backbone_out_channels
    bs = args.batch_size or cfg.batch_size_val
    out = args.out or os.path.join(probe_dir, f"nonlinear_probe_seed{args.seed}.json")
    log = lambda s: print(s, flush=True)
    t0 = time.time(); set_seed(args.seed)
    model = build_model(cfg.model).cuda().eval()
    ep, it = load_backbone(model, cfg.weight)
    log(f"[{run}/{img}] backbone {os.path.basename(cfg.weight)} (epoch {ep}, iter {it}) D={D} loaded in {time.time() - t0:.0f}s")
    ds = build_dataset(cfg.data.val)
    init_fn = functools.partial(worker_init_fn, num_workers=args.num_workers, rank=0, seed=args.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=args.num_workers, pin_memory=True,
                                         collate_fn=collate_fn, worker_init_fn=init_fn, drop_last=False)
    dev = torch.device("cuda")
    rng = np.random.default_rng(args.seed)
    # reservoir per class for the fit set (even batches); uniform reservoir for the test set (odd batches)
    fit_X = [torch.empty(0, D, dtype=torch.float16, device=dev) for _ in range(K)]; fit_seen = [0] * K
    test_X = torch.empty(0, D, dtype=torch.float16, device=dev); test_y = torch.empty(0, dtype=torch.long, device=dev); test_seen = 0
    t1 = time.time()
    for bi, input_dict in enumerate(loader):
        if args.max_batches and bi >= args.max_batches:
            break
        for kk in input_dict:
            if isinstance(input_dict[kk], torch.Tensor):
                input_dict[kk] = input_dict[kk].cuda(non_blocking=True)
        with torch.no_grad():
            feat = model.backbone(input_dict, return_point=True)["point"].feat.half()
        seg = input_dict["segment"]; ok = seg >= 0
        feat, seg = feat[ok], seg[ok]
        if bi % 2 == 0:
            for c in range(K):
                fc = feat[seg == c]
                if fc.shape[0] == 0:
                    continue
                cap = args.fit_per_class; have = fit_X[c].shape[0]
                if have < cap:  # fill
                    take = min(cap - have, fc.shape[0]); fit_X[c] = torch.cat([fit_X[c], fc[:take]]); fc = fc[take:]
                if fc.shape[0]:  # reservoir replacement
                    seen = fit_seen[c] + (cap if have < cap else 0)
                    j = torch.from_numpy(rng.integers(0, fit_seen[c] + fc.shape[0] + cap, fc.shape[0])).to(dev)
                    sel = j < cap
                    if sel.any():
                        fit_X[c][j[sel]] = fc[sel]
                fit_seen[c] += fc.shape[0]
        else:
            n = feat.shape[0]; cap = args.test_points; have = test_X.shape[0]
            if have < cap:
                take = min(cap - have, n); test_X = torch.cat([test_X, feat[:take]]); test_y = torch.cat([test_y, seg[:take]]); feat, seg = feat[take:], seg[take:]
            if feat.shape[0]:
                j = torch.from_numpy(rng.integers(0, test_seen + feat.shape[0] + cap, feat.shape[0])).to(dev); sel = j < cap
                if sel.any():
                    test_X[j[sel]] = feat[sel]; test_y[j[sel]] = seg[sel]
            test_seen += n
        if bi % 20 == 0:
            log(f"  batch {bi + 1}  fit {sum(x.shape[0] for x in fit_X):,}  test {test_X.shape[0]:,}  ({time.time() - t1:.0f}s)")
    Xf = torch.cat(fit_X); yf = torch.cat([torch.full((x.shape[0],), c, dtype=torch.long, device=dev) for c, x in enumerate(fit_X)])
    perm = torch.from_numpy(rng.permutation(Xf.shape[0])).to(dev); Xf, yf = Xf[perm], yf[perm]
    log(f"fit {Xf.shape[0]:,} points (per class " + " ".join(f"{names[c]}={fit_X[c].shape[0]:,}/{fit_seen[c]:,}" for c in range(K)) + f"), test {test_X.shape[0]:,} of {test_seen:,}")
    res = dict(run_id=run, img=img, weight=cfg.weight, epoch=ep, iter_in_epoch=it, D=int(D), fit_points=int(Xf.shape[0]),
               fit_per_class={names[c]: int(fit_X[c].shape[0]) for c in range(K)}, test_points=int(test_X.shape[0]), args=vars(args), readouts={})
    torch.manual_seed(args.seed)
    for name, make in (("linear", lambda: Linear(D, K)), ("mlp", lambda: MLP(D, K, args.mlp_hidden, args.mlp_dropout))):
        t2 = time.time(); pred = train_head(make().to(dev), Xf, yf, test_X, K, args, dev, log)
        r = iou_table(pred, test_y, K); r["seconds"] = time.time() - t2
        res["readouts"][name] = dict(r, per_class_iou={names[c]: float(v) for c, v in enumerate(r["per_class_iou"])})
        log(f"  {name:>6s}: acc {r['accuracy']:.4f} mIoU {r['miou']:.4f}  " + " ".join(f"{names[c]}={v:.3f}" for c, v in enumerate(r["per_class_iou"])))
    t2 = time.time(); pred = knn_predict(Xf, yf, test_X, K, args.knn_k, args.knn_tau, dev)
    r = iou_table(pred, test_y, K); r["seconds"] = time.time() - t2
    res["readouts"]["knn"] = dict(r, per_class_iou={names[c]: float(v) for c, v in enumerate(r["per_class_iou"])})
    log(f"  {'knn':>6s}: acc {r['accuracy']:.4f} mIoU {r['miou']:.4f}  " + " ".join(f"{names[c]}={v:.3f}" for c, v in enumerate(r["per_class_iou"])) + f"  ({r['seconds']:.0f}s)")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"wrote {out}  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
