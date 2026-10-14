#!/usr/bin/env python3
"""Per-event validation counts for a finished linear probe (bootstrap-CI input).

The probe's SemSegEvaluator sums per-class intersection / union / target over
the whole 5,000-event val set and reports one dataset-level mIoU; the
per-event counts are discarded. This tool re-runs the frozen backbone + the
saved linear head(s) over the val set ONCE and stores, per event, the three
per-class count vectors, so that event-level (cluster) bootstrap CIs and
paired comparisons between backbones can be computed offline
(bootstrap_probe_ci.py) without touching a GPU again.

    probe_per_event_eval.py --probe-dir exp/probes/<run>/img<N> \
        [--heads best last] [--seed 0] [--num-workers 12] [--out <npz>]

- model / val pipeline / backbone snapshot come from <probe-dir>/config.py
  (the dumped config, options included, e.g. mup_base_head_dim);
- heads come from HEAD_ROOT/<run>/img<N>/head_<which>.pth
  (extract_probe_head.py); all requested heads share one backbone pass;
- the val pipeline is stochastic (GridSample 'train' mode, BiasedSphereCrop,
  drop_cosmics_prob); workers are seeded with pointcept's worker_init_fn and
  --seed, so two runs with the same seed / worker count see IDENTICAL crops,
  which is what makes the comparison between backbones paired. The output
  stores per-event n_points and target counts so pairing can be verified.
Output npz keys: intersection_<head>, union_<head> (N_events x K int64),
  target (N x K), n_points (N), class_names, run_id, images_seen_dir,
  weight, head_paths, seed, num_workers, batch_size, miou_<head> (float,
  dataset-level, for a sanity comparison with the probe log).
"""
import argparse, functools, os, sys, time
import numpy as np
import torch

HEAD_ROOT = "/cluster/tufts/wongjiradlab/twongj01/probe_heads"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--heads", nargs="+", default=["best", "last"])
    ap.add_argument("--head-root", default=HEAD_ROOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=None, help="default: cfg.batch_size_val")
    ap.add_argument("--out", default=None, help="default: <probe-dir>/per_event_val_seed<seed>.npz")
    ap.add_argument("--max-batches", type=int, default=None, help="debug: stop early")
    return ap.parse_args()


def load_backbone(model, weight_path):
    ck = torch.load(weight_path, map_location="cpu", weights_only=False)
    weight = {}
    for k, v in ck["state_dict"].items():
        if k.startswith("module."):
            k = k[7:]
        if not k.startswith("backbone."):  # SONATA pretrain snapshot -> SonataSegmentor layout
            k = "backbone." + k
        weight[k] = v
    info = model.load_state_dict(weight, strict=False)
    missing = [k for k in info.missing_keys if not k.startswith("seg_head.")]
    if missing:
        raise RuntimeError(f"backbone tensors missing from {weight_path}: {missing[:5]} ...")
    if info.unexpected_keys:
        print(f"[warn] {len(info.unexpected_keys)} unexpected keys ignored, e.g. {info.unexpected_keys[:3]}")
    return ck.get("epoch"), ck.get("iter_in_epoch")


def load_head(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in payload["state_dict"].items()}
    W, b = sd["seg_head.weight"], sd["seg_head.bias"]
    return W.cuda().float(), b.cuda().float(), payload


def per_event_counts(pred, target, offset, k, ignore_index):
    """pred/target (N,) long on GPU; offset = cumulative event ends. -> (E,K) x3 numpy int64."""
    inter, union, tgt = [], [], []
    start = 0
    for end in offset.tolist():
        p = pred[start:end].clone()
        t = target[start:end]
        p[t == ignore_index] = ignore_index
        i = torch.histc(p[p == t].float(), bins=k, min=0, max=k - 1)
        o = torch.histc(p.float(), bins=k, min=0, max=k - 1)
        g = torch.histc(t.float(), bins=k, min=0, max=k - 1)
        inter.append(i); union.append(o + g - i); tgt.append(g)
        start = end
    f = lambda L: torch.stack(L).long().cpu().numpy()
    return f(inter), f(union), f(tgt)


def main():
    args = parse()
    sys.path.insert(0, os.getcwd())
    from pointcept.utils.config import Config
    from pointcept.utils.env import set_seed
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, collate_fn
    from pointcept.engines.defaults import worker_init_fn

    probe_dir = os.path.abspath(args.probe_dir.rstrip("/"))
    img = os.path.basename(probe_dir)
    run = os.path.basename(os.path.dirname(probe_dir))
    cfg = Config.fromfile(os.path.join(probe_dir, "config.py"))
    K = cfg.data.num_classes
    ignore = cfg.data.ignore_index
    names = list(cfg.data.names)
    bs = args.batch_size or cfg.batch_size_val
    out = args.out or os.path.join(probe_dir, f"per_event_val_seed{args.seed}.npz")

    t0 = time.time()
    set_seed(args.seed)
    model = build_model(cfg.model).cuda().eval()
    ep, it = load_backbone(model, cfg.weight)
    print(f"[{run}/{img}] backbone {os.path.basename(cfg.weight)} (epoch {ep}, iter {it}) loaded in {time.time()-t0:.0f}s")

    heads, head_paths = {}, {}
    for w in args.heads:
        p = os.path.join(args.head_root, run, img, f"head_{w}.pth")
        W, b, payload = load_head(p)
        assert W.shape == (K, cfg.model.backbone_out_channels), W.shape
        heads[w] = (W, b); head_paths[w] = p
        print(f"  head_{w}: {p} (probe epoch {payload.get('epoch')}, logged best {payload.get('best_metric_value')})")

    ds = build_dataset(cfg.data.val)
    init_fn = functools.partial(worker_init_fn, num_workers=args.num_workers, rank=0, seed=args.seed)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=bs, shuffle=False, num_workers=args.num_workers, pin_memory=True,
        collate_fn=collate_fn, worker_init_fn=init_fn, drop_last=False)
    print(f"  val: {len(ds)} events, batch {bs}, {len(loader)} batches, {args.num_workers} workers, seed {args.seed}")

    acc = {w: ([], []) for w in heads}
    tgt_all, npts_all = [], []
    t1 = time.time()
    for bi, input_dict in enumerate(loader):
        if args.max_batches and bi >= args.max_batches:
            break
        for k in input_dict:
            if isinstance(input_dict[k], torch.Tensor):
                input_dict[k] = input_dict[k].cuda(non_blocking=True)
        with torch.no_grad():
            feat = model.backbone(input_dict, return_point=True)["point"].feat
            segment = input_dict["segment"]
            offset = input_dict["offset"]
            assert feat.shape[0] == segment.shape[0] == int(offset[-1])
            first = True
            for w, (W, b) in heads.items():
                pred = (feat.float() @ W.T + b).max(1)[1]
                i, u, g = per_event_counts(pred, segment, offset, K, ignore)
                acc[w][0].append(i); acc[w][1].append(u)
                if first:
                    tgt_all.append(g)
                    npts_all.append(np.diff(np.concatenate([[0], offset.cpu().numpy()])))
                    first = False
        if bi % 10 == 0:
            print(f"  batch {bi+1}/{len(loader)}  {time.time()-t1:.0f}s", flush=True)

    target = np.concatenate(tgt_all)
    n_points = np.concatenate(npts_all)
    payload = dict(target=target, n_points=n_points, class_names=np.array(names),
                   run_id=run, images_seen_dir=img, weight=cfg.weight, seed=args.seed,
                   num_workers=args.num_workers, batch_size=bs,
                   head_paths=np.array([head_paths[w] for w in heads]), heads=np.array(list(heads)))
    for w in heads:
        I = np.concatenate(acc[w][0]); U = np.concatenate(acc[w][1])
        iou = I.sum(0) / (U.sum(0) + 1e-10)
        payload[f"intersection_{w}"] = I; payload[f"union_{w}"] = U
        payload[f"miou_{w}"] = float(iou.mean())
        print(f"  head_{w}: dataset mIoU {iou.mean():.4f}  per-class " + " ".join(f"{n}={v:.3f}" for n, v in zip(names, iou)))
    np.savez_compressed(out, **payload)
    print(f"  wrote {out}  ({len(n_points)} events, {n_points.sum()} points, {time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
