#!/usr/bin/env python3
"""Feature-geometry statistics of a frozen Sonata backbone on the probe val set.

Companion to probe_per_event_eval.py: same probe config (frozen teacher
backbone + up_cast features that the linear head reads), same stochastic val
pipeline seeded the same way, so two backbones are compared on identical crops.
Instead of applying a trained head it accumulates second-order statistics of
the head-input features and reports

  global geometry   effective rank exp(H(p_i)) of the feature covariance, the
                    participation ratio, variance fraction in the top 1/10/100
                    eigendirections, dims for 90% variance, mean feature norm;
  class geometry    per-class (ssnet) centroids, within-class effective rank,
                    tr(S_b)/tr(S_w), centroid cosine-similarity matrix, and the
                    pairwise separability |mu_i - mu_j| / pooled std along the
                    centroid axis;
  closed-form probe shrinkage-LDA fitted on the even batches of the val set,
                    scored (accuracy, per-class IoU, mIoU) on the odd batches --
                    an optimiser-free linear readout, so probe-fit noise is
                    removed from backbone-vs-backbone comparisons.

    feature_stats.py --probe-dir exp/probes/<run>/img<N> [--seed 0] [--num-workers 12]
        [--shrinkage 0.1] [--out <json>]

Writes <probe-dir>/feature_stats_seed<seed>.json (+ .npz with the spectra).
"""
import argparse, functools, json, os, sys, time
import numpy as np
import torch


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=None, help="default: cfg.batch_size_val")
    ap.add_argument("--shrinkage", type=float, default=0.1, help="LDA: (1-a) S_w + a tr(S_w)/D I")
    ap.add_argument("--max-batches", type=int, default=None, help="debug: stop early")
    ap.add_argument("--out", default=None, help="default <probe-dir>/feature_stats_seed<seed>.json")
    return ap.parse_args()


def load_backbone(model, weight_path):
    ck = torch.load(weight_path, map_location="cpu", weights_only=False)
    weight = {}
    for k, v in ck["state_dict"].items():
        if k.startswith("module."):
            k = k[7:]
        if not k.startswith("backbone."):
            k = "backbone." + k
        weight[k] = v
    info = model.load_state_dict(weight, strict=False)
    missing = [k for k in info.missing_keys if not k.startswith("seg_head.")]
    if missing:
        raise RuntimeError(f"backbone tensors missing from {weight_path}: {missing[:5]} ...")
    return ck.get("epoch"), ck.get("iter_in_epoch")


def spectrum_stats(cov):
    ev = np.linalg.eigvalsh(cov)[::-1]
    ev = np.clip(ev, 0, None)
    tot = ev.sum()
    p = ev / tot if tot > 0 else np.ones_like(ev) / len(ev)
    p = p[p > 0]
    eff_rank = float(np.exp(-(p * np.log(p)).sum()))
    pr = float(tot ** 2 / (ev ** 2).sum()) if tot > 0 else 0.0
    cum = np.cumsum(ev) / tot
    return dict(effective_rank=eff_rank, participation_ratio=pr,
                var_frac_top1=float(ev[0] / tot), var_frac_top10=float(ev[:10].sum() / tot),
                var_frac_top100=float(ev[:100].sum() / tot),
                dims_for_90pct=int(np.searchsorted(cum, 0.9) + 1), trace=float(tot)), ev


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
    K, ignore, names = cfg.data.num_classes, cfg.data.ignore_index, list(cfg.data.names)
    D = cfg.model.backbone_out_channels
    bs = args.batch_size or cfg.batch_size_val
    out = args.out or os.path.join(probe_dir, f"feature_stats_seed{args.seed}.json")
    t0 = time.time()
    set_seed(args.seed)
    model = build_model(cfg.model).cuda().eval()
    ep, it = load_backbone(model, cfg.weight)
    print(f"[{run}/{img}] backbone {os.path.basename(cfg.weight)} (epoch {ep}, iter {it}) D={D} loaded in {time.time()-t0:.0f}s", flush=True)
    ds = build_dataset(cfg.data.val)
    init_fn = functools.partial(worker_init_fn, num_workers=args.num_workers, rank=0, seed=args.seed)
    make_loader = lambda: torch.utils.data.DataLoader(
        ds, batch_size=bs, shuffle=False, num_workers=args.num_workers, pin_memory=True,
        collate_fn=collate_fn, worker_init_fn=init_fn, drop_last=False)
    dev = torch.device("cuda")
    f64 = dict(dtype=torch.float64, device=dev)
    # accumulators: [all, fit(even batches)] x (n, sum, sumsq) global and per class
    acc = {g: dict(n=torch.zeros(K + 1, **f64), s=torch.zeros(K + 1, D, **f64),
                   ss=torch.zeros(K + 1, D, D, **f64), norm=torch.zeros(K + 1, **f64))
           for g in ("all", "fit")}

    def features(input_dict):
        for k in input_dict:
            if isinstance(input_dict[k], torch.Tensor):
                input_dict[k] = input_dict[k].cuda(non_blocking=True)
        with torch.no_grad():
            feat = model.backbone(input_dict, return_point=True)["point"].feat.double()
        seg = input_dict["segment"]
        return feat, seg

    t1 = time.time(); nb = 0
    for bi, input_dict in enumerate(make_loader()):
        if args.max_batches and bi >= args.max_batches:
            break
        feat, seg = features(input_dict)
        groups = ("all", "fit") if bi % 2 == 0 else ("all",)
        with torch.no_grad():
            nrm = feat.norm(dim=1)
            for g in groups:
                a = acc[g]
                a["n"][K] += feat.shape[0]; a["s"][K] += feat.sum(0); a["ss"][K] += feat.T @ feat; a["norm"][K] += nrm.sum()
                for c in range(K):
                    m = seg == c
                    if m.any():
                        fc = feat[m]
                        a["n"][c] += fc.shape[0]; a["s"][c] += fc.sum(0); a["ss"][c] += fc.T @ fc; a["norm"][c] += nrm[m].sum()
        nb += 1
        if bi % 10 == 0:
            print(f"  pass 1 batch {bi+1}  {time.time()-t1:.0f}s", flush=True)

    def moments(a, c):
        n = a["n"][c].item(); mu = (a["s"][c] / max(n, 1)); cov = a["ss"][c] / max(n, 1) - torch.outer(mu, mu)
        return n, mu, cov

    res = dict(run_id=run, images_seen_dir=img, weight=cfg.weight, seed=args.seed, D=D, class_names=names,
               batches=nb, n_points=int(acc["all"]["n"][K].item()))
    # global geometry (all batches)
    n, mu, cov = moments(acc["all"], K)
    g, ev_all = spectrum_stats(cov.cpu().numpy())
    g["mean_feature_norm"] = float(acc["all"]["norm"][K].item() / n)
    res["global"] = g
    # class geometry (all batches)
    cls = {}; mus = []; covs = []; ns = []
    for c in range(K):
        nc, muc, covc = moments(acc["all"], c)
        ns.append(nc); mus.append(muc); covs.append(covc)
        if nc > D:
            sc, _ = spectrum_stats(covc.cpu().numpy())
            cls[names[c]] = dict(n_points=int(nc), within_effective_rank=sc["effective_rank"],
                                 within_participation_ratio=sc["participation_ratio"],
                                 mean_norm=float(acc["all"]["norm"][c].item() / nc))
    N_lab = sum(ns)
    Sw = sum(nc * covc for nc, covc in zip(ns, covs)) / N_lab
    mu_lab = sum(nc * muc for nc, muc in zip(ns, mus)) / N_lab
    Sb = sum(nc * torch.outer(muc - mu_lab, muc - mu_lab) for nc, muc in zip(ns, mus)) / N_lab
    M = torch.stack(mus); Mc = M - mu_lab
    cos = (torch.nn.functional.normalize(Mc, dim=1) @ torch.nn.functional.normalize(Mc, dim=1).T).cpu().numpy()
    sep = np.full((K, K), np.nan)
    for i in range(K):
        for j in range(K):
            if i != j and ns[i] > 0 and ns[j] > 0:
                d = mus[i] - mus[j]; dn = d.norm()
                u = d / dn
                var = 0.5 * (u @ covs[i] @ u + u @ covs[j] @ u)
                sep[i, j] = float(dn / torch.sqrt(var))
    res["classes"] = cls
    res["class_counts"] = {names[c]: int(ns[c]) for c in range(K)}
    res["trace_Sb_over_trace_Sw"] = float(torch.trace(Sb) / torch.trace(Sw))
    res["centroid_cosine"] = cos.round(4).tolist()
    res["pairwise_separability"] = np.round(sep, 3).tolist()
    res["mean_pairwise_separability"] = float(np.nanmean(sep))
    # shrinkage LDA on the fit half, scored on the odd batches (second pass, same crops)
    nsf, musf, covsf = zip(*(moments(acc["fit"], c) for c in range(K)))
    Nf = sum(nsf)
    Swf = sum(nc * covc for nc, covc in zip(nsf, covsf)) / Nf
    a = args.shrinkage
    Swf = (1 - a) * Swf + a * (torch.trace(Swf) / D) * torch.eye(D, **f64)
    Mf = torch.stack(musf)                           # K x D
    Wl = torch.linalg.solve(Swf, Mf.T)               # D x K
    prior = torch.tensor(nsf, **f64) / Nf
    bl = -0.5 * (Mf * Wl.T).sum(1) + torch.log(prior.clamp(min=1e-12))
    Wl32, bl32 = Wl.float(), bl.float()
    inter = torch.zeros(K, **f64); union = torch.zeros(K, **f64); correct = 0.0; total = 0.0
    t2 = time.time()
    for bi, input_dict in enumerate(make_loader()):
        if args.max_batches and bi >= args.max_batches:
            break
        if bi % 2 == 0:
            continue
        feat, seg = features(input_dict)
        with torch.no_grad():
            pred = (feat.float() @ Wl32 + bl32).argmax(1)
            valid = seg != ignore
            p, t = pred[valid], seg[valid]
            correct += float((p == t).sum()); total += float(valid.sum())
            for c in range(K):
                pc, tc = p == c, t == c
                inter[c] += float((pc & tc).sum()); union[c] += float((pc | tc).sum())
        if bi % 10 == 1:
            print(f"  pass 2 batch {bi+1}  {time.time()-t2:.0f}s", flush=True)
    iou = (inter / union.clamp(min=1)).cpu().numpy()
    res["lda"] = dict(shrinkage=a, fit_points=int(Nf), test_points=int(total), accuracy=float(correct / max(total, 1)),
                      miou=float(iou.mean()), per_class_iou={names[c]: float(iou[c]) for c in range(K)})
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(out.replace(".json", ".npz"), eigenvalues=ev_all, centroids=M.cpu().numpy(),
                        class_counts=np.array(ns), sep=sep, cos=cos)
    print(f"  global: eff.rank {g['effective_rank']:.1f}  PR {g['participation_ratio']:.1f}  dims90 {g['dims_for_90pct']}  "
          f"tr(Sb)/tr(Sw) {res['trace_Sb_over_trace_Sw']:.4f}  mean sep {res['mean_pairwise_separability']:.3f}")
    print(f"  LDA: acc {res['lda']['accuracy']:.4f} mIoU {res['lda']['miou']:.4f}  " + " ".join(f"{n}={v:.3f}" for n, v in zip(names, iou)))
    print(f"wrote {out}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
