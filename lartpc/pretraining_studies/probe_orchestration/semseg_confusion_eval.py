#!/usr/bin/env python3
"""Confusion matrix of a trained semantic-segmentation checkpoint on the val set.

Written for the supervised-ceiling question (PI 2026-11-09): the P05A.1 ceiling is
0.8576 mIoU over 8 classes while PiLArNet/PANDA quote ~0.95 over 5 classes (shower,
track, michel, delta, low-energy). This runs the checkpoint ONCE over the val set,
accumulates the K x K confusion matrix and reports (a) the native per-class IoU /
mIoU / point accuracy (sanity check against the training log), (b) the mIoU after
merging classes into coarser taxonomies, (c) the largest off-diagonal confusions.

    semseg_confusion_eval.py --config configs/lartpc/p05/supervised-ceiling-p05a1-mc-noghost.py \
        --weight sonata/p05/P05A.1-mc_noghost-s0/model/model_last.pth \
        --val-list lartpc/filelists/h5list_v3_mc_only_val_tufts.txt \
        --label-version precomplete --out <json>

The val pipeline is the config's (stochastic crops; seeded like probe_per_event_eval.py).
label_version: 'precomplete' restores the frozen July protocol the checkpoint was
trained and validated under (the shared MC tree is a pre/post-expansion mixture).
Taxonomies are defined in MERGES below as {new class: [native classes]}; native
classes not listed are dropped (ignored in both prediction and target).
"""
import argparse, functools, json, os, sys, time
import numpy as np
import torch

MERGES = {
    # PiLArNet / PANDA-style five classes
    "pilarnet5": {"shower": ["electron", "gamma"], "track": ["muon", "pion", "proton"],
                  "michel": ["michel"], "delta": ["delta"], "led": ["led"]},
    # same but with the label-defined low-energy class dropped
    "pilarnet4_noled": {"shower": ["electron", "gamma"], "track": ["muon", "pion", "proton"],
                        "michel": ["michel"], "delta": ["delta"]},
    # MicroBooNE 2D SSNet-style: tracks split by dE/dx class (HIP = proton, MIP = muon+pion)
    "ssnet2d5": {"shower": ["electron", "gamma"], "mip": ["muon", "pion"], "hip": ["proton"],
                 "michel": ["michel"], "delta": ["delta"]},
    "trackshower2": {"shower": ["electron", "gamma", "michel", "delta"], "track": ["muon", "pion", "proton"]},
}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--val-list", default=None, help="override data.val.data_list_file")
    ap.add_argument("--label-version", default=None, help="override data.val.label_version")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--out", required=True, help="json path (a .npy confusion matrix is written beside it)")
    return ap.parse_args()


def iou_from_confusion(C):
    """C[t, p] counts. -> per-class IoU, mIoU, point accuracy."""
    C = C.astype(np.float64)
    tp = np.diag(C); fn = C.sum(1) - tp; fp = C.sum(0) - tp
    iou = tp / np.maximum(tp + fn + fp, 1e-10)
    return iou, float(iou.mean()), float(tp.sum() / max(C.sum(), 1e-10))


def merge_confusion(C, names, merge):
    """Map native classes to merged ones; unlisted native classes are dropped (rows AND columns)."""
    new_names = list(merge)
    idx = {n: i for i, n in enumerate(names)}
    M = np.zeros((len(new_names), len(new_names)), dtype=np.int64)
    for a, srcs_a in merge.items():
        for b, srcs_b in merge.items():
            M[new_names.index(a), new_names.index(b)] = sum(C[idx[s], idx[t]] for s in srcs_a for t in srcs_b)
    return new_names, M


def main():
    args = parse()
    sys.path.insert(0, os.getcwd())
    from pointcept.utils.config import Config
    from pointcept.utils.env import set_seed
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, collate_fn
    from pointcept.engines.defaults import worker_init_fn

    cfg = Config.fromfile(args.config)
    if args.val_list:
        cfg.data.val.data_list_file = os.path.abspath(args.val_list)
    if args.label_version:
        cfg.data.val.label_version = args.label_version
    K = cfg.data.num_classes
    ignore = cfg.data.ignore_index
    names = list(cfg.data.names)
    bs = args.batch_size or cfg.batch_size_val

    t0 = time.time()
    set_seed(args.seed)
    model = build_model(cfg.model).cuda().eval()
    ck = torch.load(args.weight, map_location="cpu", weights_only=False)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ck["state_dict"].items()}
    info = model.load_state_dict(sd, strict=False)
    if info.missing_keys:
        raise RuntimeError(f"missing keys: {info.missing_keys[:5]} ... ({len(info.missing_keys)})")
    if info.unexpected_keys:
        print(f"[warn] {len(info.unexpected_keys)} unexpected keys ignored, e.g. {info.unexpected_keys[:3]}")
    print(f"loaded {args.weight} (epoch {ck.get('epoch')}) in {time.time()-t0:.0f}s; val label_version={cfg.data.val.get('label_version', 'asis')}")

    ds = build_dataset(cfg.data.val)
    init_fn = functools.partial(worker_init_fn, num_workers=args.num_workers, rank=0, seed=args.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=args.num_workers,
                                         pin_memory=True, collate_fn=collate_fn, worker_init_fn=init_fn, drop_last=False)
    print(f"val: {len(ds)} events, batch {bs}, {len(loader)} batches")

    C = torch.zeros(K * K, dtype=torch.int64, device="cuda")
    n_events = 0
    t1 = time.time()
    for bi, input_dict in enumerate(loader):
        if args.max_batches and bi >= args.max_batches:
            break
        for k in input_dict:
            if isinstance(input_dict[k], torch.Tensor):
                input_dict[k] = input_dict[k].cuda(non_blocking=True)
        with torch.no_grad():
            out = model(input_dict)
            pred = out["seg_logits"].max(1)[1]
            tgt = input_dict["segment"]
            m = tgt != ignore
            C += torch.bincount(tgt[m] * K + pred[m], minlength=K * K)
        n_events += int(input_dict["offset"].numel())
        if bi % 10 == 0:
            print(f"  batch {bi+1}/{len(loader)}  {time.time()-t1:.0f}s", flush=True)
    C = C.view(K, K).cpu().numpy()

    res = {"config": args.config, "weight": args.weight, "val_list": cfg.data.val.data_list_file,
           "label_version": cfg.data.val.get("label_version", "asis"), "seed": args.seed,
           "n_events": n_events, "n_points": int(C.sum()), "class_names": names}
    iou, miou, acc = iou_from_confusion(C)
    res["native"] = {"miou": miou, "all_acc": acc, "iou": dict(zip(names, map(float, iou))),
                     "target_fraction": dict(zip(names, map(float, C.sum(1) / C.sum())))}
    print(f"\nNATIVE {K} classes: mIoU {miou:.4f}  allAcc {acc:.4f}")
    for n, v, f in zip(names, iou, C.sum(1) / C.sum()):
        print(f"  {n:9s} IoU {v:.4f}  ({100*f:5.2f}% of points)")
    res["merged"] = {}
    for tag, merge in MERGES.items():
        mn, M = merge_confusion(C, names, merge)
        mi, mm, ma = iou_from_confusion(M)
        res["merged"][tag] = {"classes": mn, "miou": mm, "all_acc": ma, "iou": dict(zip(mn, map(float, mi)))}
        print(f"MERGED {tag:16s} mIoU {mm:.4f}  allAcc {ma:.4f}  " + " ".join(f"{n}={v:.3f}" for n, v in zip(mn, mi)))
    # row-normalised confusion and the largest off-diagonal confusions
    R = C / np.maximum(C.sum(1, keepdims=True), 1)
    res["confusion_counts"] = C.tolist()
    res["confusion_row_normalised"] = R.tolist()
    off = [(int(C[i, j]), names[i], names[j], float(R[i, j])) for i in range(K) for j in range(K) if i != j]
    off.sort(reverse=True)
    res["top_confusions"] = [{"true": a, "pred": b, "points": c, "fraction_of_true": r} for c, a, b, r in off[:15]]
    print("\nTOP CONFUSIONS (true -> predicted, points, fraction of the true class):")
    for c, a, b, r in off[:15]:
        print(f"  {a:9s} -> {b:9s} {c:11d}  {100*r:5.2f}%")
    print("\nROW-NORMALISED CONFUSION (rows = true, cols = predicted):")
    print("           " + " ".join(f"{n[:7]:>7s}" for n in names))
    for n, row in zip(names, R):
        print(f"  {n:9s}" + " ".join(f"{100*v:7.2f}" for v in row))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    np.save(args.out.replace(".json", "_confusion.npy"), C)
    print(f"\nwrote {args.out}  ({n_events} events, {C.sum()} points, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
