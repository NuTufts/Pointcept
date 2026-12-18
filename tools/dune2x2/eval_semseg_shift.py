#!/usr/bin/env python3
"""
Frozen-backbone semseg inference on shifted samples (plan §7.2 use 1, milestone M5b).

Takes a finished linear-probe directory (config.py + seg_head_best.pth; the backbone is the snapshot named by
config.weight, or random init if that is None), runs it on any number of file lists and writes, per list, the
per-spill confusion matrices so that samples sharing edep-sim events can be compared spill by spill:

    <out>/<sample>.npz : file_index (S,), spill (S,), mc_event_id (S,), n_hits (S,), conf (S, C, C) [true, pred]

Usage:
  python tools/dune2x2/eval_semseg_shift.py --probe-dir <probe dir> --out <dir> \
      --lists cv65=<filelist> cv62=<filelist> ...
"""
import argparse
import os
import re
import sys
from collections import OrderedDict
from functools import partial

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from pointcept.datasets import build_dataset  # noqa: E402
from pointcept.datasets.utils import point_collate_fn  # noqa: E402
from pointcept.engines.defaults import default_config_parser  # noqa: E402
from pointcept.models import build_model  # noqa: E402


def _strip(sd):
    return OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd.items())


def load_model(probe_dir, ckpt=None):
    cfg = default_config_parser(os.path.join(probe_dir, "config.py"), None)
    model = build_model(cfg.model)
    if ckpt:  # fully trained model (e.g. the supervised ceiling): one checkpoint holds backbone and head
        info = model.load_state_dict(_strip(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]),
                                     strict=True)
        print("full checkpoint:", ckpt, info)
        return cfg, model.cuda().eval()
    w = cfg.get("weight", None)
    if w and os.path.isfile(w):
        sd = _strip(torch.load(w, map_location="cpu", weights_only=False)["state_dict"])
        if not next(iter(sd)).startswith("backbone."):
            sd = OrderedDict(("backbone." + k, v) for k, v in sd.items())
        info = model.load_state_dict(sd, strict=False)
        miss = [k for k in info.missing_keys if not k.startswith("seg_head")]
        print(f"backbone: {w}\n  missing (non-head) {len(miss)} {miss[:3]}  unexpected {len(info.unexpected_keys)}")
    else:
        print("backbone: random init (config.weight is", w, ")")
        torch.manual_seed(cfg.get("seed", 0) or 0)
    head = _strip(torch.load(os.path.join(probe_dir, "seg_head_best.pth"), map_location="cpu",
                             weights_only=False)["state_dict"])
    info = model.load_state_dict(head, strict=False)
    assert not info.unexpected_keys and not [k for k in info.missing_keys if k.startswith("seg_head")], info
    print("head:", {k: tuple(v.shape) for k, v in head.items()})
    return cfg, model.cuda().eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lists", nargs="+", required=True, help="name=filelist")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ckpt", default=None, help="full-model checkpoint, instead of config.weight + seg_head_best")
    ap.add_argument("--no-shuffle", action="store_true",
                    help="fixed serialisation orders (shuffle_orders=False on every module): deterministic encoder")
    ap.add_argument("--q-scale", type=float, default=1.0, help="multiply every hit charge by this at inference")
    ap.add_argument("--save-pred", action="store_true", help="also save the per-hit argmax (determinism checks)")
    a = ap.parse_args()
    cfg, model = load_model(a.probe_dir, a.ckpt)
    if a.no_shuffle:
        n = 0
        for m in model.modules():
            if getattr(m, "shuffle_orders", False):
                m.shuffle_orders = False
                n += 1
        print("shuffle_orders disabled on", n, "modules")
    C = cfg.data.num_classes
    os.makedirs(a.out, exist_ok=True)
    for item in a.lists:
        name, flist = item.split("=", 1)
        d = dict(cfg.data.val)
        d.update(split="val", data_list_file=flist)
        if a.q_scale != 1.0:
            d["strength_scale"] = d.get("strength_scale", 1.0) / a.q_scale
        np.random.seed(0)
        ds = build_dataset(d)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                                         collate_fn=partial(point_collate_fn, mix_prob=0),
                                         worker_init_fn=lambda w: np.random.seed(w))
        conf, preds = [], []
        with torch.no_grad():
            for b in dl:
                b = {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
                pred = model(b)["seg_logits"].argmax(1)
                seg = b["segment"].long()
                if a.save_pred:
                    preds.append(pred.cpu().numpy().astype(np.int8))
                off = b["offset"].tolist()
                bi = torch.zeros(len(seg), dtype=torch.long, device=seg.device)
                bi[torch.as_tensor(off[:-1], device=seg.device, dtype=torch.long)] = 1
                bi = bi.cumsum(0)
                ok = seg >= 0
                idx = bi[ok] * C * C + seg[ok] * C + pred[ok]
                conf.append(torch.bincount(idx, minlength=len(off) * C * C).view(len(off), C, C).cpu().numpy())
        conf = np.concatenate(conf)
        assert len(conf) == len(ds.data_list), (len(conf), len(ds.data_list))
        fidx = np.array([int(re.findall(r"\.(\d{7})\.", os.path.basename(p))[-1]) for p, _ in ds.data_list])
        spill = np.array([s for _, s in ds.data_list])
        # spill rows do not line up across productions: match on the generator spill id instead
        mcid = np.array([int(ds.h5(p)["spill"][s]["mc_event_id"]) for p, s in ds.data_list])
        np.savez_compressed(os.path.join(a.out, name + ".npz"), file_index=fidx, spill=spill, mc_event_id=mcid,
                            n_hits=conf.sum((1, 2)), conf=conf)
        if a.save_pred:
            np.save(os.path.join(a.out, name + ".pred.npy"), np.concatenate(preds))
        tot = conf.sum(0).astype(np.float64)
        iou = np.diag(tot) / np.maximum(tot.sum(0) + tot.sum(1) - np.diag(tot), 1)
        print(f"{name:28s} spills {len(conf):6d}  mIoU {iou.mean():.4f}  acc {np.diag(tot).sum() / tot.sum():.4f}  "
              + " ".join(f"{x:.3f}" for x in iou), flush=True)


if __name__ == "__main__":
    main()
