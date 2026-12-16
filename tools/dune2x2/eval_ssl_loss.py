#!/usr/bin/env python3
"""
Sonata SSL loss of a pretraining checkpoint on held-out and training spills (overfitting check).

The pretraining loop has no validation pass. This tool rebuilds the model of a pretraining config, loads a full-state
checkpoint (student + EMA teacher + heads), and evaluates the *training* loss (same multi-view transform, same masking
at the schedule's base values, model in train mode, no gradient) on fixed random subsets of spills:

    <split>:<subset>   split = train | val,  subset = all | flagged | unflagged

"flagged" = spills with at least one contained cluster (tools/dune2x2/contained_activity_weights.py). The spill
subsets and the augmentation seeds are fixed, so numbers from different checkpoints are directly comparable. A
train-vs-val gap that is larger for a re-weighted run than for the trunk indicates memorisation of the up-weighted
spills.

Usage:
  python tools/dune2x2/eval_ssl_loss.py --config-file <cfg> --checkpoint <model/epoch_N.pth> --out <json> \
      [--sets val:flagged train:flagged ...] [--n-batches 30] [--batch-size 128]
"""
import argparse
import json
import os
import sys
from collections import OrderedDict, defaultdict
from functools import partial

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from pointcept.datasets import build_dataset  # noqa: E402
from pointcept.datasets.utils import point_collate_fn  # noqa: E402
from pointcept.engines.defaults import default_config_parser  # noqa: E402
from pointcept.models import build_model  # noqa: E402

W = "/cluster/tufts/wongjiradlab/twongj01/dune2x2/data/2x2/weights/MiniRun6.5_1E19_RHC.final.{}.contained.npz"


def flagged_set(path):
    z = np.load(path)
    return {(os.path.basename(str(p)), int(s)) for p, s, c in zip(z["path"], z["spill"], z["n_contained_clusters"])
            if c > 0}


def _seed_worker(worker_id, base=0):
    import random
    s = base + worker_id
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def build_subset(cfg, split, subset, n, seed, weight_files):
    d = dict(cfg.data.train)
    d.update(split=split, data_list_file=cfg.data.val["data_list_file"] if split == "val" else d["data_list_file"],
             loop=1)
    for k in ("contained_weight_file", "contained_weight", "resample_seed"):
        d.pop(k, None)
    ds = build_dataset(d)
    if subset != "all":
        fl = flagged_set(weight_files[split])
        want = subset == "flagged"
        ds.data_list = [(p, s) for p, s in ds.data_list if ((os.path.basename(p), s) in fl) == want]
    n_avail = len(ds.data_list)
    rng = np.random.default_rng(seed)
    pick = rng.choice(n_avail, size=min(n, n_avail), replace=False)
    ds.data_list = [ds.data_list[i] for i in sorted(pick)]
    return ds, n_avail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-file", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="+", default=["val:all", "train:all", "val:flagged", "train:flagged",
                                                  "val:unflagged", "train:unflagged"])
    ap.add_argument("--n-batches", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--train-weights", default=W.format("train"))
    ap.add_argument("--val-weights", default=W.format("val"))
    a = ap.parse_args()

    cfg = default_config_parser(a.config_file, None)
    model = build_model(cfg.model).cuda()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in ck["state_dict"].items())
    print("load:", model.load_state_dict(sd, strict=True), "epoch", ck.get("epoch"))
    # schedule values after warm-up (the checkpoints compared are all past it)
    model.mask_size, model.mask_ratio = model.mask_size_base, model.mask_ratio_base
    model.teacher_temp = model.teacher_temp_base
    model.train()

    res = dict(checkpoint=a.checkpoint, config=a.config_file, epoch=ck.get("epoch"), batch_size=a.batch_size, sets={})
    wf = dict(train=a.train_weights, val=a.val_weights)
    for name in a.sets:
        split, subset = name.split(":")
        ds, n_avail = build_subset(cfg, split, subset, a.n_batches * a.batch_size, a.seed, wf)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                                         collate_fn=partial(point_collate_fn, mix_prob=0), drop_last=True,
                                         worker_init_fn=partial(_seed_worker, base=a.seed))
        acc = defaultdict(list)
        torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
        with torch.no_grad():
            for batch in dl:
                batch = {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                out = model(batch)
                for k, v in out.items():
                    if torch.is_tensor(v) and v.numel() == 1:
                        acc[k].append(float(v))
        r = {k: dict(mean=float(np.mean(v)), sem=float(np.std(v, ddof=1) / np.sqrt(len(v)))) for k, v in acc.items()}
        r["n_batches"], r["n_spills_available"] = len(acc["loss"]), n_avail
        res["sets"][name] = r
        print(f"{name:16s} loss {r['loss']['mean']:.4f} +- {r['loss']['sem']:.4f}  "
              + " ".join(f"{k}={x['mean']:.4f}" for k, x in r.items() if isinstance(x, dict) and k != "loss")
              + f"  ({r['n_batches']} batches of {a.batch_size}, {n_avail} spills available)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
