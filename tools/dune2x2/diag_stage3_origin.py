#!/usr/bin/env python3
"""Why are Stage-3 start points poor? Runs the particle segmenter on the true nu slices of its validation set and
saves, per matched (prediction, true particle) pair, where the predicted start point lies relative to the particle.
  python tools/dune2x2/diag_stage3_origin.py <run_dir> <out.npz> [filelist]
All distances in cm."""
import os
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pointcept.datasets import build_dataset  # noqa: E402
from pointcept.engines.defaults import default_config_parser  # noqa: E402
from pointcept.models import build_model  # noqa: E402
from pointcept.models.LArFormer.trainer import larformer_collate  # noqa: E402
from pointcept.models.LArFormer.evaluator import LArFormerSlicerEvaluator as EV  # noqa: E402

run, out = sys.argv[1], sys.argv[2]
cfg = default_config_parser(os.path.join(run, "config.py"), None)
mc = dict(cfg.model); mc.pop("backbone_weight", None)
model = build_model(mc)
sd = torch.load(os.path.join(run, "model", "model_last.pth"), map_location="cpu", weights_only=False)
sd = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd["state_dict"].items())
print(model.load_state_dict(sd, strict=True))
model = model.cuda().eval()
for m in model.modules():
    if hasattr(m, "shuffle_orders"):
        m.shuffle_orders = False
d = dict(cfg.data.val)
if len(sys.argv) > 3:
    d.update(data_list_file=sys.argv[3])
ds = build_dataset(d)
S = float(ds.lf_scale)
dl = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False, num_workers=8, collate_fn=larformer_collate)
R = {k: [] for k in ("cls", "iou", "nhit", "ke", "e_start", "e_end", "length", "d_centroid", "d_gt_hit", "d_any_hit",
                     "d_mask_hit", "start_to_centroid", "start_to_slice_centroid", "pred_to_slice_centroid",
                     "best_mask_end", "pred", "start", "end", "sample")}
i0 = 0
with torch.no_grad():
    for b in dl:
        gts = b["gt_instances_per_event"]
        off = [0] + b["offset"].tolist()
        cn_all = b["coord_norm"].float()
        bc = {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
        preds = model(bc)["predictions"]
        for j, p in enumerate(preds):
            el, sp, po = p.get("eval_loss"), p.get("mask_logits", {}).get("spacepoint"), p.get("origin")
            if el is None or sp is None or po is None or not len(el["q_idx"]):
                continue
            q, k, ti = el["q_idx"], el["k_idx"], el["gt_truth_indices"]
            iou = EV._mask_iou_per_pair(sp, ti, q, k).cpu().numpy()
            X = cn_all[off[j]:off[j + 1]].numpy() * S          # slice hits, cm (slice frame)
            sc = X.mean(0)
            po = po.float().cpu().numpy() * S
            msk = (sp > 0).cpu().numpy()
            for n in range(len(q)):
                g = gts[j][int(k[n])]
                h = X[np.asarray(ti[int(k[n])].cpu())]
                st, en = g["origin_coord_norm"] * S, g["end_coord_norm"] * S
                pr = po[int(q[n])]
                c = h.mean(0)
                mh = X[msk[int(q[n])]]
                R["cls"].append(g["class_id"]); R["iou"].append(iou[n]); R["nhit"].append(len(h)); R["ke"].append(g["ke_mev"])
                R["e_start"].append(np.linalg.norm(pr - st)); R["e_end"].append(np.linalg.norm(pr - en))
                R["length"].append(np.linalg.norm(st - en)); R["d_centroid"].append(np.linalg.norm(pr - c))
                R["d_gt_hit"].append(np.sqrt(((h - pr) ** 2).sum(1).min()))
                R["d_any_hit"].append(np.sqrt(((X - pr) ** 2).sum(1).min()))
                R["d_mask_hit"].append(np.sqrt(((mh - pr) ** 2).sum(1).min()) if len(mh) else np.nan)
                R["start_to_centroid"].append(np.linalg.norm(st - c))
                R["start_to_slice_centroid"].append(np.linalg.norm(st - sc))
                R["pred_to_slice_centroid"].append(np.linalg.norm(pr - sc))
                # what a geometric rule could do: the predicted-mask hit farthest along the mask's principal axis,
                # taking the better of the two ends (an upper bound on "mask endpoint + correct end choice")
                if len(mh) >= 3:
                    u = np.linalg.svd(mh - mh.mean(0), full_matrices=False)[2][0]
                    t = (mh - mh.mean(0)) @ u
                    e = min(np.linalg.norm(mh[t.argmin()] - st), np.linalg.norm(mh[t.argmax()] - st))
                else:
                    e = np.nan
                R["best_mask_end"].append(e)
                R["pred"].append(pr); R["start"].append(st); R["end"].append(en); R["sample"].append(i0 + j)
        i0 += len(preds)
R = {k: np.asarray(v) for k, v in R.items()}
np.savez_compressed(out, **R)
names = ["e", "gamma", "mu", "pi", "p", "other"]
md = lambda x: float(np.nanmedian(x)) if len(x) else float("nan")  # noqa: E731
print(f"\n{len(R['cls'])} matched pairs")
print("class      n   err->start  err->end  closer-to-end  length  pred->centroid  pred->own-hit  pred->any-hit  "
      "start->centroid  best-mask-end")
for c in list(range(6)) + [-1]:
    m = (R["cls"] == c) if c >= 0 else np.ones(len(R["cls"]), bool)
    if not m.any():
        continue
    amb = m & (R["length"] > 5)
    print(f"{names[c] if c >= 0 else 'all':6s} {m.sum():5d}   {md(R['e_start'][m]):7.1f}  {md(R['e_end'][m]):8.1f}  "
          f"{(R['e_end'][amb] < R['e_start'][amb]).mean():10.2f}   {md(R['length'][m]):6.1f}  {md(R['d_centroid'][m]):10.1f}  "
          f"{md(R['d_gt_hit'][m]):12.1f}  {md(R['d_any_hit'][m]):12.1f}  {md(R['start_to_centroid'][m]):12.1f}  "
          f"{md(R['best_mask_end'][m]):10.1f}")
print("(closer-to-end: fraction of particles longer than 5 cm whose prediction is nearer the far end than the start)")
print("spread of predictions vs truth about the slice centroid (cm): pred median %.1f, true-start median %.1f" % (
    md(R["pred_to_slice_centroid"]), md(R["start_to_slice_centroid"])))
for lo, hi in ((0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)):
    m = (R["iou"] >= lo) & (R["iou"] < hi)
    print(f"IoU {lo:.2f}-{hi:.2f}: n {m.sum():5d}  err->start median {md(R['e_start'][m]):.1f}  pred->own-hit {md(R['d_gt_hit'][m]):.1f}")
