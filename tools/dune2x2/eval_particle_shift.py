#!/usr/bin/env python3
"""
Stage-3 particle segmentation scored per TRUE particle of the in-LAr nu interactions, (a) on true nu slices and
(b) on slices predicted by the slicer, for one file list (run it once per production to compare 6.5 and 6.2).

  python tools/dune2x2/eval_particle_shift.py --slicer-run <dir> --particle-run <dir> --list <filelist> --out x.npz

(b) for each true nu interaction (>= 20 points) take the slicer query that overlaps it most (whatever its class),
give its hits to Stage 3, and match the predicted instances to all true particles in that input. A true particle
that the slicer lost, or that no prediction matched, scores IoU 0 and a wrong class. IoU in (b) is computed against
ALL points of the true particle, so points the slicer dropped count against it.
Saved per true particle: p_file, p_spill, p_inter, p_part, cls, n (points), iou_true, pred_true, iou_pred, pred_pred;
per true slice: sl_file, sl_spill, sl_inter, sl_n, sl_comp (completeness of the chosen query), sl_pur (its purity),
sl_pnu (its nu probability).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pointcept.datasets import build_dataset  # noqa: E402
from pointcept.datasets.larformer import larformer_collate  # noqa: E402
from eval_contained_selection import load_model, GRID  # noqa: E402

PACK = lambda x: (x[:, 0] + 2000) * 16000000 + (x[:, 1] + 2000) * 4000 + (x[:, 2] + 2000)  # noqa: E731


def loop(model, ds, bs, workers, fn):
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, collate_fn=larformer_collate)
    i0 = 0
    with torch.no_grad():
        for b in dl:
            coord, sid, org = b["coord"].numpy(), b["slice_id"].numpy(), b["origin_label"].numpy()
            gts = b["gt_instances_per_event"]
            off = np.concatenate([[0], b["offset"].numpy()])
            bc = {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
            preds = model(bc)["predictions"]
            for j, p in enumerate(preds):
                sl = slice(off[j], off[j + 1])
                fn(i0 + j, p, coord[sl], sid[sl], org[sl], gts[j])
            i0 += len(preds)
    return i0


def pairs(p, gt, no_obj):
    """[(gt index, intersection, mask size, predicted class)] from the model's own Hungarian matching."""
    el, sp = p.get("eval_loss"), p.get("mask_logits", {}).get("spacepoint")
    if el is None or sp is None or not len(el["q_idx"]):
        return []
    m = (sp > 0)
    pc = p["class_logits"].argmax(-1)
    out = []
    for q, k in zip(el["q_idx"], el["k_idx"]):
        q, k = int(q), int(k)
        ti = torch.as_tensor(gt[k]["truth_indices"], device=m.device)
        out.append((k, int(m[q][ti].sum()), int(m[q].sum()), int(pc[q])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slicer-run", required=True)
    ap.add_argument("--particle-run", required=True)
    ap.add_argument("--ckpt", default="model_last.pth")
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    files = [l.strip() for l in open(a.list) if l.strip()]
    fidx = {os.path.basename(p): i for i, p in enumerate(files)}

    # ---------------------------------------------------------------- (a) Stage 3 on true nu slices
    pcfg, pmodel, p_noobj = load_model(a.particle_run, a.ckpt)
    d = dict(pcfg.data.val); d.update(split="val", data_list_file=a.list)
    ods = build_dataset(d)
    T = {}   # (file, spill, inter, part) -> [cls, n, iou_true, pred_true, iou_pred, pred_pred]

    def true_fn(i, p, coord, sid, org, gt):
        path, s = ods.data_list[i]
        key0 = (fidx[os.path.basename(path)], int(s), int(ods.sample_inter[i]))
        for g in gt:
            T[key0 + (int(g["primary_trackid"]),)] = [int(g["class_id"]), len(g["truth_indices"]), 0.0, -1, 0.0, -1]
        for k, inter, nm, pc in pairs(p, gt, p_noobj):
            r = T[key0 + (int(gt[k]["primary_trackid"]),)]
            r[2] = inter / max(nm + r[1] - inter, 1); r[3] = pc

    n = loop(pmodel, ods, a.batch_size, a.workers, true_fn)
    print("true slices", n, "true particles", len(T), flush=True)
    pmodel.cpu()

    # ---------------------------------------------------------------- Stage 2 on spills: best query per true nu slice
    scfg, slicer, s_noobj = load_model(a.slicer_run, a.ckpt)
    d = dict(scfg.data.val); d.update(split="val", data_list_file=a.list)
    sds = build_dataset(d)
    want = {}
    for i in range(len(ods.data_list)):
        path, s = ods.data_list[i]
        want.setdefault((os.path.basename(path), int(s)), []).append(int(ods.sample_inter[i]))
    SL, cells, cand = [], [], []

    def slicer_fn(i, p, coord, sid, org, gt):
        path, s = sds.data_list[i]
        ks = want.get((os.path.basename(path), int(s)), [])
        if not ks:
            return
        m = (p["mask_logits"]["spacepoint"] > 0).cpu().numpy()
        pr = p["class_logits"].float().softmax(-1).cpu().numpy()
        for k in ks:
            tk = sid == k
            ov = (m & tk[None]).sum(1)
            q = int(ov.argmax()) if len(ov) else -1
            row = [fidx[os.path.basename(path)], int(s), k, int(tk.sum()), 0.0, 0.0, 0.0]
            if q >= 0 and ov[q] > 0:
                row[4], row[5], row[6] = ov[q] / max(tk.sum(), 1), ov[q] / m[q].sum(), float(pr[q][0])
                cells.append(np.floor(coord[m[q]] / GRID).astype(np.int64)); cand.append(((path, s), tuple(row[:3])))
            SL.append(row)

    loop(slicer, sds, a.batch_size, a.workers, slicer_fn)
    print("true nu slices seen by the slicer", len(SL), "with a matching query", len(cand), flush=True)
    del slicer
    torch.cuda.empty_cache(); pmodel.cuda()

    # ---------------------------------------------------------------- (b) Stage 3 on the predicted slices
    d = dict(pcfg.data.val); d.update(split="val", data_list_file=a.list, sample_unit="spill", min_hits=1)
    pds = build_dataset(d)
    key = {(os.path.basename(p), int(s)): j for j, (p, s) in enumerate(pds.data_list)}
    pds.data_list = [pds.data_list[key[(os.path.basename(p), int(s))]] for (p, s), _ in cand]
    pds.hit_filter = lambda idx, pos: np.isin(PACK(np.floor(pos / GRID).astype(np.int64)), PACK(cells[idx]))

    def pred_fn(i, p, coord, sid, org, gt):
        f, s, k = cand[i][1]
        for kk, inter, nm, pc in pairs(p, gt, p_noobj):
            g = gt[kk]
            r = T.get((f, s, k, int(g["primary_trackid"]))) if int(g["interaction"]) == k else None
            if r is not None:
                r[4] = inter / max(nm + r[1] - inter, 1); r[5] = pc

    if cand:
        loop(pmodel, pds, a.batch_size, a.workers, pred_fn)
    K = np.array(list(T.keys())); V = np.array(list(T.values()), float); SL = np.array(SL, float)
    np.savez_compressed(a.out, p_file=K[:, 0], p_spill=K[:, 1], p_inter=K[:, 2], p_part=K[:, 3], cls=V[:, 0].astype(int),
                        n=V[:, 1].astype(int), iou_true=V[:, 2], pred_true=V[:, 3].astype(int), iou_pred=V[:, 4],
                        pred_pred=V[:, 5].astype(int), sl_file=SL[:, 0].astype(int), sl_spill=SL[:, 1].astype(int),
                        sl_inter=SL[:, 2].astype(int), sl_n=SL[:, 3].astype(int), sl_comp=SL[:, 4], sl_pur=SL[:, 5],
                        sl_pnu=SL[:, 6])
    c = V[:, 0]
    print(f"\n{a.list}\n{len(V)} true particles in {len(np.unique(K[:, :3], axis=0))} true nu slices")
    print(f"slicer: best-query completeness mean {SL[:, 4].mean():.3f}  purity mean {SL[:, 5].mean():.3f}  "
          f"slices with no query {(SL[:, 4] == 0).mean():.3f}")
    print("            mask IoU   class acc   matched   | per class IoU: e gamma mu pi p other")
    for name, i, j in (("true slices", 2, 3), ("pred slices", 4, 5)):
        pc = " ".join(f"{V[c == x, i].mean():.3f}" for x in range(6) if (c == x).any())
        print(f"{name}   {V[:, i].mean():.4f}     {(V[:, j] == c).mean():.4f}    {(V[:, j] >= 0).mean():.4f}   | {pc}")


if __name__ == "__main__":
    main()
