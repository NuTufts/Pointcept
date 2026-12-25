#!/usr/bin/env python3
"""
Compare Stage-3 particle runs trained with different instance labels, on the true nu slices of one file list.

  python tools/dune2x2/eval_particle_labels.py --runs <dir> [<dir> ...] --list <filelist> --out x.npz

The validation numbers of runs with different labels are not comparable, so every run is scored here against the same two
truths: "raw" (the converter's instances) and "clean" (NDLArLArFormerDataset, clean_track_instances=True). Predictions are the
active masks (argmax is not no_object, >= 3 points), matched to the true particles one to one by the largest summed mask
IoU, without the training matcher. An unmatched true particle has IoU 0 and a wrong class.
Per true class: mean IoU, found (IoU > 0.5), right class (any IoU > 0), found and right class.
Per predicted track (mu, pi, p): detached = share of masks with >= 3 points not linked to the largest piece by steps <= 3 cm,
module gaps bridged up to 8 cm (hits of both sides near the same gap); extra = share of masks with no true particle at
IoU > 0.5 against that truth.
Saved per run r and truth t: r<r>_<t>_{sample, part, cls, n, iou, pred}; samples are common to all runs.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from pointcept.datasets import build_dataset  # noqa: E402
from pointcept.datasets.larformer import larformer_collate  # noqa: E402
from larformer_chain import load_model, to_cuda  # noqa: E402

NAMES = ["e", "gamma", "mu", "pi", "p", "other"]


def detached_points(x, link=3.0, gap_link=8.0):
    """Points outside the largest piece of a mask; steps up to gap_link are allowed across x = 0 or z = 0."""
    p = cKDTree(x).query_pairs(gap_link, output_type="ndarray")
    a, b = x[p[:, 0]], x[p[:, 1]]
    ok = (((a - b) ** 2).sum(1) <= link ** 2) | (a[:, 0] * b[:, 0] < 0) | (a[:, 2] * b[:, 2] < 0)
    p = p[ok]
    lab = connected_components(coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(x),) * 2), directed=False)[1]
    return len(x) - np.bincount(lab).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ckpt", default="model_last.pth")
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out, ref = dict(runs=np.array(a.runs)), None
    for ri, run in enumerate(a.runs):
        cfg, model = load_model(run, a.ckpt)
        no_obj = int(model.loss_fn.no_object_class_id)
        d = dict(cfg.data.val)
        d.update(split="val", data_list_file=a.list)
        d.pop("clean_track_instances", None)
        raw, clean = (build_dataset(dict(d, clean_track_instances=c)) for c in (False, True))
        assert ref is None or ref == raw.data_list
        ref = raw.data_list
        GT = {}
        for t, ds in (("raw", raw), ("clean", clean)):
            dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers, collate_fn=lambda s: [
                [(g["primary_trackid"], g["class_id"], g["truth_indices"]) for g in x["gt_instances"]] for x in s])
            GT[t] = [g for b in dl for g in b]
        R = {t: [] for t in GT}
        E = {t: [] for t in GT}
        det, i = [], 0
        dl = torch.utils.data.DataLoader(raw, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                                         collate_fn=larformer_collate)
        with torch.no_grad():
            for b in dl:
                coord, off = b["coord"].numpy(), np.concatenate([[0], b["offset"].numpy()])
                for j, p in enumerate(model(to_cuda(b))["predictions"]):
                    x = coord[off[j]:off[j + 1]]
                    pc = p["class_logits"].argmax(-1).cpu().numpy()
                    M = (p["mask_logits"]["spacepoint"] > 0).cpu().numpy()
                    act = (pc != no_obj) & (M.sum(1) >= 3)
                    pc, M = pc[act], M[act]
                    for m, c in zip(M, pc):
                        if 2 <= c <= 4:
                            det.append((c, detached_points(x[m]) >= 3))
                    for t in GT:
                        gt = GT[t][i]
                        G = np.zeros((len(gt), len(x)), bool)
                        for g, (_, _, ti) in zip(G, gt):
                            g[ti] = True
                        inter = M.astype(np.float32) @ G.T.astype(np.float32)
                        iou = inter / np.maximum(M.sum(1)[:, None] + G.sum(1)[None] - inter, 1)
                        q, k = linear_sum_assignment(-iou)
                        best = {int(kk): (float(iou[qq, kk]), int(pc[qq])) for qq, kk in zip(q, k) if iou[qq, kk] > 0}
                        for kk, (pid, c, ti) in enumerate(gt):
                            R[t].append((i, pid, c, len(ti)) + best.get(kk, (0.0, -1)))
                        good = set(int(qq) for qq, kk in zip(q, k) if iou[qq, kk] > 0.5)
                        E[t] += [(c, qq not in good) for qq, c in enumerate(pc) if 2 <= c <= 4]
                    i += 1
        det = np.array(det)
        print(f"\n=== {run}  ({i} slices)")
        print("predicted tracks, detached >= 3 points: "
              + "  ".join(f"{NAMES[c]} {det[det[:, 0] == c, 1].mean():.3f}" for c in (2, 3, 4)))
        for t in GT:
            r, e = np.array(R[t], float), np.array(E[t])
            for n, col in zip(("sample", "part", "cls", "n", "iou", "pred"), r.T):
                out[f"r{ri}_{t}_{n}"] = col if n == "iou" else col.astype(int)
            print(f"truth {t:5s}  " + "extra: " + "  ".join(f"{NAMES[c]} {e[e[:, 0] == c, 1].mean():.3f}" for c in (2, 3, 4)))
            print("             n    IoU   found   class   found+class")
            for c in list(range(6)) + [None]:
                m = r[:, 2] == c if c is not None else np.ones(len(r), bool)
                f, k = r[m, 4] > 0.5, r[m, 5] == r[m, 2]
                print(f"  {NAMES[c] if c is not None else 'all':6s} {m.sum():6d}  {r[m, 4].mean():.3f}  {f.mean():.3f}   "
                      f"{k.mean():.3f}   {(f & k).mean():.3f}", flush=True)
        del model
        torch.cuda.empty_cache()
    np.savez_compressed(a.out, **out)


if __name__ == "__main__":
    main()
