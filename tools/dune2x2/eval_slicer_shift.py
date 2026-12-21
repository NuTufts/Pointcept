#!/usr/bin/env python3
"""
LArFormer slicer inference on paired samples (shift study, plan §7): the per-spill quantities behind
LArFormerSlicerEvaluator (matched-pair mask IoU and class, nu-query purity counts, active queries), saved per spill
so two productions can be compared on the same generator spills (file index, mc_event_id).

  python tools/dune2x2/eval_slicer_shift.py --run-dir exp/dune2x2/larformer/slicer_v1_trunk --out <dir> \
      --lists cv65=<filelist> cv62=<filelist>
Output <out>/<name>.npz: per spill file_index, spill, mc_event_id, n_hits, n_gt, n_active, nu_q (queries predicting
nu), nu_q_hit (of those, overlapping a nu GT), loss; per matched pair pair_event, pair_iou, pair_gt, pair_pred,
pair_gt_hits; per query q_event, q_prob (class probabilities), q_nmask (hits in mask), q_nu_hits (of those, true nu
hits), q_gt (class of the matched GT slice or -1), q_iou.
"""
import argparse
import os
import re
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--ckpt", default="model_last.pth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lists", nargs="+", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--nu-class", type=int, default=0)
    a = ap.parse_args()
    cfg = default_config_parser(os.path.join(a.run_dir, "config.py"), None)
    mc = dict(cfg.model)
    mc.pop("backbone_weight", None)  # the checkpoint already holds the (frozen) backbone
    try:
        model = build_model(mc)
    except Exception as e:  # noqa: BLE001
        print("build without backbone_weight failed:", e)
        model = build_model(cfg.model)
    sd = torch.load(os.path.join(a.run_dir, "model", a.ckpt), map_location="cpu", weights_only=False)
    print("checkpoint epoch", sd.get("epoch"))
    sd = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd["state_dict"].items())
    print("load:", model.load_state_dict(sd, strict=True))
    model = model.cuda().eval()
    no_obj = int(model.loss_fn.no_object_class_id)
    os.makedirs(a.out, exist_ok=True)
    for item in a.lists:
        name, flist = item.split("=", 1)
        d = dict(cfg.data.val)
        d.update(split="val", data_list_file=flist)
        ds = build_dataset(d)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                                         collate_fn=larformer_collate)
        N = len(ds.data_list)
        ev = dict(n_hits=np.zeros(N, np.int64), n_gt=np.zeros(N, np.int64), n_active=np.zeros(N, np.int64),
                  nu_q=np.zeros(N, np.int64), nu_q_hit=np.zeros(N, np.int64), loss=np.full(N, np.nan))
        pe, pi, pg, pp, ph = [], [], [], [], []
        Q = dict(ev=[], prob=[], nmask=[], nu_hits=[], gt=[], iou=[])  # per query, for threshold scans
        i0 = 0
        with torch.no_grad():
            for b in dl:
                b = {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
                preds = model(b)["predictions"]
                nb = len(b["offset"])
                assert len(preds) == nb, (len(preds), nb)
                for j, p in enumerate(preds):
                    i = i0 + j
                    el = p.get("eval_loss")
                    cl = p.get("class_logits")
                    sp = p.get("mask_logits", {}).get("spacepoint")
                    if sp is not None:
                        ev["n_hits"][i] = sp.shape[1]
                    if cl is not None:
                        pc = cl.argmax(-1)
                        ev["n_active"][i] = int((pc != no_obj).sum())
                        ev["nu_q"][i] = int((pc == a.nu_class).sum())
                    if el is None or cl is None or sp is None:
                        continue
                    if isinstance(el.get("total"), torch.Tensor):
                        ev["loss"][i] = float(el["total"])
                    q, k, gc, ti = el["q_idx"], el["k_idx"], el["gt_classes"], el["gt_truth_indices"]
                    ev["n_gt"][i] = len(gc)
                    if len(q):
                        iou = EV._mask_iou_per_pair(sp, ti, q, k).cpu().numpy()
                        for n in range(len(q)):
                            pe.append(i); pi.append(iou[n]); pg.append(int(gc[int(k[n])]))
                            pp.append(int(pc[int(q[n])])); ph.append(int(ti[int(k[n])].numel()))
                    nu_gt = torch.zeros(sp.shape[1], dtype=torch.bool, device=sp.device)
                    for kk in range(len(gc)):
                        if int(gc[kk]) == a.nu_class and ti[kk].numel():
                            nu_gt[ti[kk].to(sp.device)] = True
                    for qq in (pc == a.nu_class).nonzero().flatten().tolist():
                        ev["nu_q_hit"][i] += int(((sp[qq] > 0) & nu_gt).any())
                    m = sp > 0
                    mgt = np.full(cl.shape[0], -1, np.int64)
                    miou = np.zeros(cl.shape[0], np.float32)
                    if len(q):
                        for n in range(len(q)):
                            mgt[int(q[n])] = int(gc[int(k[n])]); miou[int(q[n])] = iou[n]
                    Q["ev"].append(np.full(cl.shape[0], i)); Q["prob"].append(cl.float().softmax(-1).cpu().numpy())
                    Q["nmask"].append(m.sum(1).cpu().numpy()); Q["nu_hits"].append((m & nu_gt[None]).sum(1).cpu().numpy())
                    Q["gt"].append(mgt); Q["iou"].append(miou)
                i0 += nb
        assert i0 == N, (i0, N)
        fidx = np.array([int(re.findall(r"\.(\d{7})\.", os.path.basename(p))[-1]) for p, _ in ds.data_list])
        spill = np.array([s for _, s in ds.data_list])
        mcid = np.array([int(ds.h5(p)["spill"][s]["mc_event_id"]) for p, s in ds.data_list])
        pi, pg, pp = np.array(pi), np.array(pg), np.array(pp)
        np.savez_compressed(os.path.join(a.out, name + ".npz"), file_index=fidx, spill=spill, mc_event_id=mcid,
                            pair_event=np.array(pe), pair_iou=pi, pair_gt=pg, pair_pred=pp, pair_gt_hits=np.array(ph), no_object_class=no_obj,
                            q_event=np.concatenate(Q['ev']), q_prob=np.concatenate(Q['prob']),
                            q_nmask=np.concatenate(Q['nmask']), q_nu_hits=np.concatenate(Q['nu_hits']),
                            q_gt=np.concatenate(Q['gt']), q_iou=np.concatenate(Q['iou']),
                            **ev)
        nu = pg == a.nu_class
        print(f"{name:8s} spills {N} pairs {len(pi)} iou_mean {pi.mean():.4f} nu_iou {pi[nu].mean():.4f} "
              f"ext_iou {pi[~nu].mean():.4f} cls_acc {(pg == pp).mean():.4f} nu_acc {(pp[nu] == pg[nu]).mean():.4f} "
              f"nu_purity {ev['nu_q_hit'].sum() / max(ev['nu_q'].sum(), 1):.4f} active {ev['n_active'].mean():.2f}",
              flush=True)


if __name__ == "__main__":
    main()
