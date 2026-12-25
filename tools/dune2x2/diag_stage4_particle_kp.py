#!/usr/bin/env python3
"""Per-particle start / end point errors of the Stage-4 phase-2 model on true nu slices, by particle class.
  python tools/dune2x2/diag_stage4_particle_kp.py <run_dir> <out.npz> [filelist]"""
import os
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pointcept.datasets import build_dataset  # noqa: E402
from pointcept.datasets.larformer import larformer_collate  # noqa: E402
from pointcept.engines.defaults import default_config_parser  # noqa: E402
from pointcept.models import build_model  # noqa: E402
from pointcept.models.LArFormer.keypoint2_particle import KP_CLS_START, KP_CLS_END  # noqa: E402

run, out = sys.argv[1], sys.argv[2]
cfg = default_config_parser(os.path.join(run, "config.py"), None)
mc = dict(cfg.model); mc.pop("backbone_weight", None)
model = build_model(mc)
sd = torch.load(os.path.join(run, "model", "model_last.pth"), map_location="cpu", weights_only=False)
sd = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd["state_dict"].items())
print(model.load_state_dict(sd, strict=True))
model = model.cuda().eval()
d = dict(cfg.data.val)
if len(sys.argv) > 3:
    d.update(data_list_file=sys.argv[3])
ds = build_dataset(d)
S = float(ds.lf_scale)
dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=8, collate_fn=larformer_collate)
R = {k: [] for k in ("cls", "nhit", "length", "e_start", "e_end", "start_to_true_end", "end_to_true_start", "has_end",
                     "has_root", "p_start", "p_end", "vtx_err")}
with torch.no_grad():
    for b in dl:
        gts = b["gt_instances_per_event"]
        bc = {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
        preds = model(bc)["predictions"]
        for j, p in enumerate(preds):
            for r in (p.get("particle_kp") or []):
                g = gts[j][r["inst_idx"]]
                prob = r["class_logits"].float().softmax(-1).cpu().numpy()
                pos = r["pos"].float().cpu().numpy() * S
                st, en = g["start_coord_norm"] * S, g["end_coord_norm"] * S
                qs, qe = int(prob[:, KP_CLS_START].argmax()), int(prob[:, KP_CLS_END].argmax())
                R["cls"].append(g["class_id"]); R["nhit"].append(len(g["truth_indices"]))
                R["length"].append(np.linalg.norm(st - en)); R["has_end"].append(g["has_end"])
                R["has_root"].append(g["has_root_hits"])
                R["e_start"].append(np.linalg.norm(pos[qs] - st)); R["e_end"].append(np.linalg.norm(pos[qe] - en))
                R["start_to_true_end"].append(np.linalg.norm(pos[qs] - en))
                R["end_to_true_start"].append(np.linalg.norm(pos[qe] - st))
                R["p_start"].append(prob[qs, KP_CLS_START]); R["p_end"].append(prob[qe, KP_CLS_END])
R = {k: np.asarray(v, float) for k, v in R.items()}
np.savez_compressed(out, **R)
names = ["e", "gamma", "mu", "pi", "p", "other"]
print(f"\n{len(R['cls'])} true particles")
print("START  class      n   median  mean   <1cm   <3cm   >10cm | swapped (nearer the true end, tracks > 5 cm) | "
      "no-root-hit particles: median, >10cm")
for c in list(range(6)) + [-1]:
    m = (R["cls"] == c) if c >= 0 else np.ones(len(R["cls"]), bool)
    if not m.any():
        continue
    e = R["e_start"][m]
    t = m & (R["has_end"] > 0) & (R["length"] > 5)
    sw = (R["start_to_true_end"][t] < R["e_start"][t]).mean() if t.any() else float("nan")
    nr = m & (R["has_root"] == 0)
    print(f"       {names[c] if c >= 0 else 'all':6s} {m.sum():5d}  {np.median(e):6.2f} {e.mean():6.2f}  {(e < 1).mean():.3f}  "
          f"{(e < 3).mean():.3f}  {(e > 10).mean():.3f} | {sw:.3f} | "
          + (f"{np.median(R['e_start'][nr]):.2f}, {(R['e_start'][nr] > 10).mean():.3f} (n {nr.sum()})" if nr.any() else "-"))
print("END    class      n   median  mean   <1cm   <3cm   >10cm | swapped")
for c in list(range(2, 6)) + [-1]:
    m = ((R["cls"] == c) if c >= 0 else np.ones(len(R["cls"]), bool)) & (R["has_end"] > 0)
    if not m.any():
        continue
    e = R["e_end"][m]
    t = m & (R["length"] > 5)
    sw = (R["end_to_true_start"][t] < R["e_end"][t]).mean() if t.any() else float("nan")
    print(f"       {names[c] if c >= 0 else 'tracks':6s} {m.sum():5d}  {np.median(e):6.2f} {e.mean():6.2f}  {(e < 1).mean():.3f}  "
          f"{(e < 3).mean():.3f}  {(e > 10).mean():.3f} | {sw:.3f}")
print("START error by particle size (hits): ", "  ".join(
    f"{lo}-{hi}: med {np.median(R['e_start'][(R['nhit'] >= lo) & (R['nhit'] < hi)]):.2f} >10cm "
    f"{(R['e_start'][(R['nhit'] >= lo) & (R['nhit'] < hi)] > 10).mean():.3f}"
    for lo, hi in ((3, 10), (10, 30), (30, 100), (100, 10**6))))
big = R["e_start"] > 10
print("of the START misses > 10 cm: swapped with the true end %.3f; small (<10 hits) %.3f; no root hits %.3f" % (
    (R["start_to_true_end"][big] < 3).mean(), (R["nhit"][big] < 10).mean(), (R["has_root"][big] == 0).mean()))
