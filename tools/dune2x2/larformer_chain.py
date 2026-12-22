#!/usr/bin/env python3
"""
LArFormer chain for the 2x2: slicer (Stage 2) -> particle segmenter (Stage 3) -> keypoints (Stage 4) on PREDICTED
inputs, written once for the selection and reco tools. No containment or wall cut is applied here.

  python tools/dune2x2/larformer_chain.py --list <points filelist> --out <out.npz> [--mode slicer|nu_slice]
      [--slicer-run ...] [--particle-run ...] [--vertex-run ...] [--kp-run ...] [--pnu-min 0.3] [--nmin 30]

mode "slicer" (default): the slicer runs on whole spills; every predicted slice with p(nu) >= --pnu-min and >= --nmin
points becomes one chain slice. Its hits are all spill hits whose 0.3 cm grid cell is in the slicer mask, then the
usual 0.3 cm dedup (NDLArLArFormerDataset.hit_filter). mode "nu_slice": one chain slice per true in-LAr nu interaction
with >= 20 hits (oracle slicing, same output format; slicer fields are -1).
Stage 3, Stage 4 phase 1 (nu vertex, dense spacepoint head) and Stage 4 phase 2 (per-particle start/end, run on Stage 3's
predicted masks via particle_instances_per_event) all run on the same slice sample.

Output npz (positions in cm, detector frame; "flat + off" = concatenated arrays with an (n+1,) offsets array):
  files (str), mode
  slices (n_s):  sl_file (index into files), sl_spill, sl_query (slicer query, -1 in nu_slice mode),
                 sl_prob (slicer class probs: nu, external, no_object; -1 in nu_slice mode),
                 sl_nmask_slicer (points in the slicer mask, slicer sample), sl_npts (points in the chain sample),
                 sl_hit_off + sl_hits (flat: row in the points file's spill hit table, after dedup),
                 sl_pos (flat, aligned with sl_hits: hit position cm), sl_vtx_score (flat, aligned: phase-1 nu_vertex
                 sigmoid per hit), sl_vtx (decoded vertex: score-weighted mean of hits with score > 0.3, else the
                 argmax hit), sl_vtx_max (max score);
                 truth: sl_kmaj (majority interaction, spill-local row of `inter`, -1 none), sl_nkmaj (slice points
                 from it), sl_nlab (slice points with any interaction label), sl_kmaj_npts (that interaction's points
                 in the same sample, so completeness = sl_nkmaj / sl_kmaj_npts, purity = sl_nkmaj / sl_npts),
                 sl_kmaj_origin (1 in-LAr nu, 2 external, 0 unknown). In "slicer" mode the counts use the slicer's
                 sample (points of interactions with >= 10 points), in "nu_slice" mode the chain sample.
  instances (n_i): in_slice (row in slices), in_query (Stage 3 query), in_prob (7: e, gamma, mu, pi, p, other,
                 no_object), in_mask_off + in_mask (flat: indices into the slice's hits, i.e. into
                 sl_hits[sl_hit_off[s]:sl_hit_off[s+1]]). Active = argmax != no_object and >= 3 points. Masks are the
                 raw Stage 3 masks (mask logit > 0): a hit can belong to two instances, or to none.
                 in_start, in_end (3): phase-2 query with the highest START / END probability; in_start_prob,
                 in_end_prob (3: start, end, no_object probabilities of that query).
                 truth: in_match_part (row of the spill's `part` table with the best mask IoU, -1 none),
                 in_match_iou.
"""
import argparse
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

E = "exp/dune2x2/larformer/"
GRID = 0.3
VTX_THRESH = 0.3


def load_model(run_dir, ckpt="model_last.pth"):
    cfg = default_config_parser(os.path.join(run_dir, "config.py"), None)
    mc = dict(cfg.model)
    mc.pop("backbone_weight", None)
    model = build_model(mc)
    sd = torch.load(os.path.join(run_dir, "model", ckpt), map_location="cpu", weights_only=False)
    sd = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd["state_dict"].items())
    print(run_dir, "epoch", sd.get("epoch"), model.load_state_dict(sd, strict=True), flush=True)
    return cfg, model.cuda().eval()


def collate(samples):
    b = larformer_collate(samples)
    b["_hit_index"] = [s["hit_index"] for s in samples]
    b["_interaction"] = [s["interaction"] for s in samples]
    return b


def to_cuda(b):
    return {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()
            if not k.startswith("_")}


def slicer_pass(a, files, fidx):
    """Slicer on whole spills -> candidate list [(data_list entry, query, probs, nmask, cells, truth...)]."""
    cfg, slicer = load_model(a.slicer_run)
    d = dict(cfg.data.val)
    d.update(split="val", data_list_file=a.list)
    ds = build_dataset(d)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                                     collate_fn=larformer_collate)
    cands = []
    i0 = 0
    with torch.no_grad():
        for bi, b in enumerate(dl):
            coord = b["coord"].numpy()
            sid_all, org_all = b["slice_id"].numpy(), b["origin_label"].numpy()
            off = np.concatenate([[0], b["offset"].numpy()])
            preds = slicer(to_cuda(b))["predictions"]
            for j, p in enumerate(preds):
                sl = slice(off[j], off[j + 1])
                c, sid, org = coord[sl], sid_all[sl], org_all[sl]
                prob = p["class_logits"].float().softmax(-1).cpu().numpy()
                m = (p["mask_logits"]["spacepoint"] > 0).cpu().numpy()
                nm = m.sum(1)
                for qq in np.nonzero((prob[:, 0] >= a.pnu_min) & (nm >= a.nmin))[0]:
                    lab = sid[m[qq]]
                    lab = lab[lab >= 0]
                    if len(lab):
                        ks, cs = np.unique(lab, return_counts=True)
                        k, nk = int(ks[cs.argmax()]), int(cs.max())
                        kn = int((sid == k).sum())
                        ko = int(np.bincount(org[sid == k], minlength=3)[1:].argmax()) + 1
                    else:
                        k, nk, kn, ko = -1, 0, 0, 0
                    cands.append(dict(entry=ds.data_list[i0 + j], query=int(qq), prob=prob[qq], nmask=int(nm[qq]),
                                      cells=np.floor(c[m[qq]] / GRID).astype(np.int64), kmaj=k, nkmaj=nk,
                                      nlab=int(len(lab)), kn=kn, ko=ko))
            i0 += len(preds)
            if bi % 50 == 0:
                print(f"  slicer batch {bi} spills {i0} candidates {len(cands)}", flush=True)
    print("slicer: spills", i0, "candidates", len(cands), flush=True)
    del slicer
    torch.cuda.empty_cache()
    return cands


def pack(x):
    return (x[:, 0] + 2000) * 16000000 + (x[:, 1] + 2000) * 4000 + (x[:, 2] + 2000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="slicer", choices=["slicer", "nu_slice"])
    ap.add_argument("--slicer-run", default=E + "slicer_v2_nupaste_trunk")
    ap.add_argument("--particle-run", default=E + "particle_v2_contained16")
    ap.add_argument("--vertex-run", default=E + "keypoint2_slice_v1_contained16")
    ap.add_argument("--kp-run", default=E + "keypoint2_particle_v1_contained16")
    ap.add_argument("--pnu-min", type=float, default=0.3)
    ap.add_argument("--nmin", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-files", type=int, default=0)
    a = ap.parse_args()
    files = [l.strip() for l in open(a.list) if l.strip()]
    if a.max_files:
        files = files[:a.max_files]
        a.list = a.out + ".list.txt"
        open(a.list, "w").write("\n".join(files) + "\n")
    fidx = {os.path.basename(p): i for i, p in enumerate(files)}

    # ---------------------------------------------------------------- slice samples
    pcfg, seg = load_model(a.particle_run)
    _, vtx = load_model(a.vertex_run)
    _, kpm = load_model(a.kp_run)
    seg_noobj = int(seg.loss_fn.no_object_class_id)
    pd = dict(pcfg.data.val)
    pd.update(split="val", data_list_file=a.list)
    if a.mode == "slicer":
        cands = slicer_pass(a, files, fidx)
        pd.update(sample_unit="spill", min_hits=1)
        pds = build_dataset(pd)
        key = {(os.path.basename(p), s): j for j, (p, s) in enumerate(pds.data_list)}
        pds.data_list = [pds.data_list[key[(os.path.basename(c["entry"][0]), c["entry"][1])]] for c in cands]
        cpack = [pack(c["cells"]) for c in cands]
        pds.hit_filter = lambda idx, pos: np.isin(pack(np.floor(pos / GRID).astype(np.int64)), cpack[idx])
    else:
        pds = build_dataset(pd)  # Stage 3 val config: sample_unit="nu_slice"
        cands = None
    n_s = len(pds.data_list)
    print("chain slices", n_s, flush=True)

    SL = {k: [] for k in ("sl_file", "sl_spill", "sl_query", "sl_prob", "sl_nmask_slicer", "sl_npts", "sl_vtx",
                          "sl_vtx_max", "sl_kmaj", "sl_nkmaj", "sl_nlab", "sl_kmaj_npts", "sl_kmaj_origin")}
    FL = {k: [] for k in ("sl_hits", "sl_pos", "sl_vtx_score")}
    IN = {k: [] for k in ("in_slice", "in_query", "in_prob", "in_start", "in_end", "in_start_prob", "in_end_prob",
                          "in_match_part", "in_match_iou")}
    MK = []
    scale = float(pds.lf_scale)
    dl = torch.utils.data.DataLoader(pds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                                     collate_fn=collate)
    i0 = 0
    with torch.no_grad():
        for bi, b in enumerate(dl):
            coord = b["coord"].numpy()
            off = np.concatenate([[0], b["offset"].numpy()])
            gts = b["gt_instances_per_event"]
            bc = to_cuda(b)
            sp = seg(dict(bc))["predictions"]
            vp = vtx(dict(bc))["predictions"]
            inst_ev, act_ev = [], []
            for j, p in enumerate(sp):
                prob = p["class_logits"].float().softmax(-1).cpu().numpy()
                mk = (p["mask_logits"]["spacepoint"] > 0).cpu().numpy()
                act = np.nonzero((prob.argmax(1) != seg_noobj) & (mk.sum(1) >= 3))[0]
                act_ev.append((act, prob, mk))
                inst_ev.append([{"truth_indices": np.nonzero(mk[q])[0].astype(np.int64)} for q in act])
            kd = dict(bc)
            kd["particle_instances_per_event"] = inst_ev
            kp = kpm(kd)["predictions"]
            for j in range(len(sp)):
                si = i0 + j
                sl = slice(off[j], off[j + 1])
                c = coord[sl]
                n = len(c)
                path, spill = pds.data_list[si]
                centre = (c.min(0) + c.max(0)) / 2  # coord_norm = (coord - centre) / scale (centre=0, no flip)
                # ---- slice record
                SL["sl_file"].append(fidx[os.path.basename(path)]); SL["sl_spill"].append(int(spill))
                if cands is not None:
                    cd = cands[si]
                    SL["sl_query"].append(cd["query"]); SL["sl_prob"].append(cd["prob"])
                    SL["sl_nmask_slicer"].append(cd["nmask"])
                    for k_, v_ in (("sl_kmaj", "kmaj"), ("sl_nkmaj", "nkmaj"), ("sl_nlab", "nlab"),
                                   ("sl_kmaj_npts", "kn"), ("sl_kmaj_origin", "ko")):
                        SL[k_].append(cd[v_])
                else:
                    inter = b["_interaction"][j]
                    lab = inter[inter >= 0]
                    ks, cs = np.unique(lab, return_counts=True) if len(lab) else (np.array([-1]), np.array([0]))
                    k = int(ks[cs.argmax()])
                    SL["sl_query"].append(-1); SL["sl_prob"].append(np.full(3, -1, np.float32))
                    SL["sl_nmask_slicer"].append(-1)
                    SL["sl_kmaj"].append(k); SL["sl_nkmaj"].append(int(cs.max())); SL["sl_nlab"].append(len(lab))
                    SL["sl_kmaj_npts"].append(int(cs.max())); SL["sl_kmaj_origin"].append(1)
                SL["sl_npts"].append(n)
                FL["sl_hits"].append(b["_hit_index"][j]); FL["sl_pos"].append(c)
                nv = vp[j]["level_kp"]["nu_vertex"]
                s2l = nv["sp_to_level_id"].cpu().numpy()
                vs = nv["score"].cpu().numpy()[s2l]
                FL["sl_vtx_score"].append(vs.astype(np.float32))
                sel = vs > VTX_THRESH
                SL["sl_vtx"].append((c[sel] * vs[sel, None]).sum(0) / vs[sel].sum() if sel.any() else c[vs.argmax()])
                SL["sl_vtx_max"].append(float(vs.max()))
                # ---- instances
                act, prob, mk = act_ev[j]
                pk = kp[j].get("particle_kp") or []
                assert len(pk) == len(act), (len(pk), len(act))
                gt = gts[j]
                gti = [np.asarray(g["truth_indices"]) for g in gt]
                for r, q in zip(pk, act):
                    pr = r["class_logits"].float().softmax(-1).cpu().numpy()
                    pos = r["pos"].float().cpu().numpy() * scale + centre
                    qs, qe = int(pr[:, KP_CLS_START].argmax()), int(pr[:, KP_CLS_END].argmax())
                    mi = np.nonzero(mk[q])[0]
                    best, biou = -1, 0.0
                    for g, t in zip(gt, gti):
                        inter_ = len(np.intersect1d(mi, t, assume_unique=True))
                        if inter_:
                            iou = inter_ / (len(mi) + len(t) - inter_)
                            if iou > biou:
                                best, biou = int(g["primary_trackid"]), iou
                    IN["in_slice"].append(si); IN["in_query"].append(int(q)); IN["in_prob"].append(prob[q])
                    IN["in_start"].append(pos[qs]); IN["in_end"].append(pos[qe])
                    IN["in_start_prob"].append(pr[qs]); IN["in_end_prob"].append(pr[qe])
                    IN["in_match_part"].append(best); IN["in_match_iou"].append(biou)
                    MK.append(mi.astype(np.int32))
            i0 += len(sp)
            if bi % 20 == 0:
                print(f"  chain batch {bi} slices {i0} instances {len(MK)}", flush=True)

    def flat(lst, dt):
        offs = np.concatenate([[0], np.cumsum([len(x) for x in lst])]).astype(np.int64)
        return (np.concatenate(lst).astype(dt) if lst else np.zeros(0, dt)), offs

    out = {k: np.asarray(v) for k, v in SL.items()}
    out.update({k: np.asarray(v) for k, v in IN.items()})
    out["sl_hits"], out["sl_hit_off"] = flat(FL["sl_hits"], np.int64)
    out["sl_pos"] = np.concatenate(FL["sl_pos"]).astype(np.float32) if FL["sl_pos"] else np.zeros((0, 3), np.float32)
    out["sl_vtx_score"], _ = flat(FL["sl_vtx_score"], np.float32)
    out["in_mask"], out["in_mask_off"] = flat(MK, np.int32)
    np.savez_compressed(a.out, files=np.array(files), mode=a.mode, **out)
    print("saved", a.out, "slices", n_s, "instances", len(MK), flush=True)


if __name__ == "__main__":
    main()
