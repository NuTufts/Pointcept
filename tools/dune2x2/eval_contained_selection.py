#!/usr/bin/env python3
"""
End-to-end inputs for the contained no-muon nu selection: slicer (Stage 2) on whole spills, then the particle
segmenter (Stage 3) on each predicted nu-candidate slice, plus Stage 3 on the true (oracle) nu slices.
The selection cuts themselves are applied offline (tools/dune2x2/ana_contained_selection.py), so thresholds can be
scanned without rerunning the models.

  python tools/dune2x2/eval_contained_selection.py --slicer-run exp/.../slicer_v2_nupaste_trunk \
      --particle-run exp/.../particle_v1_contained16 --list <filelist> --out <dir>/selection.npz

Saved (npz):
  spills  : s_file (basename index in --list), s_spill
  gt      : g_sample, g_inter (spill-local interaction), g_npts (points after dedup), g_origin (1 nu, 2 external)
  queries : q_sample, q_query, q_prob (C+1), q_nmask, q_dmin_mod, q_dmin_out (cm, min over mask points of the
            distance to the nearest module face / outer face), q_kmaj (majority interaction, -1 none), q_nkmaj
            (mask points from it), q_nlab (mask points with any interaction label)  -- every query with >= 10 points
  stage 3 on candidates (q_prob[nu] >= --pnu-min, q_dmin_out >= --dmin-min, q_nmask >= --nmin-cand):
            c_q (row in the query table), c_npts, c_free_dmin (mod, out) of points in no instance; instances i_c
            (candidate row), i_prob (7), i_nmask, i_geo (dmin mod/out, wall distance of both principal-axis ends mod/out)
  stage 3 on oracle nu slices: o_file, o_spill, o_inter, o_npts; instances oi_o, oi_prob, oi_nmask
"""
import argparse
import os
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pointcept.datasets import build_dataset  # noqa: E402
from pointcept.engines.defaults import default_config_parser  # noqa: E402
from pointcept.models import build_model  # noqa: E402
from pointcept.datasets.larformer import larformer_collate  # noqa: E402

HI = np.array([64.0897522, 62.07600021, 64.53800201])  # lar_bounds upper corner (cm), symmetric box
GRID = 0.3  # backbone_grid_size_cm of both configs


def wall_dist(xyz):
    ax, ay, az = np.abs(xyz[:, 0]), np.abs(xyz[:, 1]), np.abs(xyz[:, 2])
    out = np.minimum.reduce([HI[0] - ax, HI[1] - ay, HI[2] - az])
    return np.minimum.reduce([out, ax, az]), out


def load_model(run_dir, ckpt):
    cfg = default_config_parser(os.path.join(run_dir, "config.py"), None)
    mc = dict(cfg.model)
    mc.pop("backbone_weight", None)
    model = build_model(mc)
    sd = torch.load(os.path.join(run_dir, "model", ckpt), map_location="cpu", weights_only=False)
    print(run_dir, "checkpoint epoch", sd.get("epoch"), flush=True)
    sd = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd["state_dict"].items())
    print("load:", model.load_state_dict(sd, strict=True), flush=True)
    return cfg, model.cuda().eval(), int(model.loss_fn.no_object_class_id)


def run(model, ds, bs, workers, fn):
    """Iterate ds in order; fn(sample_index, pred_dict, coord_np) per sample."""
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers,
                                     collate_fn=larformer_collate)
    i0 = 0
    with torch.no_grad():
        for bi, b in enumerate(dl):
            coord = b["coord"].numpy()
            sid_all, org_all = b["slice_id"].numpy(), b["origin_label"].numpy()
            off = np.concatenate([[0], b["offset"].numpy()])
            b = {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
            preds = model(b)["predictions"]
            for j, p in enumerate(preds):
                sl = slice(off[j], off[j + 1])
                fn(i0 + j, p, coord[sl], sid_all[sl], org_all[sl])
            i0 += len(preds)
            if bi % 50 == 0:
                print(f"  batch {bi} samples {i0}", flush=True)
    return i0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slicer-run", required=True)
    ap.add_argument("--particle-run", required=True)
    ap.add_argument("--ckpt", default="model_last.pth")
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pnu-min", type=float, default=0.3)
    ap.add_argument("--dmin-min", type=float, default=1.0)
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--nmin-cand", type=int, default=10, help="min slice points for a Stage 3 candidate")
    ap.add_argument("--skip-oracle", action="store_true")
    a = ap.parse_args()
    files = [l.strip() for l in open(a.list) if l.strip()]
    if a.max_files:
        files = files[:a.max_files]
        lst = a.out + ".list.txt"
        open(lst, "w").write("\n".join(files) + "\n")
        a.list = lst
    fidx = {os.path.basename(p): i for i, p in enumerate(files)}

    # ------------------------------------------------------------------ Stage 2 on spills
    cfg, slicer, no_obj = load_model(a.slicer_run, a.ckpt)
    d = dict(cfg.data.val)
    d.update(split="val", data_list_file=a.list)
    ds = build_dataset(d)
    S = dict(s_file=np.array([fidx[os.path.basename(p)] for p, _ in ds.data_list]),
             s_spill=np.array([s for _, s in ds.data_list]))
    G = {k: [] for k in ("g_sample", "g_inter", "g_npts", "g_origin")}
    Q = {k: [] for k in ("q_sample", "q_query", "q_prob", "q_nmask", "q_dmin_mod", "q_dmin_out", "q_kmaj", "q_nkmaj",
                         "q_nlab")}
    cells = {}  # query row -> set of grid cells (only for candidates)

    def slicer_fn(i, p, coord, sid, org):
        assert len(sid) == len(coord), (len(sid), len(coord))
        for k in np.unique(sid[sid >= 0]):
            G["g_sample"].append(i); G["g_inter"].append(int(k)); G["g_npts"].append(int((sid == k).sum()))
            G["g_origin"].append(int(np.bincount(org[sid == k], minlength=3)[1:].argmax()) + 1)
        cl = p["class_logits"].float().softmax(-1).cpu().numpy()
        m = (p["mask_logits"]["spacepoint"] > 0).cpu().numpy()
        dmod, dout = wall_dist(coord)
        for qq in np.nonzero(m.sum(1) >= 10)[0]:
            mm = m[qq]
            lab = sid[mm]
            lab = lab[lab >= 0]
            if len(lab):
                ks, cs = np.unique(lab, return_counts=True)
                kmaj, nk = int(ks[cs.argmax()]), int(cs.max())
            else:
                kmaj, nk = -1, 0
            r = len(Q["q_sample"])
            Q["q_sample"].append(i); Q["q_query"].append(int(qq)); Q["q_prob"].append(cl[qq])
            Q["q_nmask"].append(int(mm.sum())); Q["q_dmin_mod"].append(float(dmod[mm].min()))
            Q["q_dmin_out"].append(float(dout[mm].min())); Q["q_kmaj"].append(kmaj); Q["q_nkmaj"].append(nk)
            Q["q_nlab"].append(int(len(lab)))
            if cl[qq][0] >= a.pnu_min and dout[mm].min() >= a.dmin_min and mm.sum() >= a.nmin_cand:
                cells[r] = np.floor(coord[mm] / GRID).astype(np.int64)

    n = run(slicer, ds, a.batch_size, a.workers, slicer_fn)
    print("slicer samples", n, "queries", len(Q["q_sample"]), "candidates", len(cells), flush=True)
    del slicer
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------ Stage 3 on candidate slices
    pcfg, pmodel, p_noobj = load_model(a.particle_run, a.ckpt)
    cand = sorted(cells)
    pd = dict(pcfg.data.val)
    pd.update(split="val", data_list_file=a.list, sample_unit="spill", min_hits=1)
    pds = build_dataset(pd)
    key = {(os.path.basename(p), s): j for j, (p, s) in enumerate(pds.data_list)}
    spl = [ds.data_list[Q["q_sample"][r]] for r in cand]
    pds.data_list = [pds.data_list[key[(os.path.basename(p), s)]] for p, s in spl]
    cand_cells = [cells[r] for r in cand]

    def filt(idx, pos):
        c = np.floor(pos / GRID).astype(np.int64)
        ref = cand_cells[idx]
        # set membership on packed int64 keys (cells are within +-1000 per axis)
        pack = lambda x: (x[:, 0] + 2000) * 16000000 + (x[:, 1] + 2000) * 4000 + (x[:, 2] + 2000)  # noqa: E731
        return np.isin(pack(c), pack(ref))

    pds.hit_filter = filt
    C = dict(c_q=np.array(cand, np.int64), c_npts=np.zeros(len(cand), np.int64))
    I = {k: [] for k in ("i_c", "i_prob", "i_nmask", "i_geo")}
    C["c_free_dmin"] = np.full((len(cand), 2), 99.0)  # points in no active instance: min wall distance (mod, out)

    def inst_geo(xyz):
        """(dmin_mod, dmin_out, end_a_mod, end_b_mod, end_a_out, end_b_out): wall distances of the instance and of
        its two extreme points along the principal axis (track end-point proxy)."""
        dm, do = wall_dist(xyz)
        if len(xyz) >= 2:
            c = xyz - xyz.mean(0)
            ax = np.linalg.svd(c, full_matrices=False)[2][0]
            t = c @ ax
            ia, ib = int(t.argmin()), int(t.argmax())
        else:
            ia = ib = 0
        return [dm.min(), do.min(), dm[ia], dm[ib], do[ia], do[ib]]

    def part_fn(i, p, coord, sid=None, org=None, out=C, inst=I, prefix=("i_c", "i_prob", "i_nmask", "i_geo"),
                npts_key="c_npts"):
        out[npts_key][i] = len(coord)
        cl = p["class_logits"].float().softmax(-1).cpu().numpy()
        mk = (p["mask_logits"]["spacepoint"] > 0).cpu().numpy()
        m = mk.sum(1)
        act = np.nonzero((cl.argmax(1) != p_noobj) & (m >= 3))[0]
        for qq in act:
            inst[prefix[0]].append(i); inst[prefix[1]].append(cl[qq]); inst[prefix[2]].append(int(m[qq]))
            if len(prefix) > 3:
                inst[prefix[3]].append(inst_geo(coord[mk[qq]]))
        if "c_free_dmin" in out:
            free = ~mk[act].any(0) if len(act) else np.ones(len(coord), bool)
            if free.any():
                dm, do = wall_dist(coord[free])
                out["c_free_dmin"][i] = (dm.min(), do.min())

    if len(cand):
        n = run(pmodel, pds, a.batch_size, a.workers, part_fn)
        print("stage3 candidate samples", n, "instances", len(I["i_c"]), flush=True)

    # ------------------------------------------------------------------ Stage 3 on oracle nu slices
    O, OI = {}, {}
    if not a.skip_oracle:
        O, OI = oracle(a, pcfg, pmodel, fidx, part_fn)
    arr = lambda D: {k: np.asarray(v) for k, v in D.items()}  # noqa: E731
    np.savez_compressed(a.out, no_object_slicer=no_obj, no_object_particle=p_noobj,
                        **S, **arr(G), **arr(Q), **C, **arr(I), **O, **arr(OI))
    print("saved", a.out, flush=True)


def oracle(a, pcfg, pmodel, fidx, part_fn):
    od = dict(pcfg.data.val)
    od.update(split="val", data_list_file=a.list)
    ods = build_dataset(od)
    O = dict(o_file=np.array([fidx[os.path.basename(p)] for p, _ in ods.data_list]),
             o_spill=np.array([s for _, s in ods.data_list]), o_inter=ods.sample_inter.copy(),
             o_npts=np.zeros(len(ods.data_list), np.int64))
    OI = {k: [] for k in ("oi_o", "oi_prob", "oi_nmask")}
    n = run(pmodel, ods, a.batch_size, a.workers,
            lambda i, p, c, s_, o_: part_fn(i, p, c, None, None, O, OI, ("oi_o", "oi_prob", "oi_nmask"), "o_npts"))
    print("stage3 oracle samples", n, "instances", len(OI["oi_o"]), flush=True)
    return O, OI


if __name__ == "__main__":
    main()
