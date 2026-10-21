#!/usr/bin/env python3
"""Paired base-vs-knobs summary for the Stage-3 handoff margin study.

    python3 pair_summary.py NAME [--truth lists/isogamma_conv3000_truth.csv] [--study-dir DIR]

Walks study/out/NAME/{base,knobs}/stage3pred_*.h5 (same events, same GPU, same
process-order), writes study/summary/NAME_events.csv and NAME_pairs.csv, and prints
paired tables: per-event handoff diagnostics (input set diff, centroid shift, query
flips, per-point class flips), the particle_eval-style pair metrics per arm with the
paired difference and a 95% bootstrap CI, per-class rows, and (with --truth, the
single-photon gun) photon completeness/purity/fragmentation binned in true E_gamma.
"""
import argparse, csv, glob, os, sys
import h5py, numpy as np

CLASS_NAMES = ["e", "gamma", "mu", "pi", "p", "other", "unused", "no_object"]


def load(path):
    with h5py.File(path, "r") as f:
        d = {"attrs": {k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()}}
        for k in ("pre/keep", "stage3/coord", "stage3/coord_norm", "stage3/pred_class", "stage3/pred_particle_idx",
                  "stage3/particle_class_id_gt", "stage3/stage2_nu_mask_prob",
                  "stage3_queries/class_probs", "stage3_queries/is_active_postdedup",
                  "stage3_gt/class_id", "stage3_gt/n_truth_points", "stage3_gt/matched_query", "stage3_gt/pair_iou",
                  "stage3_gt/pair_cls_correct", "stage3_gt/pair_origin_l2_cm", "stage3_gt/primary_trackid", "stage3_gt/ke_mev"):
            d[k] = f[k][:] if k in f else None
    return d


def photon_metrics(d):
    """Gun sample: GT photon mask = all SPs with a GT particle class (nu-origin). Dominant predicted
    instance's completeness/purity and the number of predicted instances holding >=5% of the mask."""
    gt = d["stage3/particle_class_id_gt"]; pidx = d["stage3/pred_particle_idx"]
    if gt is None or pidx is None:
        return dict(ph_n=0, ph_compl=np.nan, ph_purity=np.nan, ph_nfrag=0)
    noobj = int(d["attrs"].get("stage3_meta_no_object_class_id", 7))
    m = gt != noobj
    n = int(m.sum())
    if n == 0:
        return dict(ph_n=0, ph_compl=np.nan, ph_purity=np.nan, ph_nfrag=0)
    ids, cnt = np.unique(pidx[m & (pidx >= 0)], return_counts=True)
    if ids.size == 0:
        return dict(ph_n=n, ph_compl=0.0, ph_purity=0.0, ph_nfrag=0)
    k = ids[cnt.argmax()]; inst = pidx == k
    return dict(ph_n=n, ph_compl=float(cnt.max() / n), ph_purity=float((inst & m).sum() / inst.sum()),
                ph_nfrag=int((cnt >= 0.05 * n).sum()))


def compare(stem, A, B):
    a, b = A["attrs"], B["attrs"]
    r = dict(stem=stem, run=a.get("stage3_meta_run"), event=a.get("stage3_meta_event"),
             n_pre=a.get("meta_n_sp_pre"), n_post_a=a.get("meta_n_sp_post"), n_post_b=b.get("meta_n_sp_post"),
             drop_a=int(a.get("stage3_meta_event_dropped", 0)), drop_b=int(b.get("stage3_meta_event_dropped", 0)),
             keep_flips=int((A["pre/keep"] != B["pre/keep"]).sum()) if A["pre/keep"] is not None and B["pre/keep"] is not None
             and len(A["pre/keep"]) == len(B["pre/keep"]) else -1,
             n_gt=int(a.get("stage3_meta_n_gt_instances", 0)))
    for arm, D, s in (("a", A, a), ("b", B, b)):
        r["n_s3_" + arm] = len(D["stage3/coord"]) if D["stage3/coord"] is not None else 0
        act = D["stage3_queries/is_active_postdedup"]
        r["n_active_" + arm] = int(act.sum()) if act is not None else 0
        r["n_matched_" + arm] = int(s.get("stage3_meta_n_matched", 0))
        pi = D["stage3_gt/pair_iou"]; mq = D["stage3_gt/matched_query"]
        ok = (mq >= 0) if mq is not None else np.zeros(0, bool)
        r["iou_mean_" + arm] = float(np.where(ok, pi, 0.0).mean()) if pi is not None and pi.size else np.nan  # unmatched -> 0
        cc = D["stage3_gt/pair_cls_correct"]
        r["cls_acc_" + arm] = float(cc[ok].mean()) if cc is not None and ok.any() else np.nan
        l2 = D["stage3_gt/pair_origin_l2_cm"]
        r["l2_med_" + arm] = float(np.median(l2[ok & (l2 >= 0)])) if l2 is not None and (ok & (l2 >= 0)).any() else np.nan
        for k, v in photon_metrics(D).items():
            r[k + "_" + arm] = v
    r["s3_only_a"] = r["s3_only_b"] = r["centroid_shift_cm"] = r["qflips"] = r["pflips"] = r["n_shared"] = 0
    r["recentered_maxd_cm"] = 0.0
    if r["drop_a"] or r["drop_b"] or A["stage3/coord"] is None or B["stage3/coord"] is None:
        return r
    ca, cb = A["stage3/coord"], B["stage3/coord"]
    ia = {tuple(np.round(x, 4)): i for i, x in enumerate(ca)}; ib = {tuple(np.round(x, 4)): i for i, x in enumerate(cb)}
    common = [(ia[k], ib[k]) for k in ia if k in ib]
    r["s3_only_a"] = len(ia) - len(common); r["s3_only_b"] = len(ib) - len(common); r["n_shared"] = len(common)
    if len(ca) and len(cb):
        r["centroid_shift_cm"] = float(np.linalg.norm(cb.mean(0) - ca.mean(0)))
    if common:
        ja = np.array([c[0] for c in common]); jb = np.array([c[1] for c in common])
        scale = float(a.get("stage3_meta_coord_scale", 179.55))
        r["recentered_maxd_cm"] = float(np.abs(A["stage3/coord_norm"][ja] - B["stage3/coord_norm"][jb]).max() * scale)
        r["pflips"] = int((A["stage3/pred_class"][ja] != B["stage3/pred_class"][jb]).sum())
    qa, qb = A["stage3_queries/class_probs"], B["stage3_queries/class_probs"]
    aa, ab = A["stage3_queries/is_active_postdedup"], B["stage3_queries/is_active_postdedup"]
    if qa is not None and qb is not None and qa.shape == qb.shape:
        r["qflips"] = int(((qa.argmax(1) != qb.argmax(1)) | (aa != ab)).sum())
    return r


def pairs(stem, A, B):
    out = []
    ta, tb = A["stage3_gt/primary_trackid"], B["stage3_gt/primary_trackid"]
    if ta is None or tb is None or len(ta) != len(tb) or not np.array_equal(ta, tb):
        return out
    for i in range(len(ta)):
        rec = dict(stem=stem, gt_idx=i, class_id=int(A["stage3_gt/class_id"][i]), n_truth=int(A["stage3_gt/n_truth_points"][i]),
                   ke_mev=float(A["stage3_gt/ke_mev"][i]) if A["stage3_gt/ke_mev"] is not None else np.nan)
        for arm, D in (("a", A), ("b", B)):
            ok = D["stage3_gt/matched_query"][i] >= 0
            rec["matched_" + arm] = int(ok)
            rec["iou_" + arm] = float(D["stage3_gt/pair_iou"][i]) if ok else 0.0
            rec["cls_" + arm] = int(D["stage3_gt/pair_cls_correct"][i]) if ok else -1
            rec["l2_" + arm] = float(D["stage3_gt/pair_origin_l2_cm"][i]) if ok else -1.0
        out.append(rec)
    return out


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if x.size < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, x.size, x.size)].mean() for _ in range(n)])
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def fmt(v, p=3):
    return "nan" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{p}f}"


ARM = "knobs"


def paired_row(label, xa, xb):
    xa = np.asarray(xa, float); xb = np.asarray(xb, float); ok = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = xa[ok], xb[ok]
    if xa.size == 0:
        return f"  {label:38s} n=0"
    d = xb - xa; lo, hi = boot_ci(d)
    return (f"  {label:38s} n={xa.size:5d}  base={xa.mean():.4f}  {ARM}={xb.mean():.4f}  "
            f"diff={d.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  |diff|>0.1: {np.mean(np.abs(d) > 0.1):.3f}  changed: {np.mean(d != 0):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("--truth", default=None)
    ap.add_argument("--study-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--arm", default="knobs", help="second arm's directory name under out/NAME (default knobs)")
    args = ap.parse_args()
    global ARM; ARM = args.arm
    tag = args.name if ARM == "knobs" else f"{args.name}_{ARM}"
    O = os.path.join(args.study_dir, "out", args.name); S = os.path.join(args.study_dir, "summary"); os.makedirs(S, exist_ok=True)
    fa = sorted(glob.glob(os.path.join(O, "base", "stage3pred_*.h5")))
    ev, pr, missing = [], [], 0
    for pa in fa:
        pb = os.path.join(O, ARM, os.path.basename(pa))
        if not os.path.exists(pb):
            missing += 1; continue
        stem = os.path.basename(pa)[len("stage3pred_"):-3]
        A, B = load(pa), load(pb)
        ev.append(compare(stem, A, B)); pr.extend(pairs(stem, A, B))
    if not ev:
        sys.exit(f"no paired events under {O}")
    truth = {}
    if args.truth:
        for row in csv.DictReader(open(args.truth)):
            truth[row["stem"]] = row
        for r in ev:
            t = truth.get(r["stem"], {})
            r["E_gamma_MeV"] = float(t.get("E_gamma_MeV", "nan")); r["E_vis_MeV"] = float(t.get("E_vis_MeV", "nan"))
    for name, rows in (("events", ev), ("pairs", pr)):
        if rows:
            with open(os.path.join(S, f"{tag}_{name}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    col = lambda k, rows=ev: np.array([r.get(k, np.nan) for r in rows], float)
    print(f"=== {args.name} base vs {ARM}: {len(ev)} paired events ({missing} base-only), {len(pr)} GT pairs")
    print(f"  dropped: base {int(col('drop_a').sum())}  knobs {int(col('drop_b').sum())}   "
          f"deghost keep flips (expect 0): {int(col('keep_flips').clip(0).sum())}   n_gt total {int(col('n_gt').sum())}")
    both = (col("drop_a") == 0) & (col("drop_b") == 0)
    e = [r for r, k in zip(ev, both) if k]
    s3n = col("n_s3_a", e).sum()
    print(f"  Stage-3 input: {int(s3n)} SPs; only-base {int(col('s3_only_a', e).sum())}  only-knobs {int(col('s3_only_b', e).sum())}  "
          f"events with a set diff: {np.mean(col('s3_only_a', e) + col('s3_only_b', e) > 0):.3f}")
    cs = col("centroid_shift_cm", e)
    print(f"  centroid shift cm: median {np.median(cs):.2f}  p90 {np.percentile(cs, 90):.2f}  max {cs.max():.2f}   "
          f"recentered max|d| cm: median {np.median(col('recentered_maxd_cm', e)):.2f}")
    print(f"  query flips: total {int(col('qflips', e).sum())}  events with >=1: {np.mean(col('qflips', e) > 0):.3f}   "
          f"per-point class flips: {int(col('pflips', e).sum())} / {int(col('n_shared', e).sum())} shared "
          f"= {col('pflips', e).sum() / max(1, col('n_shared', e).sum()):.4f}  events with >=1: {np.mean(col('pflips', e) > 0):.3f}")
    print("  per-event metrics (paired, knobs - base; events with GT):")
    g = [r for r in e if r["n_gt"] > 0]
    print(paired_row("n_active_queries", col("n_active_a", e), col("n_active_b", e)))
    print(paired_row("n_matched", col("n_matched_a", g), col("n_matched_b", g)))
    print(paired_row("mean pair IoU (unmatched=0)", col("iou_mean_a", g), col("iou_mean_b", g)))
    print(paired_row("cls accuracy (matched)", col("cls_acc_a", g), col("cls_acc_b", g)))
    print(paired_row("origin L2 median cm (matched)", col("l2_med_a", g), col("l2_med_b", g)))
    if pr:
        print("  GT pairs (paired, knobs - base):")
        pc = lambda k, rows: np.array([r[k] for r in rows], float)
        print(paired_row("ALL  matched", pc("matched_a", pr), pc("matched_b", pr)))
        print(paired_row("ALL  IoU (unmatched=0)", pc("iou_a", pr), pc("iou_b", pr)))
        bm = [r for r in pr if r["matched_a"] and r["matched_b"]]
        print(paired_row("ALL  cls correct (both matched)", pc("cls_a", bm), pc("cls_b", bm)))
        for c in sorted(set(r["class_id"] for r in pr)):
            sub = [r for r in pr if r["class_id"] == c]; subm = [r for r in sub if r["matched_a"] and r["matched_b"]]
            nm = CLASS_NAMES[c] if c < len(CLASS_NAMES) else str(c)
            print(paired_row(f"{nm:6s} matched", pc("matched_a", sub), pc("matched_b", sub)))
            print(paired_row(f"{nm:6s} IoU (unmatched=0)", pc("iou_a", sub), pc("iou_b", sub)))
            print(paired_row(f"{nm:6s} cls correct (both matched)", pc("cls_a", subm), pc("cls_b", subm)))
        small = [r for r in pr if r["n_truth"] <= np.percentile([q["n_truth"] for q in pr], 25)]
        print(paired_row("smallest-25% IoU (unmatched=0)", pc("iou_a", small), pc("iou_b", small)))
    if truth:
        print("  photon (gun) metrics binned in true E_gamma [MeV]: completeness / purity of the dominant predicted "
              "instance, n fragments (>=5% of GT mask), matched, cls correct")
        E = col("E_gamma_MeV", g); edges = [0, 100, 200, 400, 800, 1e9]
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [r for r, x in zip(g, E) if lo <= x < hi]
            if not sel:
                continue
            print(f"   E in [{lo:.0f},{hi if hi < 1e8 else 'inf'}): n={len(sel)}")
            print(paired_row("    completeness", col("ph_compl_a", sel), col("ph_compl_b", sel)))
            print(paired_row("    purity", col("ph_purity_a", sel), col("ph_purity_b", sel)))
            print(paired_row("    n fragments", col("ph_nfrag_a", sel), col("ph_nfrag_b", sel)))
            print(paired_row("    matched", col("n_matched_a", sel).clip(0, 1), col("n_matched_b", sel).clip(0, 1)))
            print(paired_row("    cls correct (matched)", col("cls_acc_a", sel), col("cls_acc_b", sel)))
            print(paired_row("    n_active_queries", col("n_active_a", sel), col("n_active_b", sel)))
            print(paired_row("    query flips", np.zeros(len(sel)), col("qflips", sel)))


if __name__ == "__main__":
    main()
