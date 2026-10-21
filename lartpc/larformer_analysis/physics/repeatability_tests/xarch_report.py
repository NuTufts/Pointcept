#!/usr/bin/env python3
"""Cross-GPU report for stage-3 full-cascade outputs: python3 xarch_report.py DIR_A DIR_B [--label-a L40S --label-b A100]
Per event: deghost keep flips, slicer slice-id flips, Stage-3 input set difference, recentering centroid shift,
voxel-level counts, Stage-3 query argmax/active flips, per-point class flips on the shared points, and the
number of SPs whose nu-mask prob sits within the band of tau_loose (from stage3/stage2_nu_mask_prob)."""
import argparse, glob, os, sys
import h5py, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--label-a", default="A"); ap.add_argument("--label-b", default="B")
args = ap.parse_args()
fa = sorted(glob.glob(os.path.join(args.a, "stage3pred_*.h5")))
tot = dict(keep=0, slice=0, s3set=0, qflip=0, pflip=0, s3n=0)
for pa in fa:
    pb = os.path.join(args.b, os.path.basename(pa))
    if not os.path.exists(pb):
        print(f"{os.path.basename(pa)}: missing in {args.b}"); continue
    A, B = h5py.File(pa), h5py.File(pb)
    name = os.path.basename(pa).replace("stage3pred_merged_mcc9_v28_run1_bnboverlay_", "")
    tau = float(A.attrs["meta_tau"])
    ka, kb = A["pre/keep"][:], B["pre/keep"][:]
    pa_, pb_ = A["pre/p_real"][:].astype(np.float64), B["pre/p_real"][:].astype(np.float64)
    print(f"\n=== {name}  (N_pre={len(ka)}, tau={tau}, snap={A.attrs.get('stage3_meta_recenter_snap_cm','?')}, "
          f"band={A.attrs.get('stage3_meta_nu_keep_hysteresis_band','?')}, radius={A.attrs.get('stage3_meta_nu_keep_hysteresis_radius_cm','?')})")
    print(f"  deghost: max|dP(real)|={np.abs(pa_-pb_).max():.2e}  keep flips={int((ka!=kb).sum())}")
    tot["keep"] += int((ka != kb).sum())
    if not np.array_equal(ka, kb):
        print("  (kept sets differ; downstream comparison by coordinates only)")
    else:
        sa, sb = A["post/pred_slice_id"][:], B["post/pred_slice_id"][:]
        mpa, mpb = A["post/pred_mask_prob"][:].astype(np.float64), B["post/pred_mask_prob"][:].astype(np.float64)
        print(f"  slicer : slice-id flips={int((sa!=sb).sum())} / {len(sa)}   max|d maskprob|={np.abs(mpa-mpb).max():.2e}")
        tot["slice"] += int((sa != sb).sum())
    dropA, dropB = int(A.attrs.get("stage3_meta_event_dropped", 0)), int(B.attrs.get("stage3_meta_event_dropped", 0))
    if dropA or dropB:
        print(f"  stage3 : event dropped  {args.label_a}={dropA} {args.label_b}={dropB}"); continue
    ca, cb = A["stage3/coord"][:], B["stage3/coord"][:]
    ia = {tuple(np.round(r, 4)): i for i, r in enumerate(ca)}; ib = {tuple(np.round(r, 4)): i for i, r in enumerate(cb)}
    onlyA = [k for k in ia if k not in ib]; onlyB = [k for k in ib if k not in ia]
    common = [(ia[k], ib[k]) for k in ia if k in ib]
    ja = np.array([c[0] for c in common], dtype=int); jb = np.array([c[1] for c in common], dtype=int)
    shift = np.linalg.norm(cb.mean(0) - ca.mean(0)) if len(ca) and len(cb) else 0.0
    na, nb = A["stage3/coord_norm"][:], B["stage3/coord_norm"][:]
    dcn = float(np.abs(na[ja] - nb[jb]).max()) if len(ja) else 0.0
    scale = float(A.attrs["stage3_meta_coord_scale"])
    print(f"  stage3 input: n={len(ca)} vs {len(cb)}  only-{args.label_a}={len(onlyA)} only-{args.label_b}={len(onlyB)}  "
          f"centroid shift={shift:.3f} cm  recentered coord max|d|={dcn*scale:.3f} cm")
    tot["s3set"] += len(onlyA) + len(onlyB); tot["s3n"] += len(ca)
    pm = A["stage3/stage2_nu_mask_prob"][:]
    if pm.size and pm.max() > 0:
        print(f"  nu-mask prob of kept SPs: min={pm.min():.3f}  n in [0.45,0.55]={int(((pm>=0.45)&(pm<=0.55)).sum())}  "
              f"n in [0.49,0.51]={int(((pm>=0.49)&(pm<=0.51)).sum())}")
    lv = " ".join(f"{l}:{A[f'stage3_levels/{l}/coord'].shape[0]}/{B[f'stage3_levels/{l}/coord'].shape[0]}" for l in A["stage3_levels"])
    print(f"  voxel levels ({args.label_a}/{args.label_b}): {lv}")
    qa, qb = A["stage3_queries/class_probs"][:], B["stage3_queries/class_probs"][:]
    aa, ab = A["stage3_queries/is_active_postdedup"][:], B["stage3_queries/is_active_postdedup"][:]
    qf = int(((qa.argmax(1) != qb.argmax(1)) | (aa != ab)).sum())
    print(f"  stage3 queries: argmax/active flips={qf}  active {int(aa.sum())} vs {int(ab.sum())}  max|d classprob|={np.abs(qa-qb).max():.2e}")
    tot["qflip"] += qf
    if len(ja):
        pca, pcb = A["stage3/pred_class"][:][ja], B["stage3/pred_class"][:][jb]
        mpa, mpb = A["stage3/pred_mask_prob"][:][ja].astype(np.float64), B["stage3/pred_mask_prob"][:][jb].astype(np.float64)
        pf = int((pca != pcb).sum()); tot["pflip"] += pf
        print(f"  stage3 points (shared {len(ja)}): class flips={pf}  max|d maskprob|={np.abs(mpa-mpb).max():.2e}")
    ga, gb = A["stage3_gt/pair_iou"][:], B["stage3_gt/pair_iou"][:]
    if ga.size or gb.size:
        print(f"  stage3 GT: matched {int((A['stage3_gt/matched_query'][:]>=0).sum())}/{ga.size} vs {int((B['stage3_gt/matched_query'][:]>=0).sum())}/{gb.size}  "
              f"mean IoU {ga.mean() if ga.size else 0:.3f} vs {gb.mean() if gb.size else 0:.3f}")
print(f"\nTOTAL: deghost keep flips={tot['keep']}  slice-id flips={tot['slice']}  stage3 input set diff={tot['s3set']} of {tot['s3n']}  "
      f"stage3 query flips={tot['qflip']}  stage3 point class flips={tot['pflip']}")
