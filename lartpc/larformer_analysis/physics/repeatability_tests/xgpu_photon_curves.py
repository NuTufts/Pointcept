#!/usr/bin/env python3
"""Cross-GPU photon curves at the Stage-3 level from two stage3pred dirs holding the SAME events:
  efficiency vs true photon energy : GT photon instance matched with IoU >= 0.5 and predicted class gamma
  purity vs reco photon energy     : predicted gamma instances (active post-dedup queries, argmax gamma);
                                     "true photon" if >= 50% of its SPs carry the GT gamma label;
                                     reco E = exp(a) * (sum of the stored, normalized Y-plane pixval with U/V fallback)**b, a,b from
                                     --calib (fit on gun photons against truth E_vis; the stored pixval is
                                     the model's compressed input, not raw ADC)
Paired statistics: per-bin difference with an event-bootstrap 95% CI, McNemar discordant counts for the
efficiency, and a paired permutation test (swap A/B per event) of the whole curve.
  python3 xgpu_photon_curves.py DIR_A DIR_B --label-a A100 --label-b L40S [--truth CSV] --out PREFIX
"""
import argparse, csv, glob, os, sys
import h5py, numpy as np

A_GAMMA = 0.0110  # MeV / ADC (PixelSumQ proxy used for E_vis in the isogamma selection)
GAMMA = 1
EB = np.array([0, 100, 200, 300, 400, 500, 600, 800, 1000, np.inf])
ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--label-a", default="A"); ap.add_argument("--label-b", default="B")
ap.add_argument("--truth", default=None); ap.add_argument("--out", required=True); ap.add_argument("--iou", type=float, default=0.5)
ap.add_argument("--calib", default=None, help="a,b: reco E [MeV] = exp(a) * (sum normalized Y pixval)**b (fit on gun photons vs truth E_vis)")
ap.add_argument("--nboot", type=int, default=1000); ap.add_argument("--nperm", type=int, default=2000)
args = ap.parse_args()
rng = np.random.default_rng(0)
CAL_A, CAL_B = (float(v) for v in args.calib.split(",")) if args.calib else (np.log(A_GAMMA), 1.0)
reco_e = lambda sq: float(np.exp(CAL_A) * max(sq, 0.0) ** CAL_B)
truth = {}
if args.truth:
    for r in csv.DictReader(open(args.truth)):
        truth[r["stem"]] = float(r["E_gamma_MeV"])


def charge_y(pix):
    y = pix[:, 2].astype(np.float64); uv = 0.5 * (pix[:, 0] + pix[:, 1]).astype(np.float64)
    return np.where(y > 0, y, uv)


def read(path):
    with h5py.File(path, "r") as f:
        noobj = int(f.attrs.get("stage3_meta_no_object_class_id", 7))
        g = {k: f["stage3_gt/" + k][:] for k in ("class_id", "matched_query", "pair_iou", "pair_cls_correct", "ke_mev")}
        pidx = f["stage3/pred_particle_idx"][:]; pq = f["stage3/pred_query"][:]; gtc = f["stage3/particle_class_id_gt"][:]
        pcls = f["stage3/pred_class"][:]; sc = f["stage3/coord"][:]
        qa = f["stage3_queries/class_argmax"][:]; act = f["stage3_queries/is_active_postdedup"][:]
        pre_c = f["pre/coord"][:]; pre_q = charge_y(f["pre/pixval"][:])
    # charge of each Stage-3 SP by coordinate lookup into the pre-deghost SPs
    key = lambda c: (np.round(c, 2) * 100).astype(np.int64)
    kp = key(pre_c); ks = key(sc)
    d = {}
    for i in range(kp.shape[0]):
        d[(kp[i, 0], kp[i, 1], kp[i, 2])] = i
    idx = np.array([d.get((k[0], k[1], k[2]), -1) for k in ks], dtype=np.int64)
    q = np.where(idx >= 0, pre_q[np.clip(idx, 0, None)], 0.0)
    # GT photons: found?
    gm = g["class_id"] == GAMMA
    found = (g["matched_query"] >= 0) & (g["pair_iou"] >= args.iou) & (g["pair_cls_correct"] == 1)
    gt_rows = [(float(g["ke_mev"][i]), bool(found[i])) for i in np.where(gm)[0]]
    # predicted photon instances
    inst = []
    for k in np.unique(pidx[pidx >= 0]):
        m = pidx == k
        qs, cnt = np.unique(pq[m], return_counts=True); qq = int(qs[cnt.argmax()])
        cls = int(qa[qq]) if 0 <= qq < qa.size else int(np.bincount(pcls[m]).argmax())
        if cls != GAMMA:
            continue
        inst.append((reco_e(float(q[m].sum())), float((gtc[m] == GAMMA).mean())))
    return gt_rows, inst, float((idx >= 0).mean())


fa = sorted(glob.glob(os.path.join(args.a, "stage3pred_*.h5")))
EV = []  # per event: (eff_num_A[b], eff_den_A[b], eff_num_B, eff_den_B, pur_num_A, pur_den_A, pur_num_B, pur_den_B, found_A, found_B, ebin)
nb = EB.size - 1; miss = 0; match_rates = []
for pa in fa:
    pb = os.path.join(args.b, os.path.basename(pa))
    if not os.path.exists(pb):
        miss += 1; continue
    stem = os.path.basename(pa)[len("stage3pred_"):-3]
    try:
        gA, iA, mA = read(pa); gB, iB, mB = read(pb)
    except Exception as e:
        print("skip", stem, e); continue
    match_rates += [mA, mB]
    row = np.zeros((8, nb)); fA = fB = -1; eb = -1
    for (ke, f), arm in ((x, 0) for x in gA):
        pass
    # efficiency (one GT photon per gun event; overlay may have several -> all counted)
    if len(gA) == len(gB):
        for (keA, fAi), (keB, fBi) in zip(gA, gB):
            E = truth.get(stem, keA) if truth else keA
            b = int(np.searchsorted(EB, E, side="right") - 1); b = min(max(b, 0), nb - 1)
            row[0, b] += fAi; row[1, b] += 1; row[2, b] += fBi; row[3, b] += 1
            if fA < 0: fA, fB, eb = int(fAi), int(fBi), b
    for (er, pur) in iA:
        b = min(max(int(np.searchsorted(EB, er, side="right") - 1), 0), nb - 1); row[4, b] += pur >= 0.5; row[5, b] += 1
    for (er, pur) in iB:
        b = min(max(int(np.searchsorted(EB, er, side="right") - 1), 0), nb - 1); row[6, b] += pur >= 0.5; row[7, b] += 1
    EV.append((row, fA, fB, eb))
R = np.stack([e[0] for e in EV]); n = R.shape[0]
print(f"=== {args.label_a} ({args.a}) vs {args.label_b} ({args.b}): {n} paired events ({miss} unpaired); "
      f"SP charge lookup match rate {np.mean(match_rates):.4f}")


def curves(Rs):
    s = Rs.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s[0] / s[1], s[2] / s[3], s[4] / s[5], s[6] / s[7]


effA, effB, purA, purB = curves(R)
# event bootstrap on the differences
BD = np.full((args.nboot, 2, nb), np.nan)
for i in range(args.nboot):
    ii = rng.integers(0, n, n); a, b, c, d = curves(R[ii]); BD[i, 0] = b - a; BD[i, 1] = d - c
lo = np.nanpercentile(BD, 2.5, axis=0); hi = np.nanpercentile(BD, 97.5, axis=0)
# paired permutation test of the whole curve: statistic = sum_b (diff_b / sd_boot_b)^2 over bins with data
sd = np.nanstd(BD, axis=0)
def stat(Rs):
    a, b, c, d = curves(Rs); out = []
    for k, dd in ((0, b - a), (1, d - c)):
        ok = np.isfinite(dd) & (sd[k] > 0); out.append(float(np.nansum((dd[ok] / sd[k][ok]) ** 2)))
    return out
T0 = stat(R); cnt = np.zeros(2)
Rsw = R.copy()
for i in range(args.nperm):
    sw = rng.random(n) < 0.5
    Rp = R.copy(); Rp[sw] = R[sw][:, [2, 3, 0, 1, 6, 7, 4, 5]]
    t = stat(Rp); cnt += np.array(t) >= np.array(T0)
pperm = (cnt + 1) / (args.nperm + 1)
# McNemar on the per-event photon found flag (gun: one photon per event)
fa_ = np.array([e[1] for e in EV]); fb_ = np.array([e[2] for e in EV]); eb_ = np.array([e[3] for e in EV]); ok = fa_ >= 0
from math import comb
def mcnemar(b, c):
    nn = b + c; k = min(b, c)
    return 1.0 if nn == 0 else min(1.0, 2 * sum(comb(nn, j) for j in range(k + 1)) / 2 ** nn)
print(f"\n{'efficiency vs true E [MeV]':30s} {'n_GT':>6s} {args.label_a:>8s} {args.label_b:>8s} {'diff':>8s} {'95% CI (event bootstrap)':>26s}  {'A-only/B-only':>13s} {'McNemar p':>9s}")
S = R.sum(0)
for b in range(nb):
    lab = f"[{EB[b]:.0f},{EB[b+1]:.0f})" if np.isfinite(EB[b + 1]) else f">={EB[b]:.0f}"
    m = ok & (eb_ == b); bo = int(((fa_ == 1) & (fb_ == 0))[m].sum()); co = int(((fa_ == 0) & (fb_ == 1))[m].sum())
    print(f"  {lab:28s} {int(S[1,b]):6d} {effA[b]:8.4f} {effB[b]:8.4f} {effB[b]-effA[b]:+8.4f} [{lo[0,b]:+.4f},{hi[0,b]:+.4f}]{'':9s} {bo:5d}/{co:<5d} {mcnemar(bo,co):9.3f}")
bo = int(((fa_ == 1) & (fb_ == 0))[ok].sum()); co = int(((fa_ == 0) & (fb_ == 1))[ok].sum())
print(f"  {'ALL':28s} {int(S[1].sum()):6d} {S[0].sum()/S[1].sum():8.4f} {S[2].sum()/S[3].sum():8.4f} {(S[2].sum()/S[3].sum()-S[0].sum()/S[1].sum()):+8.4f} {'':26s}  {bo:5d}/{co:<5d} {mcnemar(bo,co):9.3f}")
print(f"  whole-curve paired permutation test: T={T0[0]:.2f}  p={pperm[0]:.3f}")
print(f"\n{'purity vs reco E [MeV]':30s} {'nA':>6s} {'nB':>6s} {args.label_a:>8s} {args.label_b:>8s} {'diff':>8s} {'95% CI (event bootstrap)':>26s}")
for b in range(nb):
    lab = f"[{EB[b]:.0f},{EB[b+1]:.0f})" if np.isfinite(EB[b + 1]) else f">={EB[b]:.0f}"
    print(f"  {lab:28s} {int(S[5,b]):6d} {int(S[7,b]):6d} {purA[b]:8.4f} {purB[b]:8.4f} {purB[b]-purA[b]:+8.4f} [{lo[1,b]:+.4f},{hi[1,b]:+.4f}]")
print(f"  {'ALL':28s} {int(S[5].sum()):6d} {int(S[7].sum()):6d} {S[4].sum()/S[5].sum():8.4f} {S[6].sum()/S[7].sum():8.4f} {(S[6].sum()/S[7].sum()-S[4].sum()/S[5].sum()):+8.4f}")
print(f"  whole-curve paired permutation test: T={T0[1]:.2f}  p={pperm[1]:.3f}")
np.savez(args.out + ".npz", R=R, EB=EB, effA=effA, effB=effB, purA=purA, purB=purB, lo=lo, hi=hi, S=S, pperm=pperm,
         label_a=args.label_a, label_b=args.label_b)
