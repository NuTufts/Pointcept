#!/usr/bin/env python3
"""Arrow-of-time / endpoint-proximity readout of a frozen Sonata backbone (Panda Diplomacy App. F.1 style).
Targets are built per event BEFORE the probe crop, from fields the loader already carries (coord, instance=trackid),
the HDF5 keypoints (track start/end, shower start) and, when present, the pilot truth sidecar (Geant4 step tables ->
remaining-KE fraction and time since TPC entry).  For every particle with >= --min-points points:
  tracks (start+end keypoint): geodesic distance along the particle's own kNN graph from the start (d_start) and from
      the end (d_end); s = d_start / (d_start + d_end); ke_frac, t_rel interpolated on the step table at d_start
  showers (shower-start keypoint): d_start geodesic from the start; s = d_start / max d_start
Frozen up_cast features (same pipeline as the linear probe, drop_cosmics off so cosmic muons stay) are read out with
closed-form ridge regression, each particle given equal total weight, fit on even events / scored on odd events and on
the val-split events.  Metrics: within-particle Spearman (median, mean, frac > 0), global Spearman, R^2; an input-only
baseline (normalised coord + log strength, quadratic) says how much is trivial geometry.
    arrow_of_time_probe.py --probe-dir exp/probes/<run>/img<N> --pairs pilot_pairs.tsv --aux-root <dir> --out <json>
"""
import argparse, functools, json, os, sys, time
import numpy as np, h5py, torch
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr

MASS = {13: 105.66, 211: 139.57, 2212: 938.27, 321: 493.68, 11: 0.511, 22: 0.0}
CLASSES = ["electron", "muon", "pion", "proton", "gamma", "michel", "delta", "led"]
AOT_KEYS = ["aot_s", "aot_dstart", "aot_dend", "aot_kefrac", "aot_trel", "aot_kind", "aot_pid"]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", required=True); ap.add_argument("--pairs", required=True); ap.add_argument("--aux-root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--max-events", type=int, default=1200, help="train-split events (val events are all used)")
    ap.add_argument("--min-points", type=int, default=20); ap.add_argument("--knn", type=int, default=10)
    ap.add_argument("--per-particle-cap", type=int, default=400); ap.add_argument("--max-points", type=int, default=4_000_000)
    ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--num-workers", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop-radius", type=float, default=None); ap.add_argument("--point-max", type=int, default=None)
    ap.add_argument("--keep-cosmics", type=int, default=1)
    return ap.parse_args()


# ----------------------------------------------------------------------------- targets
def geodesic_from(points, src, k):
    """Geodesic distance of every point from src through a kNN graph over points+src (unreached -> Euclidean)."""
    P = np.vstack([points, src[None]]); n = len(P)
    tree = cKDTree(P); kk = min(k + 1, n)
    d, j = tree.query(P, k=kk)
    rows = np.repeat(np.arange(n), kk); cols = j.ravel(); vals = d.ravel()
    ok = rows != cols
    G = coo_matrix((vals[ok], (rows[ok], cols[ok])), shape=(n, n)).tocsr()
    G = G.maximum(G.T)
    dist = dijkstra(G, directed=False, indices=n - 1)
    dist = dist[:-1]
    bad = ~np.isfinite(dist)
    if bad.any():
        dist[bad] = np.linalg.norm(points[bad] - src, axis=1)
    return dist


def build_targets(coord, tid, kp_pos, kp_type, kp_tid, aux, event_idx, min_points, k):
    n = len(coord)
    s = np.full(n, np.nan, np.float32); dst = s.copy(); den = s.copy(); kef = s.copy(); trl = s.copy()
    kind = np.zeros(n, np.int8); pid = np.full(n, -1, np.int64)
    ks = {int(t): kp_pos[i] for i, t in enumerate(kp_tid) if kp_type[i] == 1}
    ke = {int(t): kp_pos[i] for i, t in enumerate(kp_tid) if kp_type[i] == 2}
    ksh = {int(t): kp_pos[i] for i, t in enumerate(kp_tid) if kp_type[i] in (3, 4, 5)}
    steps = None
    if aux is not None:
        steps = {}
        mt = aux["mctrack"]; off = mt["step_offsets"][:]; st = mt["steps"][:]; tids = mt["trackid"][:]; pdgs = mt["pdg"][:]
        for i, t in enumerate(tids):
            seg = st[off[i]:off[i + 1]]
            seg = seg[seg[:, 5] > 0.5]  # in-TPC steps
            if len(seg) >= 2:
                steps[int(t)] = (seg[:, 6] - seg[0, 6], seg[:, 3] - seg[0, 3], seg[:, 4], int(pdgs[i]))
    uniq, inv, cnt = np.unique(tid, return_inverse=True, return_counts=True)
    for ui, t in enumerate(uniq):
        t = int(t)
        if cnt[ui] < min_points: continue
        m = inv == ui; P = coord[m].astype(np.float64)
        if t in ks and t in ke:
            d0 = geodesic_from(P, ks[t].astype(np.float64), k); d1 = geodesic_from(P, ke[t].astype(np.float64), k)
            tot = d0 + d1; tot[tot <= 0] = 1.0
            s[m] = d0 / tot; dst[m] = d0; den[m] = d1; kind[m] = 1
            if steps and t in steps:
                arc, tt, EE, pdg = steps[t]
                mass = MASS.get(abs(pdg), 0.0); ke0 = max(EE[0] - mass, 1e-3)
                q = np.clip(d0, 0, arc[-1])
                kef[m] = np.clip((np.interp(q, arc, EE) - mass) / ke0, 0, 1.5); trl[m] = np.interp(q, arc, tt)
        elif t in ksh:
            d0 = geodesic_from(P, ksh[t].astype(np.float64), k)
            s[m] = d0 / max(d0.max(), 1e-3); dst[m] = d0; kind[m] = 2
        else:
            continue
        pid[m] = event_idx * (1 << 21) + (t & ((1 << 21) - 1))
    return dict(aot_s=s, aot_dstart=dst, aot_dend=den, aot_kefrac=kef, aot_trel=trl, aot_kind=kind, aot_pid=pid)


def wrap_dataset(ds, aux_root, min_points, k):
    orig = ds.get_data

    def get_data(idx):
        dd = orig(idx)
        if "aot_s" in dd:
            # the loader's min-points retry already routed through this wrapper for a substitute event
            return dd
        path = ds.data_list[idx % len(ds.data_list)]
        with h5py.File(path, "r") as f:
            at = f["entry_0"].attrs; rse = (int(at["run"]), int(at["subrun"]), int(at["event"]))
            kp = f["/entry_0/mckeypoints"]; kp_pos = kp["pos"][:]; kp_type = kp["kptype"][:]; kp_tid = kp["trackid"][:]
        sample = path.split("/v3_larmatch/")[1].split("/")[0]
        sample = sample.replace("_set2_prod2", "").replace("_prod2", "")
        auxp = os.path.join(aux_root, sample, f"rse_{rse[0]}_{rse[1]}_{rse[2]}.h5")
        aux = h5py.File(auxp, "r") if os.path.exists(auxp) else None
        try:
            tg = build_targets(dd["coord"], dd["instance"].astype(np.int64), kp_pos, kp_type, kp_tid, aux, idx % len(ds.data_list), min_points, k)
        finally:
            if aux is not None: aux.close()
        dd.update(tg); dd["aot_event"] = np.full(len(dd["coord"]), idx % len(ds.data_list), np.int64)
        # dedupe: a duplicated key would be indexed twice by index_operator (the smoke-test IndexError)
        dd["index_valid_keys"] = list(dict.fromkeys(list(dd["index_valid_keys"]) + AOT_KEYS + ["aot_event"]))
        return dd
    ds.get_data = get_data
    return ds


# ----------------------------------------------------------------------------- ridge + metrics
def ridge_fit(X, y, w, lams):
    """X (n,d) float32 cuda standardised, y (n,), w (n,) -> list of (lam, w_vec, b)."""
    Xw = X * w[:, None]; A = X.T @ Xw; bvec = X.T @ (w * y); ysum = (w * y).sum() / w.sum()
    out = []
    for lam in lams:
        W = torch.linalg.solve(A + lam * torch.eye(X.shape[1], device=X.device), bvec).contiguous()
        xbar = (X * w[:, None]).sum(0) / w.sum()
        out.append((lam, W, ysum - (xbar * W).sum()))  # elementwise instead of a cuBLAS dot (CUBLAS_STATUS_NOT_SUPPORTED on 3M-row inputs)
    return out


def within_particle(pred, y, pid, min_pts=20, min_range=0.0):
    """Spearman per particle over its test points; particles whose target spans < min_range inside the crop are skipped
    (a 150 cm muon seen through a 20 cm crop has no ordering to recover)."""
    rhos = []; n_skipped = 0
    order = np.argsort(pid, kind="stable"); pid_s = pid[order]; cuts = np.flatnonzero(np.diff(pid_s)) + 1
    for grp in np.split(order, cuts):
        if len(grp) < min_pts: continue
        yy = y[grp]
        if np.nanstd(yy) < 1e-6 or (np.nanmax(yy) - np.nanmin(yy)) < min_range: n_skipped += 1; continue
        r = spearmanr(pred[grp], yy).correlation
        if np.isfinite(r): rhos.append(r)
    rhos = np.asarray(rhos)
    if len(rhos) == 0: return dict(n_particles=0, n_skipped_range=int(n_skipped))
    return dict(n_particles=int(len(rhos)), n_skipped_range=int(n_skipped), rho_median=float(np.median(rhos)), rho_mean=float(rhos.mean()), frac_pos=float((rhos > 0).mean()))


def evaluate(pred, y, pid, cls, names, tag, min_range=0.0):
    res = {}
    ok = np.isfinite(y) & np.isfinite(pred)
    pred, y, pid, cls = pred[ok], y[ok], pid[ok], cls[ok]
    if len(y) < 50: return res
    res["all"] = dict(n_points=int(len(y)), r2=float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                      global_spearman=float(spearmanr(pred, y).correlation), **within_particle(pred, y, pid, min_range=min_range))
    for ci, nm in enumerate(names):
        m = cls == ci
        if m.sum() < 200: continue
        res[nm] = dict(n_points=int(m.sum()), global_spearman=float(spearmanr(pred[m], y[m]).correlation), **within_particle(pred[m], y[m], pid[m], min_range=min_range))
    return res


def main():
    a = parse(); sys.path.insert(0, os.getcwd())
    from pointcept.utils.config import Config
    from pointcept.utils.env import set_seed
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, collate_fn
    from pointcept.engines.defaults import worker_init_fn
    sys.path.insert(0, os.path.join(os.getcwd(), "lartpc/pretraining_studies/probe_orchestration"))
    from feature_stats import load_backbone
    log = lambda s: print(s, flush=True)
    probe_dir = os.path.abspath(a.probe_dir.rstrip("/")); img = os.path.basename(probe_dir); run = os.path.basename(os.path.dirname(probe_dir))
    cfg = Config.fromfile(os.path.join(probe_dir, "config.py")); names = list(cfg.data.names); D = cfg.model.backbone_out_channels
    # ---- pilot event list: all val-split events + first max-events train-split events
    rows = [l.rstrip("\n").split("\t") for l in open(a.pairs) if l.strip()]
    val_h5 = [r[7] for r in rows if r[6] == "val"]; train_h5 = [r[7] for r in rows if r[6] == "train"]
    rng = np.random.default_rng(a.seed); rng.shuffle(train_h5); train_h5 = train_h5[: a.max_events]
    paths = val_h5 + train_h5; n_val = len(val_h5)
    lst = a.out + ".events.txt"; open(lst, "w").write("\n".join(paths) + "\n")
    dcfg = cfg.data.val; dcfg.data_list_file = os.path.abspath(lst)
    if a.keep_cosmics: dcfg.drop_cosmics = False
    for tr in dcfg.transform:
        if tr["type"] == "BiasedSphereCrop":
            if a.crop_radius: tr["radius"] = a.crop_radius
            if a.point_max: tr["point_max"] = a.point_max
        if tr["type"] == "Collect": tr["keys"] = tuple(tr["keys"]) + tuple(AOT_KEYS) + ("aot_event",)
    set_seed(a.seed); t0 = time.time()
    model = build_model(cfg.model).cuda().eval(); ep, it = load_backbone(model, cfg.weight)
    log(f"[{run}/{img}] backbone {os.path.basename(cfg.weight)} (epoch {ep}, iter {it}) D={D}; events: {n_val} val + {len(train_h5)} train")
    ds = wrap_dataset(build_dataset(dcfg), a.aux_root, a.min_points, a.knn)
    init_fn = functools.partial(worker_init_fn, num_workers=a.num_workers, rank=0, seed=a.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, pin_memory=True,
                                         collate_fn=collate_fn, worker_init_fn=init_fn, drop_last=False)
    dev = torch.device("cuda")
    X = []; Xin = []; T = {k: [] for k in AOT_KEYS + ["aot_event", "segment"]}; n_kept = 0
    for bi, inp in enumerate(loader):
        for kk in inp:
            if isinstance(inp[kk], torch.Tensor): inp[kk] = inp[kk].cuda(non_blocking=True)
        with torch.no_grad():
            feat = model.backbone(inp, return_point=True)["point"].feat.half()
        kind = inp["aot_kind"]; keep = (kind > 0) & (inp["segment"] >= 0)
        # per-particle cap: random subsample within each particle
        pid = inp["aot_pid"]
        if keep.any():
            idx = torch.nonzero(keep).squeeze(1)
            perm = idx[torch.randperm(len(idx), device=dev)]
            _, first_pos = torch.unique(pid[perm], return_inverse=True)
            # rank within particle
            order = torch.argsort(first_pos, stable=True); perm = perm[order]; fp = first_pos[order]
            starts = torch.cat([torch.tensor([0], device=dev), torch.nonzero(torch.diff(fp)).squeeze(1) + 1])
            rank = torch.arange(len(fp), device=dev) - torch.repeat_interleave(starts, torch.diff(torch.cat([starts, torch.tensor([len(fp)], device=dev)])))
            sel = perm[rank < a.per_particle_cap]
            X.append(feat[sel]); Xin.append(inp["feat"][sel].half())
            for k in T: T[k].append(inp[k][sel].cpu())
            n_kept += len(sel)
        if bi % 10 == 0: log(f"  batch {bi}/{len(loader)} kept {n_kept} pts  {time.time()-t0:.0f}s")
        if n_kept >= a.max_points: break
    X = torch.cat(X); Xin = torch.cat(Xin); T = {k: torch.cat(v).numpy() for k, v in T.items()}
    ev = T["aot_event"]; is_val = ev < n_val; fit = (~is_val) & (ev % 2 == 0); test_tr = (~is_val) & (ev % 2 == 1)
    log(f"features {tuple(X.shape)}; fit {fit.sum()} / test-train {test_tr.sum()} / test-val {is_val.sum()} points; {time.time()-t0:.0f}s")
    # particle weights: equal total weight per particle
    _, inv, cnt = np.unique(T["aot_pid"], return_inverse=True, return_counts=True); w_all = torch.tensor(1.0 / cnt[inv], device=dev, dtype=torch.float32)
    # standardise on the fit split
    def prep(M):
        mu = M[fit].float().mean(0); sd = M[fit].float().std(0) + 1e-6; return ((M.float() - mu) / sd)
    Xs = prep(X); Xi = prep(Xin); Xq = prep(torch.cat([Xin.float(), Xin.float() ** 2, Xin.float()[:, :, None].mul(Xin.float()[:, None, :]).flatten(1)], 1))
    results = dict(run=run, img=img, weight=cfg.weight, n_val_events=n_val, n_train_events=len(train_h5), n_points=int(len(ev)), D=D, targets={})
    # (name, key, kind, min within-particle target range for the Spearman metric)
    TARGETS = [("s_track", "aot_s", 1, 0.3), ("s_shower", "aot_s", 2, 0.3), ("log_dstart_track", "aot_dstart", 1, 0.7), ("log_dend_track", "aot_dend", 1, 0.7),
               ("kefrac_track", "aot_kefrac", 1, 0.1), ("trel_track", "aot_trel", 1, 0.3), ("log_dstart_shower", "aot_dstart", 2, 0.7), ("end_half_track", "aot_s", 1, 0.0)]
    lams = [1e-1, 1e0, 1e1, 1e2, 1e3]
    for name, key, kind, min_range in TARGETS:
        y = T[key].astype(np.float64).copy()
        if name.startswith("log_"): y = np.log1p(np.clip(y, 0, None))
        if name == "end_half_track": y = np.where(y > 0.5, 1.0, -1.0)
        km = (T["aot_kind"] == kind) & np.isfinite(y)
        if (km & fit).sum() < 500: continue
        yt = torch.tensor(np.nan_to_num(y), device=dev, dtype=torch.float32)
        results["targets"][name] = {}
        for feat_name, M in (("features", Xs), ("input_quadratic", Xq)):
            mf = torch.tensor(km & fit, device=dev)
            fits = ridge_fit(M[mf], yt[mf], w_all[mf], lams)
            best = None
            for lam, W, b in fits:
                pred = (M @ W + b).cpu().numpy()
                m_tt = km & test_tr
                g = spearmanr(pred[m_tt], y[m_tt]).correlation if m_tt.sum() > 50 else -1
                if best is None or g > best[0]: best = (g, lam, pred)
            g, lam, pred = best
            r = {"lambda": lam}
            for split_name, msk in (("test_train", km & test_tr), ("test_val", km & is_val), ("fit", km & fit)):
                if msk.sum() < 50: continue
                if name == "end_half_track":
                    acc = float((np.sign(pred[msk]) == y[msk]).mean()); r[split_name] = dict(n_points=int(msk.sum()), accuracy=acc)
                else:
                    r[split_name] = evaluate(pred[msk], y[msk], T["aot_pid"][msk], T["segment"][msk], names, name, min_range=min_range)
            results["targets"][name][feat_name] = r
            top = r.get("test_train", {}).get("all", {})
            log(f"  {name:18s} {feat_name:16s} lam={lam:g}  test-train: rho_within_med={top.get('rho_median', float('nan')):.3f} frac_pos={top.get('frac_pos', float('nan')):.2f} global={top.get('global_spearman', float('nan')):.3f} R2={top.get('r2', float('nan')):.3f} n_part={top.get('n_particles', 0)}" if top else f"  {name} {feat_name}: {r}")
    json.dump(results, open(a.out, "w"), indent=1)
    log(f"wrote {a.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
