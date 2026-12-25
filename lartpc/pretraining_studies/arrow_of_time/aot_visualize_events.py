#!/usr/bin/env python3
"""Pictures of the arrow-of-time readout: fit the ridge directions (same recipe as arrow_of_time_probe.py) on train-split
events, then render held-out val-split particles of each type coloured by TRUE and PREDICTED progression, with the
start (circle) and end (square) keypoints, and a few whole-event views (input charge | true | predicted).
    aot_visualize_events.py --probe-dir exp/probes/<run>/img<N> --pairs pilot_pairs.tsv --aux-root <dir> --out-dir <dir>
                            [--fit-events 400] [--vis-events 16] [--crop-radius 60 --point-max 120000]"""
import argparse, functools, json, os, sys, time
import numpy as np, torch
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arrow_of_time_probe import wrap_dataset, AOT_KEYS, ridge_fit, CLASSES

SURFACE = "#fcfcfb"; INK = "#1d1d1b"; MUTED = "#8a8a86"; GRID = "#e6e6e3"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", required=True); ap.add_argument("--pairs", required=True); ap.add_argument("--aux-root", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--fit-events", type=int, default=400); ap.add_argument("--vis-events", type=int, default=16)
    ap.add_argument("--crop-radius", type=float, default=None); ap.add_argument("--point-max", type=int, default=None); ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=8); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--lam", type=float, default=10.0)
    return ap.parse_args()


def run_events(model, ds, paths, a, collate_fn, worker_init_fn, dev, keep_all=False, max_points=3_000_000):
    """Forward a list of events; return dict of concatenated per-point arrays (features fp16 on GPU, rest numpy)."""
    init_fn = functools.partial(worker_init_fn, num_workers=a.num_workers, rank=0, seed=a.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, pin_memory=True,
                                         collate_fn=collate_fn, worker_init_fn=init_fn, drop_last=False)
    X = []; T = {k: [] for k in AOT_KEYS + ["aot_event", "segment", "aot_xyz", "feat"]}
    for inp in loader:
        for kk in inp:
            if isinstance(inp[kk], torch.Tensor): inp[kk] = inp[kk].cuda(non_blocking=True)
        with torch.no_grad():
            feat = model.backbone(inp, return_point=True)["point"].feat.half()
        keep = torch.ones(len(feat), dtype=torch.bool, device=dev) if keep_all else (inp["aot_kind"] > 0) & (inp["segment"] >= 0)
        if not keep_all:
            # random subsample so the fit set stays ~max_points (the full pilot set is ~20M points = OOM on 40 GB)
            budget = max(1, max_points // max(1, len(loader)))
            idx = torch.nonzero(keep).squeeze(1)
            if len(idx) > budget:
                drop = idx[torch.randperm(len(idx), device=dev)[budget:]]; keep[drop] = False
        X.append(feat[keep])
        for k in T: T[k].append(inp[k][keep].cpu())
    return torch.cat(X), {k: torch.cat(v).numpy() for k, v in T.items()}


def trunc_cmap(name, lo=0.2, hi=1.0):
    import matplotlib.pyplot as plt, matplotlib.colors as mc
    c = plt.get_cmap(name); return mc.LinearSegmentedColormap.from_list(name + "_t", c(np.linspace(lo, hi, 256)))


def main():
    a = parse(); sys.path.insert(0, os.getcwd())
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pointcept.utils.config import Config
    from pointcept.utils.env import set_seed
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, collate_fn
    from pointcept.engines.defaults import worker_init_fn
    sys.path.insert(0, os.path.join(os.getcwd(), "lartpc/pretraining_studies/probe_orchestration"))
    from feature_stats import load_backbone
    log = lambda s: print(s, flush=True); os.makedirs(a.out_dir, exist_ok=True)
    probe_dir = os.path.abspath(a.probe_dir.rstrip("/")); img = os.path.basename(probe_dir); run = os.path.basename(os.path.dirname(probe_dir)).split("-")[0]
    cfg = Config.fromfile(os.path.join(probe_dir, "config.py")); names = list(cfg.data.names)
    rows = [l.rstrip("\n").split("\t") for l in open(a.pairs) if l.strip()]
    val_h5 = [r[7] for r in rows if r[6] == "val"]; train_h5 = [r[7] for r in rows if r[6] == "train"]
    rng = np.random.default_rng(a.seed); rng.shuffle(train_h5); rng.shuffle(val_h5)
    fit_paths = train_h5[: a.fit_events]; vis_paths = val_h5[: a.vis_events]
    set_seed(a.seed); model = build_model(cfg.model).cuda().eval(); ep, it = load_backbone(model, cfg.weight); dev = torch.device("cuda")
    log(f"[{run}/{img}] backbone epoch {ep}; fit on {len(fit_paths)} train events, draw {len(vis_paths)} val events")

    def make_ds(paths, tag):
        lst = os.path.join(a.out_dir, f"events_{tag}.txt"); open(lst, "w").write("\n".join(paths) + "\n")
        d = cfg.data.val  # mutated in place; each dataset is built right after, so sequential reuse is safe
        d.data_list_file = os.path.abspath(lst); d.drop_cosmics = False
        for tr in d.transform:
            if tr["type"] == "BiasedSphereCrop":
                if a.crop_radius: tr["radius"] = a.crop_radius
                if a.point_max: tr["point_max"] = a.point_max
            if tr["type"] == "Collect": tr["keys"] = tuple(k for k in tr["keys"] if not k.startswith("aot")) + tuple(AOT_KEYS) + ("aot_event", "aot_xyz")
        ds = wrap_dataset(build_dataset(d), a.aux_root, 20, 10); inner = ds.get_data

        def get_data(idx):
            dd = inner(idx)
            if "aot_xyz" not in dd:
                dd["aot_xyz"] = dd["coord"].astype(np.float32).copy(); dd["index_valid_keys"] = list(dict.fromkeys(list(dd["index_valid_keys"]) + ["aot_xyz"]))
            return dd
        ds.get_data = get_data; return ds

    t0 = time.time()
    Xf, Tf = run_events(model, make_ds(fit_paths, "fit"), fit_paths, a, collate_fn, worker_init_fn, dev)
    log(f"fit features {tuple(Xf.shape)} in {time.time()-t0:.0f}s")
    mu = Xf.float().mean(0); sd = Xf.float().std(0) + 1e-6
    _, inv, cnt = np.unique(Tf["aot_pid"], return_inverse=True, return_counts=True); w = torch.tensor(1.0 / cnt[inv], device=dev, dtype=torch.float32)
    Xs = (Xf.float() - mu) / sd
    # ridge directions: track progression, shower progression, track log distance-to-end
    specs = {"s_track": ("aot_s", 1, False), "s_shower": ("aot_s", 2, False), "logdend_track": ("aot_dend", 1, True)}
    W = {}
    for nm, (key, kind, lg) in specs.items():
        y = Tf[key].astype(np.float64); y = np.log1p(np.clip(y, 0, None)) if lg else y
        m = (Tf["aot_kind"] == kind) & np.isfinite(y); mt = torch.tensor(m, device=dev)
        lam, wv, b = ridge_fit(Xs[mt], torch.tensor(y[m], device=dev, dtype=torch.float32), w[mt], [a.lam])[0]
        W[nm] = (wv, b, key, kind, lg)
    del Xf, Xs
    Xv, Tv = run_events(model, make_ds(vis_paths, "vis"), vis_paths, a, collate_fn, worker_init_fn, dev, keep_all=True)
    Xv = (Xv.float() - mu) / sd
    pred = {nm: (Xv @ wv + b).cpu().numpy() for nm, (wv, b, *_r) in W.items()}
    log(f"vis features {tuple(Xv.shape)}; total {time.time()-t0:.0f}s")
    xyz = Tv["aot_xyz"]; kind = Tv["aot_kind"]; pid = Tv["aot_pid"]; seg = Tv["segment"]; ev = Tv["aot_event"]
    strength = Tv["feat"][:, -1]  # log-strength channel after LogTransform (feat = coord(3) + strength(1..3)); last column
    cmap = trunc_cmap("viridis", 0.0, 1.0)
    # ---------------- per-particle panels
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    groups = {"tracks": (["muon", "proton", "pion"], "s_track", "aot_s"), "showers": (["electron", "gamma", "michel", "delta"], "s_shower", "aot_s"),
              "tracks_dend": (["proton", "pion", "muon"], "logdend_track", "aot_dend")}
    summary = {}
    for gname, (clist, pnm, tkey) in groups.items():
        sel = []
        for cname in clist:
            ci = names.index(cname) if cname in names else -1
            if ci < 0: continue
            cands = []
            for p in np.unique(pid[(seg == ci) & (pid >= 0)]):
                m = pid == p
                if not (150 <= m.sum() <= 4000): continue
                y = Tv[tkey][m]
                if not np.isfinite(y).all(): continue
                if tkey == "aot_s" and (y.max() - y.min()) < 0.5: continue
                if tkey == "aot_dend" and (np.log1p(y).max() - np.log1p(y).min()) < 1.0: continue
                ext = np.ptp(xyz[m] @ np.linalg.svd(xyz[m] - xyz[m].mean(0), full_matrices=False)[2][0])
                if not (15.0 <= ext <= 80.0): continue  # readable panels: no 5 m cosmics, no 1 cm stubs
                cands.append((m.sum(), p))
            cands.sort(reverse=True)
            for _, p in cands[: a.per_class]: sel.append((cname, p))
        if not sel: continue
        nrow = len(sel); fig, axes = plt.subplots(nrow, 3, figsize=(10.5, 3.1 * nrow), squeeze=False); fig.patch.set_facecolor(SURFACE)
        rhos = []
        for r, (cname, p) in enumerate(sel):
            m = pid == p; Pm = xyz[m]; y = Tv[tkey][m]; yl = np.log1p(y) if tkey == "aot_dend" else y; pr = pred[pnm][m]
            rho = spearmanr(pr, yl).correlation; rhos.append((cname, float(rho), int(m.sum())))
            c = Pm - Pm.mean(0); U = np.linalg.svd(c, full_matrices=False)[2]; q = c @ U[:2].T
            d0 = y if tkey == "aot_s" else Tv["aot_dstart"][m]; i0 = np.argmin(d0); i1 = np.argmax(d0) if tkey == "aot_s" else np.argmin(y)
            for ax, val, title in ((axes[r, 0], yl, "true"), (axes[r, 1], pr, "predicted (ridge on frozen features)")):
                lo, hi = np.percentile(yl, [1, 99]) if title == "true" else np.percentile(pr, [1, 99])
                ax.set_facecolor(SURFACE); ax.scatter(q[:, 0], q[:, 1], c=val, cmap=cmap, s=3, vmin=lo, vmax=hi, linewidths=0)
                ax.scatter(q[i0, 0], q[i0, 1], s=70, facecolors="none", edgecolors=INK, linewidths=1.2, marker="o")
                ax.scatter(q[i1, 0], q[i1, 1], s=60, facecolors="none", edgecolors=INK, linewidths=1.2, marker="s")
                ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
                if r == 0: ax.set_title(title, fontsize=10, color=INK, loc="left")
            axes[r, 0].set_ylabel(f"{cname}\n{m.sum()} pts, {np.ptp(q[:, 0]):.0f} cm", fontsize=9)
            ax = axes[r, 2]; ax.set_facecolor(SURFACE); ax.scatter(yl, pr, s=3, color="#2a78d6", alpha=0.5, linewidths=0)
            ax.set_xlabel("true" + (" log(1+d_end)" if tkey == "aot_dend" else " progression s")); ax.set_ylabel("predicted")
            ax.text(0.03, 0.92, f"Spearman ρ = {rho:+.2f}", transform=ax.transAxes, fontsize=9, color=INK)
            for sp in ax.spines.values(): sp.set_color(GRID)
            if r == 0: ax.set_title("point by point", fontsize=10, color=INK, loc="left")
        ttl = {"tracks": "Track progression start → end (s)", "showers": "Shower progression from the start (s)", "tracks_dend": "Track distance to the END, log(1+d)"}[gname]
        fig.suptitle(f"{ttl} — {run} @ {int(img[3:])/1e6:.2f}M images, held-out val events, whole-event features; ○ start, □ end", fontsize=10, color=INK, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97)); out = os.path.join(a.out_dir, f"particles_{gname}_{run}_{img}.png"); fig.savefig(out, dpi=150, facecolor=SURFACE); plt.close(fig)
        summary[gname] = rhos; log(f"wrote {out}")
    # ---------------- whole-event views: input charge | true s | predicted s (tracks and showers each from their own ridge)
    pred_all = np.where(kind == 1, pred["s_track"], np.where(kind == 2, pred["s_shower"], np.nan)); true_all = np.where(kind > 0, Tv["aot_s"], np.nan)
    mu_i = names.index("muon") if "muon" in names else -1
    evs = [e for e in np.unique(ev) if ((ev == e) & (kind > 0) & (seg != mu_i)).sum() > 1500][:4]
    if evs:
        fig, axes = plt.subplots(len(evs), 3, figsize=(12, 4.2 * len(evs)), squeeze=False); fig.patch.set_facecolor(SURFACE)
        for r, e in enumerate(evs):
            act = (ev == e) & (kind > 0) & (seg != mu_i); ctr = np.median(xyz[act], axis=0); half = 75.0
            m = (ev == e) & (np.abs(xyz[:, 2] - ctr[2]) < half) & (np.abs(xyz[:, 1] - ctr[1]) < half); Pm = xyz[m]
            for cidx, (val, title, cm, vmin, vmax) in enumerate(((strength[m], "input (log charge)", "Greys", None, None), (true_all[m], "true progression s", cmap, 0, 1), (np.clip(pred_all[m], 0, 1), "predicted progression s", cmap, 0, 1))):
                ax = axes[r, cidx]; ax.set_facecolor(SURFACE)
                bg = ~np.isfinite(val); ax.scatter(Pm[bg, 2], Pm[bg, 1], s=1.5, color="#d9d9d6", linewidths=0)
                ax.scatter(Pm[~bg, 2], Pm[~bg, 1], c=val[~bg], cmap=cm, s=1.5, vmin=vmin, vmax=vmax, linewidths=0)
                ax.set_aspect("equal"); ax.set_xlabel("z (cm)"); ax.set_ylabel("y (cm)" if cidx == 0 else "")
                for sp in ax.spines.values(): sp.set_color(GRID)
                if r == 0: ax.set_title(title, fontsize=10, color=INK, loc="left")
        fig.suptitle(f"Val events, 150 cm window on the interaction region (no crop; features from the whole event). grey = no target — {run} @ {int(img[3:])/1e6:.2f}M", fontsize=10, color=INK, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97)); out = os.path.join(a.out_dir, f"events_{run}_{img}.png"); fig.savefig(out, dpi=150, facecolor=SURFACE); plt.close(fig); log(f"wrote {out}")
    json.dump(dict(run=run, img=img, lam=a.lam, crop_radius=a.crop_radius, particles=summary), open(os.path.join(a.out_dir, f"summary_{run}_{img}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
