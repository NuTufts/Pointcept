"""Realised island / gap geometry of the Sonata masks along real tracks (2026-11-25).

Runs Sonata.generate_mask on whole neutrino events (val list, origin == 1, lm_score > 0.5, 0.25 cm voxels) for the
cube-tiling mode (mask_size / mask_ratio) and the seeded-island mode (island_size / island_gap) and measures, along
every neutrino track >= --min-track cm (points projected on the track's principal axis), the visible-island lengths,
the gaps between islands, the island-centre spacing and the visible fraction; also the visible fraction over all
points (showers included) and the seeds per event.  Also checks that the grid mode is identical to the HEAD version
of the model file (--old-module) and times both modes on a training-like batch (--timing-views views).

    python3 lartpc/pretraining_studies/physics_probes/island_geometry.py \
        --event-list lartpc/filelists/h5list_v3_mc_only_val_tufts.txt --n-events 40 --n-masks 20 \
        --out lartpc/pretraining_studies/physics_probes/results/val5k/island_geometry
"""
import argparse, json, re, time, types
import numpy as np
import h5py
import torch

TRACK_PDG = (13, 211, 2212)
VOXEL = 0.25


def load_event(path, min_track):
    with h5py.File(path, "r") as f:
        t = f["entry_0/triplet_data"]
        pos = t["pos"][:]; origin = t["origin"][:]; lm = t["lm_score"][:]; tid = t["trackid"][:]; pid = t["pid"][:]
    keep = (origin == 1) & (lm > 0.5)
    pos, tid, pid = pos[keep], tid[keep], pid[keep]
    if pos.shape[0] < 500:
        return None
    vox = np.floor(pos / VOXEL).astype(np.int64)
    _, first = np.unique(vox, axis=0, return_index=True)
    pos, tid, pid = pos[first], tid[first], pid[first]
    tracks = []
    for u in np.unique(tid):
        m = tid == u
        if m.sum() < 40 or abs(int(pid[m][0])) not in TRACK_PDG:
            continue
        p = pos[m]
        c = p - p.mean(0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        tt = c @ vt[0]
        length = float(tt.max() - tt.min())
        if length >= min_track:
            order = np.argsort(tt)
            tracks.append(dict(trackid=int(u), pdg=int(pid[m][0]), length=length,
                               idx=np.nonzero(m)[0][order], t=tt[order]))
    if not tracks:
        return None
    return dict(pos=pos.astype(np.float32), tracks=tracks)


TBIN = 0.5   # cm along the track


def runs_along_track(visible, t):
    """visible: bool per track point (sorted by t, the projection on the track axis). The track is binned along t
    (TBIN) and a bin counts as visible when >= half of its points are (the reconstructed track is a 1-2 cm tube, so at
    a cube face the sorted points alternate between cubes point by point). Returns island lengths, gaps, centre
    spacings (cm) along the track and the raw visible fraction of the track's points."""
    b = np.floor((t - t[0]) / TBIN).astype(np.int64)
    nb = int(b[-1]) + 1
    cnt = np.bincount(b, minlength=nb); vis = np.bincount(b, weights=visible.astype(float), minlength=nb)
    occ = np.nonzero(cnt)[0]                       # occupied bins only (gaps in the reconstructed track are skipped)
    v = (vis[occ] >= 0.5 * cnt[occ]).astype(np.int8)
    tb = (occ + 0.5) * TBIN + t[0]
    change = np.nonzero(np.diff(v))[0] + 1
    starts = np.concatenate([[0], change]); ends = np.concatenate([change, [len(v)]])
    seg_vis = v[starts].astype(bool)
    seg_len = tb[ends - 1] - tb[starts] + TBIN
    seg_c = 0.5 * (tb[ends - 1] + tb[starts])
    islands = seg_len[seg_vis]
    # gaps: masked segments strictly between two islands
    inner = np.ones(len(seg_len), bool); inner[0] = inner[-1] = False
    gaps = seg_len[(~seg_vis) & inner]
    spacing = np.diff(seg_c[seg_vis]) if seg_vis.sum() > 1 else np.zeros(0)
    return islands, gaps, spacing, float(visible.mean())


def summarize(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return dict(n=0)
    return dict(n=int(x.size), mean=float(x.mean()), median=float(np.median(x)), p16=float(np.percentile(x, 16)),
                p84=float(np.percentile(x, 84)), p_gt25=float((x > 25).mean()), p_gt40=float((x > 40).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event-list", required=True)
    ap.add_argument("--n-events", type=int, default=40)
    ap.add_argument("--n-masks", type=int, default=20)
    ap.add_argument("--min-track", type=float, default=40.0)
    ap.add_argument("--island-size", type=float, default=5.0)
    ap.add_argument("--gaps", default="3,5,7.5,10,12.5,15,20")
    ap.add_argument("--grid-ratios", default="0.5,0.6,0.7")
    ap.add_argument("--grid-size", type=float, default=5.0)
    ap.add_argument("--old-module", default=None, help="HEAD copy of sonata_v1m1_base.py for the grid-mode identity check")
    ap.add_argument("--timing-views", type=int, default=384)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from pointcept.models.sonata.sonata_v1m1_base import Sonata

    class MaskOnly:
        """Attribute carrier with Sonata's two mask generators bound (the rest of the model is not needed)."""
        generate_mask = Sonata.generate_mask
        generate_island_mask = Sonata.generate_island_mask

        def __init__(self, **kw):
            self.__dict__.update(kw)

    events = []
    for line in open(args.event_list):
        p = line.strip()
        if not p:
            continue
        ev = load_event(p, args.min_track)
        if ev is not None:
            events.append(ev)
        if len(events) >= args.n_events:
            break
    n_tracks = sum(len(e["tracks"]) for e in events)
    print(f"{len(events)} events, {n_tracks} tracks >= {args.min_track} cm, "
          f"{np.mean([e['pos'].shape[0] for e in events]):.0f} points/event mean", flush=True)
    coord = torch.from_numpy(np.concatenate([e["pos"] for e in events])).to(dev)
    counts = [e["pos"].shape[0] for e in events]
    offset = torch.tensor(np.cumsum(counts), device=dev, dtype=torch.long)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])

    modes = [("grid", dict(mask_size=args.grid_size, mask_ratio=r), f"grid {args.grid_size:g} cm @ {r:g}")
             for r in map(float, args.grid_ratios.split(","))]
    modes += [("island", dict(island_size=args.island_size, island_gap=g), f"island {args.island_size:g} cm gap>={g:g} cm")
              for g in map(float, args.gaps.split(","))]
    results = {}
    lines = [f"{'mode':28s} {'island mean/med':>16s} {'gap mean/med':>14s} {'P(gap>25)':>9s} {'P(>40)':>7s} "
             f"{'spacing':>8s} {'vis(track)':>10s} {'vis(all)':>8s} {'seeds/ev':>8s}"]
    torch.manual_seed(args.seed)
    for mode, pars, label in modes:
        self = MaskOnly(**{**dict(mask_mode=mode, mask_size=args.grid_size, mask_ratio=0.7, island_size=args.island_size,
                                  island_gap=10.0, island_stats=None), **pars})
        isl, gaps, spac, vis_tr, vis_all, seeds = [], [], [], [], [], []
        for _ in range(args.n_masks):
            mask, cluster = Sonata.generate_mask(self, coord, offset)
            visible = (~mask).cpu().numpy()
            vis_all.append(float(visible.mean()))
            if mode == "island":
                seeds.append(self.island_stats[1])
            for ei, e in enumerate(events):
                for tr in e["tracks"]:
                    v = visible[starts[ei] + tr["idx"]]
                    a, b, c, f = runs_along_track(v, tr["t"])
                    isl.append(a); gaps.append(b); spac.append(c); vis_tr.append(f)
        isl, gaps, spac = np.concatenate(isl), np.concatenate(gaps), np.concatenate(spac)
        r = dict(mode=mode, params=pars, island=summarize(isl), gap=summarize(gaps), spacing=summarize(spac),
                 visible_frac_track=float(np.mean(vis_tr)), visible_frac_all=float(np.mean(vis_all)),
                 seeds_per_event=(float(np.mean(seeds)) if seeds else None))
        results[label] = r
        lines.append(f"{label:28s} {r['island']['mean']:7.1f}/{r['island']['median']:<8.1f} {r['gap']['mean']:6.1f}/{r['gap']['median']:<7.1f} "
                     f"{r['gap']['p_gt25']:9.3f} {r['gap']['p_gt40']:7.3f} {r['spacing']['mean']:8.1f} {r['visible_frac_track']:10.3f} "
                     f"{r['visible_frac_all']:8.3f} {(r['seeds_per_event'] or float('nan')):8.1f}")
        print(lines[-1], flush=True)

    checks = {}
    if args.old_module:
        # exec the HEAD copy without its registry decorator (Sonata-v1m1 is already registered by the live module)
        src = re.sub(r"^@MODELS\.register_module\(.*\)\n", "", open(args.old_module).read(), flags=re.M)
        old = types.ModuleType("sonata_old"); exec(compile(src, args.old_module, "exec"), old.__dict__)
        self = MaskOnly(mask_mode="grid", mask_size=args.grid_size, mask_ratio=0.7)
        torch.manual_seed(123); m_new, c_new = Sonata.generate_mask(self, coord, offset)
        torch.manual_seed(123); m_old, c_old = old.Sonata.generate_mask(self, coord, offset)
        checks["grid_identical_to_HEAD"] = bool(torch.equal(m_new, m_old) and torch.equal(c_new, c_old))
        print("grid mode identical to HEAD:", checks["grid_identical_to_HEAD"], flush=True)
    if args.timing_views > 0 and dev.type == "cuda":
        reps = -(-args.timing_views // len(events))
        tc = torch.cat([coord] * reps)[: sum(counts) * reps]
        toff = torch.tensor(np.cumsum(counts * reps), device=dev, dtype=torch.long)[: args.timing_views]
        tc = tc[: int(toff[-1])]
        for mode, pars in (("grid", dict(mask_size=args.grid_size, mask_ratio=0.7)),
                           ("island", dict(island_size=args.island_size, island_gap=10.0))):
            self = MaskOnly(**{**dict(mask_mode=mode, mask_size=args.grid_size, mask_ratio=0.7, island_size=args.island_size,
                                      island_gap=10.0, island_stats=None), **pars})
            for i in range(6):
                if i == 1:
                    torch.cuda.synchronize(); t0 = time.time()
                Sonata.generate_mask(self, tc, toff)
            torch.cuda.synchronize()
            checks[f"ms_per_call_{mode}"] = 1000 * (time.time() - t0) / 5
            print(f"{mode}: {checks[f'ms_per_call_{mode}']:.1f} ms per generate_mask on {int(toff.shape[0])} views, "
                  f"{int(tc.shape[0]):,} points", flush=True)
    json.dump(dict(args=vars(args), n_events=len(events), n_tracks=n_tracks, results=results, checks=checks),
              open(args.out + ".json", "w"), indent=1)
    open(args.out + ".txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
