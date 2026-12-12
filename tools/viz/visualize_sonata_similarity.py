#!/usr/bin/env python3
"""Cosine-similarity maps of Sonata point features, several checkpoints side by side.

The DINOv3 diagnostic for the loss of dense features: pick one point, colour every other point of the event by the
cosine similarity of its feature to the picked point's. Local, physically meaningful features light up the picked
point's own track / shower; "global" features light up scattered points all over the event. Here the same event
(identical voxelisation) is pushed through several checkpoints -- e.g. the DOS C run at its effective-prototype
peak (epoch 5), its probe peak (epoch 10), its late checkpoint (epoch 36), the uniform-Sonata twin, a Gram
restoration branch -- and the maps are shown in one row per picked point, synchronised on the same point.

Features = the up-cast pre-head point features of the EMA teacher backbone (what the linear probe and the Gram
anchor read), L2-normalised. The input pipeline is a config's val pipeline (default: the P5E linear-probe config:
true points only, no ghosts, ssnet labels) without the sphere crop, so the whole event is shown.

Three sub-commands (features are extracted once, on a GPU, and viewed / plotted from the saved file):

  extract   GPU. One event through N checkpoints -> <out>.npz
      python3 tools/viz/visualize_sonata_similarity.py extract --entry 0 --out exp/probes/analysis/simvis/ev0.npz \\
          --model "DOS ep5=sonata/p5e/<dos run>:model/epoch_5.pth" \\
          --model "DOS ep36=sonata/p5e/<dos run>:model/epoch_36.pth" \\
          --model "uniform 15M=sonata/p5e/<uniform run>:snapshot/14964480.pth" \\
          --model "random init=random:sonata/p5e/<dos run>"
      --model LABEL=RUN_DIR:WEIGHT (WEIGHT relative to RUN_DIR or absolute; the model is built from RUN_DIR/config.py),
      or LABEL=random:RUN_DIR for a randomly initialised model of that config.

  figure    CPU. Static matplotlib panel: rows = picked points, columns = [true labels] + checkpoints.
      python3 tools/viz/visualize_sonata_similarity.py figure --npz ev0.npz --select-class muon,proton,gamma --out ev0.png
      Pick points by index (--select 1234 --select 777), by position (--select-xyz x,y,z in cm) or by class
      (--select-class muon,proton: a seeded random point of each class). --projection zy|zx|xy (detector cm).
      Each panel's title carries a locality number: the median distance (cm) of the 1 % most similar points to
      the picked point, and the fraction of them within --local-radius cm (default 10).

  merge-fields   CPU. Re-run only the data pipeline and merge labels / instances / raw ADC into existing npz files
      (same voxelisation seed; the coordinates are checked), so the GPU extraction is not repeated for truth-side changes.

  view      CPU. Interactive Dash app, one 3-D panel per checkpoint; clicking a point in any panel recolours all
      panels by similarity to that point; cameras are kept in sync.
      python3 tools/viz/visualize_sonata_similarity.py view --npz ev0.npz --port 8050
      (from a compute node: ssh -L 8050:<node>:8050, then http://localhost:8050)
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tools/viz -> repo root
sys.path.insert(0, REPO)

DEFAULT_DATA_CFG = os.path.join(REPO, "configs/lartpc/p05/linearprobe-sonata-p5e-smallwidth-tufts.py")
TOP_FRACTION = 0.02  # the "most similar" set (fraction of feature cells) used for the locality numbers


# --------------------------------------------------------------------------------------------- extraction (GPU)
def parse_model_spec(spec):
    """'LABEL=RUN_DIR:WEIGHT' or 'LABEL=random:RUN_DIR' -> (label, run_dir, weight or None)."""
    if "=" not in spec:
        raise ValueError(f"--model needs LABEL=RUN_DIR:WEIGHT, got {spec!r}")
    label, rest = spec.split("=", 1)
    if rest.startswith("random:"):
        return label, os.path.abspath(rest[len("random:"):]), None
    if ":" not in rest:
        raise ValueError(f"--model {spec!r}: no ':WEIGHT' (use LABEL=random:RUN_DIR for random init)")
    run_dir, weight = rest.rsplit(":", 1)
    run_dir = os.path.abspath(run_dir)
    if not os.path.isabs(weight):
        weight = os.path.join(run_dir, weight)
    return label, run_dir, weight


def build_event_pipeline(data_cfg_path, entry, data_list=None, label_version=None, keep_crop=False, seed=0):
    """One event through a config's val pipeline (whole event: the sphere crop is dropped unless keep_crop),
    with the detector-cm coordinates carried along as origin_coord. Returns the collated batch dict."""
    from pointcept.utils.config import Config
    from pointcept.utils.env import set_seed
    from pointcept.datasets import build_dataset, point_collate_fn

    cfg = Config.fromfile(data_cfg_path)
    dcfg = copy.deepcopy(cfg.data.val)
    dcfg.loop = 1
    if data_list:
        dcfg.data_list_file = data_list
    if label_version:
        dcfg.label_version = label_version
    tf = []
    for t in dcfg.transform:
        t = dict(t)
        if t["type"] == "BiasedSphereCrop" and not keep_crop:
            continue
        if t["type"] == "Collect":
            keys = list(t["keys"])
            for k in ("origin_coord", "instance", "adc", "origin"):  # cm coords; true instances; raw ADC; nu/cosmic origin
                if k not in keys:
                    keys.append(k)
            t["keys"] = tuple(keys)
        tf.append(t)
        if t["type"] == "GridSample":  # cm coordinates and raw (pre-log) ADC of the voxel-sampled points
            tf.append(dict(type="Copy", keys_dict={"coord": "origin_coord", "strength": "adc"}))
    dcfg.transform = tf
    grid_size = next((float(t["grid_size"]) for t in tf if t["type"] == "GridSample"), None)
    ds = build_dataset(dcfg)
    if entry >= len(ds):
        raise IndexError(f"--entry {entry} >= {len(ds)} events in {dcfg.data_list_file}")
    set_seed(seed)  # GridSample 'train' mode picks one point per voxel at random
    sample = ds[entry]
    batch = point_collate_fn([sample], mix_prob=0)
    if "grid_size" not in batch and grid_size is not None:
        import torch
        batch["grid_size"] = torch.tensor([grid_size])
    return batch, dcfg, cfg.data.get("names", None)


def load_model_for_features(run_dir, weight, device):
    """Sonata model from <run_dir>/config.py; EMA teacher weights from the checkpoint (None = random init)."""
    import torch
    from pointcept.utils.config import Config
    from pointcept.models import build_model

    cfg = Config.fromfile(os.path.join(run_dir, "config.py"))
    model = build_model(cfg.model)
    info = {}
    if weight is not None:
        ck = torch.load(weight, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        res = model.load_state_dict(sd, strict=False)
        missing = [k for k in res.missing_keys if k.startswith("teacher.backbone.")]
        if missing:
            raise RuntimeError(f"{weight}: teacher backbone keys missing, e.g. {missing[:3]}")
        info = dict(epoch=ck.get("epoch"), iter_in_epoch=ck.get("iter_in_epoch"))
    model = model.to(device).eval()
    return model, cfg, info


def extract_features(model, batch, device):
    """Up-cast pre-head teacher features for the batch; returns (features, origin_coord) in the model's point order."""
    import torch
    from pointcept.models.utils.structure import Point

    with torch.no_grad():
        feat_in = batch["feat"].to(device)
        point = Point(
            feat=feat_in,
            coord=batch["coord"].to(device),
            origin_coord=batch["origin_coord"].to(device),
            grid_coord=batch["grid_coord"].to(device),
            offset=batch["offset"].to(device),
            grid_size=float(batch["grid_size"][0]) if "grid_size" in batch else None,
        )
        if point["grid_size"] is None:
            point.pop("grid_size")
        out = model(point, return_point=True)["point"]
        # Sonata's return_point stops at up_cast_level (level 2 for S: 4x pooled, ~1 cm cells) -- the resolution the
        # heads and the linear probe read. Carry those features down to every input point through the remaining
        # pooling inverses (each fine point takes its cell's feature), so the map covers the whole event exactly.
        n_levels = 0
        while "pooling_parent" in out.keys():
            parent = out.pop("pooling_parent")
            inverse = out.pop("pooling_inverse")
            parent.feat = out.feat[inverse]
            out = parent
            n_levels += 1
        return out.feat.float().cpu().numpy(), out.origin_coord.float().cpu().numpy(), n_levels


def cmd_extract(args):
    import torch
    from scipy.spatial import cKDTree

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    batch, dcfg, names = build_event_pipeline(args.data_cfg, args.entry, args.data_list, args.label_version,
                                              args.keep_crop, args.seed)
    coords_cm = batch["origin_coord"].numpy().astype(np.float32)
    labels = batch["segment"].numpy().astype(np.int64)
    instances = batch["instance"].numpy().astype(np.int64) if "instance" in batch else np.full(len(labels), -1, np.int64)
    adc = batch["adc"].numpy().astype(np.float32) if "adc" in batch else np.zeros((len(labels), 3), np.float32)  # (N, 3): U, V, Y planes
    origin = batch["origin"].numpy().astype(np.int64) if "origin" in batch else np.zeros(len(labels), np.int64)  # 0 none, 1 neutrino, 2 cosmic
    n = len(coords_cm)
    print(f"event {args.entry} of {dcfg.data_list_file}: {n:,} points after GridSample ({time.time() - t0:.0f}s)", flush=True)
    class_names = list(names) if names else [str(i) for i in range(int(labels.max()) + 1)]
    tree = cKDTree(coords_cm)

    out = dict(coords=coords_cm, labels=labels, instances=instances, adc=adc, origin=origin, class_names=np.array(class_names))
    meta = dict(entry=args.entry, data_list=dcfg.data_list_file, data_cfg=os.path.abspath(args.data_cfg),
                label_version=dcfg.get("label_version", "asis"), n_points=int(n), models=[])
    for spec in args.model:
        label, run_dir, weight = parse_model_spec(spec)
        t1 = time.time()
        model, cfg, info = load_model_for_features(run_dir, weight, device)
        feat, oc, n_down = extract_features(model, batch, device)
        del model
        torch.cuda.empty_cache()
        # the backbone may reorder points: map its output back to the input order by exact position match
        d, idx = tree.query(oc, k=1)
        if d.max() > 1e-3 or len(np.unique(idx)) != n:
            raise RuntimeError(f"{label}: output points do not match the input points (max d {d.max():.3g}, "
                               f"{len(np.unique(idx))}/{n} unique)")
        feat_in_order = np.empty_like(feat)
        feat_in_order[idx] = feat
        feat_in_order /= np.clip(np.linalg.norm(feat_in_order, axis=1, keepdims=True), 1e-8, None)
        key = f"feat::{label}"
        out[key] = feat_in_order.astype(np.float16)
        n_cells = len(np.unique(feat_in_order.round(5), axis=0))
        meta["models"].append(dict(label=label, run_dir=run_dir, weight=weight, dim=int(feat.shape[1]),
                                   levels_broadcast=int(n_down), n_feature_cells=int(n_cells), **info))
        print(f"  {label:>24s}: {os.path.relpath(weight, run_dir) if weight else 'random init'}  dim {feat.shape[1]}  "
              f"{n_cells:,} feature cells broadcast over {n_down} pooling level(s)  ({time.time() - t1:.0f}s)", flush=True)
    out["meta"] = np.array(json.dumps(meta))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.0f} MB, {len(meta['models'])} models)")


def cmd_merge_fields(args):
    """CPU: re-run the event pipeline (no model) and merge the label-side fields (adc, instances, labels) into an
    existing npz, so a feature file never has to be re-extracted on a GPU when only the truth / ADC side changes.
    The voxelisation is re-done with the same seed and checked against the stored coordinates."""
    for path in args.npz:
        z = dict(np.load(path, allow_pickle=False))
        meta = json.loads(str(z["meta"]))
        batch, dcfg, names = build_event_pipeline(meta.get("data_cfg", args.data_cfg), meta["entry"], meta.get("data_list"),
                                                  meta.get("label_version"), False, args.seed)
        coords = batch["origin_coord"].numpy().astype(np.float32)
        if coords.shape != z["coords"].shape or np.abs(coords - z["coords"]).max() > 1e-3:
            raise RuntimeError(f"{path}: re-voxelised coordinates differ from the stored ones (shape {coords.shape} vs "
                               f"{z['coords'].shape}); re-extract on a GPU instead")
        z["labels"] = batch["segment"].numpy().astype(np.int64)
        z["instances"] = batch["instance"].numpy().astype(np.int64) if "instance" in batch else np.full(len(coords), -1, np.int64)
        z["adc"] = batch["adc"].numpy().astype(np.float32) if "adc" in batch else np.zeros((len(coords), 3), np.float32)
        z["origin"] = batch["origin"].numpy().astype(np.int64) if "origin" in batch else np.zeros(len(coords), np.int64)
        meta["merged_fields"] = ["labels", "instances", "adc", "origin"]
        z["meta"] = np.array(json.dumps(meta))
        np.savez_compressed(path, **z)
        o = z["origin"]
        print(f"{path}: merged labels / instances / adc / origin for {len(coords):,} points (coords match); "
              f"origin: {int((o == 1).sum()):,} neutrino, {int((o == 2).sum()):,} cosmic, {int((o == 0).sum()):,} untagged")


# ------------------------------------------------------------------------------------------ shared (CPU)
class SimData:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.coords = z["coords"]
        self.labels = z["labels"]
        self.instances = z["instances"] if "instances" in z.files else np.full(len(self.labels), -1, np.int64)
        self.adc = z["adc"] if "adc" in z.files else None  # (N, 3) raw wire-plane ADC: U, V, Y (collection)
        self.origin = z["origin"] if "origin" in z.files else None  # 0 untagged, 1 neutrino, 2 cosmic
        self.class_names = [str(c) for c in z["class_names"]]
        self.meta = json.loads(str(z["meta"]))
        self.labels_of = [m["label"] for m in self.meta["models"]]
        self.feats = {m["label"]: z[f"feat::{m['label']}"].astype(np.float32) for m in self.meta["models"]}
        self.n = len(self.coords)

    def class_name(self, lbl):
        return self.class_names[lbl] if 0 <= lbl < len(self.class_names) else f"cls{lbl}"

    def similarity(self, label, idx):
        f = self.feats[label]
        return f @ f[idx]

    def _cells(self):
        """Feature cells: the backbone's output lives on ~1 cm cells broadcast to the points (see extract); the
        locality numbers are computed per cell so the picked point's own cell does not dominate them."""
        if not hasattr(self, "_cell_of"):
            f0 = self.feats[self.labels_of[0]]
            _, first, inv = np.unique(f0.round(4), axis=0, return_index=True, return_inverse=True)
            self._cell_of = inv.reshape(-1)
            n_cells = len(first)
            cnt = np.bincount(self._cell_of, minlength=n_cells).astype(np.float64)
            self._cell_xyz = np.stack([np.bincount(self._cell_of, weights=self.coords[:, a], minlength=n_cells) / cnt
                                       for a in range(3)], axis=1)
            self._cell_rep = first  # one representative point per cell
        return self._cell_of, self._cell_xyz, self._cell_rep

    def locality(self, sim, idx, radius):
        """Over feature cells (own cell excluded): median distance (cm) of the TOP_FRACTION most similar cells to the
        picked point and the fraction of them within radius; returns (median, fraction, k)."""
        cell_of, cell_xyz, rep = self._cells()
        csim = sim[rep]
        own = cell_of[idx]
        csim = csim.copy(); csim[own] = -np.inf
        k = max(10, int(round(TOP_FRACTION * (len(rep) - 1))))
        k = min(k, len(rep) - 1)
        top = np.argpartition(-csim, k)[:k]
        d = np.linalg.norm(cell_xyz[top] - self.coords[idx], axis=1)
        lt = self.labels[rep[top]]
        lt = lt[lt >= 0]  # cells whose representative point is unlabelled (ignore index) do not count
        same = float((lt == self.labels[idx]).mean()) if self.labels[idx] >= 0 and len(lt) else float("nan")
        return float(np.median(d)), float((d <= radius).mean()), k, same

    def sim_adc_corr(self, sim, idx, plane=2):
        """Pearson r between the similarity to the picked point and log10(ADC) of the collection plane over the
        cells of the picked point's own instance (own cell excluded): is the similarity tracking local charge?"""
        if self.adc is None or self.instances[idx] < 0:
            return float("nan")
        cell_of, _, rep = self._cells()
        same = np.where((self.instances[rep] == self.instances[idx]) & (np.arange(len(rep)) != cell_of[idx]))[0]
        if len(same) < 5:
            return float("nan")
        # cell ADC = mean over the cell's points
        cnt = np.bincount(cell_of, minlength=len(rep)).astype(float)
        cell_adc = np.bincount(cell_of, weights=self.adc[:, plane], minlength=len(rep)) / np.maximum(cnt, 1)
        x = np.log10(np.clip(cell_adc[same], 1e-2, None)); y = sim[rep[same]]
        if x.std() < 1e-9 or y.std() < 1e-9:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    def pick_points(self, select, select_xyz, select_class, seed):
        picks = []
        for i in select or []:
            picks.append(int(i))
        for s in select_xyz or []:
            xyz = np.array([float(v) for v in s.split(",")], dtype=np.float32)
            picks.append(int(np.argmin(np.linalg.norm(self.coords - xyz, axis=1))))
        rng = np.random.RandomState(seed)
        for cname in (select_class.split(",") if select_class else []):
            cname = cname.strip()
            if cname not in self.class_names:
                raise ValueError(f"class {cname!r} not in {self.class_names}")
            cand = np.where(self.labels == self.class_names.index(cname))[0]
            if len(cand) == 0:
                print(f"[warn] no points of class {cname} in this event; skipped")
                continue
            picks.append(int(rng.choice(cand)))
        return picks


CLASS_COLORS = ["#999999", "#0072B2", "#D55E00", "#E69F00", "#009E73", "#56B4E9", "#CC79A7", "#F0E442", "#000000"]


def _draw_panel(ax, data, idx, h, v, model, args, cmap_cls, norm_cls, window=None, msize=None):
    """One panel: true labels (model None) or similarity to point idx for one model. Returns the scatter."""
    msize = msize or args.marker_size
    if window is None:
        sel = np.ones(data.n, dtype=bool)
    else:
        c = data.coords[idx]
        sel = (np.abs(data.coords[:, h] - c[h]) <= window) & (np.abs(data.coords[:, v] - c[v]) <= window)
    xy = data.coords[sel]
    if model is None:
        ok = data.labels[sel] >= 0
        sc = ax.scatter(xy[ok, h], xy[ok, v], c=data.labels[sel][ok], cmap=cmap_cls, norm=norm_cls, s=msize,
                        linewidths=0, rasterized=True)
        title = f"true labels; picked {data.class_name(data.labels[idx])} #{idx}"
    elif model == "adc":
        from matplotlib.colors import LogNorm
        a = np.clip(data.adc[sel, args.adc_plane], 1.0, None)
        order = np.argsort(a)
        sc = ax.scatter(xy[order, h], xy[order, v], c=a[order], cmap="magma", norm=LogNorm(vmin=max(args.adc_min, 1.0), vmax=args.adc_max),
                        s=msize, linewidths=0, rasterized=True)
        title = f"{['U', 'V', 'Y (collection)'][args.adc_plane]} plane ADC (log colour)"
    else:
        sim = data.similarity(model, idx)
        med, frac, _, same = data.locality(sim, idx, args.local_radius)
        r_adc = data.sim_adc_corr(sim, idx, args.adc_plane)
        order = np.argsort(sim[sel])
        sc = ax.scatter(xy[order, h], xy[order, v], c=sim[sel][order], cmap=args.colormap, vmin=args.vmin, vmax=1.0,
                        s=msize, linewidths=0, rasterized=True)
        title = (f"{model}\ntop {100 * TOP_FRACTION:g} % cells: med {med:.0f} cm | {100 * frac:.0f} % <{args.local_radius:g} cm"
                 f" | {100 * same:.0f} % same cls\nr(sim, log ADC) along the picked instance = {r_adc:.2f}")
    ax.scatter([data.coords[idx, h]], [data.coords[idx, v]], marker="*", s=140, c="black", edgecolors="white",
               linewidths=0.8, zorder=5)
    ax.set_title(title, fontsize=7)
    ax.set_aspect("equal")
    if window is not None:
        c = data.coords[idx]
        ax.set_xlim(c[h] - window, c[h] + window); ax.set_ylim(c[v] - window, c[v] + window)
    ax.tick_params(labelsize=6)
    return sc


def cmd_figure(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm

    data = SimData(args.npz)
    models = args.models.split(",") if args.models else data.labels_of
    for m in models:
        if m not in data.feats:
            raise ValueError(f"model {m!r} not in {data.labels_of}")
    picks = data.pick_points(args.select, args.select_xyz, args.select_class, args.seed)
    if not picks:
        raise SystemExit("nothing selected: use --select / --select-xyz / --select-class")
    ax_of = {"x": 0, "y": 1, "z": 2}
    h, v = ax_of[args.projection[0]], ax_of[args.projection[1]]
    axis_name = {0: "x drift (cm)", 1: "y (cm)", 2: "z beam (cm)"}
    present = sorted(set(int(l) for l in np.unique(data.labels) if l >= 0))
    cmap_cls = ListedColormap([CLASS_COLORS[c % len(CLASS_COLORS)] for c in range(len(data.class_names))])
    norm_cls = BoundaryNorm(np.arange(len(data.class_names) + 1) - 0.5, cmap_cls.N)
    handles = [plt.Line2D([], [], marker="o", ls="", color=CLASS_COLORS[c % len(CLASS_COLORS)],
                          label=data.class_name(c)) for c in present]
    ev = data.meta.get("entry")
    rows_models = [None] + (["adc"] if data.adc is not None and not args.no_adc else []) + models

    # ---- full-event figure: rows = true labels + models, columns = picked points (wide events stay legible)
    ext = data.coords.max(0) - data.coords.min(0)
    ratio = max(ext[h], 1.0) / max(ext[v], 1.0)
    pw = min(max(3.0 * ratio ** 0.5, 3.0), 7.0)        # panel width (in), panel height from the event's aspect
    ph = max(pw / ratio, 1.6) + 0.55
    fig, axes = plt.subplots(len(rows_models), len(picks), figsize=(pw * len(picks) + 1.2, ph * len(rows_models) + 0.5),
                             squeeze=False, constrained_layout=True)
    sc = None
    for r, m in enumerate(rows_models):
        for c, idx in enumerate(picks):
            s_ = _draw_panel(axes[r, c], data, idx, h, v, m, args, cmap_cls, norm_cls)
            if m is not None and m != "adc":
                sc = s_
            elif m == "adc" and c == len(picks) - 1:
                fig.colorbar(s_, ax=axes[r, :].ravel().tolist(), fraction=0.02, pad=0.01).set_label("ADC", fontsize=7)
            if r == len(rows_models) - 1:
                axes[r, c].set_xlabel(axis_name[h], fontsize=7)
            if c == 0:
                axes[r, c].set_ylabel(axis_name[v], fontsize=7)
    axes[0, 0].legend(handles=handles, fontsize=6, loc="best", frameon=True, ncol=2)
    if sc is not None:
        r0 = len(rows_models) - len(models)
        cb = fig.colorbar(sc, ax=axes[r0:, :].ravel().tolist(), fraction=0.02, pad=0.01)
        cb.set_label("cosine similarity to the picked point", fontsize=8)
    fig.suptitle(args.title or f"Feature cosine similarity to a picked point -- event {ev} ({data.n:,} points), "
                 f"{args.projection.upper()} projection", fontsize=11)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}: {len(picks)} picked point(s) x {len(models)} models; picks {picks}")

    # ---- zoom figure: rows = picked points, columns = true labels + models, +-zoom cm around the pick
    if args.zoom:
        zout = os.path.splitext(args.out)[0] + f"_zoom{args.zoom:g}.png"
        ncol = len(rows_models)
        fig, axes = plt.subplots(len(picks), ncol, figsize=(3.1 * ncol + 1.0, 3.4 * len(picks) + 0.5), squeeze=False,
                                 constrained_layout=True)
        for r, idx in enumerate(picks):
            for c, m in enumerate(rows_models):
                s_ = _draw_panel(axes[r, c], data, idx, h, v, m, args, cmap_cls, norm_cls, window=args.zoom,
                                 msize=args.marker_size * 4)
                if m is not None and m != "adc":
                    sc = s_
                elif m == "adc" and r == len(picks) - 1:
                    fig.colorbar(s_, ax=axes[:, c].ravel().tolist(), fraction=0.05, pad=0.01, location="bottom").set_label("ADC", fontsize=7)
                if r == len(picks) - 1:
                    axes[r, c].set_xlabel(axis_name[h], fontsize=7)
                if c == 0:
                    axes[r, c].set_ylabel(axis_name[v], fontsize=7)
        axes[0, 0].legend(handles=handles, fontsize=6, loc="best", frameon=True, ncol=2)
        if sc is not None:
            c0 = ncol - len(models)
            cb = fig.colorbar(sc, ax=axes[:, c0:].ravel().tolist(), fraction=0.015, pad=0.01)
            cb.set_label("cosine similarity to the picked point", fontsize=8)
        fig.suptitle(f"Zoom +-{args.zoom:g} cm around each picked point -- event {ev}, {args.projection.upper()} projection",
                     fontsize=11)
        fig.savefig(zout, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {zout}")

    for idx in picks:
        row = [f"#{idx} {data.class_name(data.labels[idx])}"]
        for m in models:
            med, frac, _, same = data.locality(data.similarity(m, idx), idx, args.local_radius)
            row.append(f"{m}: {med:.0f} cm / {100 * frac:.0f} % / {100 * same:.0f} % same class")
        print("  " + " | ".join(row))


# ---------------------------------------------------------------------------------------------- Dash viewer
def cmd_view(args):
    import dash
    from dash import dcc, html, Input, Output, State, ALL  # noqa: F401
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import matplotlib
    import matplotlib.pyplot as plt

    data = SimData(args.npz)
    models = args.models.split(",") if args.models else data.labels_of
    n_m = len(models)
    cmap = plt.get_cmap(args.colormap)

    def sim_colors(sim):
        t = np.clip((sim - args.vmin) / (1.0 - args.vmin), 0, 1)
        rgb = (cmap(t)[:, :3] * 255).astype(int)
        return [f"rgb({r},{g},{b})" for r, g, b in rgb]

    cls_colors = [CLASS_COLORS[int(l) % len(CLASS_COLORS)] if l >= 0 else "rgb(120,120,120)" for l in data.labels]
    hover = [f"#{i} {data.class_name(l)}<br>({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}) cm"
             for i, (l, c) in enumerate(zip(data.labels, data.coords))]
    filter_options = [{"label": "all points", "value": "all"}] + [
        {"label": data.class_name(c), "value": str(c)} for c in sorted(set(int(l) for l in np.unique(data.labels) if l >= 0))]

    app = dash.Dash(__name__)
    app.layout = html.Div([
        html.Div([
            html.H4(f"Sonata feature similarity, event {data.meta.get('entry')} ({data.n:,} points)",
                    style={"color": "white", "margin": "4px"}),
            html.Div([
                html.Label("show:", style={"color": "white", "marginRight": "6px"}),
                dcc.Dropdown(id="filter", options=filter_options, value="all", clearable=False,
                             style={"width": "180px", "display": "inline-block"}),
                html.Span(id="info", style={"color": "#4CAF50", "marginLeft": "20px", "fontWeight": "bold"}),
            ], style={"display": "flex", "alignItems": "center"}),
            html.P("click a point in any panel; all panels recolour by cosine similarity to it (camera is shared)",
                   style={"color": "#aaa", "margin": "4px", "fontSize": "13px"}),
        ], style={"backgroundColor": "#141414", "padding": "6px"}),
        dcc.Store(id="selected", data=None),
        dcc.Store(id="camera", data=None),
        dcc.Graph(id="panels", style={"height": "82vh"}, config={"scrollZoom": True}),
    ], style={"backgroundColor": "#141414", "height": "100vh"})

    def mask_for(filter_value):
        if filter_value == "all":
            return np.ones(data.n, dtype=bool)
        return data.labels == int(filter_value)

    @app.callback(Output("selected", "data"), Input("panels", "clickData"), State("selected", "data"), State("filter", "value"))
    def on_click(click, current, filter_value):
        if not click:
            return current
        p = click["points"][0]
        panel = p.get("curveNumber", 0) // 2  # two traces per panel (points, picked marker)
        if panel >= n_m:
            return current
        shown = np.where(mask_for(filter_value))[0]
        pn = p.get("pointNumber")
        if pn is None or pn >= len(shown):
            return current
        return int(shown[pn])

    @app.callback(Output("camera", "data"), Input("panels", "relayoutData"), State("camera", "data"))
    def on_relayout(relayout, cam):
        if not relayout:
            return cam
        for k, v in relayout.items():
            if k.endswith("camera"):
                return v
        return cam

    @app.callback(Output("panels", "figure"), Output("info", "children"),
                  Input("filter", "value"), Input("selected", "data"), Input("camera", "data"))
    def draw(filter_value, sel, cam):
        mask = mask_for(filter_value)
        xyz = data.coords[mask]
        hv = [hover[i] for i in np.where(mask)[0]]
        fig = make_subplots(rows=1, cols=n_m, specs=[[{"type": "scene"}] * n_m], subplot_titles=models,
                            horizontal_spacing=0.01)
        info = "no point selected"
        for c, m in enumerate(models, start=1):
            if sel is not None:
                sim = data.similarity(m, sel)
                colors = sim_colors(sim)
                colors = [colors[i] for i in np.where(mask)[0]]
                med, frac, _, same = data.locality(sim, sel, args.local_radius)
                fig.layout.annotations[c - 1].text = (f"{m}  (top {100 * TOP_FRACTION:g} % cells: median {med:.0f} cm, "
                                                      f"{100 * frac:.0f} % < {args.local_radius:g} cm, {100 * same:.0f} % same class)")
            else:
                colors = [cls_colors[i] for i in np.where(mask)[0]]
            fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers",
                                       marker=dict(color=colors, size=args.marker_size, opacity=args.opacity),
                                       hovertext=hv, hoverinfo="text", showlegend=False), row=1, col=c)
            if sel is not None:
                s = data.coords[sel]
                fig.add_trace(go.Scatter3d(x=[s[0]], y=[s[1]], z=[s[2]], mode="markers",
                                           marker=dict(color="rgb(0,255,0)", size=args.marker_size * 4, symbol="diamond",
                                                       line=dict(color="white", width=2)),
                                           hoverinfo="skip", showlegend=False), row=1, col=c)
            else:
                fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="markers", showlegend=False), row=1, col=c)
        if sel is not None:
            s = data.coords[sel]
            info = f"picked #{sel} ({data.class_name(data.labels[sel])}) at ({s[0]:.1f}, {s[1]:.1f}, {s[2]:.1f}) cm"
        axis = dict(showbackground=True, backgroundcolor="#141414", gridcolor="rgb(90,90,90)", color="white")
        scene = dict(xaxis=dict(axis, title="x"), yaxis=dict(axis, title="y"), zaxis=dict(axis, title="z"),
                     aspectmode="data")
        if cam:
            scene["camera"] = cam
        for c in range(1, n_m + 1):
            fig.update_layout({("scene" if c == 1 else f"scene{c}"): scene})
        fig.update_layout(paper_bgcolor="#141414", font=dict(color="white", size=11), margin=dict(t=40, b=0, l=0, r=0),
                          uirevision="keep")
        return fig, info

    print(f"serving {len(models)} panels on port {args.port}: {models}")
    app.run(debug=False, host=args.host, port=args.port)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="GPU: features of one event through N checkpoints -> npz")
    e.add_argument("--model", action="append", required=True, help="LABEL=RUN_DIR:WEIGHT or LABEL=random:RUN_DIR (repeat)")
    e.add_argument("--entry", type=int, default=0)
    e.add_argument("--data-cfg", default=DEFAULT_DATA_CFG, help="config whose data.val pipeline is used (default: P5E probe cfg)")
    e.add_argument("--data-list", default=None, help="override the file list")
    e.add_argument("--label-version", default=None)
    e.add_argument("--keep-crop", action="store_true", help="keep the BiasedSphereCrop of the val pipeline")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", required=True)
    e.set_defaults(func=cmd_extract)

    mf = sub.add_parser("merge-fields", help="CPU: merge labels / instances / ADC from the data pipeline into existing npz files")
    mf.add_argument("--npz", nargs="+", required=True)
    mf.add_argument("--data-cfg", default=DEFAULT_DATA_CFG)
    mf.add_argument("--seed", type=int, default=0)
    mf.set_defaults(func=cmd_merge_fields)

    f = sub.add_parser("figure", help="CPU: static panel figure from an npz")
    f.add_argument("--npz", required=True)
    f.add_argument("--models", default=None, help="comma-separated subset / order of model labels")
    f.add_argument("--select", action="append", help="point index (repeat)")
    f.add_argument("--select-xyz", action="append", help="x,y,z in cm -> nearest point (repeat)")
    f.add_argument("--select-class", default=None, help="comma-separated class names: one seeded random point each")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--projection", default="zy", choices=["zy", "zx", "xy", "yz", "xz", "yx"])
    f.add_argument("--colormap", default="viridis")
    f.add_argument("--vmin", type=float, default=0.0, help="similarity at the bottom of the colour scale")
    f.add_argument("--local-radius", type=float, default=10.0, help="cm, for the 'fraction within' number")
    f.add_argument("--marker-size", type=float, default=2.5)
    f.add_argument("--zoom", type=float, default=None, help="cm: also write a +-zoom window figure around each pick")
    f.add_argument("--adc-plane", type=int, default=2, help="wire plane for the ADC panel / correlation: 0 U, 1 V, 2 Y (collection)")
    f.add_argument("--adc-min", type=float, default=5.0); f.add_argument("--adc-max", type=float, default=1000.0)
    f.add_argument("--no-adc", action="store_true", help="omit the ADC panel")
    f.add_argument("--dpi", type=int, default=130)
    f.add_argument("--title", default=None)
    f.add_argument("--out", required=True)
    f.set_defaults(func=cmd_figure)

    v = sub.add_parser("view", help="CPU: interactive Dash viewer")
    v.add_argument("--npz", required=True)
    v.add_argument("--models", default=None)
    v.add_argument("--colormap", default="viridis")
    v.add_argument("--vmin", type=float, default=0.0)
    v.add_argument("--local-radius", type=float, default=10.0)
    v.add_argument("--marker-size", type=float, default=2.0)
    v.add_argument("--opacity", type=float, default=0.85)
    v.add_argument("--port", type=int, default=8050)
    v.add_argument("--host", default="0.0.0.0")
    v.set_defaults(func=cmd_view)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
