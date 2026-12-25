#!/usr/bin/env python3
"""GPU stage of the physics-probes benchmark: frozen up_cast features of ONE checkpoint on the benchmark event set,
subsampled per particle, with per-particle endpoint summaries, written as npz shards + meta.json.
    extract_feature_cache.py --probe-dir exp/probes/<run>/img<N> --event-list <h5 list> --cache-root <dir>
        [--aux-root <sidecars>] [--per-particle-cap 60] [--per-event-cap 3000] [--end-radius 5] [--max-events 0]
Output: <cache-root>/features/<run>/img<N>/shard_XXXX.npz  (X fp16 [n,D]; y_* per point; pid, cls, event, kind, xyz,
        instr = the model's input strength channels (log-transformed, fp16), origin (1 nu, 2 cosmic))
        and particle_XXXX.npz (per particle: pid, cls, kind, origin, n_points, length, feat_mean, feat_start, feat_end, n_start, n_end,
        xyz_mean/start/end, str_mean/start/end = mean input strength overall / near the start / near the end)
Features are the head inputs the linear probe reads (backbone + up_cast), whole events, cosmics kept."""
import argparse, functools, json, os, sys, time
import numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument("--probe-dir", required=True); ap.add_argument("--event-list", required=True); ap.add_argument("--cache-root", required=True)
ap.add_argument("--aux-root", default=""); ap.add_argument("--per-particle-cap", type=int, default=60); ap.add_argument("--per-event-cap", type=int, default=3000)
ap.add_argument("--end-radius", type=float, default=5.0); ap.add_argument("--min-end-points", type=int, default=8)
ap.add_argument("--batch-size", type=int, default=4); ap.add_argument("--num-workers", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--flash-backend", default="", help="override backbone flash_backend (flash_attn on containers without xformers)"); ap.add_argument("--max-events", type=int, default=0); ap.add_argument("--shard-batches", type=int, default=50); ap.add_argument("--require-cache", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.getcwd(), "lartpc/pretraining_studies/probe_orchestration"))
from pointcept.utils.config import Config
from pointcept.utils.env import set_seed
from pointcept.models import build_model
from pointcept.datasets import build_dataset, collate_fn
from pointcept.engines.defaults import worker_init_fn
from feature_stats import load_backbone
from targets import canonical_data_cfg, wrap_dataset, TARGET_KEYS
log = lambda s: print(s, flush=True)
probe_dir = os.path.abspath(a.probe_dir.rstrip("/")); img = os.path.basename(probe_dir); run = os.path.basename(os.path.dirname(probe_dir))
out_dir = os.path.join(a.cache_root, "features", run, img); os.makedirs(out_dir, exist_ok=True)
cfg = Config.fromfile(os.path.join(probe_dir, "config.py")); names = list(cfg.data.names); D = cfg.model.backbone_out_channels
if a.flash_backend:   # probe configs name xformers; the cu128 container (B200/H200) only has flash_attn
    def _fb(d):
        for k in list(d.keys()):
            if k == "flash_backend": d[k] = a.flash_backend
            elif hasattr(d[k], "keys"): _fb(d[k])
    _fb(cfg.model)
lst = a.event_list
if a.max_events:
    paths = [l.strip() for l in open(a.event_list) if l.strip()][: a.max_events]; lst = os.path.join(out_dir, "events.txt"); open(lst, "w").write("\n".join(paths) + "\n")
d = canonical_data_cfg(cfg.data.val, lst)
set_seed(a.seed); t0 = time.time()
model = build_model(cfg.model).cuda().eval(); ep, it = load_backbone(model, cfg.weight)
ds = wrap_dataset(build_dataset(d), a.cache_root, a.aux_root or None, require_cache=bool(a.require_cache))
init_fn = functools.partial(worker_init_fn, num_workers=a.num_workers, rank=0, seed=a.seed)
loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, pin_memory=True,
                                     collate_fn=collate_fn, worker_init_fn=init_fn, drop_last=False)
dev = torch.device("cuda"); log(f"[{run}/{img}] backbone epoch {ep} iter {it}, D={D}, {len(ds)} events, cache -> {out_dir}")
YK = [k for k in TARGET_KEYS if k not in ("phys_kind", "phys_pid")]
buf = {k: [] for k in ["X"] + YK + ["pid", "cls", "event", "kind", "xyz", "instr", "origin"]}
pbuf = {k: [] for k in ["pid", "cls", "kind", "origin", "n_points", "length", "feat_mean", "feat_start", "feat_end", "n_start", "n_end", "event", "xyz_mean", "xyz_start", "xyz_end", "str_mean", "str_start", "str_end"]}
shard = 0; n_pts = n_parts = 0
def flush():
    global shard, buf, pbuf
    if not buf["X"]: return
    np.savez(os.path.join(out_dir, f"shard_{shard:04d}.npz"), **{k: np.concatenate(v) for k, v in buf.items()})
    if pbuf["pid"]: np.savez(os.path.join(out_dir, f"particle_{shard:04d}.npz"), **{k: np.concatenate(v) for k, v in pbuf.items()})
    shard += 1; buf = {k: [] for k in buf}; pbuf = {k: [] for k in pbuf}
gen = torch.Generator(device=dev)
for bi, inp in enumerate(loader):
    for kk in inp:
        if isinstance(inp[kk], torch.Tensor): inp[kk] = inp[kk].cuda(non_blocking=True)
    with torch.no_grad():
        feat = model.backbone(inp, return_point=True)["point"].feat.half()
    kind = inp["phys_kind"]; pid = inp["phys_pid"]; seg = inp["segment"]; ev = inp["phys_event"]
    instr = inp["feat"][:, 3:].half()  # feat_keys = (coord, strength): the strength channels as the model sees them
    org = inp["origin"].long() if "origin" in inp else torch.zeros_like(kind).long()
    valid = (kind > 0) & (seg >= 0)
    if not valid.any(): continue
    # ---- per-particle summaries (all valid points of the particle)
    up, inv = torch.unique(pid[valid], return_inverse=True); nP = len(up)
    fv = feat[valid].float(); cnt = torch.bincount(inv, minlength=nP).float()
    fmean = torch.zeros(nP, D, device=dev).index_add_(0, inv, fv) / cnt[:, None]
    ds_ = inp["phys_dstart"][valid]; de_ = inp["phys_dend"][valid]
    near_s = ds_ < a.end_radius; near_e = de_ < a.end_radius
    ns = torch.bincount(inv[near_s], minlength=nP); ne = torch.bincount(inv[near_e], minlength=nP)
    fs = torch.zeros(nP, D, device=dev).index_add_(0, inv[near_s], fv[near_s]) / ns.clamp(min=1)[:, None].float()
    fe = torch.zeros(nP, D, device=dev).index_add_(0, inv[near_e], fv[near_e]) / ne.clamp(min=1)[:, None].float()
    length = torch.zeros(nP, device=dev).index_add_(0, inv, torch.nan_to_num(ds_ + de_, nan=0.0)) / cnt
    xyz_v = inp["phys_xyz"][valid].float()
    xyz_mean = torch.zeros(nP, 3, device=dev).index_add_(0, inv, xyz_v) / cnt[:, None]
    xyz_s = torch.zeros(nP, 3, device=dev).index_add_(0, inv[near_s], xyz_v[near_s]) / ns.clamp(min=1)[:, None].float()
    xyz_e = torch.zeros(nP, 3, device=dev).index_add_(0, inv[near_e], xyz_v[near_e]) / ne.clamp(min=1)[:, None].float()
    sv = instr[valid].float(); nS = sv.shape[1]
    str_mean = torch.zeros(nP, nS, device=dev).index_add_(0, inv, sv) / cnt[:, None]
    str_s = torch.zeros(nP, nS, device=dev).index_add_(0, inv[near_s], sv[near_s]) / ns.clamp(min=1)[:, None].float()
    str_e = torch.zeros(nP, nS, device=dev).index_add_(0, inv[near_e], sv[near_e]) / ne.clamp(min=1)[:, None].float()
    org_p = torch.zeros(nP, dtype=torch.long, device=dev).scatter_(0, inv, org[valid])
    cls_p = torch.zeros(nP, dtype=torch.long, device=dev).scatter_(0, inv, seg[valid])  # last write wins ~ majority for clean particles
    kind_p = torch.zeros(nP, dtype=torch.long, device=dev).scatter_(0, inv, kind[valid].long()); ev_p = torch.zeros(nP, dtype=torch.long, device=dev).scatter_(0, inv, ev[valid])
    for k, v in dict(pid=up, cls=cls_p, kind=kind_p, n_points=cnt.long(), length=length, feat_mean=fmean.half(), feat_start=fs.half(), feat_end=fe.half(), n_start=ns, n_end=ne, event=ev_p,
                     xyz_mean=xyz_mean, xyz_start=xyz_s, xyz_end=xyz_e, str_mean=str_mean, str_start=str_s, str_end=str_e, origin=org_p.to(torch.int8)).items():
        pbuf[k].append(v.cpu().numpy())
    n_parts += nP
    # ---- per-point subsample: deterministic per event (seeded by event index), <= cap per particle, <= per-event cap
    idx = torch.nonzero(valid).squeeze(1)
    gen.manual_seed(int(ev[idx[0]]) * 7919 + a.seed)
    perm = idx[torch.randperm(len(idx), device=dev, generator=gen)]
    _, pos = torch.unique(pid[perm], return_inverse=True); order = torch.argsort(pos, stable=True); perm = perm[order]; fp = pos[order]
    starts = torch.cat([torch.tensor([0], device=dev), torch.nonzero(torch.diff(fp)).squeeze(1) + 1])
    sizes = torch.diff(torch.cat([starts, torch.tensor([len(fp)], device=dev)]))
    rank = torch.arange(len(fp), device=dev) - torch.repeat_interleave(starts, sizes)
    keep = perm[rank < a.per_particle_cap]
    # per-event cap: keep the first per-event-cap of a random permutation
    kev = ev[keep]; keep2 = []
    for e in torch.unique(kev):
        ke = keep[kev == e]
        if len(ke) > a.per_event_cap: ke = ke[torch.randperm(len(ke), device=dev, generator=gen)[: a.per_event_cap]]
        keep2.append(ke)
    keep = torch.cat(keep2)
    buf["X"].append(feat[keep].cpu().numpy())
    for k in YK: buf[k].append(inp[k][keep].cpu().numpy().astype(np.float32))
    buf["pid"].append(pid[keep].cpu().numpy()); buf["cls"].append(seg[keep].cpu().numpy().astype(np.int16)); buf["event"].append(ev[keep].cpu().numpy())
    buf["kind"].append(kind[keep].cpu().numpy().astype(np.int8)); buf["xyz"].append(inp["phys_xyz"][keep].cpu().numpy())
    buf["instr"].append(instr[keep].cpu().numpy()); buf["origin"].append(org[keep].cpu().numpy().astype(np.int8))
    n_pts += len(keep)
    if (bi + 1) % a.shard_batches == 0: flush()
    if bi % 50 == 0: log(f"  batch {bi}/{len(loader)}  points {n_pts}  particles {n_parts}  {time.time()-t0:.0f}s")
flush()
json.dump(dict(run=run, img=img, weight=cfg.weight, epoch=ep, iter=it, D=D, names=names, n_events=len(ds), n_points=n_pts, n_particles=n_parts,
               per_particle_cap=a.per_particle_cap, per_event_cap=a.per_event_cap, end_radius=a.end_radius, event_list=os.path.abspath(a.event_list),
               seconds=round(time.time() - t0)), open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
log(f"done: {n_pts} points, {n_parts} particles, {shard} shards, {time.time()-t0:.0f}s")
