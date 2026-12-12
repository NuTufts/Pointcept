"""Per-point PHYSICS targets for frozen-feature readouts (the "physics probes" benchmark).

Every target is built BEFORE any crop from fields the LArTPC HDF5 files already carry (coord, trackid = ``instance``,
the mckeypoints) plus, when a truth sidecar exists, the Geant4 step tables.  Targets are per point and NaN where
undefined; ``kind`` says what the point belongs to (0 none, 1 track with both keypoints, 2 shower with a start keypoint).

  s          progression along the particle: tracks d_start/(d_start+d_end), showers d_start/max(d_start)
  dstart     geodesic distance (cm) from the start keypoint through the particle's own kNN graph
  dend       geodesic distance (cm) from the end keypoint (tracks only) = residual range
  kefrac     remaining kinetic-energy fraction at the point (sidecar step table; tracks)
  trel       time since the particle entered the TPC, ns (sidecar; tracks)
  pid        particle id = event_index << 21 | trackid (unique across an event set)

Add a target: extend ``build_targets`` and ``TARGET_KEYS``; the caches, readouts and tables pick it up by name.
"""
import os, hashlib
import numpy as np, h5py
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

TARGET_KEYS = ["phys_s", "phys_dstart", "phys_dend", "phys_kefrac", "phys_trel", "phys_kind", "phys_pid"]
MASS = {13: 105.66, 211: 139.57, 2212: 938.27, 321: 493.68, 11: 0.511, 22: 0.0}
KP_NU, KP_TRACK_START, KP_TRACK_END, KP_SHOWER, KP_MICHEL, KP_DELTA = 0, 1, 2, 3, 4, 5


def geodesic_from(points, src, k=10):
    """Geodesic distance of every point from ``src`` through a kNN graph over points+src (unreached -> Euclidean)."""
    P = np.vstack([points, src[None]]); n = len(P)
    kk = min(k + 1, n); d, j = cKDTree(P).query(P, k=kk)
    rows = np.repeat(np.arange(n), kk); cols = j.ravel(); vals = d.ravel(); ok = rows != cols
    G = coo_matrix((vals[ok], (rows[ok], cols[ok])), shape=(n, n)).tocsr(); G = G.maximum(G.T)
    dist = dijkstra(G, directed=False, indices=n - 1)[:-1]
    bad = ~np.isfinite(dist)
    if bad.any(): dist[bad] = np.linalg.norm(points[bad] - src, axis=1)
    return dist


def read_keypoints(h5path):
    with h5py.File(h5path, "r") as f:
        kp = f["/entry_0/mckeypoints"]; at = f["entry_0"].attrs
        return kp["pos"][:], kp["kptype"][:], kp["trackid"][:], (int(at["run"]), int(at["subrun"]), int(at["event"]))


def sidecar_path(aux_root, h5path, rse):
    if not aux_root: return None
    sample = h5path.split("/v3_larmatch/")[1].split("/")[0].replace("_set2_prod2", "").replace("_prod2", "")
    p = os.path.join(aux_root, sample, f"rse_{rse[0]}_{rse[1]}_{rse[2]}.h5")
    return p if os.path.exists(p) else None


def load_step_tables(auxp):
    """trackid -> (arclen from TPC entry, t - t_entry, E, pdg) for in-TPC steps."""
    steps = {}
    with h5py.File(auxp, "r") as f:
        mt = f["mctrack"]; off = mt["step_offsets"][:]; st = mt["steps"][:]; tids = mt["trackid"][:]; pdgs = mt["pdg"][:]
    for i, t in enumerate(tids):
        seg = st[off[i]:off[i + 1]]; seg = seg[seg[:, 5] > 0.5]
        if len(seg) >= 2: steps[int(t)] = (seg[:, 6] - seg[0, 6], seg[:, 3] - seg[0, 3], seg[:, 4], int(pdgs[i]))
    return steps


def build_targets(coord, trackid, kp_pos, kp_type, kp_tid, steps, event_index, min_points=20, knn=10):
    n = len(coord); nan = np.full(n, np.nan, np.float32)
    out = dict(phys_s=nan.copy(), phys_dstart=nan.copy(), phys_dend=nan.copy(), phys_kefrac=nan.copy(), phys_trel=nan.copy(),
               phys_kind=np.zeros(n, np.int8), phys_pid=np.full(n, -1, np.int64))
    ks = {int(t): kp_pos[i] for i, t in enumerate(kp_tid) if kp_type[i] == KP_TRACK_START}
    ke = {int(t): kp_pos[i] for i, t in enumerate(kp_tid) if kp_type[i] == KP_TRACK_END}
    ksh = {int(t): kp_pos[i] for i, t in enumerate(kp_tid) if kp_type[i] in (KP_SHOWER, KP_MICHEL, KP_DELTA)}
    uniq, inv, cnt = np.unique(trackid, return_inverse=True, return_counts=True)
    for ui, t in enumerate(uniq):
        t = int(t)
        if cnt[ui] < min_points: continue
        m = inv == ui; P = coord[m].astype(np.float64)
        if t in ks and t in ke:
            d0 = geodesic_from(P, ks[t].astype(np.float64), knn); d1 = geodesic_from(P, ke[t].astype(np.float64), knn)
            tot = d0 + d1; tot[tot <= 0] = 1.0
            out["phys_s"][m] = d0 / tot; out["phys_dstart"][m] = d0; out["phys_dend"][m] = d1; out["phys_kind"][m] = 1
            if steps and t in steps:
                arc, tt, EE, pdg = steps[t]; mass = MASS.get(abs(pdg), 0.0); ke0 = max(EE[0] - mass, 1e-3)
                q = np.clip(d0, 0, arc[-1])
                out["phys_kefrac"][m] = np.clip((np.interp(q, arc, EE) - mass) / ke0, 0, 1.5); out["phys_trel"][m] = np.interp(q, arc, tt)
        elif t in ksh:
            d0 = geodesic_from(P, ksh[t].astype(np.float64), knn)
            out["phys_s"][m] = d0 / max(d0.max(), 1e-3); out["phys_dstart"][m] = d0; out["phys_kind"][m] = 2
        else:
            continue
        out["phys_pid"][m] = (int(event_index) << 21) | (t & ((1 << 21) - 1))
    return out


def trackid_checksum(trackid):
    return hashlib.sha1(np.ascontiguousarray(trackid.astype(np.int64)).tobytes()).hexdigest()[:16]


def cache_path(cache_root, h5path):
    return os.path.join(cache_root, "targets", os.path.basename(h5path).replace(".h5", ".npz"))


def compute_event_targets(dd, h5path, event_index, aux_root=None, min_points=20, knn=10):
    """Targets for the point set the loader returned (``dd`` from LArTPCDataset.get_data)."""
    kp_pos, kp_type, kp_tid, rse = read_keypoints(h5path)
    auxp = sidecar_path(aux_root, h5path, rse); steps = load_step_tables(auxp) if auxp else None
    tg = build_targets(dd["coord"], dd["instance"].astype(np.int64), kp_pos, kp_type, kp_tid, steps, event_index, min_points, knn)
    tg["_n"] = np.int64(len(dd["coord"])); tg["_checksum"] = np.array(trackid_checksum(dd["instance"])); tg["_has_sidecar"] = np.bool_(auxp is not None)
    return tg


def canonical_data_cfg(data_cfg, event_list_file, drop_crop=True):
    """The benchmark's dataset definition: the linear-probe val pipeline on WHOLE events (no crop), cosmics kept."""
    d = data_cfg; d.data_list_file = os.path.abspath(event_list_file); d.drop_cosmics = False
    if drop_crop: d.transform = [t for t in d.transform if t["type"] not in ("BiasedSphereCrop", "SphereCrop")]
    for tr in d.transform:
        if tr["type"] == "Collect":
            tr["keys"] = tuple(k for k in tr["keys"] if not k.startswith("phys_") and k != "origin") + tuple(TARGET_KEYS) + ("phys_event", "phys_xyz", "origin")
    return d


def wrap_dataset(ds, cache_root=None, aux_root=None, min_points=20, knn=10, require_cache=False):
    """Attach the targets to every get_data() result: from the target cache when it matches the point set, else computed."""
    inner = ds.get_data

    def get_data(idx):
        dd = inner(idx)
        if "phys_s" in dd: return dd  # the loader's few-points retry already routed through here
        i = idx % len(ds.data_list); path = ds.data_list[i]; n = len(dd["coord"])
        tg = None
        if cache_root:
            cp = cache_path(cache_root, path)
            if os.path.exists(cp):
                z = np.load(cp)
                if int(z["_n"]) == n and str(z["_checksum"]) == trackid_checksum(dd["instance"]):
                    tg = {k: z[k] for k in TARGET_KEYS}
        if tg is None:
            if require_cache: raise RuntimeError(f"no valid target cache for {path}")
            tg = {k: v for k, v in compute_event_targets(dd, path, i, aux_root, min_points, knn).items() if k in TARGET_KEYS}
        dd.update(tg); dd["phys_event"] = np.full(n, i, np.int64); dd["phys_xyz"] = dd["coord"].astype(np.float32).copy()
        dd["index_valid_keys"] = list(dict.fromkeys(list(dd["index_valid_keys"]) + TARGET_KEYS + ["phys_event", "phys_xyz"]))
        return dd
    ds.get_data = get_data
    return ds
