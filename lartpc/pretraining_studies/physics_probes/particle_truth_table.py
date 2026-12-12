"""Per-particle truth table for the physics-probes benchmark: kinetic energy (h5 mc_particle_tree energy_mev, which is kinetic) and
geometric size (from the target cache) keyed by the benchmark particle id ((event_index << 21) | trackid).

    python3 particle_truth_table.py --event-list <list> --cache-root <root> --out results/<set>/particle_truth.npz
"""
import argparse, os, sys, numpy as np, h5py
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from targets import cache_path

p = argparse.ArgumentParser()
p.add_argument("--event-list", required=True); p.add_argument("--cache-root", required=True); p.add_argument("--out", required=True)
p.add_argument("--workers", type=int, default=3)
a = p.parse_args()
paths = [l.strip() for l in open(a.event_list) if l.strip()]
PMASK = (1 << 21) - 1


def one(args):
    ei, path = args
    out = {}
    try:
        with h5py.File(path, "r") as f:
            mt = f["entry_0/mc_particle_tree"]
            tid = mt["trackid"][:].astype(np.int64); pdg = mt["pid"][:].astype(np.int64); E = mt["energy_mev"][:].astype(np.float64)
            org = mt["origin"][:].astype(np.int64)
        for t, g, e, o in zip(tid, pdg, E, org):
            out[int(t) & PMASK] = dict(pdg=int(g), ke=e, origin=int(o))  # energy_mev is already kinetic (proton 5-10 cm <-> 96 MeV)
    except Exception as ex:
        print(f"[{ei}] truth read failed: {ex}", file=sys.stderr)
    cp = cache_path(a.cache_root, path)
    if not os.path.exists(cp): return ei, []
    z = np.load(cp)
    pid = z["phys_pid"]; ds = z["phys_dstart"]; de = z["phys_dend"]; kind = z["phys_kind"]
    ok = pid >= 0
    rows = []
    for u in np.unique(pid[ok]):
        m = pid == u; k = int(kind[m][0]); d0 = ds[m]; d1 = de[m]
        length = float(np.nanmedian(d0 + d1)) if k == 1 else float(np.nanmax(d0))
        tr = out.get(int(u) & PMASK, {})
        rows.append((int(u), k, int(m.sum()), length, float(np.nanmax(d0)), tr.get("pdg", 0), tr.get("ke", np.nan), tr.get("origin", -1)))
    return ei, rows


if __name__ == "__main__":
    allrows = []
    with Pool(a.workers) as pool:
        for n, (ei, rows) in enumerate(pool.imap_unordered(one, list(enumerate(paths)), chunksize=8)):
            allrows += rows
            if n % 500 == 0: print(f"{n}/{len(paths)} events, {len(allrows)} particles", flush=True)
    R = np.array(allrows, dtype=[("pid", "i8"), ("kind", "i1"), ("n_points", "i4"), ("length", "f4"), ("max_dstart", "f4"), ("pdg", "i4"), ("ke_mev", "f4"), ("origin", "i1")])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, **{k: R[k] for k in R.dtype.names})
    print(f"wrote {a.out}: {len(R)} particles, KE known for {np.isfinite(R['ke_mev']).sum()}")
