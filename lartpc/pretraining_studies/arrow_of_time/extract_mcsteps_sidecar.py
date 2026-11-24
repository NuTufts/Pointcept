#!/usr/bin/env python3
"""Per-event truth sidecar from a dlmerged ROOT file: Geant4 step tables of every mctrack (x,y,z,t,E per step, in-TPC
flag, cumulative arc length) and the mcshower summary (start, first in-TPC deposit 'DetProfile', start dir, dEdx,
daughters).  Frame-free: no SCE / t0 shift is applied; targets are built later from arc length + trackid.
Run in the production container with the ubdl environment (see dlmerged_mctrack_steptime_check.py).
    extract_mcsteps_sidecar.py --root <dlmerged.root> --out-dir <dir> [--entries 0,3,7] [--pairs pilot_pairs.tsv]
Output: <out-dir>/<sample>/rse_<run>_<subrun>_<event>.h5"""
import argparse, os, sys, time, numpy as np, h5py
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=""); ap.add_argument("--root-list", default="", help="file with one dlmerged path per line")
ap.add_argument("--out-dir", required=True)
ap.add_argument("--entries", default="", help="comma list; default all entries (or those in --pairs for this file)")
ap.add_argument("--pairs", default="", help="pilot_pairs.tsv: restrict to entries listed for this root file")
ap.add_argument("--overwrite", action="store_true")
a = ap.parse_args()
import ROOT
from larlite import larlite
TPC = ((0.0, 256.35), (-116.5, 116.5), (0.0, 1036.8))
def in_tpc(x, y, z): return TPC[0][0] <= x <= TPC[0][1] and TPC[1][0] <= y <= TPC[1][1] and TPC[2][0] <= z <= TPC[2][1]
def process(root):
    sample = root.split("/dlmerged_scratch/")[1].split("/")[0] if "/dlmerged_scratch/" in root else "unknown"
    entries = None
    if a.pairs:
        entries = sorted({int(l.split("\t")[2]) for l in open(a.pairs) if l.split("\t")[1] == root})
    if a.entries:
        entries = [int(x) for x in a.entries.split(",")]
    io = larlite.storage_manager(larlite.storage_manager.kREAD); io.add_in_filename(root); io.open()
    n = io.get_entries(); entries = list(range(n)) if entries is None else [e for e in entries if e < n]
    os.makedirs(os.path.join(a.out_dir, sample), exist_ok=True)
    t0 = time.time(); written = 0
    for e in entries:
        io.go_to(e)
        ev_trk = io.get_data(larlite.data.kMCTrack, "mcreco"); ev_shr = io.get_data(larlite.data.kMCShower, "mcreco")
        run, sub, evt = io.run_id(), io.subrun_id(), io.event_id()
        out = os.path.join(a.out_dir, sample, f"rse_{run}_{sub}_{evt}.h5")
        if os.path.exists(out) and not a.overwrite: continue
        # --- tracks ---
        tid, pdg, org, mom, anc, proc, off = [], [], [], [], [], [], [0]
        steps = []  # rows: x y z t E intpc arclen
        for i in range(ev_trk.size()):
            t = ev_trk.at(i)
            tid.append(t.TrackID()); pdg.append(t.PdgCode()); org.append(t.Origin()); mom.append(t.MotherTrackID()); anc.append(t.AncestorTrackID()); proc.append(str(t.Process()))
            arr = np.array([(s.X(), s.Y(), s.Z(), s.T(), s.E()) for s in t], dtype=np.float64).reshape(-1, 5)
            if len(arr):
                d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(arr[:, :3], axis=0), axis=1))]
                flag = np.array([in_tpc(*p[:3]) for p in arr], dtype=np.float64)
                arr = np.c_[arr, flag, d]
            steps.append(arr.reshape(-1, 7)); off.append(off[-1] + len(arr))
        steps = np.concatenate(steps, 0) if steps else np.zeros((0, 7))
        # --- showers ---
        s_tid, s_pdg, s_org, s_mom, s_anc, s_start, s_det, s_dir, s_dedx, s_doff, s_dau = [], [], [], [], [], [], [], [], [], [0], []
        for i in range(ev_shr.size()):
            s = ev_shr.at(i); dp = s.DetProfile(); st = s.Start(); sd = s.StartDir()
            s_tid.append(s.TrackID()); s_pdg.append(s.PdgCode()); s_org.append(s.Origin()); s_mom.append(s.MotherTrackID()); s_anc.append(s.AncestorTrackID())
            s_start.append((st.X(), st.Y(), st.Z(), st.T(), st.E()))
            det = (dp.X(), dp.Y(), dp.Z(), dp.T(), dp.E()); s_det.append(tuple(v if abs(v) < 1e30 else np.nan for v in det))
            s_dir.append((sd.X(), sd.Y(), sd.Z())); s_dedx.append(s.dEdx())
            dau = [int(x) for x in s.DaughterTrackID()]; s_dau.extend(dau); s_doff.append(s_doff[-1] + len(dau))
        with h5py.File(out, "w") as f:
            f.attrs.update(dict(run=run, subrun=sub, event=evt, source_root=root, source_entry=e, schema="truthaux_v0",
                                step_columns="x y z t_ns E_MeV in_tpc arclen_cm"))
            g = f.create_group("mctrack")
            for k, v in dict(trackid=tid, pdg=pdg, origin=org, mother_trackid=mom, ancestor_trackid=anc).items(): g.create_dataset(k, data=np.asarray(v, np.int64))
            g.create_dataset("process", data=np.array(proc, dtype=h5py.string_dtype()))
            g.create_dataset("step_offsets", data=np.asarray(off, np.int64)); g.create_dataset("steps", data=steps.astype(np.float32), compression="gzip", compression_opts=4)
            g = f.create_group("mcshower")
            for k, v in dict(trackid=s_tid, pdg=s_pdg, origin=s_org, mother_trackid=s_mom, ancestor_trackid=s_anc, daughter_offsets=s_doff, daughter_trackids=s_dau).items(): g.create_dataset(k, data=np.asarray(v, np.int64))
            for k, v in dict(start_xyztE=s_start, detprofile_xyztE=s_det, start_dir=s_dir, dedx=s_dedx).items(): g.create_dataset(k, data=np.asarray(v, np.float32).reshape(len(s_tid), -1))
        written += 1
    print(f"{os.path.basename(root)}: wrote {written}/{len(entries)} sidecars in {time.time()-t0:.1f}s -> {a.out_dir}/{sample}")
    io.close()

roots = [a.root] if a.root else [l.strip() for l in open(a.root_list) if l.strip()]
for r in roots:
    try:
        process(r)
    except Exception as ex:
        print(f'FAILED {r}: {ex}', flush=True)
