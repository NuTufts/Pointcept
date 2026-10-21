#!/usr/bin/env python3
"""Pick a reproducible subset of the isotropic single-photon gun sample whose photon converted in
the TPC with a visible deposit, for Stage-3 A/B studies (validation sample of the margin knobs).

    python3 select_isogamma_events.py --n 3000 --seed 0 --out lists/isogamma_conv3000

Reads the sample's LArFormer ntuple (row i <-> line i of the merged_sp list, verified on random
rows against the h5 run/subrun/event attrs), keeps events with exactly one gun photon row
(trueSimPartPDG 22, process 0) whose EDep point is finite (converted in the TPC) and whose
deposited energy a_gamma x PixelSumQ >= --evis-min MeV (0.0110 MeV/ADC, truth_calib), and writes
<out>.txt (merged_sp paths) and <out>_truth.csv (row, run/subrun/event, stem, E_gamma, E_vis,
conversion point, gun trackid) for energy binning.
"""
import argparse, os
import h5py, numpy as np, uproot, awkward as ak

L = "/cluster/tufts/wongjiradlab/larbys/data/larformer/mcc9.10_isotropic_one_gamma_run45/"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ntuple", default=L + "dlgen2_larformer_ntuple_isogamma_run45.root")
ap.add_argument("--list", default=L + "merged_sp_isogamma_run45.txt")
ap.add_argument("--n", type=int, default=3000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--evis-min", type=float, default=20.0); ap.add_argument("--a-gamma", type=float, default=0.0110)
ap.add_argument("--out", required=True)
args = ap.parse_args()

t = uproot.open(args.ntuple)["EventTree"]
a = t.arrays(["run", "subrun", "event", "trueNuE", "trueSimPartPDG", "trueSimPartProcess", "trueSimPartEDepX",
              "trueSimPartEDepY", "trueSimPartEDepZ", "trueSimPartPixelSumQ", "trueSimPartTID"])
lines = [ln.split()[0] for ln in open(args.list).read().strip().split("\n")]
assert len(lines) == t.num_entries, (len(lines), t.num_entries)
gun = (a["trueSimPartPDG"] == 22) & (a["trueSimPartProcess"] == 0)
first = lambda x, fill=np.nan: np.asarray(ak.to_numpy(ak.fill_none(ak.firsts(x[gun]), fill)), np.float64)
conv = np.stack([first(a["trueSimPartEDep" + c]) for c in "XYZ"], 1)
converted = np.all(np.isfinite(conv), 1) & np.all(np.abs(conv) < 1e4, 1)
evis = first(args.a_gamma * np.maximum(a["trueSimPartPixelSumQ"], 0.0))
ngun = ak.to_numpy(ak.sum(gun, axis=1))
E = np.asarray(ak.to_numpy(a["trueNuE"]), np.float64) * 1000.0
rng = np.random.default_rng(args.seed)
for i in rng.choice(len(lines), 5, replace=False):   # row <-> file linkage check
    g = h5py.File(lines[i], "r")["entry_0"]
    assert (int(g.attrs["run"]), int(g.attrs["subrun"]), int(g.attrs["event"])) == (int(a["run"][i]), int(a["subrun"][i]), int(a["event"][i])), i
sel = np.where(converted & (evis >= args.evis_min) & (ngun == 1))[0]
pick = np.sort(rng.choice(sel, args.n, replace=False))
print(f"events {len(E)}  converted {converted.mean():.3f}  E_vis>={args.evis_min:g} {np.mean(converted & (evis >= args.evis_min)):.3f}  "
      f"picked {len(pick)}  E_gamma median {np.median(E[pick]):.0f} MeV")
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out + ".txt", "w") as f:
    for i in pick:
        f.write(lines[i] + "\n")
with open(args.out + "_truth.csv", "w") as f:
    f.write("row,run,subrun,event,stem,E_gamma_MeV,E_vis_MeV,conv_x,conv_y,conv_z,gun_tid\n")
    tid = first(a["trueSimPartTID"], -1)
    for i in pick:
        stem = os.path.basename(lines[i])[:-3]
        f.write(f"{i},{a['run'][i]},{a['subrun'][i]},{a['event'][i]},{stem},{E[i]:.2f},{evis[i]:.2f},"
                f"{conv[i,0]:.2f},{conv[i,1]:.2f},{conv[i,2]:.2f},{int(tid[i])}\n")
