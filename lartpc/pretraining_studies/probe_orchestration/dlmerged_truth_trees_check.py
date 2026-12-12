import sys, glob, uproot, numpy as np, h5py, awkward as ak
rf, h5glob = sys.argv[1], sys.argv[2]
f = uproot.open(rf)
idt = f["larlite_id_tree"]; print("id tree branches", idt.keys()[:6])
rse = {k: idt[k].array() for k in idt.keys() if any(s in k for s in ("Run", "SubRun", "Event"))}
print("ROOT entries", idt.num_entries, "first RSE", {k: list(v[:5]) for k, v in rse.items()})
h5s = sorted(glob.glob(h5glob))[:5]
for p in h5s:
    with h5py.File(p) as h: print("  h5", p.split("/")[-1], dict(h["entry_0"].attrs))
mt = f["mctrack_mcreco_tree"]; pre = "mctrack_mcreco_branch/vector<larlite::mctrack>/vector<larlite::mctrack>."
steps = mt[pre + "vector<larlite::mcstep>"]
print("step sub-branches:", [k.split(".")[-1] for k in steps.keys()][:12])
# positions/time of steps for entry 0
try:
    pos = steps["vector<larlite::mctrack>.vector<larlite::mcstep>._position"].array(entry_stop=1)[0]
    print("  mcstep _position fields:", pos.fields if hasattr(pos, "fields") else type(pos))
except Exception as e: print("  position read ERR", str(e)[:120])
for b in steps.keys():
    try:
        a = steps[b].array(entry_stop=1)[0]
        print("   ", b.split("vector<larlite::mcstep>.")[-1], "ntracks", len(a), "steps[0]", len(a[0]) if len(a) else None)
    except Exception as e: print("   ", b.split(".")[-1], "ERR", str(e)[:80])
dedx = mt[pre + "fdEdx"].array(entry_stop=1)[0]; print("  dEdx per track lens (first 8):", [len(x) for x in dedx[:8]])
pdg = mt[pre + "fPDGCode"].array(entry_stop=1)[0]; orig = mt[pre + "fOrigin"].array(entry_stop=1)[0]
print("  ntracks", len(pdg), "origins", np.unique(ak.to_numpy(orig), return_counts=True))
ms = f["mcshower_mcreco_tree"]; print("mcshower branches:", [k.split(".")[-1] for k in ms.keys() if "mcshower>." in k][:30])
sc = f["simch_driftWC:simpleSC:Detsim_tree"]
ide = [k for k in sc.keys() if "fTDCIDEs" in k]; print("simch IDE sub-branches:", [k.split(".")[-1] for k in ide][:12])
