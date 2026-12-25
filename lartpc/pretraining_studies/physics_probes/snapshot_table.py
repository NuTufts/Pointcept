#!/usr/bin/env python3
"""Compact representation-quality snapshot across checkpoints (2026-11-26): which-end accuracy, per-class within-particle
Spearman (ridge / MLP, with the input control), and the endpoint window test (d_end by true distance to the end).
  python3 snapshot_table.py LABEL=results/val5k/<run>_img<N>.json ...   (the _window.json next to each is used when present)"""
import json, sys, os
CLS_FIT = [("proton", "s_track"), ("pion", "s_track"), ("muon:nu", "s_track"), ("muon:cosmic", "s_track"),
           ("michel", "s_shower"), ("gamma", "s_shower"), ("proton", "logdend_track"), ("muon:nu", "logdend_track"),
           ("pion", "logdend_track"), ("gamma", "logdstart_shower")]
items = [a.split("=", 1) for a in sys.argv[1:]]
res = {lab: json.load(open(f)) for lab, f in items}
win = {lab: (json.load(open(f.replace(".json", "_window.json"))) if os.path.exists(f.replace(".json", "_window.json")) else None) for lab, f in items}
labs = [l for l, _ in items]
print("WHICH-END accuracy (tracks >= 10 cm; features / coordinate control / strength control)")
print(f"{'checkpoint':22s} " + " ".join(f"{c:>22s}" for c in ("all", "muon", "pion", "proton")))
for l in labs:
    r = res[l]; pe, pc, ps = r["pairwise_endpoint"], r.get("pairwise_endpoint_control", {}), r.get("pairwise_endpoint_strength", {})
    print(f"{l:22s} " + " ".join(f"{pe[c]['accuracy']:.3f} / {pc.get(c, {}).get('accuracy', float('nan')):.3f} / {ps.get(c, {}).get('accuracy', float('nan')):.3f}".rjust(22) for c in ("all", "muon", "pion", "proton")))
print("\nCLASS FITS: median within-particle Spearman on the test split (ridge / MLP; input control in the last column)")
print(f"{'class / target':24s} " + " ".join(f"{l:>15s}" for l in labs) + "   input ctrl")
for c, tgt in CLS_FIT:
    row = []
    for l in labs:
        cf = res[l]["class_fit"].get(c, {}).get(tgt, {})
        g = lambda ro: cf.get(ro, {}).get("test", {}).get("rho_median", float("nan"))
        row.append(f"{g('ridge'):.2f} / {g('mlp'):.2f}".rjust(15))
    ctrl = res[labs[0]]["class_fit"].get(c, {}).get(tgt, {}).get("input", {}).get("test", {}).get("rho_median", float("nan"))
    print(f"{c + ' ' + tgt:24s} " + " ".join(row) + f"   {ctrl:.2f}")
if any(win.values()):
    print("\nWINDOW TEST: d_end, median within-particle Spearman inside windows of the TRUE distance to the end (ridge / MLP)")
    for cls in ("muon:nu", "muon:cosmic", "pion", "proton"):
        w0 = next(w for w in win.values() if w)
        if cls not in w0["classes"]: continue
        wins = [tuple(x["window"]) for x in w0["classes"][cls]["targets"]["logdend"]["ridge"]["windows"]]
        print(f"  {cls} (n long test tracks {w0['classes'][cls]['n_long_test_particles']}): windows " + " ".join(f"{int(a)}-{int(b) if b < 1e6 else 'inf'}" for a, b in wins))
        for l in labs:
            w = win[l]
            if not w or cls not in w["classes"]: continue
            t = w["classes"][cls]["targets"]["logdend"]
            print(f"    {l:20s} " + " ".join(f"{a['within_median']:5.2f}/{b['within_median']:5.2f}" for a, b in zip(t["ridge"]["windows"], t["mlp"]["windows"])))
        t = w0["classes"][cls]["targets"]["logdend"]["input"]["windows"]
        print(f"    {'input control':20s} " + " ".join(f"{a['within_median']:5.2f}      " for a in t))
