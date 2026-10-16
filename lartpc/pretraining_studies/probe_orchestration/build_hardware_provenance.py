#!/usr/bin/env python3
"""Hardware/container provenance for every pretraining run and probe (T0 of
B200_MIXING_TEST_PLAN.md).

Each job start writes one events.out.tfevents.<unix_ts>.<host> in the run
dir, and every resume appends to the same train.log (one 'Start Training'
marker per job, one 'Train result' line per completed epoch). Hosts nid*
are Isambard GH200 (aarch64 container), pax008-011 Tufts H200, the other pax
nodes are looked up in the --nodes map (sinfo -N -o "%N %G").

Writes exp/provenance_runs.csv (one row per job segment), exp/provenance_probes.csv
(one row per probe) and prints the resume-continuity table: for every resume the
epoch-9... no, the loss decrement across the resume boundary vs the mean of the
neighbouring decrements, split by same-cluster vs cross-cluster resumes.
"""
import argparse, csv, glob, os, re, statistics, sys
from datetime import datetime

ISAMBARD_CONTAINER = "/projects/u6jo/containers/pointcept_cuml.sif (aarch64, NGC pytorch:24.10, torch 2.5/cu12.6)"
TUFTS_CONTAINER = "/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif (x86_64, torch 2.5.0+cu124, built 2026-02-06)"

def load_nodes(path):
    m = {}
    if path and os.path.exists(path):
        for line in open(path):
            p = line.split()
            if len(p) >= 2:
                m[p[0]] = re.sub(r"\(S:[^)]*\)", "", p[1])
    return m

def classify(host, nodes):
    if host.startswith("nid"):
        return "isambard", "GH200", ISAMBARD_CONTAINER
    g = nodes.get(host, "")
    mm = re.search(r"gpu:([a-z0-9_]+):", g)
    gpu = mm.group(1).upper() if mm else "?"
    return "tufts", gpu, TUFTS_CONTAINER

TR = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ INFO .*Train result: loss: ([0-9.]+)")
ST = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ INFO .*Start Training")

def parse_run(d):
    ev = sorted(
        ((int(m.group(1)), m.group(2)) for f in glob.glob(os.path.join(d, "events.out.tfevents.*"))
         for m in [re.search(r"tfevents\.(\d+)\.(.+)$", f)] if m))
    segs = []     # (start_marker_idx, host)
    epochs = []   # (epoch_no, seg_idx, loss, time)
    log = os.path.join(d, "train.log")
    if not os.path.exists(log):
        return ev, segs, epochs
    seg = -1; ep = 0
    for line in open(log, errors="replace"):
        if ST.search(line):
            seg += 1; segs.append(ST.search(line).group(1))
        else:
            m = TR.match(line)
            if m:
                ep += 1; epochs.append((ep, seg, float(m.group(2)), m.group(1)))
    return ev, segs, epochs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--nodes", default=None, help="sinfo -N -h -o '%N %G' output")
    ap.add_argument("--out-dir", default="exp")
    a = ap.parse_args()
    nodes = load_nodes(a.nodes)
    runs = sorted(glob.glob(os.path.join(a.repo, "sonata", "*", "*-s*")))
    rows = []; cont = []
    for d in runs:
        run = os.path.basename(d)
        ev, segs, epochs = parse_run(d)
        if not ev:
            continue
        mismatch = "" if len(ev) == len(segs) else f"tfevents={len(ev)} start_markers={len(segs)}"
        # epochs per segment (by Start Training order; tfevents order assumed identical)
        for i, (ts, host) in enumerate(ev):
            cl, gpu, cont_ = classify(host, nodes)
            eps = [e for e in epochs if e[1] == i]
            rows.append(dict(run_id=run, segment=i + 1, start_utc=datetime.utcfromtimestamp(ts).strftime("%Y-%m-%dT%H:%MZ"),
                             host=host, cluster=cl, gpu=gpu, container=cont_,
                             epochs=f"{eps[0][0]}-{eps[-1][0]}" if eps else "", n_epochs=len(eps), note=mismatch))
        # continuity: at every segment boundary with epochs on both sides
        byseg = {}
        for e in epochs:
            byseg.setdefault(e[1], []).append(e)
        losses = {e[0]: e[2] for e in epochs}
        for i in range(1, len(ev)):
            if i - 1 not in byseg or i not in byseg:
                continue
            last_prev = byseg[i - 1][-1][0]; first_new = byseg[i][0][0]
            if first_new != last_prev + 1:
                continue
            e = last_prev
            if e - 1 not in losses or e + 2 not in losses:
                continue
            d_switch = losses[e + 1] - losses[e]
            d_prev = losses[e] - losses[e - 1]; d_next = losses[e + 2] - losses[e + 1]
            kind = "same" if classify(ev[i - 1][1], nodes)[0] == classify(ev[i][1], nodes)[0] else "CROSS"
            cont.append((run, e, f"{ev[i-1][1]}->{ev[i][1]}", kind, d_prev, d_switch, d_next,
                         d_switch - 0.5 * (d_prev + d_next)))
    os.makedirs(os.path.join(a.repo, a.out_dir), exist_ok=True)
    p = os.path.join(a.repo, a.out_dir, "provenance_runs.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    # probes
    prows = []
    for d in sorted(glob.glob(os.path.join(a.repo, "exp", "probes", "*", "img*"))):
        evs = sorted(glob.glob(os.path.join(d, "events.out.tfevents.*")))
        host = re.search(r"tfevents\.\d+\.(.+)$", evs[-1]).group(1) if evs else ""
        cl, gpu, cont_ = classify(host, nodes) if host else ("", "", "")
        prows.append(dict(run_id=os.path.basename(os.path.dirname(d)), img=os.path.basename(d), host=host,
                          gpu=gpu, container=cont_, n_starts=len(evs), done=os.path.exists(os.path.join(d, ".done"))))
    pp = os.path.join(a.repo, a.out_dir, "provenance_probes.csv")
    with open(pp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(prows[0].keys())); w.writeheader(); w.writerows(prows)
    # summary
    print(f"wrote {p} ({len(rows)} segments, {len(set(r['run_id'] for r in rows))} runs) and {pp} ({len(prows)} probes)")
    print("\nruns by hardware mix:")
    mix = {}
    for r in rows:
        mix.setdefault(r["run_id"], set()).add(r["gpu"] + "-" + r["cluster"])
    for run, s in sorted(mix.items()):
        print(f"  {run:45s} {' + '.join(sorted(s))}")
    print("\nprobe GPUs:", {g: sum(1 for r in prows if r['gpu'] == g) for g in set(r['gpu'] for r in prows)})
    print("\nresume continuity (epoch-loss decrement across the boundary after epoch e vs neighbours):")
    print(f"  {'run':40s} {'e':>3s} {'hosts':22s} {'kind':5s} {'d_prev':>7s} {'d_sw':>7s} {'d_next':>7s} {'excess':>7s}")
    for c in cont:
        print(f"  {c[0]:40s} {c[1]:3d} {c[2]:22s} {c[3]:5s} {c[4]:7.3f} {c[5]:7.3f} {c[6]:7.3f} {c[7]:7.3f}")
    for kind in ("same", "CROSS"):
        xs = [c[7] for c in cont if c[3] == kind]
        if xs:
            print(f"  {kind}: n={len(xs)} excess mean={statistics.mean(xs):+.4f} "
                  f"sd={statistics.pstdev(xs):.4f} max|.|={max(abs(x) for x in xs):.4f}")
    if any(r["note"] for r in rows):
        print("\nsegment-count mismatches (tfevents vs Start Training markers):")
        for r in rows:
            if r["note"]: print("  ", r["run_id"], r["note"])

if __name__ == "__main__":
    main()
