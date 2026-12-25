#!/usr/bin/env python3
"""
Probe-sweep launcher (RUNS AT TUFTS): one linear-probe SLURM job per
(run, snapshot) pair that hasn't been probed yet.

Scans <repo>/sonata/p05/*/snapshot/snapshot_iter*_img*.pth (synced from
Isambard by sync_from_isambard.sh), picks the matching probe config per run
(see PROBE_MAP), and submits submit_probe_tufts.sbatch with the frozen probe
budget. Idempotent: a .submitted marker in each probe dir prevents
duplicates; rerun after each sync to pick up new snapshots.

Usage:
  python3 launch_probe_sweep.py --repo <REPO> [--dry-run] [--max-submit N]
      [--runs P05B.1 P05C.5 ...] [--budget-opts "epoch=1 eval_epoch=1"]
      [--families p05 p1a p5b p5e p5a] [--label-version precomplete]

Walks sonata/<family>/<run>/snapshot for every family (p05, p1a, p5b, p5e,
p5a). --label-version (default "precomplete") is appended to every probe as
data.{train,val}.label_version=... : since 2026-08-19 the shared MC tree is a
MIXTURE of pre/post A2-label-expansion files (STATUS_AND_HANDOFF.md 3c-bis),
and "precomplete" restores the frozen July protocol exactly. Pass
"expanded" for the second (expanded-label) protocol, which also needs its
own save root (--save-root) so the two curves never collide.

The default budget-opts are a PLACEHOLDER until the calibration step in
ORCHESTRATION.md freezes them — pass the frozen values explicitly.
"""
import argparse
import glob
import os
import re
import subprocess
import sys

# run_id prefix -> (probe config, extra --options tokens)
# ORDER MATTERS: first matching prefix wins.
PROBE_MAP = [
    ("P05B.4", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-sumcharge-tufts.py", []),
    # P05B.5/P05B.6 (asinh variants) — live on this branch: snapshots
    # pretrained on asinh inputs MUST be probed with the asinh config.
    ("P05B.5", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-asinh-tufts.py", []),
    ("P05B.6", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-asinh-tufts.py", []),
    ("P05C.1", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py",
     ["model.backbone.head_num_prototypes=2048"]),
    ("P05C.3", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py",
     ["model.backbone.head_num_prototypes=8192"]),
    ("P05", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py", []),
    # Phase 1 2x2 cells: all four use log scaling + 4096 prototypes, so the
    # standard 6-channel MC probe applies (data-domain backbones P1A.3/.4 are
    # probed on MC truth by design — same protocol for every cell).
    ("P1A", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py", []),
    # P5B mixture backbones: same base/scaling — standard MC probe.
    ("P5B", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py", []),
    # P5E scaling grid: width-matched probes (checkpoint dims must match).
    # Relative-muP cells: the backbone was trained with the relative
    # attention scale (d_base^-1/2 * d_base/d_head, d_base=8), so the probe
    # must build it the same way (matters for L: d_head=16; M: no-op).
    # P5E.L2a uses muP rates but the SP attention scale: NO mup option, and
    # it must precede "P5E.L2" (prefix match).
    ("P5E.L2a", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py", []),
    ("P5E.M4", "configs/lartpc/p05/linearprobe-sonata-p5e-midwidth-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.M5", "configs/lartpc/p05/linearprobe-sonata-p5e-midwidth-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.M6", "configs/lartpc/p05/linearprobe-sonata-p5e-midwidth-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.L2", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.L3", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.L4", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.XS", "configs/lartpc/p05/linearprobe-sonata-p5e-xswidth-tufts.py", []),  # head_dim 8 = base: attention scale unchanged
    ("P5E.L6", "configs/lartpc/p05/linearprobe-sonata-p5e-lfixheads-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.L5", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    # L7/L8/L9 (2026-10-23): in-family L (head_dim 8, heads (6,12,24,48,64)); muP
    # option kept for consistency with the training config (a no-op at d_head 8).
    ("P5E.L7", "configs/lartpc/p05/linearprobe-sonata-p5e-lhd8-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.L8", "configs/lartpc/p05/linearprobe-sonata-p5e-lhd8-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.L9", "configs/lartpc/p05/linearprobe-sonata-p5e-lhd8-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    # compute tiers C/36, C/12 (2026-10-20): S = SP (generic entry below);
    # M/L = relative muP (mup_base_head_dim=8). (L<tier>sp cells dropped 2026-10-25.)
    ("P5E.Mc36", "configs/lartpc/p05/linearprobe-sonata-p5e-midwidth-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.Mc12", "configs/lartpc/p05/linearprobe-sonata-p5e-midwidth-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.Lc36", "configs/lartpc/p05/linearprobe-sonata-p5e-lhd8-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.Lc12", "configs/lartpc/p05/linearprobe-sonata-p5e-lhd8-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    # full-C tier c1 (2026-10-27): S = SP (generic entry), M/L/XL relative muP.
    ("P5E.Mc1", "configs/lartpc/p05/linearprobe-sonata-p5e-midwidth-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.Lc1", "configs/lartpc/p05/linearprobe-sonata-p5e-lhd8-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    ("P5E.XLc1", "configs/lartpc/p05/linearprobe-sonata-p5e-xlhd8-tufts.py",
     ["model.backbone.backbone.mup_base_head_dim=8"]),
    # 32,768-prototype S cell (PI 2026-12-04): the probe builds the pretraining heads, so the count must match.
    ("P5E.Sc4.lr32wei5r70m4u2p32kson", "configs/lartpc/p05/linearprobe-sonata-p5e-smallwidth-tufts.py",
     ["model.backbone.head_num_prototypes=32768"]),
    ("P5E.S", "configs/lartpc/p05/linearprobe-sonata-p5e-smallwidth-tufts.py", []),
    ("P5E.M", "configs/lartpc/p05/linearprobe-sonata-p5e-midwidth-tufts.py", []),
    ("P5E.L", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py", []),
    # P5A data-scaling rows: 1x width — standard probe.
    ("P5A", "configs/lartpc/p05/linearprobe-sonata-p05-mc-noghost-tufts.py", []),
]

SNAP_RE = re.compile(r"snapshot_iter(\d+)_img(\d+)\.pth$")


def probe_config_for(run_id):
    for prefix, cfg, extra in PROBE_MAP:
        if run_id.startswith(prefix):
            return cfg, list(extra)
    raise KeyError(run_id)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get(
        "LOCAL_REPO",
        "/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept"))
    ap.add_argument("--runs", nargs="*", default=None,
                    help="restrict to these run_ids (default: all found)")
    ap.add_argument("--budget-opts", default="epoch=1 eval_epoch=1",
                    help="frozen probe budget as --options tokens "
                         "(set from the calibration step!)")
    ap.add_argument("--max-submit", type=int, default=50)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--first", nargs="*", default=[],
                    help="cell ids (run_id before the first '-', e.g. P5E.S9P) whose "
                         "probes go ahead of everything else, largest snapshot first "
                         "(the decision point); pacer passes PROBE_FIRST from pacer.conf")
    ap.add_argument("--families", nargs="*", default=["p05", "p1a", "p5b", "p5e", "p5a"],
                    help="sonata/<family> directories to walk")
    ap.add_argument("--images", nargs="*", type=int, default=None,
                    help="restrict to snapshots with these images-seen counts (e.g. 3072000)")
    ap.add_argument("--label-version", default="precomplete",
                    choices=["asis", "precomplete", "expanded"],
                    help="LArTPCDataset.label_version for train+val (see module doc)")
    ap.add_argument("--save-root", default=None,
                    help="probe output root relative to repo (default exp/probes for "
                         "precomplete/asis, exp/probes_expanded for expanded)")
    args = ap.parse_args()
    if args.save_root is None:
        args.save_root = "exp/probes_expanded" if args.label_version == "expanded" else "exp/probes"
    protocol_tokens = [f"data.train.label_version={args.label_version}",
                       f"data.val.label_version={args.label_version}"]

    here = os.path.dirname(os.path.abspath(__file__))
    sbatch_script = os.path.join(here, "submit_probe_tufts.sbatch")
    budget_tokens = args.budget_opts.split()

    pending, skipped = [], 0
    snap_dirs = []
    for fam in args.families:
        snap_dirs += glob.glob(os.path.join(args.repo, f"sonata/{fam}/*/snapshot"))
    for snap_dir in sorted(snap_dirs):
        run_id = os.path.basename(os.path.dirname(snap_dir))
        if run_id == "smoke":
            continue
        if args.runs and run_id not in args.runs:
            continue
        try:
            cfg, extra = probe_config_for(run_id)
        except KeyError:
            print(f"WARN no probe mapping for {run_id}; skipping "
                  f"(add it to PROBE_MAP)", file=sys.stderr)
            continue
        if not os.path.isfile(os.path.join(args.repo, cfg)):
            print(f"WARN probe config missing for {run_id}: {cfg}", file=sys.stderr)
            continue
        for snap in sorted(glob.glob(os.path.join(snap_dir, "snapshot_*.pth"))):
            m = SNAP_RE.search(os.path.basename(snap))
            if not m:
                continue
            img = int(m.group(2))
            if args.images is not None and img not in args.images:
                continue
            save_rel = f"{args.save_root}/{run_id}/img{img:09d}"
            probe_dir = os.path.join(args.repo, save_rel)
            if os.path.exists(os.path.join(probe_dir, ".submitted")):
                skipped += 1
                continue
            pending.append((run_id, img, cfg, snap, save_rel, extra))

    # Submission order = handoff §3 P1 priority: Wave A/asinh (p05) ->
    # P1A core table -> P5E scaling grid -> P5B mixtures -> P5A rows.
    # --first cells jump the queue (PI 2026-10-18: S9P decides reruns), their
    # largest snapshot first so the decision probe lands in the first wave.
    fam_rank = {"P05": 0, "P1A": 1, "P5E": 2, "P5B": 3, "P5A": 4}
    first = set(args.first)
    def _key(t):
        cell = t[0].split("-")[0]
        if cell in first:
            return (0, args.first.index(cell), -t[1], t[0])
        return (1, fam_rank.get(t[0].split(".")[0], 9), t[0], t[1])
    pending.sort(key=_key)
    print(f"{len(pending)} pending probes ({skipped} already submitted)")
    n = 0
    for run_id, img, cfg, snap, save_rel, extra in pending:
        if n >= args.max_submit:
            print(f"reached --max-submit={args.max_submit}; rerun for the rest")
            break
        cmd = ["sbatch", "--parsable",
               f"--job-name=probe_{run_id.split('-')[0]}_{img//1000}k",
               sbatch_script, cfg, snap, save_rel] + budget_tokens + protocol_tokens + extra
        if args.dry_run:
            print("DRY:", " ".join(cmd))
            continue
        probe_dir = os.path.join(args.repo, save_rel)
        os.makedirs(probe_dir, exist_ok=True)
        jobid = subprocess.check_output(cmd, cwd=here, text=True).strip()
        with open(os.path.join(probe_dir, ".submitted"), "w") as f:
            f.write(f"{jobid}\n{snap}\n{cfg}\n{' '.join(budget_tokens + protocol_tokens + extra)}\n")
        print(f"submitted {run_id} img={img:,}: job {jobid}")
        n += 1


if __name__ == "__main__":
    main()
