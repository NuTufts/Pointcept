#!/usr/bin/env python3
"""Extract the trained linear-probe head from a probe run's checkpoints.

A probe checkpoint (model_best.pth / model_last.pth) is ~787 MB because it
embeds a full copy of the frozen Sonata backbone, which is already kept as
a snapshot under sonata/. Only the head (seg_head.*, ~10k params, ~40 KB)
is new information. This tool saves the head(s) to a small file tree and
appends one line per head to a text log, so the big checkpoints can be
deleted (the 2026-10-06 disk-full incident: 456 GB of probe checkpoints).

    extract_probe_head.py --probe-dir exp/probes/<run>/img<N>      # one probe
    extract_probe_head.py --all [--repo REPO]                      # every probe dir
Options: --out-root (default /cluster/tufts/wongjiradlab/twongj01/probe_heads)
         --log (default <out-root>/extracted_heads.txt)
         --which best last epoch_1 (default: best last)
Output:  <out-root>/<run>/<imgN>/head_<which>.pth with keys
         state_dict (head tensors only), epoch, best_metric_value, meta
         (source checkpoint, probe dir, config / snapshot / options from
         .submitted, extraction time). Idempotent: existing outputs are kept.
Exit status 0 only if every requested head that exists on disk was written.
"""
import argparse, datetime, fcntl, glob, hashlib, os, sys
import torch

DEFAULT_ROOT = "/cluster/tufts/wongjiradlab/twongj01/probe_heads"
BACKBONE_PREFIXES = ("backbone.", "module.backbone.")


def head_from_checkpoint(path):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:  # older torch without mmap kwarg
        ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    head = {k: v.clone() for k, v in sd.items() if not k.startswith(BACKBONE_PREFIXES)}
    if not head:
        raise RuntimeError(f"no non-backbone tensors in {path}")
    return head, ck.get("epoch"), ck.get("best_metric_value"), len(sd) - len(head)


def read_submitted(probe_dir):
    p = os.path.join(probe_dir, ".submitted")
    if not os.path.exists(p):
        return {}
    lines = [l.rstrip("\n") for l in open(p)]
    keys = ("slurm_jobid", "snapshot", "probe_config", "options")
    return {k: lines[i] for i, k in enumerate(keys) if i < len(lines)}


def extract_probe(probe_dir, out_root, log_path, which):
    probe_dir = os.path.abspath(probe_dir.rstrip("/"))
    img = os.path.basename(probe_dir)
    run = os.path.basename(os.path.dirname(probe_dir))
    out_dir = os.path.join(out_root, run, img)
    meta_common = read_submitted(probe_dir)
    n_ok = n_missing = n_fail = 0
    for w in which:
        src = os.path.join(probe_dir, "model", f"{'model_' if w in ('best', 'last') else ''}{w}.pth")
        dst = os.path.join(out_dir, f"head_{w}.pth")
        if os.path.exists(dst):
            n_ok += 1
            continue
        if not os.path.exists(src):
            n_missing += 1
            continue
        try:
            head, epoch, best, n_bb = head_from_checkpoint(src)
            os.makedirs(out_dir, exist_ok=True)
            payload = dict(
                state_dict=head, epoch=epoch, best_metric_value=best,
                meta=dict(source_checkpoint=src, probe_dir=probe_dir, run_id=run, images_seen_dir=img,
                          n_backbone_tensors_dropped=n_bb,
                          extracted=datetime.datetime.now().isoformat(timespec="seconds"),
                          **meta_common))
            tmp = dst + ".tmp"
            torch.save(payload, tmp)
            os.replace(tmp, dst)
            n_params = sum(v.numel() for v in head.values())
            sha = hashlib.sha256(open(dst, "rb").read()).hexdigest()[:12]
            line = (f"{payload['meta']['extracted']}\t{run}\t{img}\t{w}\tepoch={epoch}\t"
                    f"best_mIoU={best if best is None else f'{best:.4f}'}\tparams={n_params}\t"
                    f"keys={','.join(head)}\tsha256={sha}\t{dst}\tfrom={src}\n")
            with open(log_path, "a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write(line)
                fcntl.flock(f, fcntl.LOCK_UN)
            print(line.rstrip())
            n_ok += 1
        except Exception as e:  # keep going; report at the end
            print(f"ERROR {src}: {e!r}", file=sys.stderr)
            n_fail += 1
    return n_ok, n_missing, n_fail


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--probe-dir", action="append", default=[])
    ap.add_argument("--all", action="store_true", help="every <repo>/exp/probes/*/img*/ with a model/ dir")
    ap.add_argument("--repo", default=os.environ.get(
        "LOCAL_REPO", "/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept"))
    ap.add_argument("--out-root", default=DEFAULT_ROOT)
    ap.add_argument("--log", default=None)
    ap.add_argument("--which", nargs="+", default=["best", "last"], choices=["best", "last", "epoch_1"])
    args = ap.parse_args()
    log_path = args.log or os.path.join(args.out_root, "extracted_heads.txt")
    os.makedirs(args.out_root, exist_ok=True)
    dirs = list(args.probe_dir)
    if args.all:
        dirs += sorted(os.path.dirname(d) for d in glob.glob(os.path.join(args.repo, "exp/probes/*/img*/model")))
    if not dirs:
        ap.error("give --probe-dir or --all")
    tot = [0, 0, 0]
    for d in dirs:
        r = extract_probe(d, args.out_root, log_path, args.which)
        tot = [a + b for a, b in zip(tot, r)]
    print(f"[extract_probe_head] heads ok={tot[0]} missing-source={tot[1]} failed={tot[2]} -> {args.out_root} (log {log_path})")
    sys.exit(1 if tot[2] else 0)


if __name__ == "__main__":
    main()
