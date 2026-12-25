#!/usr/bin/env python3
"""Event-level bootstrap CIs and paired comparisons for linear-probe mIoU.

Input: per-event count files written by probe_per_event_eval.py (one per
backbone, same --seed / worker count so the crops are identical).

    bootstrap_probe_ci.py --inputs L1=<npz> L2=<npz> M3=<npz> M4=<npz> \
        --pairs L2:L1 M4:M3 L1:M4 [--head best] [--B 5000] [--seed 1] --out <md>

Statistic: dataset-level mIoU exactly as SemSegEvaluator computes it
(sum intersection / sum union per class over the drawn events, mean over
classes). Resampling unit = event (points within an event are correlated).
One (B x N) multiplicity matrix is drawn once and applied to every input, so
all intervals and differences are paired on the same event draws.
Reports: mIoU, percentile 95% CI, bootstrap SE, per-class IoU CIs; for each
pair A:B the difference A-B with CI, bootstrap SE, and the one-sided
probability that the sign flips (fraction of draws with A-B <= 0 when the
point estimate is > 0, and vice versa).
"""
import argparse, os, sys
import numpy as np


def miou_from(I, U, W=None):
    """I, U: (N,K). W: (B,N) multiplicities or None -> (B,K) or (K,) IoU."""
    if W is None:
        inter, union = I.sum(0), U.sum(0)
    else:
        inter, union = W @ I, W @ U
    return inter / (union + 1e-10)


def pct(x, lo=2.5, hi=97.5):
    return np.percentile(x, lo, axis=0), np.percentile(x, hi, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="NAME=path.npz")
    ap.add_argument("--pairs", nargs="*", default=[], help="A:B -> reports A-B")
    ap.add_argument("--head", default="best", choices=["best", "last"])
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None, help="markdown report path")
    ap.add_argument("--save-draws", default=None, help="npz with per-draw mIoU per input")
    args = ap.parse_args()

    data = {}
    for item in args.inputs:
        name, path = item.split("=", 1)
        z = np.load(path, allow_pickle=True)
        data[name] = dict(I=z[f"intersection_{args.head}"].astype(np.float64),
                          U=z[f"union_{args.head}"].astype(np.float64),
                          T=z["target"], n=z["n_points"], names=list(z["class_names"]),
                          run=str(z["run_id"]), img=str(z["images_seen_dir"]), seed=int(z["seed"]))
    names = next(iter(data.values()))["names"]
    K = len(names)
    N = len(next(iter(data.values()))["n"])

    # pairing check: identical crops => identical per-event target counts
    ref = next(iter(data.values()))
    for k, d in data.items():
        if d["T"].shape != ref["T"].shape or not np.array_equal(d["T"], ref["T"]):
            print(f"[WARN] {k}: per-event target counts differ from {next(iter(data))} -> NOT paired on identical crops")
        if d["seed"] != ref["seed"]:
            print(f"[WARN] {k}: eval seed {d['seed']} != {ref['seed']}")

    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, N, size=(args.B, N))
    W = np.zeros((args.B, N), dtype=np.float64)
    for b in range(args.B):
        W[b] = np.bincount(idx[b], minlength=N)

    lines = []
    lines.append(f"# Event-level bootstrap CIs for probe mIoU (head_{args.head})\n")
    lines.append(f"N = {N} val events, B = {args.B} resamples, bootstrap seed {args.seed}, "
                 f"eval seed {ref['seed']}; percentile 95% intervals; all inputs paired on the same event draws.\n")
    lines.append("## Per backbone\n")
    lines.append("| backbone | run | mIoU | 95% CI | SE | " + " | ".join(names) + " |")
    lines.append("|---|---|---|---|---|" + "---|" * K)
    draws = {}
    for k, d in data.items():
        iou0 = miou_from(d["I"], d["U"])
        iou_b = miou_from(d["I"], d["U"], W)          # (B,K)
        m0, m_b = iou0.mean(), iou_b.mean(1)
        draws[k] = m_b
        lo, hi = pct(m_b)
        clo, chi = pct(iou_b)
        cls = " | ".join(f"{iou0[c]:.3f} [{clo[c]:.3f},{chi[c]:.3f}]" for c in range(K))
        lines.append(f"| {k} | {d['run']}/{d['img']} | {m0:.4f} | [{lo:.4f}, {hi:.4f}] | {m_b.std(ddof=1):.4f} | {cls} |")
    lines.append("")
    if args.pairs:
        lines.append("## Paired differences (A - B)\n")
        lines.append("| pair | d mIoU | 95% CI | SE | P(sign flips) | " + " | ".join(names) + " |")
        lines.append("|---|---|---|---|---|" + "---|" * K)
        for pr in args.pairs:
            a, b = pr.split(":")
            A, Bd = data[a], data[b]
            d0 = miou_from(A["I"], A["U"]) - miou_from(Bd["I"], Bd["U"])
            db = miou_from(A["I"], A["U"], W) - miou_from(Bd["I"], Bd["U"], W)  # (B,K)
            dm0, dmb = d0.mean(), db.mean(1)
            lo, hi = pct(dmb)
            pflip = (dmb <= 0).mean() if dm0 > 0 else (dmb >= 0).mean()
            clo, chi = pct(db)
            cls = " | ".join(f"{d0[c]:+.3f} [{clo[c]:+.3f},{chi[c]:+.3f}]" for c in range(K))
            lines.append(f"| {a}-{b} | {dm0:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {dmb.std(ddof=1):.4f} | {pflip:.4f} | {cls} |")
        lines.append("")
    lines.append("P(sign flips) is the one-sided bootstrap probability that the difference has the opposite sign "
                 "to its point estimate (validation-sampling noise only; training/probe-fit seeds not included).")
    report = "\n".join(lines)
    print(report)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        open(args.out, "w").write(report + "\n")
        print(f"wrote {args.out}")
    if args.save_draws:
        np.savez_compressed(args.save_draws, **{k: v for k, v in draws.items()}, seed=args.seed, B=args.B)


if __name__ == "__main__":
    main()
