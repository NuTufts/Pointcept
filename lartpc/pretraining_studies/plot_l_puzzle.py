# "L puzzle" figure (2026-10-23): why do lower-loss L cells probe worse?
# Reads sonata/p5e/<run>/pretext_loss_asis_seed0.json (eval-mode Sonata loss on the common asis
# inputs; pretext_val_loss.py), exp/probes/<run>/img003072000/feature_stats_seed0.json
# (feature_stats.py) and exp/probes/analysis/p5e_cells_<date>.json (probe scores).
# Run in the container from the repo root:
#   python3 lartpc/pretraining_studies/plot_l_puzzle.py exp/probes/analysis/p5e_cells_2026-10-23.json exp/probes/analysis/l_puzzle_2026-10-25.png
import glob, json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
cells = json.load(open(sys.argv[1])); out = sys.argv[2]
ISAMBARD = {"L1", "L0", "M1", "M2", "M3", "S1", "S2", "S3", "S4", "S5", "S6", "S7"}
col = {"XS": "#2a78d6", "S": "#eb6834", "M": "#1baf7a", "L": "#c98500"}
def short(run): return run.split("-")[0].replace("P5E.", "")
def width(c): return "XS" if c.startswith("XS") else c[0]
pre = {}
for f in glob.glob("sonata/p5e/*/pretext_loss_asis_seed0.json"):
    d = json.load(open(f)); pre[d["run_id"]] = d
feat = {}
for f in glob.glob("exp/probes/*/img003072000/feature_stats_seed0.json"):
    d = json.load(open(f)); feat[d["run_id"]] = d
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8)); fig.patch.set_facecolor("#fcfcfb")
for a in ax: a.set_facecolor("#fcfcfb"); a.grid(True, color="#e4e3df", lw=0.8); a.tick_params(colors="#52514e"); [s.set_color("#c3c2b7") for s in a.spines.values()]
# A: probe (3072k, or last) vs eval-mode val loss on common inputs, every evaluated checkpoint
A = ax[0]
for run, d in sorted(pre.items()):
    c = short(run); p = cells.get(run, {}).get("probes", {})
    if not p: continue
    y = p.get("3072000", p[max(p, key=int)]); x = d["lists"]["val"]["loss"]
    isa = c in ISAMBARD
    A.plot(x, y, "o", ms=8, color=col[width(c)], mfc="none" if isa else col[width(c)], mew=1.8, mec=col[width(c)] if isa else "#fcfcfb")
    A.annotate(c, (x, y), xytext=(5, 3), textcoords="offset points", fontsize=7.5, color="#0b0b0b")
for w in ["XS", "S", "M", "L"]: A.plot([], [], "o", color=col[w], label=w)
A.plot([], [], "o", mfc="none", mec="#52514e", label="Isambard (open)")
A.set_xlabel("eval-mode Sonata val loss, common asis inputs, 5k events, bs 48"); A.set_ylabel("linear-probe mIoU (3072k or final snapshot)")
A.legend(frameon=False, fontsize=8, loc="lower left"); A.set_title("Probe vs held-out pretext loss (common inputs)", fontsize=10, loc="left")
# B: probe vs effective rank of the 3072k features
B = ax[1]
for run, d in sorted(feat.items()):
    c = short(run); y = cells[run]["probes"]["3072000"]; x = d["global"]["effective_rank"]
    B.plot(x, y, "o", ms=8, color=col[width(c)], mec="#fcfcfb", mew=1.5); B.annotate(c, (x, y), xytext=(5, 3), textcoords="offset points", fontsize=7.5, color="#0b0b0b")
B.set_xlabel("effective rank exp(H) of the feature covariance (probe val set)"); B.set_ylabel("linear-probe mIoU (3072k)")
B.set_title("Probe vs feature effective rank (10 L cells: r = -0.89)", fontsize=10, loc="left")
# C: probe vs shrinkage-LDA readout
C = ax[2]
for run, d in sorted(feat.items()):
    c = short(run); y = cells[run]["probes"]["3072000"]; x = d["lda"]["miou"]
    C.plot(x, y, "o", ms=8, color=col[width(c)], mec="#fcfcfb", mew=1.5); C.annotate(c, (x, y), xytext=(5, 3), textcoords="offset points", fontsize=7.5, color="#0b0b0b")
C.set_xlabel("shrinkage-LDA mIoU (closed-form linear readout, odd batches)"); C.set_ylabel("linear-probe mIoU (3072k)")
C.set_title("Trained probe vs closed-form readout (10 L cells: r = +0.96)", fontsize=10, loc="left")
fig.suptitle("P5E L puzzle: pretext loss, feature geometry and the linear probe (2026-10-25, incl. in-family L7/L8/L9)", fontsize=12, x=0.01, ha="left", color="#0b0b0b")
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out, dpi=150); print("wrote", out)
