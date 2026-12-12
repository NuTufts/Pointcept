# Pretext-loss vs linear-probe scatter across P5E cells and along runs.
# Input JSON = {run_id: {epochs: [epoch-avg train loss...], iters_per_epoch, probes: {images: final_mIoU}}}
# (built from sonata/p5e/<run>/train*.log and exp/probes/<run>/img*/train.log; see exp/probes/analysis/p5e_cells_2026-10-23.json).
# Run in the container from the repo root: python3 lartpc/pretraining_studies/plot_loss_vs_probe.py <cells.json> <out.png>
import json, sys, re, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
cells = json.load(open(sys.argv[1])); out = sys.argv[2]
TUFTS = {"L2","L2a","L3","L4","L5","L6","M4","M5","M6","S10","S11","S8","S9","XS1"}   # asis, post-expansion inputs
col = {"XS":"#2a78d6","S":"#eb6834","M":"#1baf7a","L":"#c98500"}
def short(r): return r.split("-")[0].replace("P5E.","")
def width(s): return "XS" if s.startswith("XS") else s[0]
def group(s): return "precomplete" if s=="S9P" else ("tufts" if s in TUFTS else "isambard")
def loss_at(c, D):
    """epoch-average train loss interpolated (in log D) between epoch midpoints; None outside range"""
    E = c["iters_per_epoch"]*48; ep = np.array(c["epochs"]); mids = (np.arange(len(ep))+0.5)*E
    if D < mids[0] or D > mids[-1]: return None
    return float(np.interp(np.log(D), np.log(mids), ep))
rows = []   # across-cell: 3072k probe vs loss at 3.072M
for r, c in cells.items():
    s = short(r); p = c["probes"].get("3072000")
    if p is None: continue
    l = loss_at(c, 3072000)
    if l is None: continue
    rows.append((s, width(s), group(s), l, p, "subset" if not "416k" in r else ("fullC" if re.search(r"416k-s0$", r) else "c4")))
fig, ax = plt.subplots(1, 2, figsize=(14, 6.5)); fig.patch.set_facecolor("#fcfcfb")
for a in ax: a.set_facecolor("#fcfcfb"); a.grid(True, color="#e4e3df", lw=0.8); a.tick_params(colors="#52514e"); [sp.set_color("#c3c2b7") for sp in a.spines.values()]
A = ax[0]
mk = {"tufts":dict(marker="o", mfc=None), "isambard":dict(marker="o", mfc="none"), "precomplete":dict(marker="D", mfc=None)}
for s, w, g, l, p, kind in rows:
    kw = dict(ms=9 if kind=="c4" else 8, mec=col[w], mew=2, ls="none", color=col[w])
    if g=="isambard": kw["mfc"]="none"
    if kind=="fullC": kw["marker"]="s"
    elif kind=="subset": kw["marker"]="^"
    elif g=="precomplete": kw["marker"]="D"
    else: kw["marker"]="o"
    A.plot(l, p, **kw)
    A.annotate(s, (l, p), xytext=(6, 4), textcoords="offset points", fontsize=8, color="#0b0b0b")
A.set_xlabel("pretext (Sonata) train loss, epoch-average interpolated at 3.07M images seen")
A.set_ylabel("linear-probe mIoU at the 3.07M-image snapshot (precomplete labels)")
A.set_title("Across cells: same images-seen point, one probe per cell", fontsize=10, loc="left")
# legend: width colours + marker meanings
from matplotlib.lines import Line2D
h = [Line2D([],[],marker="o",ls="none",color=col[w],ms=8,label=f"{w} width") for w in ["XS","S","M","L"]]
h += [Line2D([],[],marker="o",ls="none",color="#52514e",ms=8,label="C/4 cell, Tufts inputs (asis)"),
      Line2D([],[],marker="o",ls="none",color="#52514e",mfc="none",mew=2,ms=8,label="Isambard inputs (pre-expansion; loss ~0.06 lower)"),
      Line2D([],[],marker="D",ls="none",color="#52514e",ms=7,label="S9P precomplete inputs"),
      Line2D([],[],marker="s",ls="none",color="#52514e",mfc="none",mew=2,ms=8,label="full-C cell (3.07M = epoch 8 of 36, lr still high)"),
      Line2D([],[],marker="^",ls="none",color="#52514e",mfc="none",mew=2,ms=8,label="data-subset cell (104k/26k/6.5k, repeated epochs)")]
A.legend(handles=h, frameon=False, fontsize=7.5, loc="upper left")
# correlations
def corr(sel, name):
    if len(sel) < 3: return
    x = np.array([r[3] for r in sel]); y = np.array([r[4] for r in sel])
    print(f"{name:42s} n={len(sel):2d}  pearson r={pearsonr(x,y)[0]:+.3f}  spearman rho={spearmanr(x,y)[0]:+.3f}")
    return pearsonr(x,y)[0], spearmanr(x,y)[0]
c_all = corr(rows, "all cells"); c_t = corr([r for r in rows if r[2]=="tufts" and r[5]=="c4"], "Tufts C/4 cells (one data version)")
c_c4 = corr([r for r in rows if r[5]=="c4"], "all C/4 cells (both data versions)")
for w in ["S","M","L"]: corr([r for r in rows if r[1]==w and r[5]=="c4" and r[2]=="tufts"], f"  Tufts C/4, width {w} (lr sweep)")
corr([r for r in rows if r[1]=="L" and r[5]=="c4" and r[0]!="L1"], "  L muP cells only (L2-L6)")
A.text(0.98, 0.04, f"Tufts C/4 cells (n={sum(1 for r in rows if r[2]=='tufts' and r[5]=='c4')}): Pearson {c_t[0]:+.2f}, Spearman {c_t[1]:+.2f}\nall cells (n={len(rows)}): Pearson {c_all[0]:+.2f}, Spearman {c_all[1]:+.2f}", transform=A.transAxes, ha="right", va="bottom", fontsize=8, color="#0b0b0b")
A.invert_xaxis()
# B: within-run trajectories (all snapshots with a valid interpolated loss)
B = ax[1]
for r, c in cells.items():
    s = short(r); pts = []
    for D, p in sorted((int(k), v) for k, v in c["probes"].items()):
        l = loss_at(c, D)
        if l is not None: pts.append((l, p, D))
    if len(pts) < 2: continue
    x, y, D = zip(*pts); w = width(s); g = group(s)
    kind = "subset" if "416k" not in r else ("fullC" if re.search(r"416k-s0$", r) else "c4")
    ls = {"c4":"-", "fullC":"--", "subset":":"}[kind]
    B.plot(x, y, ls, color=col[w], lw=1.6 if kind=="c4" else 1.3, alpha=0.9 if g=="tufts" else 0.55)
    B.plot(x[-1], y[-1], "o", color=col[w], ms=4)
    if s in ("L0","M1","S1","XS1","S6","S4","S3","L2"): B.annotate(s, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7.5, color="#0b0b0b", va="center")
B.set_xlabel("pretext train loss (epoch-average, interpolated at the snapshot's images seen)")
B.set_ylabel("linear-probe mIoU at that snapshot"); B.set_xlim(5.9, 3.85); B.text(0.02, 0.5, "data-subset cells enter from\nloss > 5.9 (clipped)", transform=B.transAxes, fontsize=7.5, color="#52514e")
B.set_title("Within runs: snapshot probes along each cell (solid C/4, dashed full C, dotted data subsets)", fontsize=10, loc="left")
h2 = [Line2D([],[],color=col[w],lw=2,label=f"{w} width") for w in ["XS","S","M","L"]] + [Line2D([],[],color="#52514e",lw=2,alpha=0.9,label="Tufts inputs (asis)"), Line2D([],[],color="#52514e",lw=2,alpha=0.45,label="Isambard inputs")]
B.legend(handles=h2, frameon=False, fontsize=8, loc="lower left")
fig.suptitle("Pretext loss vs linear-probe score, P5E cells (2026-10-23)", fontsize=12, x=0.01, ha="left")
fig.tight_layout(rect=(0,0,1,0.96)); fig.savefig(out, dpi=150); print("wrote", out)
