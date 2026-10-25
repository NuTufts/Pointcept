# Log-log width-scaling figure for the P5E C/4 cells (numbers inlined from the train logs / probe logs on 2026-10-23;
# run in the container: apptainer exec --bind /cluster:/cluster <pointcept_cuml.sif> python3 lartpc/pretraining_studies/plot_width_scaling.py
# from the repo root; writes exp/probes/analysis/scaling_loglog_<date>.png). XS1 final numbers entered 2026-10-23 (loss 4.339, probe 0.5208). L point = L7 (in-family head_dim 8; loss 4.0435, probe 0.5915) since 2026-10-24.
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import brentq
N = {"XS":2.43e6,"S":9.68e6,"M":22.71e6,"L":90.75e6}
col = {"XS":"#2a78d6","S":"#eb6834","M":"#1baf7a","L":"#c98500"}
LBL = {"XS":"XS (XS1)","S":"S (S9)","M":"M (M4)","L":"L (L7)"}  # cell behind each fit point
EP = 415_680
loss = {"XS":[5.5077,4.7982,4.6510,4.5651,4.5084,4.4678,4.4261,4.3775,4.3392],
        "S":[5.5192,4.7276,4.5435,4.4395,4.3688,4.3134,4.2627,4.2152,4.1832],
        "M":[5.4149,4.6194,4.4406,4.3422,4.2780,4.2272,4.1801,4.1390,4.1118],
        "L":[5.3208,4.5700,4.3827,4.2794,4.2081,4.1553,4.1104,4.0712,4.0435]}  # L7 (in-family, head_dim 8) since 2026-10-24; L2 was [5.3159,4.5756,4.3882,4.2828,4.2117,4.1548,4.1075,4.0691,4.0430]
img = np.array([24,48,96,192,384,768,1536,2304,3072])*1000
probe = {"XS":[0.2466,0.2867,0.3257,0.3678,0.4062,0.4423,0.4838,0.5107,0.5208],
         "S":[0.2710,0.3034,0.3319,0.3767,0.4295,0.4794,0.5200,0.5450,0.5562],
         "M":[0.2867,0.3194,0.3445,0.3902,0.4396,0.4875,0.5388,0.5596,0.5678],
         "L":[0.3099,0.3382,0.3672,0.4085,0.4684,0.5144,0.5648,0.5838,0.5915]}  # L7 probes since 2026-10-24; L2 was [0.3099,0.3384,0.3687,0.4079,0.4677,0.5117,0.5611,0.5824,0.5901]
# --- width fit on the three tuned C/4 cells (S, M, L): floor form E + A N^-a (exact, 3 pts) and pure power law
n3 = np.array([N["S"],N["M"],N["L"]]); l3 = np.array([loss["S"][-1],loss["M"][-1],loss["L"][-1]])
def resid(a):  # with E, A solved from two points, residual on the third
    x = n3**-a; A = (l3[0]-l3[2])/(x[0]-x[2]); E = l3[0]-A*x[0]; return E + A*x[1] - l3[1]
a = brentq(resid, 0.05, 3.0); x = n3**-a; A = (l3[0]-l3[2])/(x[0]-x[2]); E = l3[0]-A*x[0]
b, c = np.polyfit(np.log(n3), np.log(l3), 1)
# 4-point least-squares floor form (XS, S, M, L): 3 parameters, 1 degree of freedom
from scipy.optimize import curve_fit
n4 = np.array([N[w] for w in ["XS","S","M","L"]]); l4 = np.array([loss[w][-1] for w in ["XS","S","M","L"]])
(E4, A4, a4), _ = curve_fit(lambda n, E, A, a: E + A*n**-a, n4, l4, p0=(E, A, a), maxfev=20000)
res4 = l4 - (E4 + A4*n4**-a4)
ng = np.logspace(np.log10(1.5e6), np.log10(5e8), 200)
fig, ax = plt.subplots(2, 2, figsize=(12, 9.5)); fig.patch.set_facecolor("#fcfcfb")
for a_ in ax.flat: a_.set_facecolor("#fcfcfb"); a_.grid(True, which="major", color="#e4e3df", lw=0.8); a_.tick_params(colors="#52514e"); [s.set_color("#c3c2b7") for s in a_.spines.values()]
# A: final loss vs N
A_ = ax[0,0]
A_.plot(ng, E4 + A4*ng**-a4, color="#0b0b0b", lw=1.8, label=f"floor form, 4-pt LSQ: {E4:.3f} + A/N^{a4:.2f} (max resid {np.abs(res4).max():.3f})")
A_.plot(ng, E + A*ng**-a, color="#52514e", lw=1.2, ls="-.", label=f"floor form, S/M/L exact: {E:.3f} + A/N^{a:.2f} (XS resid {loss['XS'][-1]-(E+A*N['XS']**-a):+.3f})")
A_.plot(ng, np.exp(c)*ng**b, color="#52514e", lw=1.2, ls="--", label=f"pure power law S/M/L, exponent {-b:.3f} (XS resid {loss['XS'][-1]-np.exp(c)*N['XS']**b:+.3f})")
for w in ["XS","S","M","L"]: A_.plot(N[w], loss[w][-1], "o", ms=9, color=col[w], mec="#fcfcfb", mew=1.5); A_.annotate(f"{LBL[w]}  {loss[w][-1]:.3f}", (N[w], loss[w][-1]), xytext=(8,6), textcoords="offset points", color="#0b0b0b", fontsize=9)
A_.axvline(3.63e8, color="#c3c2b7", lw=1, ls=":"); A_.text(3.63e8, 4.40, " XL (2x L)", color="#52514e", fontsize=8, rotation=90, va="top")
A_.set_xscale("log"); A_.set_yscale("log"); A_.set_xlabel("backbone parameters N"); A_.set_ylabel("final train loss at C/4 (9 epochs, 3.74M images)")
A_.set_yticks([4.0,4.1,4.2,4.3,4.4,4.5]); A_.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); A_.set_ylim(3.97, 4.42)
A_.legend(frameon=False, fontsize=7.5, loc="lower left"); A_.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); A_.set_title("Loss vs width (tuned lr, label version asis)", fontsize=10, loc="left")
# B: probe vs N at 2304k and 3072k (all four widths)
B_ = ax[0,1]
for k, i, mk, lab in [(7, 7, "s", "2304k images"), (8, 8, "o", "3072k images (last snapshot)")]:
    ws = [w for w in ["XS","S","M","L"] if len(probe[w]) > i]
    B_.plot([N[w] for w in ws], [probe[w][i] for w in ws], "-", color="#c3c2b7", lw=1, zorder=1)
    for w in ws: B_.plot(N[w], probe[w][i], mk, ms=9, color=col[w], mec="#fcfcfb", mew=1.5, zorder=2)
    B_.plot([], [], mk, color="#52514e", label=lab)
for w in ["XS","S","M","L"]: B_.annotate(f"{LBL[w]}  {probe[w][8]:.4f}", (N[w], probe[w][8]), xytext=(8,4), textcoords="offset points", fontsize=9, color="#0b0b0b")
B_.set_xscale("log"); B_.set_yscale("log"); B_.set_xlabel("backbone parameters N"); B_.set_ylabel("linear-probe mIoU (precomplete labels)")
B_.set_yticks([0.5,0.52,0.54,0.56,0.58,0.6]); B_.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); B_.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); B_.set_ylim(0.49, 0.61)
B_.legend(frameon=False, fontsize=8, loc="lower right"); B_.set_title("Probe vs width", fontsize=10, loc="left")
# C: loss vs images seen (per-epoch train loss), one OneCycle schedule per cell
C_ = ax[1,0]
for w in ["XS","S","M","L"]:
    y = np.array(loss[w]); xx = EP*np.arange(1, len(y)+1)
    C_.plot(xx, y, "-o", color=col[w], lw=2, ms=5, mec="#fcfcfb", mew=1, label=w); C_.annotate(w, (xx[-1], y[-1]), xytext=(6,0), textcoords="offset points", color="#0b0b0b", fontsize=9, va="center")
C_.set_xscale("log"); C_.set_yscale("log"); C_.set_xlabel("images seen D (epoch-average train loss, one OneCycle schedule per cell)"); C_.set_ylabel("train loss")
C_.set_yticks([4.0,4.2,4.4,4.6,4.8,5.0,5.5]); C_.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); C_.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); C_.legend(frameon=False, fontsize=8)
C_.set_title("Loss along the C/4 run (schedule-dependent, not fit points)", fontsize=10, loc="left")
# D: probe vs images seen
D_ = ax[1,1]
for w in ["XS","S","M","L"]:
    y = np.array(probe[w]); xx = img[:len(y)]
    D_.plot(xx, y, "-o", color=col[w], lw=2, ms=5, mec="#fcfcfb", mew=1, label=w); D_.annotate(w, (xx[-1], y[-1]), xytext=(6,0), textcoords="offset points", color="#0b0b0b", fontsize=9, va="center")
D_.set_xscale("log"); D_.set_yscale("log"); D_.set_xlabel("images seen D (snapshot probes along the C/4 run)"); D_.set_ylabel("linear-probe mIoU")
D_.set_yticks([0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6]); D_.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); D_.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); D_.legend(frameon=False, fontsize=8)
D_.set_title("Probe along the C/4 run", fontsize=10, loc="left")
fig.suptitle("P5E width scaling at C/4 (2026-10-24; XS1 / S9 / M4 / L7, fixed head_dim 8)", fontsize=12, x=0.01, ha="left", color="#0b0b0b")
fig.tight_layout(rect=(0,0,1,0.97))
out = "exp/probes/analysis/scaling_loglog_2026-10-24.png"; fig.savefig(out, dpi=150); print("wrote", out)
print(f"floor form: E={E:.4f} A={A:.4g} alpha={a:.3f}; XS pred {E + A*N['XS']**-a:.3f}; XL pred {E + A*3.63e8**-a:.3f}")
print(f"pure power law: exponent {-b:.4f}; XS pred {np.exp(c)*N['XS']**b:.3f}; XL pred {np.exp(c)*3.63e8**b:.3f}")
print(f"4-pt LSQ floor form: E={E4:.4f} A={A4:.4g} alpha={a4:.3f}; residuals XS/S/M/L {np.round(res4,4)}; XL pred {E4 + A4*3.63e8**-a4:.3f}; LL(155M) pred {E4 + A4*1.55e8**-a4:.3f}")
