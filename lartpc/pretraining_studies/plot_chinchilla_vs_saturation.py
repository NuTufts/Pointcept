import sys, numpy as np, matplotlib
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,"lartpc/pretraining_studies")
import fit_compute_surface as F
from chinchilla_vs_saturation import chin_fit, sat_fit
COL={"XS":"#8c8c8c","S":"#1f77b4","M":"#2ca02c","L":"#d62728"}
fig,axes=plt.subplots(1,2,figsize=(13,5.6))
dd=np.logspace(np.log10(3e5),np.log10(6.5e7),300)
for ax,axis,title in zip(axes,("heldout","trainlog"),("held-out eval-mode loss (5k val events)","train-log loss (last-ninth mean)")):
    keys,n,d,y=F.arrays(axis,list(F.AXES[axis]))
    pc,rc=chin_fit(n,d,y); ps,rs,fs=sat_fit(n,d,y)
    for w in ("XS","S","M","L"):
        nn=F.N[w]
        ax.plot(dd,F.model(pc,nn,dd),ls="--",lw=1.6,color=COL[w],alpha=0.9)
        ax.plot(dd,fs(ps,nn,dd),ls="-",lw=1.8,color=COL[w],alpha=0.9)
        ks=[k for k in keys if k[0]==w]
        if ks:
            ax.scatter([F.D[k[1]] for k in ks],[F.AXES[axis][k] for k in ks],s=46,color=COL[w],edgecolor="white",lw=0.8,zorder=5,label=f"{w} ({F.N[w]/1e6:.1f}M)")
    for t,lab in (("c36","C/36"),("c12","C/12"),("c4","C/4"),("c1","C")):
        ax.axvline(F.D[t],color="0.85",lw=0.8,zorder=0); ax.text(F.D[t],ax.get_ylim()[1] if False else 0.99,lab,transform=ax.get_xaxis_transform(),ha="center",va="top",fontsize=8.5,color="0.45")
    ax.axvline(4*F.D["c1"],color="0.85",lw=0.8,ls=":",zorder=0); ax.text(4*F.D["c1"],0.99,"4C",transform=ax.get_xaxis_transform(),ha="center",va="top",fontsize=8.5,color="0.45")
    lo,hi=ax.get_ylim(); ax.set_yscale("log"); ax.set_ylim(lo/1.14,hi)   # log-log (PI 2026-11-12); extension clears the parameter box
    yt=np.arange(np.floor(lo/1.14*10)/10,hi+0.1,0.2)
    ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:.1f}"))
    ax.set_xscale("log"); ax.set_xlabel("images seen (end of each cell's annealed run, tier-tuned LR)"); ax.set_ylabel("loss (nats, log scale)")
    ax.set_title(title,fontsize=11)
    ax.grid(axis="y",color="0.92",lw=0.8); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    txt=(f"dashed: Chinchilla + floor  E {pc[0]:.2f}  α {pc[2]:.2f}  β {pc[4]:.2f}   rms {np.sqrt(np.mean(rc**2)):.3f}\n"
         f"solid:  saturating D_eff(R*)  E 0  α {ps[2]:.2f}  β {ps[4]:.2f}  R* {np.exp(ps[5]):.1f} ep   rms {np.sqrt(np.mean(rs**2)):.3f}")
    ax.text(0.02,0.03,txt,transform=ax.transAxes,fontsize=8.6,va="bottom",family="monospace",bbox=dict(fc="white",ec="0.8",alpha=0.9))
    # annotate S@4C under both forms
    nn=F.N["S"]; x4=4*F.D["c1"]
    ax.annotate(f"S@4C {F.model(pc,nn,x4):.2f}",(x4,F.model(pc,nn,x4)),xytext=(6,-10),textcoords="offset points",fontsize=8,color=COL["S"])
    ax.annotate(f"{fs(ps,nn,x4):.2f}",(x4,fs(ps,nn,x4)),xytext=(6,4),textcoords="offset points",fontsize=8,color=COL["S"])
    ax.legend(title="width (encoder params)",fontsize=8.5,title_fontsize=8.5,loc="upper right",frameon=False)
fig.suptitle("12 loss cells: Chinchilla form with a free floor (dashed) vs saturating D_eff(R*) form (solid); curves extended to 4C; log-log axes",fontsize=12)
fig.tight_layout()
out="exp/probes/analysis/chinchilla_vs_saturation_2026-11-12_loglog.png"; fig.savefig(out,dpi=150); print(out)
