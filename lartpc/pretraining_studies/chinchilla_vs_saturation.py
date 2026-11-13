#!/usr/bin/env python3
"""Chinchilla-with-floor (E + A/N^a + B/D^b) vs the saturating D_eff(R*) form on the 12 loss cells (PI question 2026-11-11).
Run from the repo root inside the analysis container (see fit_compute_surface.py). Prints fits, residuals, out-of-sample
predictions, an rms profile over the floor E, and the floor-independent successive-drop test."""
import sys, itertools, numpy as np
sys.path.insert(0, "lartpc/pretraining_studies")
import fit_compute_surface as F
from scipy.optimize import least_squares
np.set_printoptions(precision=4, suppress=True)

def chin_fit(n, d, y, Efix=None, Emin=-10):
    """E + A/N^a + B/D^b, E free (or fixed). Emin: lower bound on the free floor (default -10 = the 2026-11-11 fits)."""
    best=None
    for a0,b0,lA0,lB0 in itertools.product([0.1,0.3,0.7],[0.1,0.4,0.8,1.5],[1,3,6],[3,6,10,16]):
        if Efix is None:
            f=lambda p: F.model(p,n,d)-y; p0=[y.min(),lA0,a0,lB0,b0]
            lb=[Emin,-20,0.01,-20,0.01]; ub=[20,30,3,40,3]; p0[0]=max(p0[0],Emin)
        else:
            f=lambda p: F.model([Efix,*p],n,d)-y; p0=[lA0,a0,lB0,b0]
            lb=[-20,0.01,-20,0.01]; ub=[30,3,40,3]
        try: r=least_squares(f,p0,bounds=(lb,ub),max_nfev=20000)
        except Exception: continue
        if best is None or r.cost<best.cost: best=r
    p = best.x if Efix is None else np.r_[Efix,best.x]
    return p, best.fun

def sat_fit(n,d,y):
    def f(p,n_,d_):
        E,lA,a,lB,b,lRs=p
        return E+np.exp(lA)*n_**(-a)+np.exp(lB)*F.deff(d_,np.exp(lRs))**(-b)
    best=None
    for a0,b0,lRs0 in itertools.product([0.2,0.4,0.7],[0.1,0.4,0.7],[np.log(2),np.log(6),np.log(20)]):
        try:
            r=least_squares(lambda p:f(p,n,d)-y,[y.min(),4,a0,5,b0,lRs0],
                bounds=([0,-20,0.01,-20,0.05,np.log(0.5)],[10,30,3,40,3,np.log(200)]),max_nfev=40000)
        except Exception: continue
        if best is None or r.cost<best.cost: best=r
    return best.x,best.fun,f

def main():
  for axis in ("heldout","trainlog"):
    keys,n,d,y=F.arrays(axis,list(F.AXES[axis]))
    names=[F.cell(axis,k) for k in keys]
    print(f"\n===== {axis}: {len(keys)} cells =====")
    pc,rc=chin_fit(n,d,y); ps,rs,fs=sat_fit(n,d,y)
    print(f"Chinchilla+E : E {pc[0]:.3f} A {np.exp(pc[1]):.3g} alpha {pc[2]:.3f} B {np.exp(pc[3]):.3g} beta {pc[4]:.3f}  rms {np.sqrt(np.mean(rc**2)):.4f} max {np.abs(rc).max():.4f}")
    print(f"Saturating   : E {ps[0]:.3f} A {np.exp(ps[1]):.3g} alpha {ps[2]:.3f} B {np.exp(ps[3]):.3g} beta {ps[4]:.3f} R* {np.exp(ps[5]):.2f}  rms {np.sqrt(np.mean(rs**2)):.4f} max {np.abs(rs).max():.4f}")
    print(f"{'cell':12s} {'y':>7s} {'chin':>7s} {'sat':>7s}")
    for nm,yy,a,b in zip(names,y,rc,rs): print(f"{nm:12s} {yy:7.3f} {a:+7.3f} {b:+7.3f}")
    # predictions
    for w,nn in [("S",F.N["S"]),("L",F.N["L"]),("XL",363e6)]:
        print(f"  pred {w}@C  chin {F.model(pc,nn,F.D['c1']):.3f}  sat {fs(ps,nn,F.D['c1']):.3f}   {w}@4C chin {F.model(pc,nn,4*F.D['c1']):.3f} sat {fs(ps,nn,4*F.D['c1']):.3f}   {w}@inf chin {pc[0]+np.exp(pc[1])*nn**-pc[2]:.3f} sat {ps[0]+np.exp(ps[1])*nn**-ps[2]+np.exp(ps[3])*(F.U*(1+np.exp(ps[5])))**-ps[4]:.3f}")
    # out of sample
    for drop in (["Lc1.lr8"],["Sc1.lr4","Sc1.lr8"],["Sc1.lr4","Sc1.lr8","Lc1.lr8"]):
        m=np.array([nm not in drop for nm in names])
        pcd,_=chin_fit(n[m],d[m],y[m]); psd,_,_=sat_fit(n[m],d[m],y[m])
        for i in np.where(~m)[0]:
            print(f"  OOS drop {drop}: {names[i]} meas {y[i]:.3f}  chin pred {F.model(pcd,n[i],d[i]):.3f} ({F.model(pcd,n[i],d[i])-y[i]:+.3f}, E {pcd[0]:.2f} beta {pcd[4]:.2f})  sat pred {fs(psd,n[i],d[i]):.3f} ({fs(psd,n[i],d[i])-y[i]:+.3f}, R* {np.exp(psd[5]):.1f})")
    # profile over E
    print("  profile Chinchilla rms vs fixed E:", end="")
    for Ef in (0.0,1.0,2.0,3.0,3.5,4.0):
        p,r=chin_fit(n,d,y,Efix=Ef); print(f"  E={Ef}: rms {np.sqrt(np.mean(r**2)):.4f} beta {p[4]:.2f}",end="")
    print()
    # drop-ratio beta consistency per width (floor-independent)
    print("  successive tier drops (floor cancels):")
    for w in ("S","M","L"):
        ts=[t for t in ("c36","c12","c4","c1") if (w,t) in F.AXES[axis]]
        ys=[F.AXES[axis][(w,t)] for t in ts]; ds=[F.D[t] for t in ts]
        dr=[ys[i]-ys[i+1] for i in range(len(ys)-1)]
        s=f"    {w}: " + " ".join(f"{ts[i]}->{ts[i+1]} {dr[i]:.3f}" for i in range(len(dr)))
        # implied beta from each consecutive pair of drops under B/D^beta
        for i in range(len(dr)-1):
            d0,d1,d2=ds[i],ds[i+1],ds[i+2]
            g=lambda b: (d1**-b-d2**-b)/(d0**-b-d1**-b) - dr[i+1]/dr[i]
            bs=np.linspace(0.005,3,6000); v=np.array([g(b) for b in bs]); j=np.argmin(np.abs(v))
            s+=f" | ratio {dr[i+1]/dr[i]:.2f} -> beta {bs[j]:.2f}"
        print(s)

if __name__ == "__main__":
    main()
