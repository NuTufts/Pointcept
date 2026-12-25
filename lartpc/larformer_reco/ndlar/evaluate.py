"""Truth comparison of the 2x2 reco, shared by the true-slice and chain inputs."""
import numpy as np

from .geometry import wall_dist
from .inputs import CLASS_NAMES


def _d(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def match(S, out, min_hits=3, iou_min=0.5):
    """Per true particle (>= min_hits hits in the slice): the reco particle with the best IoU, if >= iou_min.
    Returns (true particle records, slice record)."""
    t = S.truth
    if t.get("inter", -1) < 0:
        return [], None
    tp, hp = t["part"], np.where(t["hit_inter"] == t["inter"], t["hit_part"], -1)
    R = out["particles"]
    recs = []
    for j, row in enumerate(tp["row"]):
        th = np.nonzero(hp == row)[0]
        if len(th) < min_hits:
            continue
        best, bi = 0.0, -1
        for ri, r in enumerate(R):
            n = np.isin(r["hits"], th, assume_unique=True).sum()
            v = n / (len(r["hits"]) + len(th) - n)
            if v > best:
                best, bi = v, ri
        r = R[bi] if best >= iou_min else None
        te = tp["traj_end"][j]
        td = tp["traj_disp"][j]
        u = td / (np.linalg.norm(td) + 1e-9)
        vs = np.asarray(tp["vis_start"][j], float)
        rec = dict(file=S.file, spill=S.spill, row=int(row), in_lar=bool(t["in_lar"]), cls=int(tp["cls"][j]), ke=tp["ke"][j], n_hits=len(th), primary=bool(tp["primary"][j]),
                   primary_pi0=bool(tp["primary_pi0"][j]), contained=bool(wall_dist(te)[0] > 0),
                   iou=best, found=r is not None, attached=False, at_primary=False, reco_cls=-1, start_err=np.nan,
                   cos=np.nan, reco_ke=np.nan, method=-1, true_len=_d(tp["vis_end"][j], vs), reco_len=np.nan,
                   swapped=False)
        if r is not None:
            ve = np.asarray(tp["vis_end"][j], float)
            rec.update(attached=r["interaction"] >= 0, at_primary=r["interaction"] == 0 and r["depth"] == 0,
                       reco_cls=r["cls"], start_err=_d(r["start"], vs), cos=float(np.dot(r["direction"], u)),
                       reco_ke=r["ke"], method=r["method"], reco_len=r["length"],
                       swapped=bool(rec["cls"] >= 2 and r["kind"] == 0 and _d(r["start"], ve) < _d(r["start"], vs)))
        recs.append(rec)
    I = out["interactions"]
    v = t["vertex"]
    s = dict(in_lar=bool(t["in_lar"]), file=S.file, spill=S.spill, inter=t["inter"],
             n_own=float((t["hit_inter"] == t["inter"]).sum()), purity=float(np.mean(t["hit_inter"] == t["inter"])),
             n_true=len(recs), n_int=len(I), vtx_err=_d(I[0]["vertex"], v) if I else np.nan,
             vtx_err_best=min([_d(i["vertex"], v) for i in I], default=np.nan),
             cand_err=_d(S.vertex_cands[0][0], v) if S.vertex_cands else np.nan,
             Enu=t["Enu"], isCC=t["isCC"], e_vis=I[0]["e_vis"] if I else np.nan,
             n_prim_true=sum(r["primary"] for r in recs), n_prim_reco=I[0]["n_primary"] if I else 0,
             n_part=len(R), n_unattached=sum(r["interaction"] < 0 for r in R))
    return recs, s


def true_interactions(files, min_hits=20):
    """[(file, spill, interaction)] of the in-LAr nu interactions with >= min_hits hits, the efficiency denominator."""
    import h5py
    out = []
    for f in files:
        with h5py.File(f, "r") as g:
            sp, I = g["spill"][:], g["inter"][:]
        for si in np.nonzero(sp["n_in_lar_nu"] > 0)[0]:
            a, n = int(sp["inter_start"][si]), int(sp["inter_count"][si])
            out += [(f, int(si), int(k)) for k in
                    np.nonzero(I["in_lar"][a:a + n] & (I["n_hits"][a:a + n] >= min_hits))[0]]
    return out


def interaction_efficiency(S, truth):
    """Per true interaction: is there a slice matched to it, a reco interaction, a vertex within 3 cm."""
    best = {}
    for f, sp, k, e, c in zip(S["file"], S["spill"], S["inter"], S["vtx_err"], S["n_own"]):
        o = best.get((f, int(sp), int(k)))
        best[(f, int(sp), int(k))] = min(e if np.isfinite(e) else np.inf, o if o is not None else np.inf)
    n = len(truth)
    v = np.array([best.get(t, np.nan) for t in truth])
    return (f"true in-LAr nu interactions (>= 20 hits) {n}: with a matched slice {np.mean(~np.isnan(v)):.3f}, "
            f"reconstructed {np.mean(np.isfinite(v)):.3f}, vertex within 3 cm {np.mean(np.nan_to_num(v, nan=np.inf) < 3):.3f}")


def end_to_end(P, T):
    """Efficiency per true particle (T: the particle columns of a --truth-list run on the same files), slicing losses
    included: found in some slice, with the right class, and tagged primary (vertex prongs only)."""
    key = lambda X: list(zip(X["file"], X["spill"], X["row"]))  # noqa: E731
    f, c, a = set(), set(), set()
    for k, x, y, z, w in zip(key(P), P["found"], P["reco_cls"], P["cls"], P["at_primary"]):
        if x:
            f.add(k)
            c.update([k] if y == z else [])
            a.update([k] if y == z and w else [])
    tk, pr = key(T), T["primary"] | T["primary_pi0"]
    L = ["end to end, per true particle: class (all: n, found, right class) (vertex prongs: n, found, right class, "
         "right class and tagged primary)"]
    for i in range(5):
        m = T["cls"] == i
        o = []
        for sel, sets in ((m, (f, c)), (m & pr, (f, c, a))):
            ks = [k for k, x in zip(tk, sel) if x]
            o.append(f"{len(ks):5d} " + " ".join(f"{np.mean([k in s for k in ks]):.3f}" for s in sets))
        L.append(f"  {CLASS_NAMES[i]:5s} {o[0]} | {o[1]}")
    return "\n".join(L)


def table(recs):
    """Columns of the per-particle records as arrays."""
    return {k: np.array([r[k] for r in recs]) for k in recs[0]} if recs else {}


def report(P, S):
    """Text summary for slices matched to an in-LAr nu interaction. P: per-particle columns, S: per-slice columns."""
    L = [f"{len(S['in_lar'])} slices with truth, {S['in_lar'].sum()} of them in-LAr nu (used below)"]
    P = {k: v[P["in_lar"]] for k, v in P.items()}
    S = {k: v[S["in_lar"]] for k, v in S.items()}
    ok = np.isfinite(S["vtx_err"])
    f = lambda x, c: np.nan if not len(x) else float(np.mean(x < c))  # noqa: E731
    L.append(f"slices {len(ok)}; with an interaction {ok.mean():.3f}; more than one {np.mean(S['n_int'] > 1):.3f}")
    for k, n in (("cand_err", "best-scored vertex candidate"), ("vtx_err", "first interaction"),
                 ("vtx_err_best", "best of the interactions")):
        e = np.where(np.isfinite(S[k]), S[k], np.inf)
        L.append(f"  vertex, {n:29s}: median {np.median(e):5.2f} cm, within 3 cm {f(e, 3):.3f}, 10 cm {f(e, 10):.3f}")
    pr, fd = P["primary"] | P["primary_pi0"], P["found"]
    a = P["at_primary"] & fd
    L.append(f"primary tag (first interaction, depth 0), found particles: efficiency {a[pr & fd].mean():.3f}, "
             f"purity {pr[a].mean():.3f}")
    sec = P["at_primary"] & fd & ~pr
    for c in range(5):
        k, w = pr & fd & (P["cls"] == c), fd & ~pr & (P["cls"] == c)
        if k.sum() >= 5:
            L.append(f"  {CLASS_NAMES[c]:5s} primary (or pi0 photon) n {k.sum():5d}: tagged primary {a[k].mean():.3f}, "
                     f"attached {P['attached'][k].mean():.3f}" + (f" | secondary n {w.sum():5d}: tagged primary "
                     f"{sec[w].mean():.3f}, attached {P['attached'][w].mean():.3f}" if w.any() else ""))
    L.append("class      n  found right-class attached | start err med  <1cm  <3cm >10cm | cos>0.95 | swapped | KE bias, "
             "resolution (range; contained)  (calo)")
    for c in list(range(6)) + [-1]:
        m = P["cls"] == c if c >= 0 else np.ones(len(fd), bool)
        if m.sum() < 5:
            continue
        g = m & fd
        e = P["start_err"][g]
        e = e[np.isfinite(e)]
        res = []
        for w in (0, 1):
            k = g & (P["method"] == w) & (P["reco_cls"] == P["cls"]) & P["contained"]
            if k.sum() >= 20:
                q = np.percentile(P["reco_ke"][k] / P["ke"][k] - 1, [16, 50, 84])
                res.append(f"{q[1]:+.2f}, {(q[2] - q[0]) / 2:.2f} (n {k.sum()})")
            else:
                res.append("-")
        lg = g & (P["cls"] >= 2) & (P["true_len"] > 5)
        L.append(f"{CLASS_NAMES[c] if c >= 0 else 'all':5s} {m.sum():6d}  {fd[m].mean():.3f}  "
                 f"{(P['reco_cls'][g] == P['cls'][g]).mean():.3f}   {P['attached'][g].mean():.3f}    | "
                 f"{np.median(e):6.2f}       {f(e, 1):.3f} {f(e, 3):.3f} {np.mean(e > 10):.3f} | "
                 f"{np.mean(P['cos'][g] > .95):.3f}    | {P['swapped'][lg].mean() if lg.any() else np.nan:.3f}   | "
                 + "  ".join(res))
    return "\n".join(L)
