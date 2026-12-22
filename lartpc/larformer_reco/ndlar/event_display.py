#!/usr/bin/env python3
"""Side-by-side 3D display of the 2x2 reco (left) and the truth (right), one HTML page with a slice selector.

  python -m lartpc.larformer_reco.ndlar.event_display --chain <chain.npz> --file-range 20:30 --n 10 --out evd.html
"""
import argparse

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .chain_io import chain_slices
from .geometry import HI
from .inputs import CLASS_NAMES
from .reco import Reco

COL = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b"]
XYZ = lambda P: dict(x=P[:, 2], y=P[:, 0], z=P[:, 1])  # noqa: E731  beam to the right, vertical up


def box():
    s = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * HI
    L = []
    for i in range(8):
        for j in range(i + 1, 8):
            if (s[i] != s[j]).sum() == 1:
                L += [s[i], s[j], np.full(3, np.nan)]
    return np.array(L)


def traces(S, out):
    """[(trace, column)] of one slice."""
    T = []
    add = lambda c, P, **k: T.append((go.Scatter3d(**XYZ(np.atleast_2d(P)), **k), c))  # noqa: E731
    used = np.zeros(len(S.pos), bool)
    for p in out["particles"]:
        used[p["hits"]] = True
        c, solid = COL[p["cls"]], p["interaction"] >= 0
        where = "primary" if p["depth"] == 0 and p["interaction"] == 0 else (
            f"interaction {p['interaction']}, depth {p['depth']}" if solid else "unattached")
        name = f"{p['cls_name']} {p['ke']:.0f} MeV{'+' if p['exits'] else ''}, {where}"
        g = f"r{p['inst_idx']}"
        add(1, S.pos[p["hits"]], mode="markers", marker=dict(size=2, color=c, opacity=.55 if solid else .25),
            name=name, legendgroup=g)
        line = p["poly"] if p["kind"] == 0 else np.stack([p["start"], p["start"] + 8 * p["direction"]])
        add(1, line, mode="lines", line=dict(color=c, width=5, dash="solid" if p["kind"] == 0 else "dash"),
            legendgroup=g, showlegend=False, hoverinfo="skip")
    if (~used).any():
        add(1, S.pos[~used], mode="markers", marker=dict(size=1.5, color="#999999"), name="hits in no particle")
    for k, I in enumerate(out["interactions"]):
        add(1, I["vertex"], mode="markers", marker=dict(size=7, color="black", symbol="diamond"),
            name=f"reco vertex {k} (score {I['score']:.2f})")
    t = S.truth
    if t.get("inter", -1) >= 0:
        tp = t["part"]
        own = t["hit_inter"] == t["inter"]
        for j, r in enumerate(tp["row"]):
            m = own & (t["hit_part"] == r)
            if m.any():
                tag = "primary" if tp["primary"][j] else ("pi0 photon" if tp["primary_pi0"][j] else "secondary")
                add(2, S.pos[m], mode="markers", marker=dict(size=2, color=COL[tp["cls"][j]]),
                    name=f"true {CLASS_NAMES[tp['cls'][j]]} {tp['ke'][j]:.0f} MeV, {tag}")
        rest = ~(own & np.isin(t["hit_part"], tp["row"]))
        if rest.any():
            add(2, S.pos[rest], mode="markers", marker=dict(size=1.5, color="#999999"), name="true: other hits")
        if (np.abs(t["vertex"]) < HI + 20).all():
            for c in (1, 2):
                add(c, t["vertex"], mode="markers", marker=dict(size=6, color="red", symbol="x"),
                    name="true vertex", showlegend=c == 2)
    for c in (1, 2):
        T.append((go.Scatter3d(**XYZ(box()), mode="lines", line=dict(color="#bbbbbb", width=1), hoverinfo="skip",
                               showlegend=False), c))
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", required=True)
    ap.add_argument("--file-range", default="0:5")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--min-true", type=int, default=3, help="slices with at least this many true particles")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = Reco()
    fig = make_subplots(1, 2, specs=[[{"type": "scene"}] * 2], subplot_titles=("Reco", "Truth"), horizontal_spacing=.01)
    groups, titles, seen = [], [], set()
    for S in chain_slices(a.chain, [int(x) for x in a.file_range.split(":")]):
        t = S.truth
        if not t.get("in_lar") or np.sum(np.isin(t["part"]["row"], t["hit_part"])) < a.min_true:
            continue
        if (S.file, S.spill, t["inter"]) in seen:
            continue
        seen.add((S.file, S.spill, t["inter"]))
        tr = traces(S, R(S))
        groups.append((len(fig.data), len(tr)))
        for x, c in tr:
            x.visible = len(titles) == 0
            fig.add_trace(x, 1, c)
        titles.append(f"file {S.file.split('.')[-3]} spill {S.spill}: {'CC' if t['isCC'] else 'NC'}, "
                      f"Enu {t['Enu'] / 1000 if t['Enu'] > 100 else t['Enu']:.1f} GeV, p(nu) {S.p_nu:.2f}")
        if len(titles) >= a.n:
            break
    N = len(fig.data)
    btn = [dict(label=t, method="update", args=[{"visible": [g[0] <= i < g[0] + g[1] for i in range(N)]}])
           for t, g in zip(titles, groups)]
    ax = lambda t, h: dict(title=t, range=[-h - 3, h + 3])  # noqa: E731
    sc = dict(xaxis=ax("z beam (cm)", HI[2]), yaxis=ax("x drift (cm)", HI[0]), zaxis=ax("y up (cm)", HI[1]),
              aspectmode="cube")
    fig.update_layout(scene=sc, scene2=sc, height=760, margin=dict(l=0, r=0, t=80, b=0),
                      updatemenus=[dict(buttons=btn, x=0, xanchor="left", y=1.12)], legend=dict(itemsizing="constant"))
    fig.write_html(a.out, include_plotlyjs=True)
    print(len(titles), "slices ->", a.out)


if __name__ == "__main__":
    main()
