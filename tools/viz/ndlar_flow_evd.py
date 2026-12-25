"""
Plotly event display for DUNE 2x2 ndlar_flow files.

The point cloud comes from ``NDLArFlowDataset`` (exactly what get_data() hands
to the Pointcept transform pipeline); the truth overlay (true particle paths
from mc_truth/segments, interaction vertices) and the TPC outline come from
the dataset's ``NDLArFlowReader``.

Run inside the pointcept container from the repo root, e.g.

    export PYTHONPATH=$PWD
    python tools/viz/ndlar_flow_evd.py --file <FLOW.hdf5> --index 0 --out evd.html
    python tools/viz/ndlar_flow_evd.py --file <FLOW.hdf5> --event 4 --out evd.html
    python tools/viz/ndlar_flow_evd.py --file <FLOW.hdf5> --index 0 5 10 --out-dir evds/

``--index`` counts samples of the dataset (events with >= --min-hits hits);
``--event`` is the raw row in charge/events.

Plot axes: horizontal = z (beam), depth = x (drift), vertical = y.
"""

import os
import sys
import argparse
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # tools/viz -> repo root
from pointcept.datasets.ndlar_flow_reader import pdg_name  # noqa: E402

CLASS_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#7f7f7f"]
PDG_COLORS = {11: "#1f77b4", 13: "#d62728", 211: "#2ca02c", 2212: "#9467bd",
              22: "#17becf", 2112: "#8c564b", 321: "#e377c2"}
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
           "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def P(xyz):
    """detector (x,y,z) -> plot (z, x, y)."""
    xyz = np.asarray(xyz)
    return xyz[..., 2], xyz[..., 0], xyz[..., 1]


def box_edges(lo, hi):
    xs, ys, zs = [], [], []
    c = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]],
                  [lo[0], hi[1], lo[2]], [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]],
                  [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]])
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                 (0, 4), (1, 5), (2, 6), (3, 7)]:
        pz, px, py = P(np.stack([c[a], c[b]]))
        xs += list(pz) + [None]; ys += list(px) + [None]; zs += list(py) + [None]
    return xs, ys, zs


def geometry_traces(geom):
    traces = []
    xs, ys, zs = [], [], []
    for lo, hi in geom["tpcs"]:
        a, b, c = box_edges(lo, hi)
        xs += a; ys += b; zs += c
    traces.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name="TPC drift volumes",
                               line=dict(color="rgba(80,80,80,0.6)", width=2),
                               hoverinfo="skip", legendgroup="geom"))
    # cathode planes as thin translucent surfaces
    for m, xc in zip(geom["modules"], geom["cathodes"]):
        y0, y1, z0, z1 = m[0, 1], m[1, 1], m[0, 2], m[1, 2]
        traces.append(go.Mesh3d(
            x=[z0, z1, z1, z0], y=[xc] * 4, z=[y0, y0, y1, y1], i=[0, 0], j=[1, 2], k=[2, 3],
            color="orange", opacity=0.08, name="cathodes", showlegend=bool(xc == geom["cathodes"][0]),
            legendgroup="cathode", hoverinfo="skip"))
    return traces


def hit_traces(d, class_names):
    """One trace per colour mode; buttons switch between them."""
    z, x, y = P(d["coord"])
    q = d["strength"][:, 0]
    hover = [f"x={a:.1f} y={b:.1f} z={c:.1f}<br>strength={s:.2f}" for a, b, c, s in
             zip(d["coord"][:, 0], d["coord"][:, 1], d["coord"][:, 2], q)]
    if "truth_pdg" in d:
        hover = [h + f"<br>pdg={pdg_name(p)} traj={t} vtx={v}<br>frac={f:.2f}" for h, p, t, v, f in
                 zip(hover, d["truth_pdg"], d["truth_file_traj_id"], d["truth_vertex_id"], d["truth_seg_frac"])]
    mk = dict(size=2)
    modes = {}
    modes["charge"] = [go.Scatter3d(x=z, y=x, z=y, mode="markers", name="hits (log strength)",
                                    marker=dict(mk, color=np.log10(np.clip(q, 1e-3, None)), colorscale="Viridis",
                                                colorbar=dict(title="log10 strength", x=1.0, len=0.5)),
                                    text=hover, hoverinfo="text")]
    has_truth = (d["segment"] >= 0).any()
    if has_truth:
        tr = []
        for c, nm in enumerate(class_names):
            m = d["segment"] == c
            if m.any():
                tr.append(go.Scatter3d(x=z[m], y=x[m], z=y[m], mode="markers", name=f"hits: {nm}",
                                       marker=dict(mk, color=CLASS_COLORS[c % len(CLASS_COLORS)]),
                                       text=[hover[i] for i in np.nonzero(m)[0]], hoverinfo="text"))
        m = d["segment"] < 0
        if m.any():
            tr.append(go.Scatter3d(x=z[m], y=x[m], z=y[m], mode="markers", name="hits: no truth",
                                   marker=dict(mk, color="black"), hoverinfo="skip"))
        modes["semantic"] = tr
        inst = d["instance"]
        col = np.array([PALETTE[i % len(PALETTE)] if i >= 0 else "black" for i in inst])
        modes["instance"] = [go.Scatter3d(x=z, y=x, z=y, mode="markers", name="hits: by trajectory",
                                          marker=dict(mk, color=col), text=hover, hoverinfo="text")]
        it = d["interaction"]
        tr = []
        for k in np.unique(it):
            m = it == k
            nm = "no truth" if k < 0 else f"interaction {k} ({'in LAr' if d['origin'][m][0] == 1 else 'outside/rock'})"
            tr.append(go.Scatter3d(x=z[m], y=x[m], z=y[m], mode="markers", name=f"hits: {nm}",
                                   marker=dict(mk, color="black" if k < 0 else PALETTE[k % len(PALETTE)]),
                                   text=[hover[i] for i in np.nonzero(m)[0]], hoverinfo="text"))
        modes["interaction"] = tr
    return modes


def truth_traces(reader, mc_event_id, geom, min_edep=1.0, show_all_primaries=True):
    """True particle paths: chains of mc_truth/segments grouped per trajectory."""
    trows, traj, srows, segs, seg_traj = reader.spill_trajectories(mc_event_id)
    traces = []
    if len(segs) == 0:
        return traces
    edep = {}
    for r, e in zip(seg_traj, segs["dE"]):
        edep[r] = edep.get(r, 0.0) + float(e)
    row2i = {int(r): i for i, r in enumerate(trows)}
    shown = 0
    low_x, low_y, low_z = [], [], []
    for r in np.unique(seg_traj):
        m = seg_traj == r
        s = segs[m]
        s = s[np.argsort(s["t_start"])]
        i = row2i.get(int(r), None)
        pdg = int(s["pdg_id"][0])
        xs, ys, zs = [], [], []
        for a in s:
            pz, px, py = P(np.array([[a["x_start"], a["y_start"], a["z_start"]], [a["x_end"], a["y_end"], a["z_end"]]]))
            xs += list(pz) + [None]; ys += list(px) + [None]; zs += list(py) + [None]
        if edep[r] < min_edep:
            low_x += xs; low_y += ys; low_z += zs
            continue
        if i is not None:
            t = traj[i]
            info = (f"{pdg_name(pdg)} file_traj_id={t['file_traj_id']} traj_id={t['traj_id']}<br>"
                    f"parent={t['parent_id']} primary={bool(t['primary'])} vtx={t['vertex_id']}<br>"
                    f"E_start={t['E_start']:.1f} MeV  dE(in LAr)={edep[r]:.1f} MeV")
        else:
            info = f"{pdg_name(pdg)} dE={edep[r]:.1f} MeV"
        col = PDG_COLORS.get(abs(pdg), "#bcbd22")
        traces.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name=f"true {pdg_name(pdg)} ({edep[r]:.0f} MeV)",
                                   line=dict(color=col, width=5 if (i is not None and traj[i]["primary"]) else 3),
                                   text=info, hoverinfo="text", legendgroup="truth", showlegend=shown < 30))
        shown += 1
    if low_x:
        traces.append(go.Scatter3d(x=low_x, y=low_y, z=low_z, mode="lines", name=f"true, dE<{min_edep} MeV",
                                   line=dict(color="rgba(120,120,120,0.5)", width=2), hoverinfo="skip",
                                   legendgroup="truth", visible="legendonly"))
    return traces


def vertex_traces(reader, mc_event_id, geom, margin=50.0):
    irows, inter = reader.spill_interactions(mc_event_id)
    if len(inter) == 0:
        return []
    v = np.stack([inter["x_vert"], inter["y_vert"], inter["z_vert"]], 1)
    lo, hi = geom["lar_bounds"]
    near = np.all((v > lo - margin) & (v < hi + margin), axis=1)
    if not near.any():
        return []
    pz, px, py = P(v[near])
    txt = [f"vertex_id={a['vertex_id']}<br>nu_pdg={a['nu_pdg']} Enu={a['Enu']:.0f} MeV<br>"
           f"CC={a['isCC']} reaction={a['reaction']} target={a['target']}"
           for a in inter[near]]
    return [go.Scatter3d(x=pz, y=px, z=py, mode="markers", name="true interaction vertices",
                         marker=dict(size=6, symbol="diamond", color="gold", line=dict(color="black", width=1)),
                         text=txt, hoverinfo="text")]


def make_figure(ds, idx, min_edep=1.0, truth=True):
    d = ds.get_data(idx)
    reader = ds.reader(d["file"])
    geom = reader.geometry()
    modes = hit_traces(d, ds.class_names or [])
    fixed = geometry_traces(geom)
    mc_ev = d.get("mc_event_id", -1)
    if truth and mc_ev is not None and mc_ev >= 0:
        fixed += truth_traces(reader, mc_ev, geom, min_edep=min_edep)
        fixed += vertex_traces(reader, mc_ev, geom)

    fig = go.Figure()
    mode_slices = {}
    for nm, trs in modes.items():
        start = len(fig.data)
        for t in trs:
            t.visible = nm == "charge"
            fig.add_trace(t)
        mode_slices[nm] = (start, len(fig.data))
    nmode = len(fig.data)
    for t in fixed:
        fig.add_trace(t)
    buttons = []
    for nm, (a, b) in mode_slices.items():
        vis = [a <= i < b for i in range(nmode)]
        vis += [t.visible if t.visible is not None else True for t in fig.data[nmode:]]
        buttons.append(dict(label=f"hits: {nm}", method="restyle", args=[{"visible": vis}]))
    title = (f"{d['name']}  |  charge event {d['event']}  |  MC spill {mc_ev}  |  {len(d['coord'])} hits"
             f"  |  strength = {ds.strength_key}")
    lo, hi = geom["lar_bounds"]
    pad = 5
    fig.update_layout(
        title=title, template="plotly_white", height=850,
        legend=dict(itemsizing="constant", font=dict(size=10)),
        updatemenus=[dict(buttons=buttons, direction="down", x=0.0, y=1.06, xanchor="left")],
        scene=dict(
            xaxis=dict(title="z (beam) [cm]", range=[lo[2] - pad, hi[2] + pad]),
            yaxis=dict(title="x (drift) [cm]", range=[lo[0] - pad, hi[0] + pad]),
            zaxis=dict(title="y (up) [cm]", range=[lo[1] - pad, hi[1] + pad]),
            aspectmode="manual", aspectratio=dict(x=1, y=1, z=1),
            camera=dict(eye=dict(x=-1.4, y=-1.6, z=0.8)),
        ),
    )
    return fig, d


def build_dataset_for_file(path, min_hits, strength_key):
    from pointcept.datasets import build_dataset
    import tempfile
    lst = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    lst.write(os.path.abspath(path) + "\n"); lst.close()
    return build_dataset(dict(type="NDLArFlowDataset", split="evd", data_root="/",
                              data_list_file=lst.name, min_hits=min_hits,
                              strength_key=strength_key, return_truth=True, transform=None))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--index", type=int, nargs="+", help="dataset sample index(es)")
    g.add_argument("--event", type=int, nargs="+", help="charge/events row(s)")
    p.add_argument("--min-hits", type=int, default=10)
    p.add_argument("--strength", default="Q", choices=["Q", "E", "Q_raw"])
    p.add_argument("--min-edep", type=float, default=1.0,
                   help="true paths with less deposited energy (MeV) are grouped and hidden")
    p.add_argument("--no-truth", action="store_true")
    p.add_argument("--out", default=None, help="html file (single event)")
    p.add_argument("--out-dir", default=".", help="directory for multiple events")
    a = p.parse_args()

    ds = build_dataset_for_file(a.file, a.min_hits if a.event is None else 0, a.strength)
    if a.event is not None:
        lut = {ev: i for i, (_, ev) in enumerate(ds.data_list)}
        idxs = [lut[e] for e in a.event]
    else:
        idxs = a.index or [0]
    for idx in idxs:
        fig, d = make_figure(ds, idx, min_edep=a.min_edep, truth=not a.no_truth)
        out = a.out if (a.out and len(idxs) == 1) else os.path.join(a.out_dir, f"evd_{d['name']}.html")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        html = fig.to_html(include_plotlyjs="cdn", full_html=True)
        html = "<!DOCTYPE html>\n" + html.replace(
            '<head><meta charset="utf-8" />',
            '<head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>2x2 evd {d['name']}</title>", 1)
        with open(out, "w") as fout:
            fout.write(html)
        print("wrote", out)


if __name__ == "__main__":
    main()
