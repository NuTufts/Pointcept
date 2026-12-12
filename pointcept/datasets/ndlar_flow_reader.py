"""
Reader for DUNE ND-LAr / 2x2 ``ndlar_flow`` (h5flow) HDF5 files.

Pure numpy + h5py (no torch, no pointcept imports) so it can be used from
notebooks, event displays and the Pointcept dataset alike.

Format notes (see dune2x2/docs/2x2_FLOW_FORMAT.md for the full write-up):

* Every table lives at ``<group>/data`` as a structured array.
* Links between tables are h5flow references:
    ``<A>/ref/<B>/ref``        (M, 2) uint32 pairs  [row in A, row in B]
    ``<A>/ref/<B>/ref_region`` (len(A),) (start, stop) slice into that ref
  The ``ref`` array is stored only once, under one of the two directions.
  The other direction only has ``ref_region`` and shares the same array with
  the columns swapped. The region is a *bounding* slice: rows inside it must
  still be filtered on the first column.
* One ``charge/events`` row == one triggered beam spill readout window.
* ``mc_truth/calib_final_hit_backtrack`` is row-aligned with
  ``charge/calib_final_hits`` (no ref needed). Its ``segment_ids`` are values
  of ``mc_truth/segments['segment_id']`` (NOT row numbers). Its
  ``file_traj_ids`` are, despite the name, per-spill ``traj_id`` values in
  MiniRun6.5, so we go hit -> segment -> segment['file_traj_id'] ->
  trajectory instead.
"""

import os
import numpy as np
import h5py

# Units: positions in cm, times in ticks of 0.1 us for t_drift, Q in ke-,
# E in MeV (calibrated with a constant recombination factor).

PDG_NAMES = {
    11: "e-", -11: "e+", 13: "mu-", -13: "mu+", 211: "pi+", -211: "pi-",
    111: "pi0", 2212: "p", 2112: "n", 22: "gamma", 321: "K+", -321: "K-",
    130: "K0L", 310: "K0S", 12: "nu_e", -12: "anti-nu_e", 14: "nu_mu",
    -14: "anti-nu_mu", 3122: "Lambda",
}


def pdg_name(pdg):
    pdg = int(pdg)
    if pdg in PDG_NAMES:
        return PDG_NAMES[pdg]
    if abs(pdg) > 1000000000:
        z = (abs(pdg) // 10000) % 1000
        a = (abs(pdg) // 10) % 1000
        return f"nucleus(Z={z},A={a})"
    return str(pdg)


class NDLArFlowReader:
    """Random access, per-spill reader for one ndlar_flow file.

    Args:
        path: path to the ``*.FLOW.hdf5`` file.
        hit_dset: which hit table to use; ``charge/calib_final_hits``
            (default, merged hits) or ``charge/calib_prompt_hits``.
    """

    EVENTS = "charge/events"

    def __init__(self, path, hit_dset="charge/calib_final_hits"):
        self.path = path
        self.hit_dset = hit_dset
        self._f = None
        self._pid = None
        self._seg_order = None
        self._traj_lookup = None
        self._geom = None

    # ------------------------------------------------------------------ io
    @property
    def f(self):
        # re-open after fork (DataLoader workers) so handles are not shared
        if self._f is None or self._pid != os.getpid():
            self._f = h5py.File(self.path, "r")
            self._pid = os.getpid()
        return self._f

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_f"] = None
        state["_pid"] = None
        return state

    @property
    def is_mc(self):
        return "mc_truth" in self.f and "segments" in self.f["mc_truth"]

    @property
    def backtrack_dset(self):
        name = os.path.basename(self.hit_dset)  # calib_final_hits
        return "mc_truth/" + name[:-1] + "_backtrack"  # calib_final_hit_backtrack

    def __len__(self):
        return self.f[self.EVENTS + "/data"].shape[0]

    # ------------------------------------------------------------ refs
    def _ref(self, a, b):
        """Return (ref_pairs [A,B], ref_region over A) for the link A->B."""
        g = self.f[f"{a}/ref/{b}"]
        region = g["ref_region"]
        if "ref" in g:
            return g["ref"], region, False
        return self.f[f"{b}/ref/{a}/ref"], region, True

    def deref(self, a, b, i):
        """Rows of table ``b`` linked to row ``i`` of table ``a``."""
        ref, region, reverse = self._ref(a, b)
        s = region[i]
        if s["stop"] <= s["start"]:
            return np.zeros(0, dtype=np.int64)
        pairs = ref[s["start"]:s["stop"]]
        if reverse:
            pairs = pairs[:, ::-1]
        return pairs[pairs[:, 0] == i, 1].astype(np.int64)

    def event_hit_rows(self, ev):
        return self.deref(self.EVENTS, self.hit_dset, ev)

    def n_hits_per_event(self):
        """Number of hits per event, from the ref region (cheap)."""
        ref, region, reverse = self._ref(self.EVENTS, self.hit_dset)
        region = region[:]
        return (region["stop"] - region["start"]).astype(np.int64)

    @staticmethod
    def _read_rows(dset, rows):
        if len(rows) == 0:
            return dset[0:0]
        lo, hi = int(rows.min()), int(rows.max()) + 1
        if hi - lo == len(rows):  # contiguous, the usual case
            return dset[lo:hi]
        return dset[lo:hi][rows - lo]

    # ------------------------------------------------------------ hits
    def event_hits(self, ev):
        """Structured array of the event's hits (fields x,y,z,t_drift,Q,E,...)."""
        rows = self.event_hit_rows(ev)
        return rows, self._read_rows(self.f[self.hit_dset + "/data"], rows)

    # ----------------------------------------------------------- truth
    def _segment_index(self):
        if self._seg_order is None:
            sid = self.f["mc_truth/segments/data"]["segment_id"]
            order = np.argsort(sid, kind="stable")
            self._seg_order = (sid[order], order)
        return self._seg_order

    def segment_rows_from_ids(self, segment_ids):
        """Map segment_id values -> rows of mc_truth/segments (-1 if absent)."""
        sorted_ids, order = self._segment_index()
        segment_ids = np.asarray(segment_ids)
        pos = np.searchsorted(sorted_ids, segment_ids)
        pos = np.clip(pos, 0, len(sorted_ids) - 1)
        rows = order[pos]
        ok = (sorted_ids[pos] == segment_ids) & (segment_ids >= 0)
        return np.where(ok, rows, -1)

    def _traj_index(self):
        if self._traj_lookup is None:
            ftid = self.f["mc_truth/trajectories/data"]["file_traj_id"]
            order = np.argsort(ftid, kind="stable")
            self._traj_lookup = (ftid[order], order)
        return self._traj_lookup

    def traj_rows_from_file_traj_ids(self, file_traj_ids):
        sorted_ids, order = self._traj_index()
        q = np.asarray(file_traj_ids)
        pos = np.clip(np.searchsorted(sorted_ids, q), 0, len(sorted_ids) - 1)
        rows = order[pos]
        return np.where(sorted_ids[pos] == q, rows, -1)

    def hit_truth(self, hit_rows):
        """Per-hit truth from the backtrack table.

        Returns dict with, per hit:
            mc_event_id   spill id in the MC (``event_id`` in mc_truth tables)
            seg_row       row in mc_truth/segments of the largest contributor
            seg_frac      charge fraction carried by that segment
            traj_row      row in mc_truth/trajectories of that segment's track
            file_traj_id  unique trajectory id within the file
            vertex_id     interaction (vertex) id of that trajectory
            pdg           PDG code of the depositing particle
        and ``n_contrib`` (number of contributing segments).
        """
        n = len(hit_rows)
        out = dict(
            mc_event_id=np.full(n, -1, np.int64), seg_row=np.full(n, -1, np.int64),
            seg_frac=np.zeros(n, np.float32), traj_row=np.full(n, -1, np.int64),
            file_traj_id=np.full(n, -1, np.int64), vertex_id=np.full(n, -1, np.int64),
            pdg=np.zeros(n, np.int32), n_contrib=np.zeros(n, np.int32),
        )
        if n == 0 or not self.is_mc:
            return out
        bt = self._read_rows(self.f[self.backtrack_dset + "/data"], hit_rows)
        frac = bt["fraction"]
        sids = bt["segment_ids"]
        frac = np.where(sids >= 0, frac, -np.inf)
        j = np.argmax(frac, axis=1)
        best = sids[np.arange(n), j]
        out["mc_event_id"] = bt["event_ids"][:, 0]
        out["seg_frac"] = np.where(best >= 0, bt["fraction"][np.arange(n), j], 0).astype(np.float32)
        out["n_contrib"] = (sids >= 0).sum(1).astype(np.int32)
        seg_rows = self.segment_rows_from_ids(best)
        out["seg_row"] = seg_rows
        ok = seg_rows >= 0
        if ok.any():
            segs = self._read_rows(self.f["mc_truth/segments/data"], np.unique(seg_rows[ok]))
            # map back
            urows = np.unique(seg_rows[ok])
            k = np.searchsorted(urows, seg_rows[ok])
            out["file_traj_id"][ok] = segs["file_traj_id"][k]
            out["vertex_id"][ok] = segs["vertex_id"][k]
            out["pdg"][ok] = segs["pdg_id"][k]
            out["traj_row"][ok] = self.traj_rows_from_file_traj_ids(segs["file_traj_id"][k])
        return out

    def event_mc_event_id(self, ev, hit_truth=None):
        """MC spill id for a charge event (via raw_events -> interactions)."""
        raw = self.deref(self.EVENTS, "charge/raw_events", ev)
        if len(raw) and "mc_truth" in self.f["charge/raw_events/ref"]:
            irows = self.deref("charge/raw_events", "mc_truth/interactions", int(raw[0]))
            if len(irows):
                return int(self.f["mc_truth/interactions/data"][int(irows[0])]["event_id"])
        if hit_truth is not None:
            ids = hit_truth["mc_event_id"][hit_truth["mc_event_id"] >= 0]
            if len(ids):
                return int(np.bincount(ids).argmax())
        return -1

    def spill_interactions(self, mc_event_id):
        inter = self.f["mc_truth/interactions/data"]
        eid = inter["event_id"]
        rows = np.nonzero(eid == mc_event_id)[0]
        return rows, inter[rows] if len(rows) else inter[0:0]

    def spill_trajectories(self, mc_event_id):
        """All trajectories and segments of an MC spill.

        Returns (traj_rows, traj_table, seg_rows, seg_table, seg_traj_row) where
        seg_traj_row gives, for each segment, its row in mc_truth/trajectories.
        """
        t_eid = self.f["mc_truth/trajectories/data"]["event_id"]
        trows = np.nonzero(t_eid == mc_event_id)[0]
        traj = self._read_rows(self.f["mc_truth/trajectories/data"], trows)
        s_eid = self.f["mc_truth/segments/data"]["event_id"]
        srows = np.nonzero(s_eid == mc_event_id)[0]
        segs = self._read_rows(self.f["mc_truth/segments/data"], srows)
        seg_traj = self.traj_rows_from_file_traj_ids(segs["file_traj_id"])
        return trows, traj, srows, segs, seg_traj

    # -------------------------------------------------------- geometry
    def geometry(self):
        """Active-volume geometry in cm.

        Returns dict with
          lar_bounds  (2,3) min/max of the whole LAr active region
          modules     (4,2,3) module readout bounds (min, max)
          tpcs        (8,2,3) drift-volume boxes, ordered by io_group 1..8
          anodes      x positions of the anode planes
          cathodes    x positions of the cathode planes
        """
        if self._geom is not None:
            return self._geom
        a = self.f["geometry_info"].attrs
        lar = np.array(a["lar_detector_bounds"], dtype=np.float64)
        mods = np.array(a["module_RO_bounds"], dtype=np.float64)
        cath_t = float(a["cathode_thickness"])
        tpcs = []
        cathodes = []
        for m in mods:
            xc = 0.5 * (m[0, 0] + m[1, 0])
            cathodes.append(xc)
            hi = m.copy(); hi[0, 0] = xc + 0.5 * cath_t      # anode at +x side
            lo = m.copy(); lo[1, 0] = xc - 0.5 * cath_t      # anode at -x side
            # io_group order (checked against hit x ranges in MiniRun6.5):
            # odd io_group = half at larger x, even = half at smaller x,
            # modules in module_RO_bounds order -> io_groups (1,2),(3,4),...
            tpcs += [hi, lo]
        anodes = sorted(set(np.round(np.concatenate([mods[:, 0, 0], mods[:, 1, 0]]), 4).tolist()))
        self._geom = dict(lar_bounds=lar, modules=mods, tpcs=np.array(tpcs),
                          anodes=np.array(anodes), cathodes=np.array(cathodes),
                          drift_direction=str(a["drift_direction"]),
                          beam_direction=str(a["beam_direction"]))
        return self._geom

    def in_active_volume(self, xyz):
        g = self.geometry()["lar_bounds"]
        xyz = np.asarray(xyz)
        return np.all((xyz >= g[0]) & (xyz <= g[1]), axis=-1)
