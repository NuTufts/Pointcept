"""
DUNE 2x2 / ND-LAr ndlar_flow dataset for Pointcept.

One sample == one ``charge/events`` row (one triggered beam-spill readout) of
an ndlar_flow ``*.FLOW.hdf5`` file. Points are the 3D charge hits
(``charge/calib_final_hits`` by default): x, y, z in cm in the 2x2 detector
frame. Works on simulation (truth labels filled from backtracking) and on
data (labels set to ignore_index), see ``data_only``.

Format documentation: dune2x2/docs/2x2_FLOW_FORMAT.md
"""

import os
import glob
import numpy as np

from .builder import DATASETS
from .defaults import DefaultDataset
from .ndlar_flow_reader import NDLArFlowReader


@DATASETS.register_module()
class NDLArFlowDataset(DefaultDataset):
    """
    Args:
        split: 'train' | 'val' | 'test' (or list).
        data_root: base dir. File list priority as in LArTPCDataset:
            data_list_file, then data_root/{split}.txt, then a recursive glob
            of *.hdf5 / *.h5 under data_root/{split}/.
        hit_dset: 'charge/calib_final_hits' (default) or 'charge/calib_prompt_hits'.
        strength_key: hit field used as the per-point feature: 'Q' (ke-),
            'E' (MeV, constant-recombination calibration) or 'Q_raw'.
        strength_scale: divide strength by this.
        coord_scale: multiply coords (cm) by this.
        min_hits: skip events with fewer hits (index built at init).
        drop_disabled: drop hits flagged ``is_disabled``.
        label_mode: 'pid' (PDG of the dominant depositing particle mapped to
            CLASS_NAMES_PID) or 'none'.
        data_only: True (never read truth), False (require truth) or 'auto'.
        return_truth: add per-hit truth arrays (traj/vertex ids, pdg,
            fraction) and the hit row indices to the sample dict.
    """

    VALID_ASSETS = ["coord", "strength", "segment", "instance"]

    CLASS_NAMES_PID = ["electron", "muon", "pion", "proton", "other"]
    PDG_TO_CLASS = {11: 0, 13: 1, 211: 2, 2212: 3}

    def __init__(
        self,
        split="train",
        data_root="data/2x2",
        data_list_file=None,
        hit_dset="charge/calib_final_hits",
        strength_key="Q",
        strength_scale=1.0,
        coord_scale=1.0,
        min_hits=10,
        drop_disabled=False,
        label_mode="pid",
        data_only="auto",
        return_truth=False,
        transform=None,
        test_mode=False,
        test_cfg=None,
        cache=False,
        ignore_index=-1,
        loop=1,
        **kwargs,
    ):
        self.data_list_file = data_list_file
        self.hit_dset = hit_dset
        self.strength_key = strength_key
        self.strength_scale = strength_scale
        self.coord_scale = coord_scale
        self.min_hits = min_hits
        self.drop_disabled = drop_disabled
        self.label_mode = label_mode
        self.data_only = data_only
        self.return_truth = return_truth
        self._readers = {}
        super().__init__(
            split=split, data_root=data_root, transform=transform,
            test_mode=test_mode, test_cfg=test_cfg, cache=cache,
            ignore_index=ignore_index, loop=loop,
        )

    # ------------------------------------------------------- file list
    def _load_file_list(self, file_path):
        out = []
        with open(file_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                out.append(line if os.path.isabs(line) else os.path.join(self.data_root, line))
        return out

    def get_file_list(self):
        if self.data_list_file is not None:
            if not os.path.isfile(self.data_list_file):
                raise FileNotFoundError(f"data_list_file not found: {self.data_list_file}")
            return sorted(self._load_file_list(self.data_list_file))
        splits = [self.split] if isinstance(self.split, str) else list(self.split)
        files = []
        for split in splits:
            txt = os.path.join(self.data_root, f"{split}.txt")
            if os.path.isfile(txt):
                files += self._load_file_list(txt)
                continue
            d = os.path.join(self.data_root, split)
            for ext in ("*.hdf5", "*.h5"):
                files += glob.glob(os.path.join(d, "**", ext), recursive=True)
        return sorted(set(files))

    def get_data_list(self):
        """List of (file_path, event_index) for events with >= min_hits hits."""
        data_list = []
        for path in self.get_file_list():
            r = self.reader(path)
            nh = r.n_hits_per_event()
            for ev in np.nonzero(nh >= self.min_hits)[0]:
                data_list.append((path, int(ev)))
        return data_list

    def reader(self, path):
        if path not in self._readers:
            self._readers[path] = NDLArFlowReader(path, hit_dset=self.hit_dset)
        return self._readers[path]

    def get_data_name(self, idx):
        path, ev = self.data_list[idx % len(self.data_list)]
        return f"{os.path.basename(path).replace('.hdf5', '')}_ev{ev:05d}"

    def get_split_name(self, idx):
        return self.split if isinstance(self.split, str) else self.split[0]

    # ------------------------------------------------------------ data
    def _use_truth(self, r):
        if self.data_only is True:
            return False
        if self.data_only is False:
            return True
        return r.is_mc

    def map_pdg_to_class(self, pdg):
        seg = np.full(len(pdg), len(self.CLASS_NAMES_PID) - 1, dtype=np.int32)
        apdg = np.abs(pdg)
        for code, c in self.PDG_TO_CLASS.items():
            seg[apdg == code] = c
        seg[pdg == 0] = self.ignore_index
        return seg

    def get_data(self, idx):
        path, ev = self.data_list[idx % len(self.data_list)]
        r = self.reader(path)
        rows, hits = r.event_hits(ev)
        if self.drop_disabled:
            keep = ~hits["is_disabled"]
            rows, hits = rows[keep], hits[keep]
        n = len(hits)
        coord = np.stack([hits["x"], hits["y"], hits["z"]], axis=1).astype(np.float32)
        coord *= self.coord_scale
        strength = (hits[self.strength_key] / self.strength_scale).astype(np.float32)[:, None]

        data = dict(
            coord=coord, strength=strength,
            segment=np.full(n, self.ignore_index, np.int32),
            instance=np.full(n, self.ignore_index, np.int32),
            name=self.get_data_name(idx), split=self.get_split_name(idx),
            file=path, event=ev,
        )
        if self._use_truth(r):
            t = r.hit_truth(rows)
            if self.label_mode == "pid":
                data["segment"] = self.map_pdg_to_class(t["pdg"])
            # contiguous instance ids per trajectory (-1 for no truth)
            ftid = t["file_traj_id"]
            ok = ftid >= 0
            if ok.any():
                _, inv = np.unique(ftid[ok], return_inverse=True)
                data["instance"][ok] = inv.astype(np.int32)
            # interaction (vertex) index and origin: 1 = vertex in LAr active
            # volume (in-detector nu), 2 = outside (rock / other), 0 = no truth
            vid = t["vertex_id"]
            interaction = np.full(n, -1, np.int32)
            origin = np.zeros(n, np.int32)
            mc_ev = r.event_mc_event_id(ev, t)
            irows, inter = r.spill_interactions(mc_ev)
            nu_vertices = np.zeros((0, 3), np.float32)
            if len(inter):
                vxyz = np.stack([inter["x_vert"], inter["y_vert"], inter["z_vert"]], 1)
                inside = r.in_active_volume(vxyz)
                nu_vertices = (vxyz[inside] * self.coord_scale).astype(np.float32)
                vmap = {int(v): i for i, v in enumerate(inter["vertex_id"])}
                for i, v in enumerate(vid):
                    k = vmap.get(int(v), -1)
                    if k >= 0:
                        interaction[i] = k
                        origin[i] = 1 if inside[k] else 2
            data["interaction"] = interaction
            data["origin"] = origin
            data["nu_vertices"] = nu_vertices
            data["mc_event_id"] = mc_ev
            if self.return_truth:
                data["hit_rows"] = rows
                for k in ("file_traj_id", "traj_row", "vertex_id", "pdg", "seg_frac", "seg_row"):
                    data["truth_" + k] = t[k]
        elif self.return_truth:
            data["hit_rows"] = rows

        data["index_valid_keys"] = [
            "coord", "color", "normal", "superpoint", "strength",
            "segment", "instance", "interaction", "origin",
        ]
        return data

    @property
    def class_names(self):
        return self.CLASS_NAMES_PID if self.label_mode == "pid" else None

    @property
    def num_classes(self):
        return len(self.CLASS_NAMES_PID) if self.label_mode == "pid" else None
