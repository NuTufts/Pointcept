"""
Pointcept dataset over the compact DUNE 2x2 point files written by
``tools/dune2x2/convert_flow_to_points.py`` (format:
docs/reference/DUNE2x2_Points_Format.md). One sample = one spill.

Much faster than reading FLOW files (no light waveforms, truth precomputed),
and the labels are the frozen definitions of ``ndlar_truth.py``.
"""

import os
import glob
import json

import h5py
import numpy as np

from .builder import DATASETS
from .defaults import DefaultDataset
from .ndlar_truth import SEM8_NAMES

PID5_NAMES = ["electron", "muon", "pion", "proton", "other"]
# sem8 -> pid5 (electron-like classes collapse to electron)
SEM8_TO_PID5 = np.array([0, 1, 2, 3, 0, 0, 0, 0, 4], np.int64)


def _plain(a):
    """Contiguous copy; empty arrays rebuilt so their strides are sane for torch."""
    out = np.empty(a.shape, a.dtype)
    out[...] = a
    return out


@DATASETS.register_module()
class NDLArPointsDataset(DefaultDataset):
    """
    Args:
        data_list_file: text file of *.points.h5 paths (one per line), or use
            data_root/{split}.txt / a glob of data_root/{split}/**/*.points.h5.
        min_hits: skip spills with fewer hits.
        min_in_lar_nu: keep only spills with at least this many in-LAr nu
            interactions that left hits (0 = all spills).
        strength_key: 'Q' (ke-) or 'E' (MeV).
        label_mode: 'sem8' (default, 9 classes incl. 'other'), 'pid5',
            'origin' (0 none, 1 in-LAr nu, 2 external), or 'none'.
        other_as_ignore: map sem8 'other' to ignore_index (8-class probes).
        drop_disabled: drop hits flagged is_disabled.
        return_truth: add per-hit truth arrays and the spill tables
            (``truth_traj``, ``truth_part``, ``truth_inter``, ``truth_kp``).
    Per-sample keys: coord (N,3) cm, strength (N,1), segment, instance
    (particle instance, -1 none), interaction, origin, nu_vertices (K,3),
    name, file, spill.
    """

    VALID_ASSETS = ["coord", "strength", "segment", "instance"]

    def __init__(self, split="train", data_root="data/2x2", data_list_file=None,
                 min_hits=10, min_in_lar_nu=0, strength_key="Q", strength_scale=1.0,
                 coord_scale=1.0, label_mode="sem8", other_as_ignore=True,
                 drop_disabled=False, return_truth=False, return_segment_counts=0,
                 contained_weight_file=None, contained_weight=1.0, resample_seed=0,
                 strength_clip_min=None, return_contained=False, transform=None,
                 test_mode=False, test_cfg=None, cache=False, ignore_index=-1, loop=1,
                 **kwargs):
        self.data_list_file = data_list_file
        self.min_hits = min_hits
        self.min_in_lar_nu = min_in_lar_nu
        self.strength_key = strength_key
        self.strength_scale = strength_scale
        self.coord_scale = coord_scale
        self.label_mode = label_mode
        self.other_as_ignore = other_as_ignore
        self.drop_disabled = drop_disabled
        self.return_truth = return_truth
        # >0: also return segment_counts (1, C) = per-class label counts, C = this value
        # (the FocalLoss inverse-frequency weighting used by the MicroBooNE probes)
        self.return_segment_counts = int(return_segment_counts)
        # truth-free re-weighting (P2 ablation, plan §1.3): spills flagged with contained activity by
        # tools/dune2x2/contained_activity_weights.py get weight `contained_weight` (others 1); the sample list is
        # resampled with replacement to the same length (fixed per resample_seed), so epochs keep their length.
        # prompt hits carry small negative Q (pedestal-subtracted, ~0.7 % of hits): LogTransform(log10(x + min_val))
        # gives NaN for x < -min_val, so clip the strength from below (0.0 for prompt hits; None = unchanged)
        self.strength_clip_min = strength_clip_min
        # per-hit bool 'contained' (truth-free, ndlar_contained.py), e.g. to seed local crops (MultiViewGenerator)
        self.return_contained = return_contained
        self.contained_weight_file = contained_weight_file
        self.contained_weight = float(contained_weight)
        self.resample_seed = int(resample_seed)
        self._h5 = {}
        self._pid = None
        super().__init__(split=split, data_root=data_root, transform=transform,
                         test_mode=test_mode, test_cfg=test_cfg, cache=cache,
                         ignore_index=ignore_index, loop=loop)

    # ------------------------------------------------------------ files
    def _read_list(self, path):
        with open(path) as f:
            return [l.strip() if os.path.isabs(l.strip()) else os.path.join(self.data_root, l.strip())
                    for l in f if l.strip() and not l.startswith("#")]

    def get_file_list(self):
        if self.data_list_file is not None:
            return self._read_list(self.data_list_file)
        splits = [self.split] if isinstance(self.split, str) else list(self.split)
        files = []
        for s in splits:
            txt = os.path.join(self.data_root, f"{s}.txt")
            files += self._read_list(txt) if os.path.isfile(txt) else sorted(
                glob.glob(os.path.join(self.data_root, s, "**", "*.points.h5"), recursive=True))
        return files

    def h5(self, path):
        if self._pid != os.getpid():  # re-open after fork (DataLoader workers)
            self._h5, self._pid = {}, os.getpid()
        if path not in self._h5:
            self._h5[path] = h5py.File(path, "r")
        return self._h5[path]

    def get_data_list(self):
        out = []
        for path in self.get_file_list():
            with h5py.File(path, "r") as g:
                sp = g["spill"][:]
            keep = (sp["hit_count"] >= self.min_hits) & (sp["n_in_lar_nu"] >= self.min_in_lar_nu)
            out += [(path, int(i)) for i in np.nonzero(keep)[0]]
        if self.contained_weight_file and self.contained_weight != 1.0:
            z = np.load(self.contained_weight_file)
            flagged = {(os.path.basename(str(p)), int(s)) for p, s, c in
                       zip(z["path"], z["spill"], z["n_contained_clusters"]) if c > 0}
            w = np.array([self.contained_weight if (os.path.basename(p), s) in flagged else 1.0 for p, s in out])
            rng = np.random.default_rng(self.resample_seed)
            pick = rng.choice(len(out), size=len(out), replace=True, p=w / w.sum())
            out = [out[i] for i in pick]
        return out

    def get_data_name(self, idx):
        path, s = self.data_list[idx % len(self.data_list)]
        return f"{os.path.basename(path).replace('.points.h5', '')}_sp{s:05d}"

    def get_split_name(self, idx):
        return self.split if isinstance(self.split, str) else self.split[0]

    # ------------------------------------------------------------- data
    @staticmethod
    def _slice(g, name, s):
        a, n = int(s[name + "_start"]), int(s[name + "_count"])
        return g[{"hit": "hits"}.get(name, name)][a:a + n] if n else g[{"hit": "hits"}.get(name, name)][0:0]

    def get_data(self, idx):
        path, si = self.data_list[idx % len(self.data_list)]
        g = self.h5(path)
        s = g["spill"][si]
        h = self._slice(g, "hit", s)
        if self.drop_disabled:
            h = h[~h["is_disabled"]]
        coord = np.stack([h["x"], h["y"], h["z"]], 1).astype(np.float32) * self.coord_scale
        strength = (h[self.strength_key] / self.strength_scale).astype(np.float32)[:, None]
        if self.strength_clip_min is not None:
            strength = np.maximum(strength, np.float32(self.strength_clip_min))
        sem8 = h["sem8"].astype(np.int64)
        if self.label_mode == "sem8":
            seg = sem8.copy()
            if self.other_as_ignore:
                seg[seg == 8] = self.ignore_index
        elif self.label_mode == "pid5":
            seg = np.where(sem8 >= 0, SEM8_TO_PID5[np.clip(sem8, 0, None)], self.ignore_index)
        elif self.label_mode == "origin":
            seg = h["origin"].astype(np.int64)
        else:
            seg = np.full(len(h), self.ignore_index, np.int64)
        seg[sem8 < 0] = self.ignore_index if self.label_mode != "origin" else 0
        inter = self._slice(g, "inter", s)
        nu = inter["xyz"][inter["in_lar"] & (inter["n_hits"] > 0)].astype(np.float32) * self.coord_scale
        data = dict(
            coord=coord, strength=strength, segment=seg.astype(np.int32),
            instance=h["particle"].astype(np.int32), interaction=h["interaction"].astype(np.int32),
            origin=h["origin"].astype(np.int32), nu_vertices=_plain(nu.reshape(-1, 3)),
            name=self.get_data_name(idx), split=self.get_split_name(idx), file=path, spill=si,
            mc_event_id=int(s["mc_event_id"]),
            index_valid_keys=["coord", "strength", "segment", "instance", "interaction", "origin"],
        )
        if self.return_contained:
            from .ndlar_contained import contained_hit_mask
            hi = np.asarray(g.attrs["lar_bounds"])[1] * self.coord_scale
            data["contained"] = contained_hit_mask(coord, hi)
            data["index_valid_keys"].append("contained")
        if self.return_segment_counts:
            v = seg[seg >= 0]
            data["segment_counts"] = np.bincount(v, minlength=self.return_segment_counts)[
                None, :self.return_segment_counts].astype(np.int64)
        if self.return_truth:
            data["hit_rows"] = h["hit_row"].astype(np.int64)
            data["truth_traj_idx"] = h["traj"].astype(np.int64)
            data["truth_frac"] = _plain(h["frac"])
            data["truth_sem8"] = sem8
            for name in ("traj", "part", "inter", "kp"):
                tab = self._slice(g, name, s)
                # plain contiguous arrays (structured arrays break ToTensor)
                data["truth_" + name] = {k: _plain(tab[k]) for k in tab.dtype.names}
        return data

    @property
    def class_names(self):
        if self.label_mode == "sem8":
            return SEM8_NAMES[:-1] if self.other_as_ignore else SEM8_NAMES
        if self.label_mode == "pid5":
            return PID5_NAMES
        if self.label_mode == "origin":
            return ["none", "in_lar_nu", "external"]
        return None

    @property
    def num_classes(self):
        c = self.class_names
        return len(c) if c else None
