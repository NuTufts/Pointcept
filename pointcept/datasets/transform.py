"""
3D point cloud augmentation

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com), Yujia Zhang (yujia.zhang.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import random
import numbers
import scipy
import scipy.ndimage
import scipy.interpolate
import scipy.stats
import numpy as np
import torch
from torchvision import transforms
import copy
from collections.abc import Sequence, Mapping
from pointcept.utils.registry import Registry

TRANSFORMS = Registry("transforms")


def index_operator(data_dict, index, duplicate=False):
    # index selection operator for keys in "index_valid_keys"
    # custom these keys by "Update" transform in config
    if "index_valid_keys" not in data_dict:
        data_dict["index_valid_keys"] = [
            "coord",
            "color",
            "normal",
            "superpoint",
            "strength",
            "segment",
            "instance",
        ]
    if not duplicate:
        for key in data_dict["index_valid_keys"]:
            if key in data_dict:
                data_dict[key] = data_dict[key][index]
        return data_dict
    else:
        data_dict_ = dict()
        for key in data_dict.keys():
            if key in data_dict["index_valid_keys"]:
                data_dict_[key] = data_dict[key][index]
            elif key == "index_valid_keys":
                data_dict_[key] = copy.copy(data_dict[key])
            else:
                data_dict_[key] = data_dict[key]
        return data_dict_


@TRANSFORMS.register_module()
class Collect(object):
    def __init__(self, keys, offset_keys_dict=None, **kwargs):
        """
        e.g. Collect(keys=[coord], feat_keys=[coord, color])
        """
        if offset_keys_dict is None:
            offset_keys_dict = dict(offset="coord")
        self.keys = keys
        self.offset_keys = offset_keys_dict
        self.kwargs = kwargs

    def __call__(self, data_dict):
        data = dict()
        if isinstance(self.keys, str):
            self.keys = [self.keys]
        for key in self.keys:
            data[key] = data_dict[key]
        for key, value in self.offset_keys.items():
            data[key] = torch.tensor([data_dict[value].shape[0]])
        for name, keys in self.kwargs.items():
            name = name.replace("_keys", "")
            assert isinstance(keys, Sequence)
            data[name] = torch.cat([data_dict[key].float() for key in keys], dim=1)
        return data


@TRANSFORMS.register_module()
class Copy(object):
    def __init__(self, keys_dict=None):
        if keys_dict is None:
            keys_dict = dict(coord="origin_coord", segment="origin_segment")
        self.keys_dict = keys_dict

    def __call__(self, data_dict):
        for key, value in self.keys_dict.items():
            if isinstance(data_dict[key], np.ndarray):
                data_dict[value] = data_dict[key].copy()
            elif isinstance(data_dict[key], torch.Tensor):
                data_dict[value] = data_dict[key].clone().detach()
            else:
                data_dict[value] = copy.deepcopy(data_dict[key])
        return data_dict


@TRANSFORMS.register_module()
class Update(object):
    def __init__(self, keys_dict=None):
        if keys_dict is None:
            keys_dict = dict()
        self.keys_dict = keys_dict

    def __call__(self, data_dict):
        for key, value in self.keys_dict.items():
            data_dict[key] = value
        return data_dict


@TRANSFORMS.register_module()
class ToTensor(object):
    def __call__(self, data):
        if isinstance(data, torch.Tensor):
            return data
        elif isinstance(data, str):
            # note that str is also a kind of sequence, judgement should before sequence
            return data
        elif isinstance(data, (int, np.integer)):
            return torch.LongTensor([int(data)])
        elif isinstance(data, (float, np.floating)):
            return torch.FloatTensor([float(data)])
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, bool):
            return torch.from_numpy(data)
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.integer):
            return torch.from_numpy(data).long()
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.floating):
            return torch.from_numpy(data).float()
        elif isinstance(data, Mapping):
            result = {sub_key: self(item) for sub_key, item in data.items()}
            return result
        elif isinstance(data, Sequence):
            result = [self(item) for item in data]
            return result
        else:
            raise TypeError(f"type {type(data)} cannot be converted to tensor.")


@TRANSFORMS.register_module()
class NormalizeColor(object):
    def __call__(self, data_dict):
        if "color" in data_dict.keys():
            data_dict["color"] = data_dict["color"] / 255
        return data_dict


@TRANSFORMS.register_module()
class NormalizeCoord(object):
    def __init__(self, center=None, scale=None):
        self.center = center
        self.scale = scale

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            # modified from pointnet2
            if self.center is None:
                centroid = np.mean(data_dict["coord"], axis=0)
                data_dict["coord"] -= centroid
            else:
                centroid = np.array(self.center)
                data_dict["coord"] -= centroid

            if self.scale is None:
                m = np.max(np.sqrt(np.sum(data_dict["coord"] ** 2, axis=1)))
                data_dict["coord"] = data_dict["coord"] / m
            else:
                data_dict["coord"] = data_dict["coord"] / self.scale
        return data_dict


@TRANSFORMS.register_module()
class NormalizeShowerCoords(object):
    """Normalize coord and all shower-related coordinate keys with the same center/scale."""

    def __init__(self, center, scale,
                 extra_keys=("origin_coord", "start_coord")):
        self.center = np.array(center, dtype=np.float32)
        self.scale = float(scale)
        self.extra_keys = extra_keys

    def __call__(self, data_dict):
        for key in ("coord",) + tuple(self.extra_keys):
            if key in data_dict and data_dict[key] is not None:
                val = data_dict[key]
                if isinstance(val, np.ndarray) and val.size > 0:
                    data_dict[key] = (val - self.center) / self.scale
        return data_dict


@TRANSFORMS.register_module()
class PositiveShift(object):
    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            coord_min = np.min(data_dict["coord"], 0)
            data_dict["coord"] -= coord_min
        return data_dict

@TRANSFORMS.register_module()
class CenterShift(object):
    def __init__(self, apply_z=True, axes=("x", "y", "z")):
        self.apply_z = apply_z
        if not isinstance(axes, tuple):
            axes = (axes,)
        self.axes = axes
        
    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            for axis in self.axes:
                if axis == "x":
                    x_min, y_min, z_min = data_dict["coord"].min(axis=0)
                    x_max, y_max, z_max = data_dict["coord"].max(axis=0)
                    data_dict["coord"][:, 0] -= (x_min + x_max) / 2
                elif axis == "y":
                    x_min, y_min, z_min = data_dict["coord"].min(axis=0)
                    x_max, y_max, z_max = data_dict["coord"].max(axis=0)
                    data_dict["coord"][:, 1] -= (y_min + y_max) / 2
                elif axis == "z":
                    x_min, y_min, z_min = data_dict["coord"].min(axis=0)
                    x_max, y_max, z_max = data_dict["coord"].max(axis=0)
                    data_dict["coord"][:, 2] -= (z_min + z_max) / 2
        return data_dict


@TRANSFORMS.register_module()
class RandomShift(object):
    def __init__(self, shift=((-0.2, 0.2), (-0.2, 0.2), (0, 0))):
        self.shift = shift

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            shift_x = np.random.uniform(self.shift[0][0], self.shift[0][1])
            shift_y = np.random.uniform(self.shift[1][0], self.shift[1][1])
            shift_z = np.random.uniform(self.shift[2][0], self.shift[2][1])
            data_dict["coord"] += [shift_x, shift_y, shift_z]
        return data_dict


@TRANSFORMS.register_module()
class PointClip(object):
    def __init__(self, point_cloud_range=(-80, -80, -3, 80, 80, 1)):
        self.point_cloud_range = point_cloud_range

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            data_dict["coord"] = np.clip(
                data_dict["coord"],
                a_min=self.point_cloud_range[:3],
                a_max=self.point_cloud_range[3:],
            )
        return data_dict


@TRANSFORMS.register_module()
class RandomDropout(object):
    def __init__(self, dropout_ratio=0.2, dropout_application_ratio=0.5):
        """
        upright_axis: axis index among x,y,z, i.e. 2 for z
        """
        self.dropout_ratio = dropout_ratio
        self.dropout_application_ratio = dropout_application_ratio

    def __call__(self, data_dict):
        if random.random() < self.dropout_application_ratio:
            n = len(data_dict["coord"])
            idx = np.random.choice(n, int(n * (1 - self.dropout_ratio)), replace=False)
            if "sampled_index" in data_dict:
                # for ScanNet data efficient, we need to make sure labeled point is sampled.
                idx = np.unique(np.append(idx, data_dict["sampled_index"]))
                mask = np.zeros_like(data_dict["segment"]).astype(bool)
                mask[data_dict["sampled_index"]] = True
                data_dict["sampled_index"] = np.where(mask[idx])[0]
            data_dict = index_operator(data_dict, idx)
        return data_dict


@TRANSFORMS.register_module()
class RandomRotate(object):
    def __init__(self, angle=None, center=None, axis="z", always_apply=False, p=0.5):
        self.angle = [-1, 1] if angle is None else angle
        self.axis = axis
        self.always_apply = always_apply
        self.p = p if not self.always_apply else 1
        self.center = center

    def __call__(self, data_dict):
        if random.random() > self.p:
            return data_dict
        angle = np.random.uniform(self.angle[0], self.angle[1]) * np.pi
        rot_cos, rot_sin = np.cos(angle), np.sin(angle)
        if self.axis == "x":
            rot_t = np.array([[1, 0, 0], [0, rot_cos, -rot_sin], [0, rot_sin, rot_cos]])
        elif self.axis == "y":
            rot_t = np.array([[rot_cos, 0, rot_sin], [0, 1, 0], [-rot_sin, 0, rot_cos]])
        elif self.axis == "z":
            rot_t = np.array([[rot_cos, -rot_sin, 0], [rot_sin, rot_cos, 0], [0, 0, 1]])
        else:
            raise NotImplementedError
        if "coord" in data_dict.keys():
            if self.center is None:
                x_min, y_min, z_min = data_dict["coord"].min(axis=0)
                x_max, y_max, z_max = data_dict["coord"].max(axis=0)
                center = [(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2]
            else:
                center = self.center
            data_dict["coord"] -= center
            data_dict["coord"] = np.dot(data_dict["coord"], np.transpose(rot_t))
            data_dict["coord"] += center
        if "normal" in data_dict.keys():
            data_dict["normal"] = np.dot(data_dict["normal"], np.transpose(rot_t))
        return data_dict


@TRANSFORMS.register_module()
class RandomRotateTargetAngle(object):
    def __init__(
        self, angle=(1 / 2, 1, 3 / 2), center=None, axis="z", always_apply=False, p=0.75
    ):
        self.angle = angle
        self.axis = axis
        self.always_apply = always_apply
        self.p = p if not self.always_apply else 1
        self.center = center

    def __call__(self, data_dict):
        if random.random() > self.p:
            return data_dict
        angle = np.random.choice(self.angle) * np.pi
        rot_cos, rot_sin = np.cos(angle), np.sin(angle)
        if self.axis == "x":
            rot_t = np.array([[1, 0, 0], [0, rot_cos, -rot_sin], [0, rot_sin, rot_cos]])
        elif self.axis == "y":
            rot_t = np.array([[rot_cos, 0, rot_sin], [0, 1, 0], [-rot_sin, 0, rot_cos]])
        elif self.axis == "z":
            rot_t = np.array([[rot_cos, -rot_sin, 0], [rot_sin, rot_cos, 0], [0, 0, 1]])
        else:
            raise NotImplementedError
        if "coord" in data_dict.keys():
            if self.center is None:
                x_min, y_min, z_min = data_dict["coord"].min(axis=0)
                x_max, y_max, z_max = data_dict["coord"].max(axis=0)
                center = [(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2]
            else:
                center = self.center
            data_dict["coord"] -= center
            data_dict["coord"] = np.dot(data_dict["coord"], np.transpose(rot_t))
            data_dict["coord"] += center
        if "normal" in data_dict.keys():
            data_dict["normal"] = np.dot(data_dict["normal"], np.transpose(rot_t))
        return data_dict


@TRANSFORMS.register_module()
class RandomScale(object):
    def __init__(self, scale=None, anisotropic=False, extra_coord_keys=()):
        self.scale = scale if scale is not None else [0.95, 1.05]
        self.anisotropic = anisotropic
        self.extra_coord_keys = extra_coord_keys

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            scale = np.random.uniform(
                self.scale[0], self.scale[1], 3 if self.anisotropic else 1
            )
            data_dict["coord"] *= scale
            for key in self.extra_coord_keys:
                if key in data_dict and data_dict[key] is not None:
                    data_dict[key] = data_dict[key] * scale
        return data_dict


@TRANSFORMS.register_module()
class RandomFlip(object):
    def __init__(self, p=0.5, axes=("x", "y",)):
        self.p = p
        if not isinstance(axes, tuple):
            axes = (axes,)
        self.axes = axes

    def __call__(self, data_dict):
        for axis in self.axes:
            if axis == "x" and random.random() < self.p:
                data_dict["coord"][:, 0] = -data_dict["coord"][:, 0]
                if "normal" in data_dict.keys():
                    data_dict["normal"][:, 0] = -data_dict["normal"][:, 0]
            elif axis == "y" and random.random() < self.p:
                data_dict["coord"][:, 1] = -data_dict["coord"][:, 1]
                if "normal" in data_dict.keys():
                    data_dict["normal"][:, 1] = -data_dict["normal"][:, 1]
            elif axis == "z" and random.random() < self.p:
                data_dict["coord"][:, 2] = -data_dict["coord"][:, 2]
                if "normal" in data_dict.keys():
                    data_dict["normal"][:, 2] = -data_dict["normal"][:, 2]
        return data_dict


@TRANSFORMS.register_module()
class RandomFlipAxis(object):
    """
    Flip coordinates along a specific axis with probability p.

    Args:
        p (float): Probability of applying the flip.
        axis (str or int): Axis to flip. Can be 'x'/0, 'y'/1, or 'z'/2.
        center (str or float): Center point for the flip.
            - 'mean': flip around the mean coordinate (default)
            - 'zero': flip around zero (simple negation)
            - float: flip around a specific value
        swap_strength_columns (tuple or None): For LArTPC z-flip, the u and v wire
            signals need to swap because the wire directions are reflections through
            the z-plane. Set to (0, 1) to swap first two columns of 'strength' when
            flipping. Default None (no swap).
        wire_projections (list of tuples or None): For LArTPC, recalculate wire
            coordinates after flipping. Each tuple defines a wire plane projection:
            ((origin_x, origin_y, origin_z), (dir_x, dir_y, dir_z))
            The wire coordinate is computed as: dot(coord - origin, direction)
            Provide one tuple per wire plane (e.g., 3 for u, v, y planes).
            Results are written to 'color' array. Default None (no reprojection).
        wire_pitch: space between wires
        coord_scale: scale applied to coordinates

    The flip is performed as: coord_new = 2 * center - coord_old
    This maps points on one side of center to the other side.
    """
    def __init__(self, p=0.5, axis="z", center="mean", swap_strength_columns=None,
                 wire_projections=None,
                 wire_pitch=0.3,
                 coord_scale=1.0,
                 wire_scale=1.0/3456.0,
                 extra_coord_keys=()):
        self.p = p
        if isinstance(axis, str):
            self.axis = {"x": 0, "y": 1, "z": 2}[axis.lower()]
        else:
            self.axis = axis
        self.center = center
        self.swap_strength_columns = swap_strength_columns
        self.extra_coord_keys = extra_coord_keys

        # Precompute wire projection arrays if provided
        self.wire_pitch  = wire_pitch
        self.coord_scale = coord_scale
        self.wire_scale = wire_scale
        if wire_projections is not None:
            self.wire_origins = np.array([proj[0] for proj in wire_projections], dtype=np.float32)
            self.wire_directions = np.array([proj[1] for proj in wire_projections], dtype=np.float32)
            # Normalize directions
            norms = np.linalg.norm(self.wire_directions, axis=1, keepdims=True)
            self.wire_directions = self.wire_directions / norms / self.wire_pitch
        else:
            self.wire_origins = None
            self.wire_directions = None

    def _reproject_wire_coords(self, coord):
        """
        Recalculate wire coordinates for each plane.

        For each wire plane i:
            wire_coord[i] = dot(coord - origin[i], direction[i])

        Args:
            coord: (N, 3) array of 3D coordinates

        Returns:
            (N, num_planes) array of wire coordinates
        """
        num_planes = self.wire_origins.shape[0]
        wire_coords = np.zeros((coord.shape[0], num_planes), dtype=np.float32)

        for i in range(num_planes):
            # Vector from origin to each point
            #rel_coord = coord/self.coord_scale - self.wire_origins[i]
            rel_coord = coord/self.coord_scale
            # Project onto wire direction
            wire_coords[:, i] = np.dot(rel_coord, self.wire_directions[i])-self.wire_origins[i][2]
            
        wire_coords *= self.wire_scale

        return wire_coords

    def __call__(self, data_dict):
        if np.random.rand() < self.p:
            if "coord" in data_dict.keys():
                coord = data_dict["coord"]
                # Determine center point for flipping
                if self.center == "mean":
                    c = coord[:, self.axis].mean()
                elif self.center == "zero":
                    c = 0.0
                else:
                    c = float(self.center)
                # Flip: new = 2*center - old
                data_dict["coord"][:, self.axis] = 2 * c - coord[:, self.axis]

                # Apply same flip to extra coordinate keys
                for key in self.extra_coord_keys:
                    if key in data_dict and data_dict[key] is not None:
                        val = data_dict[key]
                        if val.ndim == 1 and val.shape[0] >= self.axis + 1:
                            # (3,) vector like origin_coord
                            data_dict[key] = val.copy()
                            data_dict[key][self.axis] = 2 * c - val[self.axis]
                        elif val.ndim == 2 and val.shape[1] >= self.axis + 1:
                            # (N, 3) array
                            data_dict[key] = val.copy()
                            data_dict[key][:, self.axis] = 2 * c - val[:, self.axis]

                # Recalculate wire coordinates if projections are defined
                if self.wire_origins is not None and "color" in data_dict.keys():
                    data_dict["color"] = self._reproject_wire_coords(data_dict["coord"])

            if "normal" in data_dict.keys():
                # Normal vectors just get negated on the flip axis
                data_dict["normal"][:, self.axis] = -data_dict["normal"][:, self.axis]
            # LArTPC-specific: swap wire signal columns when z-flipping
            # The u and v wire directions are reflections through the z-plane,
            # so their signals swap when the ionization pattern is z-flipped
            if self.swap_strength_columns is not None and "strength" in data_dict.keys():
                col_a, col_b = self.swap_strength_columns
                strength = data_dict["strength"]
                if strength.ndim == 2 and strength.shape[1] > max(col_a, col_b):
                    # Swap the specified columns
                    strength[:, [col_a, col_b]] = strength[:, [col_b, col_a]]
        return data_dict

@TRANSFORMS.register_module()
class RandomStrengthScale(object):
    """One random multiplicative factor per sample on a raw (linear) scalar feature, e.g. the hit charge:
    x *= exp(u), u ~ Uniform(-log_range, +log_range) (log_range may also be a (lo, hi) pair). Models a global
    charge-scale / gain uncertainty of the detector response. Apply BEFORE LogTransform."""

    def __init__(self, log_range=0.2, keys=("strength",), p=1.0):
        self.lo, self.hi = (-log_range, log_range) if np.isscalar(log_range) else log_range
        self.keys = keys if isinstance(keys, tuple) else (keys,)
        self.p = p

    def __call__(self, data_dict):
        if random.random() > self.p:
            return data_dict
        f = float(np.exp(np.random.uniform(self.lo, self.hi)))
        for k in self.keys:
            data_dict[k] = data_dict[k] * np.asarray(f, dtype=data_dict[k].dtype)
        return data_dict


@TRANSFORMS.register_module()
class RandomJitter(object):
    def __init__(self, sigma=0.01, clip=0.05, keys=("coord",), p=1.0):
        assert clip > 0
        self.sigma = sigma
        self.clip = clip
        if not isinstance(keys, tuple):
            keys = (keys,)
        self.keys = keys
        self.p = p
    def __call__(self, data_dict):
        if random.random() > self.p:
            return data_dict
        for k in self.keys:
            if k in data_dict.keys():
                jitter = np.clip(
                    self.sigma
                    * np.random.randn(data_dict[k].shape[0], data_dict[k].shape[1]),
                    -self.clip,
                    self.clip,
                )
                data_dict[k] += jitter
            else:
                raise ValueError(f"Key {k} not found in data_dict")
        return data_dict

@TRANSFORMS.register_module()
class MultiplicativeRandomJitter(object):
    """Multiplicative jitter of scalar features (charge/strength).

    value_space=None (default) preserves the legacy behavior exactly:
      - log_space=False: x *= (1+n)
      - log_space=True:  x += log10(1+n), which is multiplicative only if x
        stores a plain log10. Applied to a LogTransform-RESCALED value
        y = a*(log10(x+min_val)-log10(min_val)) - 1, it multiplies the
        underlying (x+min_val) by (1+n)^(1/a) — for the P05 parameters
        (min_val=0.01, max_val=1000) a nominal ±5% is effectively ±13%.
        All pre-P05B.5 runs share this; it is kept bit-identical on purpose.

    The value_space modes apply an EXACT multiplicative jitter of the
    underlying strength through the named transform, y' = T(clip(T_inv(y)
    * (1+n), 0, max_val)), so the output stays in [-1, 1]:
      - value_space="scaled_log": T is LogTransform(min_val, max_val, log=True)
      - value_space="asinh":      T is LogTransform(mode="asinh",
                                  asinh_scale, max_val)
    """
    def __init__(self, sigma=0.05, clip=0.05, keys=("energy",), p=0.5, log_space=False,
                 value_space=None, min_val=1.0e-2, max_val=1000.0, asinh_scale=50.0):
        assert clip > 0
        assert value_space in (None, "scaled_log", "asinh"), value_space
        self.sigma = sigma
        self.clip = clip
        if not isinstance(keys, tuple):
            keys = (keys,)
        self.keys = keys
        self.p = p
        self.log_space = log_space
        self.value_space = value_space
        self.min_val = min_val
        self.max_val = max_val
        self.asinh_scale = asinh_scale

    def jitter_scaled_log(self, y, noise):
        """Exact multiplicative jitter through the scaled log transform."""
        denom = np.log10(self.max_val + self.min_val) - np.log10(self.min_val)
        x = self.min_val * (np.power(10.0, (y + 1) * denom / 2) - 1)
        x = np.clip(x * (1.0 + noise), 0, self.max_val)
        return 2 * (np.log10(x + self.min_val) - np.log10(self.min_val)) / denom - 1

    def jitter_asinh(self, y, noise):
        """Exact multiplicative jitter through the bounded asinh transform."""
        denom = np.arcsinh(self.max_val / self.asinh_scale)
        x = self.asinh_scale * np.sinh((y + 1) / 2 * denom)
        x = np.clip(x * (1.0 + noise), 0, self.max_val)
        return 2 * np.arcsinh(x / self.asinh_scale) / denom - 1

    def __call__(self, data_dict):
        if random.random() > self.p:
            return data_dict
        for k in self.keys:
            if k in data_dict.keys():
                noise = np.clip(
                    np.random.randn(*data_dict[k].shape) * self.sigma,
                    -self.clip,
                    self.clip,
                )
                if self.value_space == "scaled_log":
                    data_dict[k] = self.jitter_scaled_log(data_dict[k], noise)
                elif self.value_space == "asinh":
                    data_dict[k] = self.jitter_asinh(data_dict[k], noise)
                elif self.log_space:
                    # Additive noise in log10 space equivalent to multiplicative
                    # noise in linear space: log10(x*(1+n)) = log10(x) + log10(1+n)
                    data_dict[k] += np.log10(1.0 + noise)
                else:
                    data_dict[k] *= 1.0 + noise
            else:
                raise ValueError(f"Key {k} not found in data_dict")
        return data_dict


@TRANSFORMS.register_module()
class ClipGaussianJitter(object):
    def __init__(self, scalar=0.02, store_jitter=False):
        self.scalar = scalar
        self.mean = np.mean(3)
        self.cov = np.identity(3)
        self.quantile = 1.96
        self.store_jitter = store_jitter

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            jitter = np.random.multivariate_normal(
                self.mean, self.cov, data_dict["coord"].shape[0]
            )
            jitter = self.scalar * np.clip(jitter / 1.96, -1, 1)
            data_dict["coord"] += jitter
            if self.store_jitter:
                data_dict["jitter"] = jitter
        return data_dict


@TRANSFORMS.register_module()
class ChromaticAutoContrast(object):
    def __init__(self, p=0.2, blend_factor=None):
        self.p = p
        self.blend_factor = blend_factor

    def __call__(self, data_dict):
        if "color" in data_dict.keys() and np.random.rand() < self.p:
            lo = np.min(data_dict["color"], 0, keepdims=True)
            hi = np.max(data_dict["color"], 0, keepdims=True)
            diff = hi - lo
            if not np.any(diff > 0):
                return data_dict
            scale = np.divide(
                255,
                diff,
                out=np.ones_like(diff, dtype=data_dict["color"].dtype),
                where=diff > 0,
            )
            contrast_feat = (data_dict["color"][:, :3] - lo) * scale
            blend_factor = (
                np.random.rand() if self.blend_factor is None else self.blend_factor
            )
            data_dict["color"][:, :3] = (1 - blend_factor) * data_dict["color"][
                :, :3
            ] + blend_factor * contrast_feat
        return data_dict


@TRANSFORMS.register_module()
class ChromaticTranslation(object):
    def __init__(self, p=0.95, ratio=0.05):
        self.p = p
        self.ratio = ratio

    def __call__(self, data_dict):
        if "color" in data_dict.keys() and np.random.rand() < self.p:
            tr = (np.random.rand(1, 3) - 0.5) * 255 * 2 * self.ratio
            data_dict["color"][:, :3] = np.clip(tr + data_dict["color"][:, :3], 0, 255)
        return data_dict


@TRANSFORMS.register_module()
class ChromaticJitter(object):
    def __init__(self, p=0.95, std=0.005):
        self.p = p
        self.std = std

    def __call__(self, data_dict):
        if "color" in data_dict.keys() and np.random.rand() < self.p:
            noise = np.random.randn(data_dict["color"].shape[0], 3)
            noise *= self.std * 255
            data_dict["color"][:, :3] = np.clip(
                noise + data_dict["color"][:, :3], 0, 255
            )
        return data_dict


@TRANSFORMS.register_module()
class RandomColorGrayScale(object):
    def __init__(self, p):
        self.p = p

    @staticmethod
    def rgb_to_grayscale(color, num_output_channels=1):
        if color.shape[-1] < 3:
            raise TypeError(
                "Input color should have at least 3 dimensions, but found {}".format(
                    color.shape[-1]
                )
            )

        if num_output_channels not in (1, 3):
            raise ValueError("num_output_channels should be either 1 or 3")

        r, g, b = color[..., 0], color[..., 1], color[..., 2]
        gray = (0.2989 * r + 0.587 * g + 0.114 * b).astype(color.dtype)
        gray = np.expand_dims(gray, axis=-1)

        if num_output_channels == 3:
            gray = np.broadcast_to(gray, color.shape)

        return gray

    def __call__(self, data_dict):
        if np.random.rand() < self.p:
            data_dict["color"] = self.rgb_to_grayscale(data_dict["color"], 3)
        return data_dict


@TRANSFORMS.register_module()
class RandomColorJitter(object):
    """
    Random Color Jitter for 3D point cloud (refer torchvision)
    """

    def __init__(self, brightness=0, contrast=0, saturation=0, hue=0, p=0.95):
        self.brightness = self._check_input(brightness, "brightness")
        self.contrast = self._check_input(contrast, "contrast")
        self.saturation = self._check_input(saturation, "saturation")
        self.hue = self._check_input(
            hue, "hue", center=0, bound=(-0.5, 0.5), clip_first_on_zero=False
        )
        self.p = p

    @staticmethod
    def _check_input(
        value, name, center=1, bound=(0, float("inf")), clip_first_on_zero=True
    ):
        if isinstance(value, numbers.Number):
            if value < 0:
                raise ValueError(
                    "If {} is a single number, it must be non negative.".format(name)
                )
            value = [center - float(value), center + float(value)]
            if clip_first_on_zero:
                value[0] = max(value[0], 0.0)
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            if not bound[0] <= value[0] <= value[1] <= bound[1]:
                raise ValueError("{} values should be between {}".format(name, bound))
        else:
            raise TypeError(
                "{} should be a single number or a list/tuple with length 2.".format(
                    name
                )
            )

        # if value is 0 or (1., 1.) for brightness/contrast/saturation
        # or (0., 0.) for hue, do nothing
        if value[0] == value[1] == center:
            value = None
        return value

    @staticmethod
    def blend(color1, color2, ratio):
        ratio = float(ratio)
        bound = 255.0
        return (
            (ratio * color1 + (1.0 - ratio) * color2)
            .clip(0, bound)
            .astype(color1.dtype)
        )

    @staticmethod
    def rgb2hsv(rgb):
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        maxc = np.max(rgb, axis=-1)
        minc = np.min(rgb, axis=-1)
        eqc = maxc == minc
        cr = maxc - minc
        s = cr / (np.ones_like(maxc) * eqc + maxc * (1 - eqc))
        cr_divisor = np.ones_like(maxc) * eqc + cr * (1 - eqc)
        rc = (maxc - r) / cr_divisor
        gc = (maxc - g) / cr_divisor
        bc = (maxc - b) / cr_divisor

        hr = (maxc == r) * (bc - gc)
        hg = ((maxc == g) & (maxc != r)) * (2.0 + rc - bc)
        hb = ((maxc != g) & (maxc != r)) * (4.0 + gc - rc)
        h = hr + hg + hb
        h = (h / 6.0 + 1.0) % 1.0
        return np.stack((h, s, maxc), axis=-1)

    @staticmethod
    def hsv2rgb(hsv):
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        i = np.floor(h * 6.0)
        f = (h * 6.0) - i
        i = i.astype(np.int32)

        p = np.clip((v * (1.0 - s)), 0.0, 1.0)
        q = np.clip((v * (1.0 - s * f)), 0.0, 1.0)
        t = np.clip((v * (1.0 - s * (1.0 - f))), 0.0, 1.0)
        i = i % 6
        mask = np.expand_dims(i, axis=-1) == np.arange(6)

        a1 = np.stack((v, q, p, p, t, v), axis=-1)
        a2 = np.stack((t, v, v, q, p, p), axis=-1)
        a3 = np.stack((p, p, t, v, v, q), axis=-1)
        a4 = np.stack((a1, a2, a3), axis=-1)

        return np.einsum("...na, ...nab -> ...nb", mask.astype(hsv.dtype), a4)

    def adjust_brightness(self, color, brightness_factor):
        if brightness_factor < 0:
            raise ValueError(
                "brightness_factor ({}) is not non-negative.".format(brightness_factor)
            )

        return self.blend(color, np.zeros_like(color), brightness_factor)

    def adjust_contrast(self, color, contrast_factor):
        if contrast_factor < 0:
            raise ValueError(
                "contrast_factor ({}) is not non-negative.".format(contrast_factor)
            )
        mean = np.mean(RandomColorGrayScale.rgb_to_grayscale(color))
        return self.blend(color, mean, contrast_factor)

    def adjust_saturation(self, color, saturation_factor):
        if saturation_factor < 0:
            raise ValueError(
                "saturation_factor ({}) is not non-negative.".format(saturation_factor)
            )
        gray = RandomColorGrayScale.rgb_to_grayscale(color)
        return self.blend(color, gray, saturation_factor)

    def adjust_hue(self, color, hue_factor):
        if not (-0.5 <= hue_factor <= 0.5):
            raise ValueError(
                "hue_factor ({}) is not in [-0.5, 0.5].".format(hue_factor)
            )
        orig_dtype = color.dtype
        hsv = self.rgb2hsv(color / 255.0)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        h = (h + hue_factor) % 1.0
        hsv = np.stack((h, s, v), axis=-1)
        color_hue_adj = (self.hsv2rgb(hsv) * 255.0).astype(orig_dtype)
        return color_hue_adj

    @staticmethod
    def get_params(brightness, contrast, saturation, hue):
        fn_idx = torch.randperm(4)
        b = (
            None
            if brightness is None
            else np.random.uniform(brightness[0], brightness[1])
        )
        c = None if contrast is None else np.random.uniform(contrast[0], contrast[1])
        s = (
            None
            if saturation is None
            else np.random.uniform(saturation[0], saturation[1])
        )
        h = None if hue is None else np.random.uniform(hue[0], hue[1])
        return fn_idx, b, c, s, h

    def __call__(self, data_dict):
        (
            fn_idx,
            brightness_factor,
            contrast_factor,
            saturation_factor,
            hue_factor,
        ) = self.get_params(self.brightness, self.contrast, self.saturation, self.hue)

        for fn_id in fn_idx:
            if (
                fn_id == 0
                and brightness_factor is not None
                and np.random.rand() < self.p
            ):
                data_dict["color"] = self.adjust_brightness(
                    data_dict["color"], brightness_factor
                )
            elif (
                fn_id == 1 and contrast_factor is not None and np.random.rand() < self.p
            ):
                data_dict["color"] = self.adjust_contrast(
                    data_dict["color"], contrast_factor
                )
            elif (
                fn_id == 2
                and saturation_factor is not None
                and np.random.rand() < self.p
            ):
                data_dict["color"] = self.adjust_saturation(
                    data_dict["color"], saturation_factor
                )
            elif fn_id == 3 and hue_factor is not None and np.random.rand() < self.p:
                data_dict["color"] = self.adjust_hue(data_dict["color"], hue_factor)
        return data_dict


@TRANSFORMS.register_module()
class HueSaturationTranslation(object):
    @staticmethod
    def rgb_to_hsv(rgb):
        # Translated from source of colorsys.rgb_to_hsv
        # r,g,b should be a numpy arrays with values between 0 and 255
        # rgb_to_hsv returns an array of floats between 0.0 and 1.0.
        rgb = rgb.astype("float")
        hsv = np.zeros_like(rgb)
        # in case an RGBA array was passed, just copy the A channel
        hsv[..., 3:] = rgb[..., 3:]
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        maxc = np.max(rgb[..., :3], axis=-1)
        minc = np.min(rgb[..., :3], axis=-1)
        hsv[..., 2] = maxc
        mask = maxc != minc
        hsv[mask, 1] = (maxc - minc)[mask] / maxc[mask]
        rc = np.zeros_like(r)
        gc = np.zeros_like(g)
        bc = np.zeros_like(b)
        rc[mask] = (maxc - r)[mask] / (maxc - minc)[mask]
        gc[mask] = (maxc - g)[mask] / (maxc - minc)[mask]
        bc[mask] = (maxc - b)[mask] / (maxc - minc)[mask]
        hsv[..., 0] = np.select(
            [r == maxc, g == maxc], [bc - gc, 2.0 + rc - bc], default=4.0 + gc - rc
        )
        hsv[..., 0] = (hsv[..., 0] / 6.0) % 1.0
        return hsv

    @staticmethod
    def hsv_to_rgb(hsv):
        # Translated from source of colorsys.hsv_to_rgb
        # h,s should be a numpy arrays with values between 0.0 and 1.0
        # v should be a numpy array with values between 0.0 and 255.0
        # hsv_to_rgb returns an array of uints between 0 and 255.
        rgb = np.empty_like(hsv)
        rgb[..., 3:] = hsv[..., 3:]
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        i = (h * 6.0).astype("uint8")
        f = (h * 6.0) - i
        p = v * (1.0 - s)
        q = v * (1.0 - s * f)
        t = v * (1.0 - s * (1.0 - f))
        i = i % 6
        conditions = [s == 0.0, i == 1, i == 2, i == 3, i == 4, i == 5]
        rgb[..., 0] = np.select(conditions, [v, q, p, p, t, v], default=v)
        rgb[..., 1] = np.select(conditions, [v, v, v, q, p, p], default=t)
        rgb[..., 2] = np.select(conditions, [v, p, t, v, v, q], default=p)
        return rgb.astype("uint8")

    def __init__(self, hue_max=0.5, saturation_max=0.2):
        self.hue_max = hue_max
        self.saturation_max = saturation_max

    def __call__(self, data_dict):
        if "color" in data_dict.keys():
            # Assume color[:, :3] is rgb
            hsv = HueSaturationTranslation.rgb_to_hsv(data_dict["color"][:, :3])
            hue_val = (np.random.rand() - 0.5) * 2 * self.hue_max
            sat_ratio = 1 + (np.random.rand() - 0.5) * 2 * self.saturation_max
            hsv[..., 0] = np.remainder(hue_val + hsv[..., 0] + 1, 1)
            hsv[..., 1] = np.clip(sat_ratio * hsv[..., 1], 0, 1)
            data_dict["color"][:, :3] = np.clip(
                HueSaturationTranslation.hsv_to_rgb(hsv), 0, 255
            )
        return data_dict


@TRANSFORMS.register_module()
class RandomDropColor(object):
    def __init__(self, drop_ratio=0.2, drop_application_ratio=0.5):
        self.drop_ratio = drop_ratio
        self.drop_application_ratio = drop_application_ratio
        self.drop_value = 0.0

    def __call__(self, data_dict):
        if (
            "color" in data_dict.keys()
            and random.random() < self.drop_application_ratio
        ):
            n = len(data_dict["color"])
            idx = np.random.choice(n, int(n * self.drop_ratio), replace=False)
            data_dict["color"][idx] = self.drop_value
        return data_dict


@TRANSFORMS.register_module()
class RandomDropNormal(object):
    def __init__(self, drop_ratio=0.2, drop_application_ratio=0.5):
        self.drop_ratio = drop_ratio
        self.drop_application_ratio = drop_application_ratio
        self.drop_value = 0.0

    def __call__(self, data_dict):
        if (
            "normal" in data_dict.keys()
            and random.random() < self.drop_application_ratio
        ):
            n = len(data_dict["normal"])
            num_to_drop = int(n * self.drop_ratio)
            idx = np.random.choice(n, num_to_drop, replace=False)
            data_dict["normal"][idx] = self.drop_value
        return data_dict


@TRANSFORMS.register_module()
class RandomColorDrop(object):
    def __init__(self, p=0.2, color_augment=0.0):
        self.p = p
        self.color_augment = color_augment

    def __call__(self, data_dict):
        if "color" in data_dict.keys() and np.random.rand() < self.p:
            data_dict["color"] *= self.color_augment
        return data_dict

    def __repr__(self):
        return "RandomColorDrop(color_augment: {}, p: {})".format(
            self.color_augment, self.p
        )


@TRANSFORMS.register_module()
class ElasticDistortion(object):
    def __init__(self, distortion_params=None):
        self.distortion_params = (
            [[0.2, 0.4], [0.8, 1.6]] if distortion_params is None else distortion_params
        )

    @staticmethod
    def elastic_distortion(coords, granularity, magnitude):
        """
        Apply elastic distortion on sparse coordinate space.
        pointcloud: numpy array of (number of points, at least 3 spatial dims)
        granularity: size of the noise grid (in same scale[m/cm] as the voxel grid)
        magnitude: noise multiplier
        """
        blurx = np.ones((3, 1, 1, 1)).astype("float32") / 3
        blury = np.ones((1, 3, 1, 1)).astype("float32") / 3
        blurz = np.ones((1, 1, 3, 1)).astype("float32") / 3
        coords_min = coords.min(0)

        # Create Gaussian noise tensor of the size given by granularity.
        noise_dim = ((coords - coords_min).max(0) // granularity).astype(int) + 3
        noise = np.random.randn(*noise_dim, 3).astype(np.float32)

        # Smoothing.
        for _ in range(2):
            noise = scipy.ndimage.filters.convolve(
                noise, blurx, mode="constant", cval=0
            )
            noise = scipy.ndimage.filters.convolve(
                noise, blury, mode="constant", cval=0
            )
            noise = scipy.ndimage.filters.convolve(
                noise, blurz, mode="constant", cval=0
            )

        # Trilinear interpolate noise filters for each spatial dimensions.
        ax = [
            np.linspace(d_min, d_max, d)
            for d_min, d_max, d in zip(
                coords_min - granularity,
                coords_min + granularity * (noise_dim - 2),
                noise_dim,
            )
        ]
        interp = scipy.interpolate.RegularGridInterpolator(
            ax, noise, bounds_error=False, fill_value=0
        )
        coords += interp(coords) * magnitude
        return coords

    def __call__(self, data_dict):
        if "coord" in data_dict.keys() and self.distortion_params is not None:
            if random.random() < 0.95:
                for granularity, magnitude in self.distortion_params:
                    data_dict["coord"] = self.elastic_distortion(
                        data_dict["coord"], granularity, magnitude
                    )
        return data_dict


@TRANSFORMS.register_module()
class GridSample(object):
    def __init__(
        self,
        grid_size=0.05,
        hash_type="fnv",
        mode="train",
        return_inverse=False,
        return_grid_coord=False,
        return_min_coord=False,
        return_displacement=False,
        project_displacement=False,
    ):
        self.grid_size = grid_size
        self.hash = self.fnv_hash_vec if hash_type == "fnv" else self.ravel_hash_vec
        assert mode in ["train", "test"]
        self.mode = mode
        self.return_inverse = return_inverse
        self.return_grid_coord = return_grid_coord
        self.return_min_coord = return_min_coord
        self.return_displacement = return_displacement
        self.project_displacement = project_displacement

    def __call__(self, data_dict):
        assert "coord" in data_dict.keys()
        scaled_coord = data_dict["coord"] / np.array(self.grid_size)
        grid_coord = np.floor(scaled_coord).astype(int)
        min_coord = grid_coord.min(0)
        grid_coord -= min_coord
        scaled_coord -= min_coord
        min_coord = min_coord * np.array(self.grid_size)
        key = self.hash(grid_coord)
        idx_sort = np.argsort(key)
        key_sort = key[idx_sort]
        _, inverse, count = np.unique(key_sort, return_inverse=True, return_counts=True)
        if self.mode == "train":  # train mode
            idx_select = (
                np.cumsum(np.insert(count, 0, 0)[0:-1])
                + np.random.randint(0, count.max(), count.size) % count
            )
            idx_unique = idx_sort[idx_select]
            if "sampled_index" in data_dict:
                # for ScanNet data efficient, we need to make sure labeled point is sampled.
                idx_unique = np.unique(
                    np.append(idx_unique, data_dict["sampled_index"])
                )
                mask = np.zeros_like(data_dict["segment"]).astype(bool)
                mask[data_dict["sampled_index"]] = True
                data_dict["sampled_index"] = np.where(mask[idx_unique])[0]
            data_dict = index_operator(data_dict, idx_unique)
            if self.return_inverse:
                data_dict["inverse"] = np.zeros_like(inverse)
                data_dict["inverse"][idx_sort] = inverse
            if self.return_grid_coord:
                data_dict["grid_coord"] = grid_coord[idx_unique]
                if "grid_coord" not in data_dict["index_valid_keys"]:
                    data_dict["index_valid_keys"].append("grid_coord")
            if self.return_min_coord:
                data_dict["min_coord"] = min_coord.reshape([1, 3])
            if self.return_displacement:
                displacement = (
                    scaled_coord - grid_coord - 0.5
                )  # [0, 1] -> [-0.5, 0.5] displacement to center
                if self.project_displacement:
                    displacement = np.sum(
                        displacement * data_dict["normal"], axis=-1, keepdims=True
                    )
                data_dict["displacement"] = displacement[idx_unique]
                if "displacement" not in data_dict["index_valid_keys"]:
                    data_dict["index_valid_keys"].append("displacement")
            return data_dict

        elif self.mode == "test":  # test mode
            data_part_list = []
            for i in range(count.max()):
                idx_select = np.cumsum(np.insert(count, 0, 0)[0:-1]) + i % count
                idx_part = idx_sort[idx_select]
                data_part = index_operator(data_dict, idx_part, duplicate=True)
                data_part["index"] = idx_part
                if self.return_inverse:
                    data_part["inverse"] = np.zeros_like(inverse)
                    data_part["inverse"][idx_sort] = inverse
                if self.return_grid_coord:
                    data_part["grid_coord"] = grid_coord[idx_part]
                    if "grid_coord" not in data_part["index_valid_keys"]:
                        data_part["index_valid_keys"].append("grid_coord")
                if self.return_min_coord:
                    data_part["min_coord"] = min_coord.reshape([1, 3])
                if self.return_displacement:
                    displacement = (
                        scaled_coord - grid_coord - 0.5
                    )  # [0, 1] -> [-0.5, 0.5] displacement to center
                    if self.project_displacement:
                        displacement = np.sum(
                            displacement * data_dict["normal"], axis=-1, keepdims=True
                        )
                    data_part["displacement"] = displacement[idx_part]
                    if "displacement" not in data_part["index_valid_keys"]:
                        data_part["index_valid_keys"].append("displacement")
                data_part_list.append(data_part)
            return data_part_list
        else:
            raise NotImplementedError

    @staticmethod
    def ravel_hash_vec(arr):
        """
        Ravel the coordinates after subtracting the min coordinates.
        """
        assert arr.ndim == 2
        arr = arr.copy()
        arr -= arr.min(0)
        arr = arr.astype(np.uint64, copy=False)
        arr_max = arr.max(0).astype(np.uint64) + 1

        keys = np.zeros(arr.shape[0], dtype=np.uint64)
        # Fortran style indexing
        for j in range(arr.shape[1] - 1):
            keys += arr[:, j]
            keys *= arr_max[j + 1]
        keys += arr[:, -1]
        return keys

    @staticmethod
    def fnv_hash_vec(arr):
        """
        FNV64-1A
        """
        assert arr.ndim == 2
        # Floor first for negative coordinates
        arr = arr.copy()
        arr = arr.astype(np.uint64, copy=False)
        hashed_arr = np.uint64(14695981039346656037) * np.ones(
            arr.shape[0], dtype=np.uint64
        )
        for j in range(arr.shape[1]):
            hashed_arr *= np.uint64(1099511628211)
            hashed_arr = np.bitwise_xor(hashed_arr, arr[:, j])
        return hashed_arr


@TRANSFORMS.register_module()
class SphereCrop(object):
    def __init__(self, point_max=80000, sample_rate=None, mode="random", point_min=None, max_retries=100):
        self.point_max = point_max
        self.sample_rate = sample_rate
        assert mode in ["random", "center", "all", "given"]
        self.mode = mode
        self.point_min = point_min
        self.max_retries = max_retries

    def __call__(self, data_dict):
        point_max = (
            int(self.sample_rate * data_dict["coord"].shape[0])
            if self.sample_rate is not None
            else self.point_max
        )

        assert "coord" in data_dict.keys()
        if data_dict["coord"].shape[0] > point_max:
            if self.mode == "random":
                # Retry logic for random mode when point_min is specified
                for attempt in range(self.max_retries):
                    center = data_dict["coord"][
                        np.random.randint(data_dict["coord"].shape[0])
                    ]
                    idx_crop = np.argsort(np.sum(np.square(data_dict["coord"] - center), 1))[
                        :point_max
                    ]
                    if self.point_min is None or len(idx_crop) >= self.point_min:
                        break
                data_dict = index_operator(data_dict, idx_crop)
            elif self.mode == "center":
                center = data_dict["coord"][data_dict["coord"].shape[0] // 2]
                idx_crop = np.argsort(np.sum(np.square(data_dict["coord"] - center), 1))[
                    :point_max
                ]
                data_dict = index_operator(data_dict, idx_crop)
            elif self.mode == "given":
                given_index = data_dict["correspondence"].reshape(
                    data_dict["correspondence"].shape[0], -1
                )
                given_index = np.all(
                    given_index != np.ones_like(given_index[0]) * -1, axis=1
                )
                given_coord = data_dict["coord"][given_index]
                if given_coord.shape[0] == 0:
                    center = data_dict["coord"][
                        np.random.randint(data_dict["coord"].shape[0])
                    ]
                else:
                    center = np.mean(given_coord, axis=0)
                idx_crop = np.argsort(np.sum(np.square(data_dict["coord"] - center), 1))[
                    :point_max
                ]
                data_dict = index_operator(data_dict, idx_crop)
            else:
                raise NotImplementedError
        return data_dict


@TRANSFORMS.register_module()
class BiasedSphereCrop(object):
    """
    Sphere crop that biases sampling toward specified anchor points (e.g., neutrino interaction vertices).

    This is useful for LArTPC data where ~10% of points come from neutrino interactions
    and ~90% come from cosmic ray backgrounds. By biasing the crop center toward the
    neutrino interaction region, we ensure the model sees relevant physics during training.

    Args:
        anchor_points_key (str): Key in data_dict containing (N, 3) array of anchor points
            to bias sampling toward (e.g., neutrino vertices, signal particle positions).
        anchor_pdf_key (str or None): Key in data_dict containing (N,) probability array
            for sampling anchor points. If None, uniform sampling over anchors.
        radius (float): Standard deviation of 3D Gaussian offset from selected anchor point.
            The actual crop center = anchor_point + N(0, radius) in each dimension.
        point_max (int): Maximum number of points to keep after cropping.
        point_min (int or None): Minimum number of points required. If crop has fewer,
            retry with a different center.
        prob_random (float): Probability of falling back to random SphereCrop behavior
            (uniform random point selection). Default 0.0 (always use biased sampling).
        max_retries (int): Maximum attempts to find a valid crop center.
        fallback_to_random (bool): If True and no valid anchor points exist, fall back
            to random mode. If False, raise an error.

    The transform expects data_dict to contain:
        - "coord": (M, 3) array of point coordinates
        - anchor_points_key: (N, 3) array of anchor coordinates
        - anchor_pdf_key (optional): (N,) probability distribution over anchors

    Example config:
        dict(
            type="BiasedSphereCrop",
            anchor_points_key="nu_vertices",  # or "signal_coords"
            anchor_pdf_key="vertex_weights",   # optional
            radius=50.0,  # cm, std dev of Gaussian offset
            point_max=80000,
            point_min=10000,
            prob_random=0.1,  # 10% chance of random crop
        )
    """

    def __init__(
        self,
        anchor_points_key="anchor_points",
        anchor_pdf_key=None,
        radius=50.0,
        point_max=80000,
        point_min=None,
        prob_random=0.0,
        max_retries=100,
        fallback_to_random=True,
    ):
        self.anchor_points_key = anchor_points_key
        self.anchor_pdf_key = anchor_pdf_key
        self.radius = radius
        self.point_max = point_max
        self.point_min = point_min
        self.prob_random = prob_random
        self.max_retries = max_retries
        self.fallback_to_random = fallback_to_random

    def _select_biased_center(self, anchor_points, anchor_pdf=None):
        """
        Select a crop center biased toward anchor points.

        1. Sample an anchor point (weighted by pdf if provided)
        2. Add a 3D Gaussian offset with std=radius

        Returns:
            (3,) array - the crop center coordinates
        """
        n_anchors = anchor_points.shape[0]

        # Normalize pdf if provided, otherwise uniform
        if anchor_pdf is not None:
            pdf = np.asarray(anchor_pdf, dtype=np.float64)
            pdf = pdf / pdf.sum()  # Ensure it sums to 1
        else:
            pdf = np.ones(n_anchors) / n_anchors

        # Sample an anchor point according to pdf
        anchor_idx = np.random.choice(n_anchors, p=pdf)
        anchor = anchor_points[anchor_idx]

        # Add 3D Gaussian offset
        offset = np.random.normal(0, self.radius, size=3)
        center = anchor + offset

        return center

    def _random_center(self, coord):
        """Select a random point from the point cloud as center."""
        idx = np.random.randint(coord.shape[0])
        return coord[idx]

    def _crop_around_center(self, data_dict, center, point_max):
        """Crop points closest to the given center."""
        coord = data_dict["coord"]
        distances_sq = np.sum(np.square(coord - center), axis=1)
        idx_crop = np.argsort(distances_sq)[:point_max]
        return idx_crop

    def __call__(self, data_dict):
        assert "coord" in data_dict.keys(), "BiasedSphereCrop requires 'coord' in data_dict"

        coord = data_dict["coord"]
        n_points = coord.shape[0]

        # If we have fewer points than max, no cropping needed
        if n_points <= self.point_max:
            return data_dict

        # Check if we should use random mode this time
        use_random = np.random.rand() < self.prob_random

        # Check if anchor points are available
        has_anchors = (
            self.anchor_points_key in data_dict
            and data_dict[self.anchor_points_key] is not None
            and len(data_dict[self.anchor_points_key]) > 0
        )

        if use_random or not has_anchors:
            if not has_anchors and not self.fallback_to_random and not use_random:
                raise ValueError(
                    f"BiasedSphereCrop: '{self.anchor_points_key}' not found or empty in data_dict, "
                    f"and fallback_to_random=False"
                )
            # Fall back to random mode (same as SphereCrop random)
            for attempt in range(self.max_retries):
                center = self._random_center(coord)
                idx_crop = self._crop_around_center(data_dict, center, self.point_max)
                if self.point_min is None or len(idx_crop) >= self.point_min:
                    break
            data_dict = index_operator(data_dict, idx_crop)
        else:
            # Use biased sampling toward anchor points
            anchor_points = np.asarray(data_dict[self.anchor_points_key])
            anchor_pdf = None
            if self.anchor_pdf_key is not None and self.anchor_pdf_key in data_dict:
                anchor_pdf = data_dict[self.anchor_pdf_key]

            for attempt in range(self.max_retries):
                center = self._select_biased_center(anchor_points, anchor_pdf)
                #print(f" attempt[{attempt}] ",center)
                idx_crop = self._crop_around_center(data_dict, center, self.point_max)
                if self.point_min is None or len(idx_crop) >= self.point_min:
                    break
            data_dict = index_operator(data_dict, idx_crop)

        return data_dict


@TRANSFORMS.register_module()
class ShufflePoint(object):
    def __call__(self, data_dict):
        assert "coord" in data_dict.keys()
        shuffle_index = np.arange(data_dict["coord"].shape[0])
        np.random.shuffle(shuffle_index)
        data_dict = index_operator(data_dict, shuffle_index)
        return data_dict


@TRANSFORMS.register_module()
class CropBoundary(object):
    def __call__(self, data_dict):
        assert "segment" in data_dict
        segment = data_dict["segment"].flatten()
        mask = (segment != 0) * (segment != 1)
        data_dict = index_operator(data_dict, mask)
        return data_dict


@TRANSFORMS.register_module()
class ContrastiveViewsGenerator(object):
    def __init__(
        self,
        view_keys=("coord", "color", "normal", "origin_coord"),
        view_trans_cfg=None,
    ):
        self.view_keys = view_keys
        self.view_trans = Compose(view_trans_cfg)

    def __call__(self, data_dict):
        view1_dict = dict()
        view2_dict = dict()
        for key in self.view_keys:
            view1_dict[key] = data_dict[key].copy()
            view2_dict[key] = data_dict[key].copy()
        view1_dict = self.view_trans(view1_dict)
        view2_dict = self.view_trans(view2_dict)
        for key, value in view1_dict.items():
            data_dict["view1_" + key] = value
        for key, value in view2_dict.items():
            data_dict["view2_" + key] = value
        return data_dict


@TRANSFORMS.register_module()
class MultiViewGenerator(object):
    def __init__(
        self,
        global_view_num=2,
        global_view_scale=(0.4, 1.0),
        local_view_num=4,
        local_view_scale=(0.1, 0.4),
        global_shared_transform=None,
        global_transform=None,
        local_transform=None,
        max_size=65536,
        enc2d_max_size=102400,
        enc2d_scale=(0.8, 1),
        center_height_scale=(0, 1),
        shared_global_view=False,
        view_keys=("coord", "origin_coord", "color", "normal", "correspondence"),
        static_view_keys=("name", "img_num"),
        local_center_key=None,
        local_center_prob=0.0,
    ):
        # local_center_key / local_center_prob (2x2 P2 ablation): with this probability a local view is centred on a
        # point where data_dict[local_center_key] (per-point bool, e.g. truth-free "contained" activity) is True,
        # instead of on any uncovered point. Default None = unchanged behaviour and random stream.
        self.local_center_key = local_center_key
        self.local_center_prob = local_center_prob
        self.global_view_num = global_view_num
        self.global_view_scale = global_view_scale
        self.local_view_num = local_view_num
        self.local_view_scale = local_view_scale
        self.global_shared_transform = Compose(global_shared_transform)
        self.global_transform = Compose(global_transform)
        self.local_transform = Compose(local_transform)
        self.max_size = max_size
        self.enc2d_max_size = enc2d_max_size
        self.enc2d_scale = enc2d_scale
        self.center_height_scale = center_height_scale
        self.shared_global_view = shared_global_view
        self.view_keys = view_keys
        self.static_view_keys = static_view_keys
        assert "coord" in view_keys

    def get_view(self, point, center, scale, if_enc2d=False):
        coord = point["coord"]
        max_size = min(self.max_size, coord.shape[0])
        enc2d_max_size = min(self.enc2d_max_size, coord.shape[0])
        size = 0
        for _ in range(10):
            if if_enc2d:
                size = enc2d_max_size
            else:
                size = int(np.random.uniform(*scale) * max_size)
            if size > 0:
                break
        if size == 0:
            size = max(10, scale[-1] * max_size)
        assert size > 0
        index = np.argsort(np.sum(np.square(coord - center), axis=-1))[:size]
        view = dict(index=index)
        for key in point.keys():
            if key in self.view_keys:
                view[key] = point[key][index]
            if key in self.static_view_keys:
                view[key] = point[key]
        if "index_valid_keys" in point.keys():
            # inherit index_valid_keys from point
            view["index_valid_keys"] = point["index_valid_keys"]
        return view

    @staticmethod
    def match_point_image(major_view, data_dict):
        major_correspondence = major_view["correspondence"].transpose(1, 0, 2)
        correspondence = data_dict["correspondence"].transpose(1, 0, 2)
        is_all_neg1 = np.any(major_correspondence != np.array([-1, -1]), axis=(1, 2))
        indices = np.where(is_all_neg1)[0]
        img_dict = {
            "images": data_dict["images"][indices],
            "img_num": indices.shape[0],
            "major_correspondence": major_correspondence[indices].transpose(1, 0, 2),
            "correspondence": correspondence[indices].transpose(1, 0, 2),
        }
        return img_dict

    def __call__(self, data_dict):
        coord = data_dict["coord"]
        point = self.global_shared_transform(copy.deepcopy(data_dict))
        z_min = coord[:, 2].min()
        z_max = coord[:, 2].max()
        z_min_ = z_min + (z_max - z_min) * self.center_height_scale[0]
        z_max_ = z_min + (z_max - z_min) * self.center_height_scale[1]
        if "correspondence" not in data_dict.keys():
            center_mask = np.logical_and(coord[:, 2] >= z_min_, coord[:, 2] <= z_max_)
            major_center = coord[np.random.choice(np.where(center_mask)[0])]
            major_view = self.get_view(point, major_center, self.global_view_scale)
        else:
            given_index = data_dict["correspondence"].reshape(
                data_dict["correspondence"].shape[0], -1
            )
            given_index = np.all(
                given_index != np.ones_like(given_index[0]) * -1, axis=1
            )
            given_coord = data_dict["coord"][given_index]
            if given_coord.shape[0] == 0:
                center_mask = np.logical_and(
                    coord[:, 2] >= z_min_, coord[:, 2] <= z_max_
                )
                major_center = coord[np.random.choice(np.where(center_mask)[0])]
            else:
                major_center = np.mean(given_coord, axis=0)
            major_view = self.get_view(
                point, major_center, self.global_view_scale, if_enc2d=True
            )
            img_dict = self.match_point_image(major_view, data_dict)
            major_view["correspondence"] = img_dict["major_correspondence"]
            data_dict["correspondence"] = img_dict["correspondence"]
            point["correspondence"] = img_dict["correspondence"]
            data_dict["img_num"] = img_dict["img_num"]
            data_dict["images"] = img_dict["images"]
        major_coord = major_view["coord"]

        # get global views: restrict the center of left global view within the major global view
        if not self.shared_global_view:
            global_views = [
                self.get_view(
                    point=point,
                    center=major_coord[np.random.randint(major_coord.shape[0])],
                    scale=self.global_view_scale,
                )
                for _ in range(self.global_view_num - 1)
            ]
        else:
            global_views = [
                {key: value.copy() for key, value in major_view.items()}
                for _ in range(self.global_view_num - 1)
            ]

        global_views = [major_view] + global_views

        # get local views: restrict the center of local view within the major global view
        cover_mask = np.zeros_like(major_view["index"], dtype=bool)
        pref_mask = None
        if self.local_center_key is not None and self.local_center_key in data_dict:
            pref_mask = np.asarray(data_dict[self.local_center_key], bool)[major_view["index"]]
        local_views = []
        for i in range(self.local_view_num):
            if sum(~cover_mask) == 0:
                # reset cover mask if all points are sampled
                cover_mask[:] = False
            candidates = np.where(~cover_mask)[0]
            if pref_mask is not None and np.random.rand() < self.local_center_prob:
                preferred = np.where(pref_mask & ~cover_mask)[0]
                if preferred.size == 0:
                    preferred = np.where(pref_mask)[0]
                if preferred.size > 0:
                    candidates = preferred
            local_view = self.get_view(
                point=data_dict,
                center=major_coord[np.random.choice(candidates)],
                scale=self.local_view_scale,
            )
            local_views.append(local_view)
            cover_mask[np.isin(major_view["index"], local_view["index"])] = True

        # augmentation and concat
        view_dict = {}
        for global_view in global_views:
            global_view.pop("index")
            global_view = self.global_transform(global_view)
            for key in self.view_keys:
                if f"global_{key}" in view_dict.keys():
                    view_dict[f"global_{key}"].append(global_view[key])
                else:
                    view_dict[f"global_{key}"] = [global_view[key]]
        view_dict["global_offset"] = np.cumsum(
            [data.shape[0] for data in view_dict["global_coord"]]
        )
        for local_view in local_views:
            local_view.pop("index")
            local_view = self.local_transform(local_view)
            for key in self.view_keys:
                if f"local_{key}" in view_dict.keys():
                    view_dict[f"local_{key}"].append(local_view[key])
                else:
                    view_dict[f"local_{key}"] = [local_view[key]]
        view_dict["local_offset"] = np.cumsum(
            [data.shape[0] for data in view_dict["local_coord"]]
        )

        for key in view_dict.keys():
            if "offset" not in key:
                if key in self.static_view_keys:
                    view_dict[key] = view_dict[key]
                else:
                    view_dict[key] = np.concatenate(view_dict[key], axis=0)
        data_dict.update(view_dict)
        return data_dict


@TRANSFORMS.register_module()
class InstanceParser(object):
    def __init__(self, segment_ignore_index=(-1, 0, 1), instance_ignore_index=-1):
        self.segment_ignore_index = segment_ignore_index
        self.instance_ignore_index = instance_ignore_index

    def __call__(self, data_dict):
        coord = data_dict["coord"]
        segment = data_dict["segment"]
        instance = data_dict["instance"]
        mask = ~np.in1d(segment, self.segment_ignore_index)
        # mapping ignored instance to ignore index
        instance[~mask] = self.instance_ignore_index
        # reorder left instance
        unique, inverse = np.unique(instance[mask], return_inverse=True)
        instance_num = len(unique)
        instance[mask] = inverse
        # init instance information
        centroid = np.ones((coord.shape[0], 3)) * self.instance_ignore_index
        bbox = np.ones((instance_num, 8)) * self.instance_ignore_index
        vacancy = [
            index for index in self.segment_ignore_index if index >= 0
        ]  # vacate class index

        for instance_id in range(instance_num):
            mask_ = instance == instance_id
            coord_ = coord[mask_]
            bbox_min = coord_.min(0)
            bbox_max = coord_.max(0)
            bbox_centroid = coord_.mean(0)
            bbox_center = (bbox_max + bbox_min) / 2
            bbox_size = bbox_max - bbox_min
            bbox_theta = np.zeros(1, dtype=coord_.dtype)
            bbox_class = np.array([segment[mask_][0]], dtype=coord_.dtype)
            # shift class index to fill vacate class index caused by segment ignore index
            bbox_class -= np.greater(bbox_class, vacancy).sum()

            centroid[mask_] = bbox_centroid
            bbox[instance_id] = np.concatenate(
                [bbox_center, bbox_size, bbox_theta, bbox_class]
            )  # 3 + 3 + 1 + 1 = 8
        data_dict["instance"] = instance
        data_dict["instance_centroid"] = centroid
        data_dict["bbox"] = bbox
        return data_dict


class Compose(object):
    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else []
        self.transforms = []
        for t_cfg in self.cfg:
            self.transforms.append(TRANSFORMS.build(t_cfg))

    def __call__(self, data_dict):
        for t in self.transforms:
            data_dict = t(data_dict)
        return data_dict


@TRANSFORMS.register_module()
class ImgToTensor(object):
    def __init__(self):
        self.totensor = transforms.ToTensor()

    def __call__(self, img):
        return self.totensor(img)


@TRANSFORMS.register_module()
class ImgGaussianBlur(object):
    """
    Apply Gaussian Blur to the PIL image.
    """

    def __init__(
        self, *, p: float = 0.5, radius_min: float = 0.1, radius_max: float = 2.0
    ):
        # NOTE: torchvision is applying 1 - probability to return the original image
        self.p = p
        self.transform = transforms.GaussianBlur(
            kernel_size=9, sigma=(radius_min, radius_max)
        )
        super().__init__()

    def __call__(self, img):
        if np.random.rand() < self.p:
            img = self.transform(img)
        return img


@TRANSFORMS.register_module()
class ImgChromaticJitter(object):
    def __init__(self, p=0.95, std=0.005):
        self.p = p
        self.std = std

    def __call__(self, img):
        if np.random.rand() < self.p:
            noise = torch.rand(3)
            noise *= self.std
            noise = noise[:, None, None].expand_as(img)
            img += noise
            img = torch.clip(img, 0, 1)
        return img


@TRANSFORMS.register_module()
class ImgPixelContrast(object):
    def __init__(self, threshold, p=0.2):
        super().__init__()
        self.p = p
        self.threshold = threshold

    def __call__(self, img):
        if np.random.rand() < self.p:
            n, h, w = img.shape[0], img.shape[2], img.shape[3]
            num_pixels = int(self.threshold * h * w * n)
            indices = torch.randint(0, n * h * w, (num_pixels,))
            img = img.permute(0, 2, 3, 1).reshape(-1, 3)
            img[indices, :] = 255.0 - img[indices, :]
            img = img.reshape(n, h, w, 3).permute(0, 3, 1, 2)
        return img


IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


@TRANSFORMS.register_module()
class Imgnormalize(object):
    def __init__(self, mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD):
        super().__init__()
        self.normalize = transforms.Normalize(mean=mean, std=std)

    def __call__(self, img):
        return self.normalize(img)


@TRANSFORMS.register_module()
class ImgRandomHorizontalFlip(object):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p
        self.imgrandomhorizontalflip = transforms.RandomHorizontalFlip(p=p)

    def __call__(self, img):
        return self.imgrandomhorizontalflip(img)


@TRANSFORMS.register_module()
class ImgRandomResizedCrop(object):
    def __init__(self, size, scale, interpolation):
        super().__init__()
        self.imgrandomresizedcrop = transforms.RandomResizedCrop(
            size=size, scale=scale, interpolation=interpolation
        )

    def __call__(self, img):
        return self.imgrandomresizedcrop(img)


@TRANSFORMS.register_module()
class ImgRandomColorJitter(object):
    def __init__(self, brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8):
        colorjitter = transforms.ColorJitter(
            brightness=brightness, contrast=contrast, saturation=saturation, hue=hue
        )
        super().__init__()
        self.p = p
        self.colorjitter = colorjitter

    def __call__(self, img):
        return self.colorjitter(img)


@TRANSFORMS.register_module()
class ImgRandomGrayscale(object):
    def __init__(self, p=0.1):
        super().__init__()
        self.p = p
        self.imgrandomgrayscale = transforms.RandomGrayscale(p=p)

    def __call__(self, img):
        return self.imgrandomgrayscale(img)


@TRANSFORMS.register_module()
class ImgRandomSolarize(object):
    def __init__(self, threshold, p=0.1):
        super().__init__()
        self.p = p
        self.imgrandomsolarize = transforms.RandomSolarize(threshold=threshold, p=p)

    def __call__(self, img):
        return self.imgrandomsolarize(img)


@TRANSFORMS.register_module()
class ImgAugmentation(object):
    def __init__(
        self,
        imgtransforms,
        crop_h=518,
        crop_w=518,
        patch_h=37,
        patch_w=37,
        patch_size=14,
    ):
        self.transforms = []
        self.transforms_cfg = imgtransforms
        for t_cfg in self.transforms_cfg:
            self.transforms.append(TRANSFORMS.build(t_cfg))
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.patch_size = patch_size
        self.crop_start = [
            random.randint(0, patch_h * patch_size - crop_h),
            random.randint(0, patch_w * patch_size - crop_w),
        ]

    def __call__(self, point):
        point["images"] = transforms.functional.crop(
            point["images"],
            top=self.crop_start[0],
            left=self.crop_start[1],
            height=self.crop_h,
            width=self.crop_w,
        )
        for id, t in enumerate(self.transforms):
            point["images"] = t(point["images"])
        correspondence = point["correspondence"]
        correspondence_shape = correspondence.shape
        correspondence = correspondence.reshape(-1, 2)
        mask = (
            (self.crop_start[0] <= correspondence[:, 0])
            & (correspondence[:, 0] < self.crop_start[0] + self.crop_h)
            & (self.crop_start[1] <= correspondence[:, 1])
            & (correspondence[:, 1] < self.crop_start[1] + self.crop_w)
        )
        correspondence[~mask] = np.array([-1, -1])
        correspondence[mask] -= np.array(self.crop_start)
        point["correspondence"] = correspondence.reshape(correspondence_shape)
        return point


@TRANSFORMS.register_module()
class LogTransform(object):
    """
    By Sam Young from https://github.com/DeepLearnPhysics/particle-imaging-models/

    `mode` selects the scaling; mode=None (default) derives it from the legacy
    `log` flag, keeping every existing config bit-identical. mode="asinh"
    (P05B.5, input_dist_study verdict) expects the LOADER output — already
    clipped to [0, max_val] and offset by add_min_pixval — so unlike the log
    branch it must not add min_val again.
    """
    def __init__(self, min_val=1.0e-2, max_val=20.0, log=True, keys=("energy",),
                 mode=None, asinh_scale=50.0):
        assert mode in (None, "log", "linear", "asinh"), mode
        self.min_val = min_val
        self.max_val = max_val
        self.log = log
        self.mode = mode
        self.asinh_scale = asinh_scale
        if not isinstance(keys, tuple):
            keys = (keys,)
        self.keys = keys

    def log_transform(self, x):
        """Transform energy to logarithmic scale on [-1,1]"""
        # [emin, emax] -> [-1,1]
        y0 = np.log10(self.min_val)
        y1 = np.log10(self.max_val + self.min_val)
        return 2 * (np.log10(x + self.min_val) - y0) / (y1 - y0) - 1

    def linear_transform(self, x):
        """Transform energy to linear scale on [-1,1]"""
        return 2 * (x - self.min_val) / (self.max_val - self.min_val) - 1

    def asinh_transform(self, x):
        """Bounded asinh: [0, max_val] -> [-1, 1] with the knee at asinh_scale"""
        denom = np.arcsinh(self.max_val / self.asinh_scale)
        return 2 * np.arcsinh(np.clip(x, 0, self.max_val) / self.asinh_scale) / denom - 1

    def __call__(self, data_dict):
        mode = self.mode if self.mode is not None else ("log" if self.log else "linear")
        for k in self.keys:
            if k in data_dict.keys():
                if mode == "log":
                    data_dict[k] = self.log_transform(data_dict[k])
                elif mode == "linear":
                    data_dict[k] = self.linear_transform(data_dict[k])
                else:
                    data_dict[k] = self.asinh_transform(data_dict[k])
            else:
                raise ValueError(f"Key {k} not found in data_dict")
        return data_dict


@TRANSFORMS.register_module()
class GeneratePatchMask(object):
    """
    Generate grid-based patch mask for multi-view point clouds.

    Reimplements the masking logic from Sonata's generate_mask() in numpy.
    Quantizes coordinates into a 3D grid, assigns points to patches,
    then randomly selects a fraction of patches to mask.

    Operates on concatenated view arrays with cumulative offsets
    (as produced by MultiViewGenerator).

    Args:
        mask_size (float): Grid cell size for defining patches.
        mask_ratio (float): Fraction of patches to mask (0 to 1).
        prefix (str): Key prefix, e.g. "global" operates on
            data_dict["global_coord"] and data_dict["global_offset"].
    """

    def __init__(self, mask_size=2.0, mask_ratio=0.5, prefix="global"):
        self.mask_size = mask_size
        self.mask_ratio = mask_ratio
        self.prefix = prefix

    def __call__(self, data_dict):
        coord = data_dict[f"{self.prefix}_coord"]
        offset = data_dict[f"{self.prefix}_offset"]
        n_total = coord.shape[0]

        mask = np.zeros(n_total, dtype=bool)
        cluster = np.zeros(n_total, dtype=np.int64)

        prev = 0
        cluster_offset = 0
        for off in offset:
            off = int(off)
            view_coord = coord[prev:off]

            # Grid quantization (mirrors torch floor-divide in Sonata)
            min_coord = view_coord.min(axis=0)
            grid_coord = ((view_coord - min_coord) // self.mask_size).astype(
                np.int64
            )

            # Find unique patches and assign each point to its patch
            _, view_cluster = np.unique(
                grid_coord, axis=0, return_inverse=True
            )

            n_patches = int(view_cluster.max() + 1)
            n_mask = int(n_patches * self.mask_ratio)

            # Randomly select patches to mask
            mask_patch_ids = np.random.choice(
                n_patches, size=n_mask, replace=False
            )
            view_mask = np.isin(view_cluster, mask_patch_ids)

            mask[prev:off] = view_mask
            cluster[prev:off] = view_cluster + cluster_offset
            cluster_offset += n_patches
            prev = off

        data_dict[f"{self.prefix}_mask"] = mask
        data_dict[f"{self.prefix}_cluster"] = cluster
        return data_dict


@TRANSFORMS.register_module()
class ApplyMaskJitter(object):
    """
    Apply coordinate jitter to masked points.

    Reimplements the mask jitter from Sonata's forward() in numpy.
    Generates Gaussian noise for masked point coordinates and clips it.

    Args:
        jitter_sigma (float): Standard deviation of Gaussian noise.
        jitter_clip (float or None): Clip noise to +/- this value.
            Defaults to 2 * jitter_sigma.
        prefix (str): Key prefix matching GeneratePatchMask.
    """

    def __init__(self, jitter_sigma=0.125, jitter_clip=None, prefix="global"):
        self.jitter_sigma = jitter_sigma
        self.jitter_clip = (
            jitter_clip if jitter_clip is not None else 2.0 * jitter_sigma
        )
        self.prefix = prefix

    def __call__(self, data_dict):
        coord = data_dict[f"{self.prefix}_coord"]
        mask = data_dict[f"{self.prefix}_mask"]

        jittered = coord.copy()
        n_masked = int(mask.sum())
        if n_masked > 0:
            noise = np.random.randn(n_masked, 3) * self.jitter_sigma
            noise = np.clip(noise, -self.jitter_clip, self.jitter_clip)
            jittered[mask] = jittered[mask] + noise

        data_dict[f"{self.prefix}_jittered_coord"] = jittered
        return data_dict


@TRANSFORMS.register_module()
class RemapGhostLabel(object):
    """Binary remap of the dataset's ``segment`` field for the deghoster.

    ``segment`` values equal to ``ghost_source_index`` map to
    ``ghost_target_index`` (default 1). All other non-ignore values map to
    ``real_target_index`` (default 0). Values equal to ``ignore_index`` are
    preserved unchanged.

    Note: this expects the dataset to have already mapped its raw labels
    into the same index space as ``ghost_source_index``. For LArTPCDataset
    with ``label_mode='ssnet'`` and ``include_ghosts=True``, the dataset's
    SSNETLABEL_TO_CLASS sends ssnet=0 (background = hasmatch=0 ghost) to
    class 8, so ``ghost_source_index=8`` is correct in that pipeline.

    Prefer ``HasmatchAsGhost`` for a more direct binding to the ghost truth
    that doesn't depend on the dataset's internal class table.
    """

    def __init__(
        self,
        ghost_source_index: int = 8,
        ghost_target_index: int = 1,
        real_target_index: int = 0,
        ignore_index: int = -1,
    ):
        self.ghost_source_index = int(ghost_source_index)
        self.ghost_target_index = int(ghost_target_index)
        self.real_target_index = int(real_target_index)
        self.ignore_index = int(ignore_index)

    def __call__(self, data_dict):
        if "segment" not in data_dict:
            return data_dict
        seg = np.asarray(data_dict["segment"]).astype(np.int64)
        ignore = (seg == self.ignore_index)
        ghost = (seg == self.ghost_source_index)
        out = np.full_like(seg, self.real_target_index)
        out[ghost] = self.ghost_target_index
        out[ignore] = self.ignore_index
        data_dict["segment"] = out.astype(np.int64)
        return data_dict


@TRANSFORMS.register_module()
class HasmatchAsGhost(object):
    """Set ``segment`` directly from the per-spacepoint ``hasmatch`` truth.

    ``hasmatch == 1`` (real spacepoint with simch match) -> ``real_target_index``
                                                          (default 0)
    ``hasmatch == 0`` (ghost spacepoint)                 -> ``ghost_target_index``
                                                          (default 1)
    Missing ``hasmatch`` (data-only mode) falls back to ``ignore_index`` (-1).

    This is the recommended deghoster target because it doesn't depend on the
    dataset's SSNETLABEL_TO_CLASS chain — the ghost label comes straight
    from the producer's hasmatch field.

    Requires the dataset to put a ``hasmatch`` array into the data_dict
    (LArTPCDataset already loads it; the field name follows the producer
    convention).
    """

    def __init__(
        self,
        real_target_index: int = 0,
        ghost_target_index: int = 1,
        ignore_index: int = -1,
        hasmatch_key: str = "hasmatch",
    ):
        self.real_target_index = int(real_target_index)
        self.ghost_target_index = int(ghost_target_index)
        self.ignore_index = int(ignore_index)
        self.hasmatch_key = hasmatch_key

    def __call__(self, data_dict):
        if self.hasmatch_key not in data_dict:
            # No hasmatch available (data-only mode): mark everything ignore.
            n = data_dict["coord"].shape[0] if "coord" in data_dict else 0
            data_dict["segment"] = np.full(n, self.ignore_index, dtype=np.int64)
            return data_dict
        hm = np.asarray(data_dict[self.hasmatch_key]).astype(np.int64)
        seg = np.where(hm == 1, self.real_target_index, self.ghost_target_index)
        seg = seg.astype(np.int64)
        data_dict["segment"] = seg
        return data_dict


@TRANSFORMS.register_module()
class ZeroKey(object):
    """
    Overwrite per-point arrays with a constant, removing their information
    content while keeping shapes (and hence model in_channels) unchanged.

    Used for the "geometry-only" supervised ceiling (P05A.2) and the
    charge-ablation diagnostic (M3): place after LogTransform to replace the
    charge features with an uninformative constant at train and/or test time.

    Args:
        keys: data_dict keys to overwrite.
        value: constant fill value.
    """

    def __init__(self, keys=("strength",), value=0.0):
        if not isinstance(keys, (tuple, list)):
            keys = (keys,)
        self.keys = keys
        self.value = value

    def __call__(self, data_dict):
        for k in self.keys:
            if k in data_dict.keys():
                data_dict[k] = np.full_like(data_dict[k], self.value)
            else:
                raise ValueError(f"Key {k} not found in data_dict")
        return data_dict


@TRANSFORMS.register_module()
class ChannelReduce(object):
    """
    Reduce a multi-channel per-point feature to a single channel.

    Used for the plane-summed charge variant (P05B.4): the three per-plane
    pixvals are reduced to one scalar, which is more nearly invariant under
    the detector-symmetry flips (u/v swap leaves the sum unchanged). Place
    BEFORE LogTransform so the reduction acts on raw charge.

    Args:
        key: data_dict key holding an (N, C) array.
        mode: "sum", "mean", or "max" over the channel axis.
    """

    def __init__(self, key="strength", mode="sum"):
        assert mode in ("sum", "mean", "max")
        self.key = key
        self.mode = mode

    def __call__(self, data_dict):
        if self.key not in data_dict.keys():
            raise ValueError(f"Key {self.key} not found in data_dict")
        x = data_dict[self.key]
        if x.ndim != 2:
            raise ValueError(f"{self.key} must be (N, C), got shape {x.shape}")
        if self.mode == "sum":
            x = x.sum(axis=1, keepdims=True)
        elif self.mode == "mean":
            x = x.mean(axis=1, keepdims=True)
        else:
            x = x.max(axis=1, keepdims=True)
        data_dict[self.key] = x.astype(np.float32)
        return data_dict

