"""
Relative muP (Maximal Update Parameterization) for the Sonata / PT-v3m2 stack.

"Relative" means the base model is an ordinary standard-parameterization (SP)
model at the base width (here the P5E S-width cells, whose LR optimum was
swept at C/4). A wider model is parameterized so that, per parameter,

    m_in  = fan_in  / fan_in(base)      m_out = fan_out / fan_out(base)

    hidden (m_in!=1, m_out!=1):  lr x 1/m_in,  init std x 1/sqrt(m_in)
    output (m_in!=1, m_out=1):   lr x 1/m_in,  init std x 1/m_in
    input  (m_in=1, m_out!=1):   unchanged
    (m < 1, a width narrower than the base, is handled by the same ratios)
    vectors (bias, LayerNorm, mask token, prototypes' norm): unchanged

(Tensor Programs V, Table 3, Adam column, expressed relative to the SP base
so every multiplier is exactly 1 at the base width.) Attention logits use
scale = d_base^-1/2 * d_base/d_head (backbone arg mup_base_head_dim), which
is the SP scale when d_head == d_base. Weight decay (AdamW, decoupled) is
left unchanged.

The learning-rate multipliers are attached to the parameters as
``p.mup_lr_mult``; ``pointcept.utils.optimizer.build_optimizer`` splits the
configured param groups by multiplier and
``pointcept.utils.scheduler.build_scheduler`` expands a list-valued max_lr.
"""
import math

import torch
import torch.nn as nn

try:
    import spconv.pytorch as spconv
    _CONV_TYPES = (spconv.SubMConv3d, spconv.SparseConv3d)
except Exception:  # pragma: no cover
    _CONV_TYPES = ()


def _fan(module):
    """(fan_in, fan_out) of a Linear or spconv conv weight."""
    w = module.weight
    if isinstance(module, nn.Linear):
        return w.shape[1], w.shape[0]
    # spconv: weight (out, k, k, k, in)
    kernel_vol = 1
    for k in w.shape[1:-1]:
        kernel_vol *= int(k)
    return int(w.shape[-1]) * kernel_vol, int(w.shape[0])


def _fan_of_shape(module, shape):
    if isinstance(module, nn.Linear):
        return shape[1], shape[0]
    kernel_vol = 1
    for k in shape[1:-1]:
        kernel_vol *= int(k)
    return int(shape[-1]) * kernel_vol, int(shape[0])


def base_shapes_of(model):
    """name -> tuple(shape) for every parameter of the base-width model."""
    return {n: tuple(p.shape) for n, p in model.named_parameters()}


def apply_relative_mup(model, base_shapes, base_std=0.02, rtol=1e-6):
    """Set ``p.mup_lr_mult`` and rescale the init of ``model`` in place.

    ``base_shapes`` comes from :func:`base_shapes_of` on a model with the
    same parameter names at the base width. Returns a summary dict.
    """
    summary = dict(hidden=0, output=0, input=0, vector=0, unchanged=0,
                   lr_mults={}, attn_scales={})
    seen = set()
    for name, module in model.named_modules():
        if not isinstance(module, (nn.Linear,) + _CONV_TYPES):
            continue
        wname = f"{name}.weight" if name else "weight"
        if wname not in base_shapes:
            # e.g. weight_norm parametrizations: their originals are handled
            # as vectors / unchanged below.
            continue
        fan_in, fan_out = _fan(module)
        bfan_in, bfan_out = _fan_of_shape(module, base_shapes[wname])
        m_in = fan_in / bfan_in
        m_out = fan_out / bfan_out
        w = module.weight
        seen.add(wname)
        if module.bias is not None:
            seen.add(f"{name}.bias" if name else "bias")
            module.bias.mup_lr_mult = 1.0
        # The rules are ratios, so they apply in both directions: a width
        # NARROWER than the base (m < 1, e.g. XS from the S base) gets
        # lr x 1/m_in > 1 and a wider init, exactly as muP prescribes.
        in_diff, out_diff = abs(m_in - 1) > rtol, abs(m_out - 1) > rtol
        if in_diff and out_diff:
            kind, lr_mult, std_mult = "hidden", 1.0 / m_in, 1.0 / math.sqrt(m_in)
        elif in_diff:
            kind, lr_mult, std_mult = "output", 1.0 / m_in, 1.0 / m_in
        elif out_diff:
            kind, lr_mult, std_mult = "input", 1.0, 1.0
        else:
            kind, lr_mult, std_mult = "unchanged", 1.0, 1.0
        w.mup_lr_mult = float(lr_mult)
        if std_mult != 1.0:
            # Re-draw only where the std changes, so the base model keeps
            # the SP draw bit-for-bit.
            with torch.no_grad():
                nn.init.trunc_normal_(w, std=base_std * std_mult)
        summary[kind] += 1
        summary["lr_mults"].setdefault(round(lr_mult, 6), []).append(wname)
    for name, p in model.named_parameters():
        if name not in seen:
            p.mup_lr_mult = 1.0
            summary["vector"] += 1
    for name, module in model.named_modules():
        if hasattr(module, "scale") and hasattr(module, "num_heads"):
            summary["attn_scales"][name] = float(module.scale)
    return summary
