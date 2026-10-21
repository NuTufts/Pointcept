"""Make spconv's sparse-convolution kernel choice deterministic across processes.

spconv 2.x selects the implicit-GEMM kernel for every SubMConv3d / SparseConv3d shape
(dtypes, K, C, arch) by TIMING all candidate kernels on first use and caching the fastest
(``spconv.algo.SimpleConv.tune_and_cache``; the same for the gather-GEMM of the Native
algorithm in ``SimpleGemm``).  The candidates are different tile shapes
(e.g. ``Simt_f32..._m32n64k16`` vs ``m64n64k8``), which accumulate the 27-tap sum in
different orders, so whichever kernel wins the race in a given process sets the low bits
of every sparse-conv output.  The pick is stable inside a process but not between
processes: with ``--deterministic`` (TF32 off, deterministic cuBLAS/cuDNN, seeds) two
single-event runs of the cascade still differed in P(real) by ~3e-6 on all points, which
the keep cut / query selection downstream amplify into point-count and label changes.
Measured 2026-10-21 on Tufts L40S and A100 (driver 575.57.08, spconv 2.3.8); localized
with ``lartpc/larformer_analysis/physics/repeatability_tests/probe_kernel_determinism.py``.

Fix: ``pin_spconv_kernel_choice()`` routes the GEMMs through spconv's Python tuner (the
default C++ tuner cannot be inspected or overridden from Python) and hands the tuner ONE
canonical candidate per shape (first by descriptor string), so the kernel depends only on
shapes/dtypes/arch.  Measured cost: none (forward time unchanged on L40S and A100).

Call it before the first sparse convolution runs (``set_deterministic()`` in
``tools/larformer/run_larformer_stage3_inference.py`` does).  Note that pinned runs are
not bit-identical to earlier timing-tuned runs (different kernel, same ~1e-6 scale), so a
golden reference recorded before the pin must be regenerated.
"""
_PATCHED = False


def _canonical(avail):
    if not avail:
        return avail
    return [sorted(avail, key=str)[0]]


def pin_spconv_kernel_choice(mode="canonical", verbose=True):
    """mode "canonical": Python tuner + one canonical candidate per shape (deterministic).
    mode "pyfree": Python tuner with its normal timing-based choice (inspectable, for probes)."""
    global _PATCHED
    if _PATCHED:
        return True
    try:
        import spconv.algo as algo
        import spconv.pytorch.ops as ops
    except ImportError as e:  # spconv not installed: nothing to pin
        if verbose:
            print(f"[spconv-pin] spconv not available ({e}); nothing to pin")
        return False
    ops.SPCONV_CPP_GEMM = False          # ops.py reads this module global at call time
    if mode == "canonical":
        for tuner in (algo.CONV, algo.GEMM):
            orig = tuner.get_all_available

            def wrapped(*a, _orig=orig, **k):
                return _canonical(_orig(*a, **k))
            tuner.get_all_available = wrapped   # instance attribute shadows the bound method
    _PATCHED = True
    if verbose:
        print("[spconv-pin] sparse-conv GEMM kernels: Python tuner, "
              + ("one canonical candidate per shape (deterministic across processes)"
                 if mode == "canonical" else "timing-based choice"))
    return True


def dump_spconv_kernel_choices(prefix="[spconv-tuner]"):
    """Print/return the kernels the (Python) tuner has chosen so far: [(table, key, desp, splitk)]."""
    import spconv.algo as algo
    rows = []
    for name, cache in (("CONV.fwd", algo.CONV.kc_forward_cache),
                        ("GEMM.fwd", algo.GEMM.nk_forward_cache)):
        for key, res in sorted(cache.items(), key=lambda kv: str(kv[0])):
            rows.append((name, str(key), str(res.algo_desp), int(res.splitk)))
    for r in rows:
        print(f"{prefix} {r[0]} key={r[1]} -> {r[2]} splitk={r[3]}")
    return rows
