# 2026-10-21 — Stage-3 cascade not reproducible across processes: spconv kernel race

**Branch:** `nutufts_lartpc_spconv_determinism` (off `7b7b8a7`, independent of the pysbn M4 branch).
**Reference doc:** `docs/reference/LArFormer_Reproducibility.md` §3.3.
**Tools:** `lartpc/larformer_analysis/physics/repeatability_tests/probe_kernel_determinism.py`,
`slurm/submit_kernel_probe.sh`; fix in `pointcept/utils/spconv_determinism.py`.

## Symptom (found during the pysbn M4 smokes)
Two single-event `--deterministic` runs of `run_larformer_stage3_inference.py --input-mode
full-cascade` on the **same L40S in the same slurm job** differed: deghoster `P(real)`
by ≤2.8e-6 on 218,961 / 259,162 points, slicer mask probabilities by ≤1e-2, Stage 3 kept
5,232 vs 5,230 points. Which of the three events differed changed from pair to pair.
Hypotheses checked and ruled out: serialization order shuffle (`shuffle_orders=False` in
both configs and forced off on 20 modules by the script), `max_spacepoints` subsample
(forced `None`; raw count and coordinates identical), different GPU/driver (same card UUID).

## Localization
`probe_kernel_determinism.py` builds the cascade exactly like the stage-3 script, loads
one event and fingerprints (bit-exact GPU hash) the input and output of every module and
of `segment_csr`, `torch.sort/unique/argsort`, flash-attn, for repeated forwards in one
process (plain, re-uploaded batch, perturbed allocator) and across processes.

| run | L40S | A100 |
|---|---|---|
| in-process repeats (8 variants) | identical trace | identical |
| two processes, default spconv (C++ tuner) | first diff `enc1.block0.cpe.0` SubMConv3d, input identical; 1210/1472 events differ | identical in 3 trials |
| three processes, spconv Python tuner + kernel dump | process C picked `Simt…m64n64k8` instead of `m32n64k16` for the 48-ch CPE; first diff `enc0.block0.cpe.0` | same: one of three picked another tile and differed |
| two processes, pinned | identical | identical |
| two processes, whole slicer, pinned | identical (3840 events) | identical |

Cause: spconv 2.3.8 chooses the implicit-GEMM kernel per (dtypes, K, C, arch) by timing
all candidate tile shapes on first use (`spconv.algo.SimpleConv.tune_and_cache`, used via
its C++ twin by default). Candidates accumulate the 27-tap sum in different orders. Near
-equal timings make the winner a per-process race. Third-party kernel: no torch warning.

## Fix
`pin_spconv_kernel_choice()` sets `spconv.pytorch.ops.SPCONV_CPP_GEMM = False` (route
through the Python tuner) and replaces `CONV/GEMM.get_all_available` so the tuner sees one
canonical candidate per shape (first by descriptor string). `set_deterministic()` calls it,
so the three cascade inference scripts and the production launchers (`--deterministic`)
inherit it. Forward time unchanged (2.6 s deghoster / 4.3 s slicer on L40S).

## End-to-end validation
Stage-3 script, one process per event, entries 0/2/5 of run-1 BNB overlay file 1:
L40S three passes → 3/3 h5 files identical for every pair; A100-80GB two passes → 3/3.
Entries 1/3/4 still die in the pre-existing slicer GT-matcher CUDA assert (unrelated).
L40S vs A100 (both pinned) still differ: P(real) by ~2e-6, slicer masks by ~1e-3. Cross-arch
differences remain (other kernels), as the reference doc already states.

## Consequences / follow-ups
- Pinned output ≠ earlier timing-tuned output (different fixed kernel, ~1e-6). Regenerate
  golden references recorded before 2026-10-21; re-measure the §4.3 conformance map.
- The pin relies on spconv internals (`ops.SPCONV_CPP_GEMM`, `get_all_available`); after
  any spconv upgrade run `submit_kernel_probe.sh` once.
- Not merged or pushed. Scratch: `m4_scratch/determinism/{out,logs}`, worktree `m4_scratch/det_fix`.
