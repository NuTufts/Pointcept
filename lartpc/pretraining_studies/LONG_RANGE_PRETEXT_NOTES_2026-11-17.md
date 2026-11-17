# Long-range context features: notes for a future pretext-task study (TABLED 2026-11-17)

Status: design notes only. Nothing built, nothing launched. The PI tabled this on 2026-11-17 in favour of
finishing the DOS study as designed (phase 3 knobs -> open-horizon C run -> knee test -> DOS backbone for
larformer retraining). Pick this up after the DOS C run exists, so the new objective is tested against it.

## 1. Why (evidence collected 2026-11-16/17, DOS phase 2, P5E_GRID_RESULTS.md readings 10-11)

PI hypothesis: early teacher sharpening bakes in LOCAL features (dE/dx, density) before the NON-LOCAL features
that PID needs (track-end topology, vertex gap, michel at the muon stop) can be learned.

- Momentum control (teacher EMA horizon 2x, 0.994 at batch 96) vs its 0.988 twin, per-class probe IoU:
  416k: proton -0.071, michel -0.017, pion -0.008, gamma -0.019 (local classes lag most);
  1.25M: pion +0.018, gamma +0.019, michel +0.019, proton +0.008 (context classes lead). Cooled: cd1 -0.015,
  cd3 +0.008 (0.5799, best cooled probe of the study). Crossover ~800k images.
- Fast-teacher cells REGRESS in pion during the constant-LR stable phase (lr16 0.266 -> 0.258, b96lr32 0.271
  -> 0.258 from 416k to 1.25M) and plateau in gamma, while effective prototypes concentrate 2950 -> 2000; the
  slow teacher keeps 2676 prototypes, pion needs 2424 prototypes for 90% of its mass vs 1955, prototype-class
  MI 0.0785 vs 0.068. Reading: once the Zipf partition has concentrated on the dominant local directions, a
  point's target no longer changes with its context, so the gradient for context features disappears.
- Feature effective rank does NOT carry the effect (rank rises monotonically under constant LR in every cell;
  the slow teacher has LOWER rank and HIGHER LDA). Readouts for any long-range objective: per-class probe
  (pion / gamma / michel), LDA mIoU, prototype-class MI and per-class prototype capacity; not rank, not loss.
- ga4 pilots: a 4x horizon at C/4 never caught up (-0.034 at 3.07M, worst in proton). The horizon is a time
  constant whose optimum grows with run length: slowing the teacher buys time for context features but delays
  everything. A pretext task that REQUIRES context would supply the gradient directly instead.

## 2. What the current objective actually asks (pointcept/models/sonata/sonata_v1m1_base.py, DOS config)

Views (configs/lartpc/p05/pretrain-sonata-p5e-sc12-lr16dosw-mc-lm-416k.py): BiasedSphereCrop keeps the 20,480
points nearest a (biased) centre at 0.25 cm voxels (several metres of track, a whole interaction); 2 global
views at 40-100% of the crop, 6 local views at 10-40%. Masking: cubes of 15 cm (mask_size_base, warmed from
2 cm), mask ratio 0.7 (from 0.2), per global view. Loss weights: mask 2/8, roll-mask 2/8, local->global 4/8.
Matching: every student point is matched to its nearest teacher point within 4 cm (match_max_r = 16 voxels)
by origin_coord; the target is the teacher's prototype code at THAT point (softmap: per-prototype distribution
over the cloud's points, Zipf-Sinkhorn).

1. **DOS cells (student_input='visible') predict NOTHING inside the hole.** The masked points are deleted from
   the student input (lines ~669-688); the mask loss matches the remaining visible points to the same points
   in the teacher view. So the mask branch is a context-DELETION INVARIANCE task: encode a point the same way
   with 70% of its 15-cm neighbourhood removed. That is exactly "stability from local features".
2. **Sonata's masked_tokens mode leaks the geometry.** Mask tokens sit at the true coordinates of the masked
   points + 0.125 cm jitter (mask_jitter). The student is told where the track goes through the hole and
   only fills in the code, which it can interpolate along the track. Consistent with the ablation: removing
   in-hole prediction (lr32v, 2026-11-01) was null on the probe.
3. The local->global loss (half the weight) matches local-view points to the SAME points in the global view
   (origin_coord): invariance under cropping. The roll-mask loss: same positions in the other global view.
   None of the three terms asks for anything that a 4-cm neighbourhood cannot supply once the teacher is local.
4. The three wire-plane charges live on every 3D point (strength = 3 channels after charge-column swaps), so
   the 2D "two planes -> third plane" task has no non-trivial 3D analogue at the point level: the 3D analogue
   of "another measurement of the same physics" is another REGION, not another plane.

## 3. Candidate designs (cheapest first)

**D1. Hidden-geometry hole prediction (JEPA-style; smallest diff; recommended first).**
Keep visible mode. Add query tokens on a coarse lattice (e.g. 2.5 cm) filling each mask cube, using the
existing PTv3 mask token (mask_token=True) with mask=True at the lattice coordinates (no true coordinates in
the input). Two targets per query, both label-free:
  (a) occupancy: is there a teacher point within r of the query (binary CE, weighted: most lattice sites are
      empty); match_neighbour already returns "no match within match_max_r", so occupancy is the matched /
      unmatched split of the existing call;
  (b) for occupied queries: the teacher's prototype target at the matched point = the existing mask loss
      (softmap), unchanged.
Holes must exceed the interpolation range: 30-50 cm (mask_size_base) at a LOWER ratio (0.3-0.4) so context
survives; stopping protons, michel electrons and the gamma conversion gap live at 10-40 cm. Keep the roll-mask
and local->global terms as they are (or re-weight: mask 3/8, roll 1/8, unmask 4/8).
Implementation: new Sonata flags (e.g. `mask_query="lattice"`, `mask_query_spacing`, `occupancy_loss_weight`),
defaults byte-identical ("none"); build the lattice in the forward from the mask cubes (the mask generator has
the cube centres), concatenate the query tokens to the visible points of mask_global_point, split the
prediction by matched / unmatched. Unit test: default path produces identical losses; lattice path has the
right counts. Config via `_dosw_cell(model_extra=...)`.

**D2. Coarse occupancy pattern of the hole (the direct wavelet analogue).**
One query token per hole predicts the hole's occupancy at 2.5-cm voxels (6x6x6 = 216 logits for a 15-cm
cube; 12^3 for 30 cm) from the context. Low-frequency occupancy is the 3D version of the wavelet components
used as the third-plane target in the 2D two-plane-consistency work: a pattern, not a per-point value, and
not interpolable from the hole boundary. Second head later: coarse charge pattern (sum of strength per coarse
voxel). More code than D1 (a pooled query per hole + an MLP head), same data.

**D3. Slab masks in wire coordinates (mask SHAPE, combinable with D1/D2).**
Remove all points whose Y-wire (or U, V) coordinate falls in a band of ~50 wires (~15 cm), so the slab cuts
every track in the crop at once and the model must bridge all of them (predict occupancy / codes on the far
side). Physics bonus: this is the shape of MicroBooNE's real dead-wire regions, so the pretext task also trains
the robustness needed on data. uwire/vwire/ywire are in the HDF5 files (pointcept/datasets/lartpc.py), so the
slab is a transform-level mask (MultiViewGenerator / a new transform) rather than a model change. Mix: e.g.
50% cube holes (D1), 50% slabs.

**D4 (view construction, alternative to D1).** Make the local->global term predictive instead of invariant:
place query tokens just OUTSIDE a local view (its continuation out to 20-30 cm) and predict the teacher codes
there = "predict your neighbourhood's semantics". Same mechanism as D1 at the crop boundary.

## 4. Diagnostic to run BEFORE building anything (existing checkpoints, A100 analysis array, ~7 min each)

Split the masked_tokens mask loss by masked vs visible student points on a uniform Sonata cell (e.g.
P5E.Sc12.lr32 / Sc1.lr8 snapshots) and, with student_input='masked_tokens' evaluated on a DOS checkpoint, the
same split. If the in-hole loss ~ the visible-point loss, in-hole prediction is interpolation and the geometry
leak (sec. 2.2) is quantified. Small extension of pretext_loss_by_class.py (it already splits by term and by
class; add a by-mask-status split using mask_global_point.mask on the matched indices). Second diagnostic:
in-hole loss vs hole size (sweep mask_size at eval: 5 / 15 / 30 / 50 cm) to find where interpolation fails =
the hole size D1 should use.

## 5. Experiment protocol (when picked up)

- Baseline: the DOS phase-2 recipe cell at C/12 (S, batch 48, lr16, momentum per the phase-3 horizon result)
  with its cd3 branch; by then the DOS C run exists and is the stronger reference at matched images.
- Cells: D1 at two hole sizes (30 / 50 cm, ratio 0.35), D1+D3 (half slabs), each 3 epochs stable + cd3 branch
  (1 GPU, ~9 h + 2 h), probed on the uncooled ladder by the pacer. ~35 GPU-h per cell incl. probes.
- Decision axes (never raw loss, objectives differ): cooled cd3 probe, per-class pion / gamma / michel IoU,
  LDA mIoU (feature_stats.py), prototype-class MI and per-class prototype capacity (pretext_loss_by_class.py),
  plus the trajectory: does pion keep rising after 416k instead of regressing?
- Success: >= +0.01 cooled probe at C/12 with the gain in pion / gamma / michel, or the same mIoU reached with
  the fast (default) teacher horizon (i.e. the context gradient replaces the need to slow the teacher).
- Interaction to check: the horizon knob (phase 3). If D1 works, re-test the EMA horizon under D1: the
  prediction is that the optimum horizon moves back toward the default.

## 6. Open questions
- Hole placement: cubes are seeded on points today; slabs cut through voids too (occupancy negatives dominate).
- Query density vs memory: a 50-cm cube at 2.5 cm spacing is 8,000 queries per hole; subsample (e.g. 256 random
  lattice sites per hole, occupancy-balanced).
- Does the teacher see the queries? No: the teacher runs on the full view; queries exist only in the student.
- Student-only up_cast: the student's up_cast interpolates level-2 features to the input points; query tokens
  need coordinates in the serialisation (they have them: the lattice sites) and must be excluded from the
  roll-mask / unmask matching (filter by a per-point is_query flag).
