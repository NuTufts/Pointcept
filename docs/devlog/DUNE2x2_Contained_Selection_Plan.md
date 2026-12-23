# Contained neutrino selection plan for the 2x2 (AGKY hadronization)

2026-12-21, Stage 4 section added 2026-12-22. Exported from the project plan doc (https://claude.ai/artifact/GaXgHEFejPsXf1XgDWumYM); that doc is the
living version.

## 2026-12-23: muons called pions, and duplicate instances

Signal events (pt65 + val65, with a matched slice): 684. How Stage 3 segments the true muon:

| | events | selected |
|---|---|---|
| one muon instance | 562 | 85 % |
| muon plus an e instance on its hits | 93 | 81 % |
| only pi instance(s) | 16 | 0 % |
| muon plus a pi instance on its hits | 4 | 3 of 4 |
| several muon instances | 3 | 0 % |
| other | 6 | 2 of 6 |

- The failure is a whole, cleanly segmented muon labelled pi, not a muon broken into pieces: 18 lost events have a pi
  instance on the muon (`exp/dune2x2/chain/merge/fix/muon_called_pion_gallery.png`). Median true muon KE is 0.7 GeV in
  the "only pi" events (4.8 GeV for the correct ones), visible length 43 cm (63 cm). Most leave the detector, so
  neither the range nor a decay electron can separate them from an exiting pion.
- p(mu) is close to calibrated for exiting mu / pi instances (> 30 cm, attached to the vertex): on val65 mean p(mu)
  0.03 / 0.20 / 0.39 / 0.67 / 0.97 has a true muon fraction of 0.09 / 0.32 / 0.40 / 0.58 / 0.96. Lowering the threshold
  therefore trades purity for efficiency.
- Stage 3 often gives several overlapping instances for one particle: with an overlap > 50 % of the smaller mask, 18 %
  of all instances are duplicates. A duplicate of the muon then fails the containment cut. About 90 % of those dropped
  belong to a particle that keeps another instance; the rest are mostly small p / gamma / e / pi pieces.

`tools/dune2x2/fix_instances.py <chain> <out>` drops duplicates (`--dedup 0.5`) and can relabel a vertex-attached exiting
track as the muon when there is none (`--rescue`, off). Settings chosen on pt65 (12 tried); efficiency / purity:

| | pt65 | val65 | val65 correct / selected |
|---|---|---|---|
| before | 74 / 75 | 78 / 78 | 292 / 372 |
| no duplicates | 75 / 75 | 80 / 77 | 299 / 386 |
| + rescue, p(mu) >= 0.1, > 30 cm | 77 / 74 | 81 / 76 | 304 / 401 |

Only about a third of the events the rescue adds are signal (9 of 27, both samples), so it stays off by default. A real gain needs a better
mu / pi classifier for exiting tracks, not another cut. The selection itself is unchanged: run it on the output file.

## Summary

- **Plan:** slicer p(ν) and size cut, then every slice point more than m from a face, then a Stage 3 muon veto, then count p and π instances and their charge. Everything uses hits and model outputs only, so it carries over to data.
- **Are the outputs enough?** For a first selection, yes. For a measurement, no. There is no handle on contained external blobs, no vertex or primary flag, and no per-instance energy.
- **Achievable now (validation MC, end to end):** 55 % efficiency at 7 % purity (outer faces, 5 cm, p(ν) ≥ 0.5), or 17 to 19 % efficiency at 17 to 19 % purity with p(ν) ≥ 0.95. About 80 % of the background is small external activity that the slicer calls ν.
- **Statistics:** fully contained no-muon events are 1 to 4 % of in-LAr ν interactions (25 to 109 per 100 validation files, depending on margin and geometry). Allowing an exiting muon (CC) gives 3 to 7 times more events and 29 to 57 % purity at 54 to 76 % efficiency, so that is the chosen selection (next section).

## Isolation by position instead of hit count (2026-12-23)

**Result:** on validation the efficiency rises from 71 % to 78 % at an unchanged purity of 78 to 79 %; isolation now removes
5 signal events instead of 30. On the tuning files it is 71 % / 77 % to 74 % / 75 %, so the purity cost is 0 to 2 points.

**Why the old cut failed.** It allowed at most 5 hits outside the slice within 3 cm of it, anywhere. On the tuning files,
16 signal events failed only this cut, and in all of them the touching hits were at least 12 cm from the vertex (often
another interaction, or leftovers of the same one). In 17 of the 20 external slices it rejected, they were within 5 cm of
the (false) vertex.

**New rule (`--iso vertex`, default; `--iso count` is the old one):**

1. at most 2 touching hits within 10 cm of the vertex;
2. the outside objects that touch the slice (hits linked within 3 cm) deposit at most 10 MeV within the margin of a face.

The scan on the tuning files (5 / 10 / 15 cm, 0 / 2 / 5 hits, 5 / 10 / 20 MeV) is flat: 73 to 75 % efficiency at 74 to 76 %
purity for every combination. The middle values were taken, not the best ones.

Outer faces, 5 cm, all cuts, relaxed signal; efficiency / purity:

| | count rule, p(ν) >= 0.5 | new rule, p(ν) >= 0.5 | new, >= 0.8 | new, >= 0.95 |
| --- | --- | --- | --- | --- |
| tuning files | 71 % / 77 % | 74 % / 75 % | 70 % / 78 % | 62 % / 82 % |
| **validation files** | 71 % / 79 % | **78 % / 78 %** | 74 % / 81 % | 66 % / 84 % |
| validation, merged slices | 71 % / 80 % | 76 % / 80 % | 73 % / 82 % | 64 % / 85 % |
| validation, true ν slices | 79 % / 87 % | 80 % / 87 % | | |

Validation: 292 correct of 372 selected (375 signal events). Background: 46 CC events that fail the signal definition, 24
external, 10 without a true muon. The 83 signal events still lost, by first cut failed: 25 no matched slice, 19 muon
requirements, 19 other tracks contained, 5 EM near a face, 5 isolation, 6 vertex, 4 p(ν). With true slices the efficiency is
only 2 points higher, so the slicer now mostly costs purity.

## Which cuts remove signal, and the low-energy instance rule (2026-12-23)

**Result:** one cut was responsible for about half of the loss. Stage 3 calls isolated low-energy EM deposits "p", and
such an instance near a face failed the track containment. Instances of a track class with at most 10 MeV are now treated
as blips: their hits count in the 10 MeV near-face sum instead (`--blip 10`, default; `--blip 0` restores the old cut).
The value was chosen on the tuning files (0, 2, 5, 10, 20, 30 MeV scanned; flat from 10 up).

Outer faces, 5 cm, p(ν) >= 0.5, all cuts, relaxed signal; efficiency / purity:

| | without the rule | with the rule |
| --- | --- | --- |
| tuning files | 58 % / 78 % | 71 % / 77 % |
| **validation files** | 57 % / 79 % | **71 % / 79 %** |
| validation, merged slices | 56 % / 82 % | 71 % / 80 % |
| validation, true ν slices | 57 % / 92 % | 79 % / 87 % |

At p(ν) >= 0.95 with the rule: 59 % / 84 % (validation).

Lost validation signal events (of 375) by the first cut they fail; "only" = no other cut fails:

| Cut | before: first / only | after: first / only | main cause after |
| --- | --- | --- | --- |
| no matched slice | 25 / 25 | 25 / 25 | slicer; 12 of them have > 200 hits |
| p(ν) >= 0.5 | 4 / 3 | 4 / 3 | |
| vertex cuts (3) | 6 / 0 | 6 / 1 | |
| muon found, at the vertex, away from inner faces | 19 / 3 | 19 / 4 | muon called π (9); start point misplaced |
| other tracks contained | 81 / 71 | 19 / 16 | muon piece called π; p on EM above 10 MeV |
| EM near a face | 2 / 2 | 5 / 3 | |
| isolation | 25 / 25 | 30 / 30 | hits of another interaction passing by (22 of 35 failures) |
| total lost | 162 | 108 | |

Other cuts scanned on the tuning files (with the rule on): isolation limit 10 instead of 5 gives +2 points efficiency for
-1 purity, no limit +4 / -7; dropping the muon-start inner-face cut +3 / -1; muon-to-vertex distance 40 cm instead of
20 cm +2 / 0. None was changed.

All numbers in this section use `--iso count`. Tool: `tools/dune2x2/ana_cc_cutflow.py`; outputs `exp/dune2x2/chain/merge/em/*_blip{0,10}*.txt`.

## Relaxed signal: low-energy EM activity near a face is allowed (2026-12-23)

**This is now the default signal** (decided by Taritree, 2026-12-23). The strict signal rejected an event for one non-muon
hit within the margin of a face. Of 125 selected CC background events (validation + tuning files, no merging) 99 have
such hits; in 87 of them every one is EM (photons, electrons, low-energy blips), with a median summed energy of 1.3 MeV.

**Truth signal at margin m:** in-LAr ν with at least 20 hits and a visible muon; vertex > m from a face; every hit made
by a hadron track > m from a face; every visible non-muon track ends > m from a face, neutron end points ignored; EM hits outside the
muon within m of a face sum to at most **10 MeV**. 10 MeV is the threshold above which the truth calls an e or γ
visible. The signal count has no plateau in this limit: 259 / 295 / 322 validation events at 5 / 10 / 20 MeV with neutron end points required (139 strict).

**Matching reco cut (`--reco-tol 10`):** slice hits near a face are allowed if they are in no track-like instance and sum
to at most 10 MeV. Chosen on the tuning files (0, 5, 10, 20 MeV scanned).

Outer faces, 5 cm, p(ν) >= 0.5, all cuts, vertex also > 5 cm from module faces; efficiency / purity:

| | true signal (val) | validation | validation, merged slices | tuning | tuning, merged |
| --- | --- | --- | --- | --- | --- |
| strict signal, strict cuts | 139 | 62 % / 52 % | 60 % / 54 % | 69 % / 53 % | 68 % / 56 % |
| relaxed signal, strict cuts | 295 | 38 % / 68 % | 36 % / 69 % | 43 % / 70 % | 41 % / 70 % |
| relaxed signal, relaxed cuts, neutron end points required | 295 | 58 % / 64 % | 58 % / 66 % | 63 % / 69 % | 60 % / 69 % |
| **same, neutron end points ignored (default)** | 375 | **57 % / 79 %** | 56 % / 82 % | 58 % / 78 % | 56 % / 79 % |

Correctly selected validation events: 86 (strict), 172 (relaxed), 213 (neutron end points ignored). Of the 55 background
slices left, 28 are CC events that fail the signal, 23 are external and 4 have no true muon. At p(ν) >= 0.95: 47 % / 87 %.
True ν slices give 57 % / 92 %.

**Neutron end points** are ignored since 2026-12-23 (decided by Taritree). The truth table labels particles whose root is a
neutron as p, so the track-end rule used the neutron's own end point, where nothing is visible. Their visible hits must
still be contained. This adds 80 validation signal events; `--neutron-ends` restores the old rule.

Tools: `truth_contained_nomuon.py` (new columns `dmin_had_*`, `enear_em_*`, `end_vis_*`; output
`exp/dune2x2/contained_sel/truth_{val65,pt65}_em.npz`), `ana_cc_stage4_selection.py`. Results in
`exp/dune2x2/chain/merge/em/`. The sections below use the strict signal; `--em-tol -1 --reco-tol 0 --iso count` reproduces them. The numbers in this section are for `--blip 0 --iso count`.

## Stage 4 update: vertex-based CC selection (2026-12-22)

Adding the Stage 4 vertex raises purity from 31 to 55 % at 63 % efficiency (outer faces, 5 cm, p(ν) ≥ 0.5). External
background falls from 156 to 11 slices. Most of the gain comes from requiring the vertex and the muon start to sit away
from the inner module faces. Duplicate slices (several slicer queries on the same hits) are removed first: 7,603 of
10,078 predicted slices remain. Efficiency counts true interactions with a selected slice; purity counts selected slices.
Earlier numbers in this doc did not remove duplicates, which made purity about 1 to 3 points lower.

**Chain** (`tools/dune2x2/larformer_chain.py`, shared with the reco work): slicer v2 on spills, then Stage 3 v2
(`particle_v2_contained16`) on every slice with p(ν) ≥ 0.3 and ≥ 30 points, Stage 4 phase 1 (`keypoint2_slice_v1_contained16`)
for the ν vertex and Stage 4 phase 2 (`keypoint2_particle_v1_contained16`) on Stage 3's predicted masks for start/end.
On predicted masks: start 1.6 cm median from truth; vertex 1.1 cm median, 78 % within 3 cm.

**Cuts, added in order:**

1. Base: the previous selection on the new chain.
2. Vertex fiducial: Stage 4 vertex > m from a face, max vertex score ≥ 0.3.
3. Muon attached: a Stage 3 muon whose Stage 4 start is within 20 cm of the vertex and nearer the vertex than its end;
   any other muon-labelled instance must be contained.
4. Module-face vertex: vertex and muon start ≥ 5 cm from every module face, including x = 0 and z = 0. The external
   background was almost all rock muons crossing between modules, read as a muon starting at the inner face. The truth
   signal for this row gets the same vertex fiducial (139 of 168 events).
5. Isolation: at most 5 spill hits outside the slice within 3 cm of it.

| Outer faces, 5 cm | p(ν) ≥ 0.5 | p(ν) ≥ 0.8 | p(ν) ≥ 0.95 |
| --- | --- | --- | --- |
| Base (previous selection) | 69 % / 31 % | 64 % / 38 % | 55 % / 49 % |
| + vertex fiducial, muon attached | 64 % / 34 % | 60 % / 40 % | 52 % / 50 % |
| + module-face vertex | 66 % / 48 % | 63 % / 52 % | 53 % / 54 % |
| + isolation | 63 % / 55 % | 60 % / 56 % | 52 % / 59 % |

Cells are efficiency / purity.

**Correction (2026-12-22):** the slicer-split explanation below is mostly wrong. Most of these CC events have only 0 to 3
non-muon hits near a face; see `DUNE2x2_Slice_Merging.md`.

**The slicer is now the limit.** On true ν slices the same cuts give 79 % efficiency at 81 % purity (23 CC events with
escaping hadrons remain). With predicted slices the background after isolation is 59 CC events whose escaping hadron the
slicer put elsewhere, 11 external slices and 2 events without a true muon.

Reproduce:

```bash
sbatch --time=04:00:00 slurm_scripts/dune2x2/submit_py_gpu.sbatch \
    "tools/dune2x2/larformer_chain.py --list <val filelist> --out exp/dune2x2/chain/val65_slicer.npz"
sbatch --time=02:00:00 slurm_scripts/dune2x2/submit_py_gpu.sbatch \
    "tools/dune2x2/larformer_chain.py --list <val filelist> --out exp/dune2x2/chain/val65_nuslice.npz --mode nu_slice"
python tools/dune2x2/ana_cc_stage4_selection.py exp/dune2x2/chain/val65_slicer.npz exp/dune2x2/contained_sel/truth_val65.npz
```

## Chosen selection: CC with an exiting muon and contained hadrons

Allowing the muon to exit gives 3 to 7 times more signal and 2 to 4 times better purity than the no-muon version: 72 % efficiency at 29 % purity, or 54 % at 50 % with a tight p(ν) cut (outer faces, 5 cm). This is the selection going forward, as decided on 2026-12-21.

**Truth signal at margin m:** in-LAr ν with at least 20 hits and at least one visible muon. The vertex must be more than m from a face. Every hit outside the muon instances must also be more than m from a face, and every other visible track must end more than m from a face. In validation MC that is 168 interactions at outer faces with 5 cm (124 with at least one visible hadron) and 78 at module faces with 5 cm.

**Reco cuts:**

1. Slice p(ν) ≥ t and at least 30 points.
2. Stage 3 finds a muon instance (argmax). One end of the muon instance (the extreme point along its principal axis) is more than m from a face. This is a vertex proxy that rejects through-going muons.
3. Every other active instance, and every slice point in no instance, is more than m from a face.

| Geometry, margin | p(ν) min | Truth signal | Selected | Efficiency | Purity |
| --- | --- | --- | --- | --- | --- |
| Outer faces, 2 cm | 0.5 | 297 | 784 | 0.76 | 0.36 |
| Outer faces, 2 cm | 0.95 | 297 | 329 | 0.62 | 0.57 |
| Outer faces, 5 cm | 0.5 | 168 | 519 | 0.72 | 0.29 |
| Outer faces, 5 cm | 0.95 | 168 | 187 | 0.54 | 0.50 |
| Module faces, 5 cm | 0.5 | 78 | 219 | 0.69 | 0.31 |
| Module faces, 5 cm | 0.95 | 78 | 80 | 0.45 | 0.45 |

All rows come from the same end-to-end inference on the 100 validation files. Requiring at least one non-muon instance, for the hadron-energy fraction, leaves efficiency about the same and lowers purity by a few points. Vetoing stopping muons (both ends inside) or requiring exactly one muon adds only 1 to 2 points of purity.

**Remaining background** (outer faces, 5 cm, p(ν) ≥ 0.5; 368 background slices):

- **185 external.** These are activity from outside the LAr with a muon-like track that has one end inside, such as entering muons that stop. Without a track direction or a vertex these look like a CC muon starting in the detector.
- **142 CC events whose hadrons do escape, but the selection misses it.** In 61 of them the slicer split off the escaping part (slice completeness below 80 %). In 81 the slice is complete, so Stage 3 likely folded the escaping hadron into the muon instance or called it a muon.
- **26 CC events with an escaping track end, 15 NC or νe events with a fake muon, and 3 with the vertex outside the fiducial volume.**

Tool: `tools/dune2x2/ana_cc_contained_selection.py` on `exp/dune2x2/contained_sel/val65_v2_c16_cc.npz`.

## Physics goal and signal definition (no-muon version)

The target is a sample of in-LAr neutrino interactions whose hadronic system is fully visible, to measure species multiplicity correlations (protons vs charged pions) and the leading-hadron share of visible hadronic energy as a test of AGKY hadronization. Without a muon, such a sample is dominated by NC interactions in the 2x2 RHC beam: in validation MC (100 files, 2,678 in-LAr ν interactions with at least 20 hits), 774 (29 %) have no visible muon, of which 721 are NC, 16 are CC νe and 37 are CC νμ with a muon below threshold.

Proposed truth signal, at wall margin m:

1. In-LAr ν interaction with at least 20 hits and no visible muon (muon KE > 30 MeV).
2. Every hit of the interaction is more than m from the nearest active-volume face. Two geometries: strict, where the inner module faces at x = 0 and z = 0 count as walls, and loose, outer faces only (a particle may cross between modules and lose a few cm in the inactive gap).
3. Every visible track-like particle (p, π, other) ends inside the same fiducial box (catches exits through dead regions).

A relaxed variant, primary charged hadrons contained, is listed below because the strict version leaves very few events.

## Selection chain (no-muon version)

The selection uses only hit positions and model outputs, so it runs unchanged on data. Each cut is a threshold scanned on validation MC and frozen before looking at data.

1. **Slicer (Stage 2, slicer v2):** keep predicted slices with p(ν) above tν and at least N_min points. The contained requirement already removes most external slices (rock muons and through-going tracks touch a face), so tν can sit lower than the 0.95 used for all ν slices.
2. **Containment:** every point of the slice is more than m from a face (strict or loose geometry). Because the particle instances are subsets of the slice, this is the same as "all instances contained" and does not need Stage 3.
3. **Muon veto (Stage 3 on the predicted slice):** no active instance with p(μ) above u. At 2x2 energies (median Eν 6.4 GeV) true muons almost never stop inside a module, so containment alone removes nearly all CC νμ; the veto mainly protects against slices where the muon was split off by the slicer.
4. **Measurement inputs (Stage 3):** count instances classed as p and π±, and sum per-instance visible charge for the leading-hadron energy fraction. Unfolding uses the Stage 3 confusion matrix from MC.

Tool: `tools/dune2x2/eval_contained_selection.py` runs steps 1 and 3 on every validation spill and stores per-slice scores, wall distances and truth matches; the cuts are applied offline so the thresholds can be scanned.

## Gaps in the current slicer and Stage 3 outputs

The outputs are enough to make the selection, but not enough for a usable purity or for the measurement itself. The gaps, in order of impact:

1. **No ν vs external separation for small contained slices.** Slicer p(ν) was tuned on all slices, where size and wall contact do most of the work. Contained external blobs (neutron-induced protons from rock and hall interactions) look like small NC events, and they outnumber the signal about 10 to 1. A vertex-based discriminant is needed: several prongs converging on one point, a vertex score, or a dedicated binary classifier trained on contained slices only.
2. **No interaction vertex and no primary/secondary flag.** Neutron-induced protons inside a true ν slice look like primary protons, which inflates the proton multiplicity the measurement wants. Stage 3 origins (median error 10 cm) are too coarse to attach prongs to a vertex. Stage 4 (keypoints and vertex) closes this gap.
3. **Muon/pion confusion.** 19 % of muonless true slices get a muon instance, so the veto loses signal, and π tracks are exactly what the measurement counts. The π IoU is 0.66 and the proton IoU 0.68.
4. **No per-instance energy.** The leading-hadron energy fraction needs calorimetric energy per instance (summed charge with recombination correction for protons, range for stopping tracks). That can be computed from the masks without retraining but has not been calibrated.
5. **Cosmics and data pile-up are not in this MC.** Real data will add contained cosmic-induced activity to the external background.

## Purity and efficiency on validation MC (no-muon version)

With the current models the selection reaches 5 to 20 % purity at 17 to 66 % efficiency, and no working point gets both above 20 %. Measured end to end on the 100 MiniRun 6.5 validation files (12,931 spills): slicer v2 on whole spills, then Stage 3 (frozen contained ×16 encoder) on every predicted slice with p(ν) ≥ 0.1, cuts applied offline. A selected slice counts as signal if its majority interaction is a truth-signal interaction supplying at least half its points.

| Geometry, margin | p(ν) min | Min points | Truth signal | Selected | Efficiency | Purity |
| --- | --- | --- | --- | --- | --- | --- |
| Outer faces, 2 cm | 0.5 | 30 | 109 | 773 | 0.57 | 0.09 |
| Outer faces, 5 cm | 0.3 | 10 | 53 | 1,103 | 0.66 | 0.04 |
| Outer faces, 5 cm | 0.5 | 30 | 53 | 459 | 0.55 | 0.07 |
| Outer faces, 5 cm | 0.95 | 30 | 53 | 53 | 0.17 | 0.17 |
| Module faces, 5 cm | 0.5 | 30 | 25 | 264 | 0.44 | 0.05 |
| Module faces, 2 cm | 0.95 | 30 | 95 | 95 | 0.19 | 0.19 |

All rows include the Stage 3 muon veto (no instance with muon as argmax class). The veto changes purity by only about 10 % relative, because containment already removes almost every slice that still holds its muon.

**What the background is.** At outer faces, 5 cm, p(ν) ≥ 0.5 (459 selected, 32 signal): 381 slices are external activity (mostly small contained blobs from neutrons and other products of rock and hall interactions), 52 are CC ν fragments split off from their muon, and 38 are pieces of no-muon ν interactions that escape elsewhere. Background slices are small (median 74 points, against 126 for signal). Raising the size cut to 100 points only reaches 10 to 13 % purity.

**Signal size is the main limit.** In validation MC only 1 to 4 % of in-LAr ν interactions are fully contained with no muon: 25 at module faces with 5 cm, 53 at outer faces with 5 cm, out of 2,678 (median Eν 6.4 GeV). The full 1,000-file MiniRun 6.5 would have about 10 times that. If only primary charged hadrons have to be contained (neutron-induced protons and π⁰ showers may leak), the count at module faces and 5 cm rises from 42 to 156. Efficiencies above therefore carry ±7 to 10 % statistical uncertainty.

**Stage 3 alone, on true slices:** argmax finds a muon in 88 % of ν slices that have one, and wrongly in 19 % of those without. That false veto costs 13 to 20 % of signal.

Inputs: `exp/dune2x2/contained_sel/val65_v2_c16.npz` and `truth_val65.npz`; scan with `tools/dune2x2/ana_contained_selection.py`.

## Next steps

1. **Done: CC version with an exiting muon (section above).** Next for it: a muon direction or vertex check against entering muons, and a spill-level check that no neighbouring slice carries the hadrons to a wall.
2. Train a contained-slice ν-vs-external classifier on the predicted slices saved here. It costs little and attacks 80 % of the background.
3. Build Stage 4 (vertex and keypoints) to tag primary prongs. Recompute multiplicities with primaries only.
4. Add a per-instance calorimetric energy estimate and check its resolution for the leading proton and pion.
5. Repeat on the 6.2 and detsys samples to see whether the selection efficiency moves with the detector model, as the slicer shift study did.
6. Get a ν-only, in-LAr production, or reuse all 1,000 files, before quoting unfolded results. The validation signal is 25 to 109 events.

## Reproducing

```bash
# truth table (CPU, ~15 s)
python tools/dune2x2/truth_contained_nomuon.py <val filelist> exp/dune2x2/contained_sel/truth_val65.npz
# no-muon inputs (slicer + Stage 3 on contained candidates + oracle slices), one GPU, ~25 min
sbatch slurm_scripts/dune2x2/submit_eval_contained_selection.sbatch exp/dune2x2/larformer/slicer_v2_nupaste_trunk \
    exp/dune2x2/larformer/particle_v1_contained16 <val filelist> exp/dune2x2/contained_sel/val65_v2_c16.npz --pnu-min 0.1
# CC inputs (no slice containment pre-cut, per-instance wall distances)
sbatch slurm_scripts/dune2x2/submit_eval_contained_selection.sbatch exp/dune2x2/larformer/slicer_v2_nupaste_trunk \
    exp/dune2x2/larformer/particle_v1_contained16 <val filelist> exp/dune2x2/contained_sel/val65_v2_c16_cc.npz \
    --dmin-min -1 --pnu-min 0.3 --nmin-cand 30 --skip-oracle
python tools/dune2x2/ana_contained_selection.py exp/dune2x2/contained_sel/val65_v2_c16.npz exp/dune2x2/contained_sel/truth_val65.npz
python tools/dune2x2/ana_cc_contained_selection.py exp/dune2x2/contained_sel/val65_v2_c16_cc.npz exp/dune2x2/contained_sel/truth_val65.npz
```
