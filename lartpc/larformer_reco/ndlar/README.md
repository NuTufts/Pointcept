# LArFormer reco for the DUNE 2x2

Tracks, showers and neutrino interactions from the 2x2 LArFormer chain. This is the MicroBooNE LArFormer reco
(`../trajfit`, `../keypoint`), reused with 2x2 inputs, geometry and charge, and without flash matching.

```
tools/dune2x2/larformer_chain.py     GPU   slicer -> Stage 3 particles -> Stage 4 vertex, start / end points
  -> chain.npz
ndlar/run_reco.py                    CPU   tracks, showers, interactions, energies (this folder)
  -> reco.h5 (+ .eval.npz and a printed truth comparison for MC)
```

## Run

```bash
sbatch slurm_scripts/dune2x2/submit_larformer_reco.sbatch <chain.npz> <reco.h5>
# upper limit of the reco itself: true slices, masks, vertices and end points, no GPU
python -m lartpc.larformer_reco.ndlar.run_reco --truth-list <points filelist> --out <reco.h5>
# reco | truth display
python -m lartpc.larformer_reco.ndlar.event_display --chain <chain.npz> --file-range 20:30 --out evd.html
# charge scale, from true particles of the TRAIN files -> calib_2x2.json
python -m lartpc.larformer_reco.ndlar.fit_calib --list <train filelist>
```

`--set name=value ...` overrides any field of `reco.RecoParams`.

## Steps

0. Duplicate slices are removed (`chain_io.unique_slices`): several slicer queries often claim the same hits.
1. Hits claimed by several Stage 3 masks go to the instance with the highest class probability.
2. Vertex candidates: Gaussian peaks (sigma 1.5 cm) of the Stage 4 `nu_vertex` score field, tried in score
   order. (Adding the Stage 4 start points as candidates did not find more true vertices.)
3. Tracks (mu, pi, p, other): `trajfit.cluster_fit_stitch` per instance, with the gaps between modules as dead regions.
   The Stage 4 start / end points orient the track. Instances too small for the fit become two-point tracks.
4. Interaction tree: tracks attach to the vertex, then to the far ends of attached tracks (`depth` 1, 2, ...).
5. Showers (e, gamma): trunk fit relative to each connection point, attached by impact parameter and back-pointing.
6. Leftover particles are tried with the next vertex candidate (up to 3 interactions per slice). What still attaches to
   nothing is kept with `interaction` = -1.
7. Energy: `method` 0 = range, for tracks whose far end is > 2 cm from the outer faces; 1 = charge (showers);
   2 = lower limit, for tracks that exit. The charge scale is one number per class (`calib_2x2.json`).

## Output tables (`reco.h5`, cm and MeV)

* `slices`: input file (index into `files`), spill, slicer query, p_nu, number of interactions and particles
* `interactions`: vertex, score, number of tracks / showers / primaries, `e_vis` = summed kinetic energy of the depth-0
  particles (+ mass for mu and pi), `any_exit`
* `vertices`: vertex tree; `depth` 0 = interaction vertex, `parent_inst` = instance whose far end it is
* `particles`: `kind` (0 track, 1 shower), `cls` (0 e, 1 gamma, 2 mu, 3 pi, 4 p, 5 other), `interaction` (-1 none),
  `vertex` (row in `vertices`), `depth`, start, end, direction, length, sumQ (ke-), ke, ke_range, ke_calo, method,
  exits, p4 = (E, px, py, pz), kp_start (Stage 4 start), `flipped` (attached by the end Stage 4 calls the end)
* `poly_cm` and `particle_hits`: track polylines and hit indices (into the chain slice), via `poly_start/_count` and
  `hit_start/_count`

A primary particle is `interaction == 0 and depth == 0`.

## Known limits

* Range is wrong for hadrons that re-interact; pions are the worst case. `ke_calo` is saved next to it.
* The energy of exiting tracks is only a lower limit: there is no momentum from multiple scattering yet.
* No attachment likelihood: the MicroBooNE tables do not apply, so showers use hard cuts.
* Only checked on MC (MiniRun6.5).

## Results (2026-12-22, MiniRun6.5 validation files 20-99; parameters tuned on files 0-19)

Full report: `exp/dune2x2/reco/val65_report.txt` (three inputs: truth, true slices, full chain).

| Full chain, per true in-LAr nu interaction with >= 20 hits (2,172) | |
|---|---|
| has a slice / reconstructed / vertex within 3 cm | 93.6 % / 92.3 % / 81.6 % |

| Vertex prongs (primaries and pi0 photons), full chain | n | found (IoU >= 0.5) | right class | and tagged primary |
|---|---|---|---|---|
| gamma | 2,019 | 0.761 | 0.712 | 0.622 |
| mu | 1,527 | 0.897 | 0.769 | 0.728 |
| pi | 2,247 | 0.687 | 0.557 | 0.486 |
| p | 1,868 | 0.763 | 0.662 | 0.612 |

Kinetic energy (median bias, half 16-84 % width): p by range -0.10, 0.29; pi by range -0.42, 0.40; gamma by charge
-0.29, 0.36.
