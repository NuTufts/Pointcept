# Merging split ν slices of the 2x2 slicer

2026-12-22. Tool: `tools/dune2x2/merge_slices.py`, used by `larformer_chain.py --merge-model`. Off by default.

**Result.** Merging makes the ν slices more complete, but it hardly changes the CC selection. Merging with true labels
(the upper limit of this approach) would not change it much either. The CC background called "escaping" mostly comes
from events with 0 to 3 non-muon hits near a face, not from hadrons that the slicer put in another slice.

## Method

The slicer's queries are saved once (`--queries`, all queries with >= 5 points, whatever their class, plus the Stage 4
vertex of each). For every ν slice, each other query that adds >= 5 points gets a boosted-tree score for "same
interaction" (sizes, overlap, class probabilities, mask logits of one query on the other's points, distances, axis,
walls, vertex pointing). Pieces are merged above 0.6, two ν slices only above 0.9, because that merge can lose a
separate interaction. Fit on 402 slicer training files, thresholds chosen on the 98 `pairedtest` files, measured on the
100 validation files. The slicer is not fully deterministic, so all rows below share one saved set of queries.

## Slice quality, validation (2,645 true in-LAr ν with >= 20 points)

| | no merging | merged | merged with true labels |
| --- | --- | --- | --- |
| completeness, mean | 0.904 | 0.916 | 0.934 |
| completeness < 0.8 | 10.6 % | 8.4 % | 6.0 % |
| completeness and purity > 0.95 | 70.2 % | 73.2 % | 80.5 % |
| purity < 0.8 | 2.3 % | 3.4 % | 2.5 % |
| ν with a slice of their own | 94.7 % | 94.2 % | 94.7 % |
| slices holding two ν (> 30 % of each) | 31 | 51 | 36 |

Completeness counts an interaction without a slice as 0. Of the pieces merged into true ν slices 902 were right and
382 wrong (72 % of the added hits are right).

## CC selection (outer faces, 5 cm, p(ν) >= 0.5, all cuts), efficiency / purity

| | no merging | merged (0.6 / 0.9) | merged (0.6 / 0.7) | true labels |
| --- | --- | --- | --- | --- |
| tuning files | 69 % / 53 % | 68 % / 56 % | 68 % / 57 % | 69 % / 62 % |
| validation files | 62 % / 52 % | 60 % / 54 % | 60 % / 56 % | 60 % / 58 % |

About 150 to 180 slices are selected per sample, so one point of purity is one to two events (statistical error about
4 points per cell). A tighter p(ν) cut without merging does as well: 58 % / 54 % at p(ν) >= 0.8 on validation.
True ν slices give 79 % / 81 %.

Reco, validation: vertex within 3 cm for 80.7 % of true interactions (81.1 % without merging); per matched slice 85.7 %
(82.9 %). Particle efficiencies change by about one point or less.

## What the "escaping hadron" background is

Selected CC events that fail the truth containment, by number of true non-muon hits within 5 cm of an outer face:

| | total | 0 | 1-3 | 4-10 | > 10 |
| --- | --- | --- | --- | --- | --- |
| no merging, tuning + validation | 125 | 26 | 56 | 29 | 14 |
| merged (0.6 / 0.9), tuning + validation | 108 | 25 | 51 | 24 | 8 |
| true ν slices, validation only | 23 | 18 | 3 | 2 | 0 |

The truth signal rejects an event for a single non-muon hit within 5 cm of a face, and for a true track end there that
left no hit (most of the "0" column; a few of these fail the vertex cuts instead). Counting events with 1 to 3 such hits
as contained would put the purity of the selected slices near 70 % on these two samples, with or without merging. The
efficiency for such a relaxed signal has not been computed.

## Reproduce

```bash
sbatch slurm_scripts/dune2x2/submit_py_gpu.sbatch "tools/dune2x2/larformer_chain.py --list <list> --out x \
    --queries <queries.npz> --queries-only"
python tools/dune2x2/merge_slices.py fit <train queries...> --scan <tuning queries> --model exp/dune2x2/chain/merge_model.joblib
sbatch slurm_scripts/dune2x2/submit_py_gpu.sbatch "tools/dune2x2/larformer_chain.py --list <list> --out <chain.npz> \
    --queries <queries.npz> --merge-model exp/dune2x2/chain/merge_model.joblib"   # "truth" = merge by true labels
sbatch slurm_scripts/dune2x2/submit_merge_compare.sbatch <chain.npz> <truth.npz> <reco truth-list .eval.npz>
```

Outputs: `exp/dune2x2/chain/merge/` (`m69` = 0.6 / 0.9, `m67` = 0.6 / 0.7).
