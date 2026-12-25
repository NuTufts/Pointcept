# Zero-shot dense readouts: what the silhouette (and ARI, purity) measure

Reference note for the "instance silhouette", "instance ARI" and "class purity" numbers in the
dense-readout figures (`*_dense_vs_images_100ev_*.png`). Written 2026-12-08.

Code: `tools/visualize_sonata_similarity.py extract` (features) and
`tools/tokencut_sonata_features.py` (scores; the silhouette is `instance_silhouette`).

## Inputs common to all three numbers

- **Features.** The frozen EMA **teacher backbone**, up-cast pre-head point features: the same
  features the linear probe and the Gram loss read. No head, no training, no labels.
- **Cells.** The backbone output lives on ~1 cm feature cells (the up-cast level, 4x pooled for S).
  Each event is reduced to one feature vector per cell, **L2-normalised**. Cells are identical for
  every checkpoint and width (same voxelisation and pooling), so events are paired across models.
- **Truth.** Each cell gets the majority true particle **instance** (simulation track id) and the
  majority class of its labelled points. Cells with no labelled instance are dropped.
- **Events.** Whole events (no crop), validation entries 0-99 of
  `lartpc/filelists/h5list_v3_mc_only_val_tufts.txt`. Per-event scores are averaged; the quoted
  error is the SE of the mean over events.

## Instance silhouette (clustering-free)

The standard silhouette coefficient, with the **true particle instances as the clustering** and the
**cosine distance** between cell features. Nothing is clustered; it asks how well the true particles
are already separated in feature space.

For cell *i* with feature `f_i` (unit norm) belonging to true instance `I(i)`:

- distance: `d(i, j) = 1 - f_i . f_j`
- `a_i` = mean distance from *i* to the **other cells of its own instance**
- `b_i` = the smallest, over all other instances `K`, of the mean distance from *i* to the cells of `K`
  (i.e. the mean distance to the nearest other particle in feature space)
- `s_i = (b_i - a_i) / max(a_i, b_i)`

The event's score is the mean of `s_i` over cells whose instance has more than one cell
(singleton instances are skipped). An event needs at least two instances.

Reading the value:

- `+1`: every particle is a tight feature group, far from every other particle.
- `0`: a cell is as close to the nearest other particle as to its own.
- negative: cells sit closer to another particle than to their own.

Typical values in this study are 0.18-0.31.

## Instance ARI (needs a clustering)

k-way spectral clustering of the same cell features, then the adjusted Rand index against the true
instances.

- Affinity: 1 where the cosine similarity of two cells exceeds a threshold, 1e-5 otherwise.
- Threshold: the 0.8 **quantile** of that event's pairwise similarities (`--tau 0.8`, percentile
  mode), i.e. the top 20 % of pairs are edges. A quantile is used because the similarity scale
  differs between checkpoints.
- Clusters: k-means on the first k generalised eigenvectors of the normalised Laplacian, k from
  the eigengap.

## Class purity

For the same spectral clusters: the fraction of cells whose cluster's majority class is their own
class.

## Caveats

- **Position leaks in.** The features take the point coordinates as input channels, so part of
  every affinity is positional; a random-init model is not a flat baseline.
- **Paired contrasts.** The event-to-event scatter is shared by all checkpoints. Compare
  checkpoints with the paired per-event difference (SE ~0.002-0.007 on the silhouette), not with
  the overlapping error bars of the means (SE ~0.01).
- **Across widths.** The cosine distance is taken in feature spaces of different dimension
  (XL is 2,112-d). Trends within one width are safe; the absolute silhouette gap between widths is
  less so. ARI depends only on the similarity ranking within an event and is the safer
  cross-width number.
- **Silhouette vs ARI disagree by design.** The silhouette uses all pairwise distances and no
  clustering choices; ARI depends on the graph threshold and the eigengap choice of k and is
  noisier (SE ~0.02).

## How to run

Extraction (GPU) and scoring (CPU) command patterns are in
`probe_orchestration/cmds_simvis100_width_XL_2026-12-08.txt` and the 2026-12-08 entries of
`DOS_STUDY_PLAN_2026-11-15.md`. Plots: `plot_dense_vs_images.py` (one run and its branches),
`plot_dense_width.py` (one series per width).
