# Arrow-of-time pilot (2026-11-24)

Does a frozen Sonata backbone know where a point sits along its particle (Panda Diplomacy Sec. 3.2 / App. F.1:
ridge direction on frozen features, within-particle Spearman 0.89) and how close it is to the start or end?

Pipeline (all analysis on existing checkpoints; nothing live is touched):
1. `match_dlmerged_to_h5.py` — pairs the 878 surviving dlmerged ROOT files (dlmerged_scratch) with training/val HDF5
   files by (run, subrun, event) -> `pilot_pairs.tsv` (11,074 events: 10,986 train / 88 val).
2. `extract_mcsteps_sidecar.py` (+ `run_extract_pilot.sh`, production container + ubdl env) -> per-event sidecar
   `.../hdf5/v3_larmatch_truthaux/pilot_v0/<sample>/rse_<run>_<subrun>_<event>.h5` with Geant4 step tables
   (x y z t E in_tpc arclen per step, offsets per mctrack) and the mcshower summary.  ~250 kB/event.
3. `arrow_of_time_probe.py` — builds per-point targets before the probe crop (geodesic d_start / d_end along the
   particle's kNN graph from the HDF5 keypoints; s = d_start/(d_start+d_end) for tracks, d_start/max for showers;
   ke_frac and t_rel from the sidecar step table), extracts frozen up_cast features with the linear-probe pipeline
   (drop_cosmics off), fits closed-form ridge with equal weight per particle on even train-split events and scores odd
   train-split events and the val-split events.  Baseline: the same ridge on the normalised input (coord + log
   strength, quadratic).  Results -> `results/<run>_img<N>.json`; commands in `cmds_aot_pilot_v0.txt`.
