# DUNE 2x2 `ndlar_flow` (FLOW.hdf5) file format

Written 2026-12-11 from inspecting
`data/2x2/simulation/productions/MiniRun6.5_1E19_RHC/MiniRun6.5_1E19_RHC.flow/FLOW/0000000/MiniRun6.5_1E19_RHC.flow.0000000.FLOW.hdf5`
(490 MB, 187 charge events). Every statement below was checked against that
file unless marked otherwise. Other MiniRuns / real-data files should share the
layout, but check the `mc_truth` caveats (section 6) on each new production.

Code that implements all of this:

| what | where (in `dune2x2/pointcept`) |
|---|---|
| numpy/h5py reader (no torch) | `pointcept/datasets/ndlar_flow_reader.py` (`NDLArFlowReader`) |
| Pointcept dataset | `pointcept/datasets/ndlar_flow.py` (`NDLArFlowDataset`) |
| plotly event display | `tools/viz/ndlar_flow_evd.py` |

Environment: run inside the cu124 container
(`/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif`, has
h5py 3.14, numpy 2.0, plotly 6.1, torch 2.5). The host python has no h5py.

```bash
module load modtree/deprecated; module load apptainer/1.2.4-suid
cd /cluster/tufts/wongjiradlab/twongj01/dune2x2/pointcept
PYTHONPATH=$PWD apptainer exec --bind /cluster:/cluster \
  /cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif \
  python tools/viz/ndlar_flow_evd.py --file <FLOW.hdf5> --index 0 --out evd.html
```

---

## 1. h5flow conventions (read this first)

* Every table is a group `<path>/` holding a structured array `<path>/data`.
  Group attributes record the producing class and its configuration.
* Links between tables are **references**:
  * `<A>/ref/<B>/ref` : `(M, 2) uint32`, each row is `[row in A, row in B]`.
  * `<A>/ref/<B>/ref_region` : one `(start, stop)` per row of A, a slice into
    that `ref` array.
* The `ref` array is stored **once**, under one direction only. The other
  direction (`<B>/ref/<A>/`) has only `ref_region`, pointing into the same
  array; swap the columns when reading it that way. Example:
  `charge/events/ref/charge/raw_events/` has no `ref`; use
  `charge/raw_events/ref/charge/events/ref[:, ::-1]`.
* `ref_region` is a *bounding* slice. Always filter the slice on
  `pairs[:, 0] == i`. (For hits it is in practice contiguous and exact.)
* An empty region is `(0, 0)` or `start == stop` (e.g. charge event 1 has
  `nhit=1` raw hits but 0 `calib_final_hits`).
* `NDLArFlowReader.deref(A, B, i)` implements this.

Some tables are row-aligned with each other instead of being linked:
`mc_truth/calib_final_hit_backtrack` row *i* is the truth for
`charge/calib_final_hits` row *i* (same length 79593, no ref group).

## 2. Top-level layout

```
charge/      packets, packets_corr_ts, raw_events, ext_trigs, events,
             raw_hits, calib_prompt_hits, calib_final_hits
combined/    t0
light/       events, wvfm, cwvfm, swvfm, stpc_wvfm, t_ns,
             sipm_hits, sum_hits, sum_tpc_hits, flash
mc_truth/    interactions, trajectories, segments, stack, light,
             packet_fraction, calib_prompt_hit_backtrack, calib_final_hit_backtrack
geometry_info/   (attrs + lookup tables)
lar_info, run_info   (attrs only)
```

Row counts in the example file: packets 204500, raw_events / events /
ext_trigs / t0 / light events 187, raw_hits & calib_prompt_hits 102586,
calib_final_hits 79593, interactions 616, trajectories 64261, segments 72776,
stack 6051.

## 3. Events

**One `charge/events` row = one triggered readout window = one beam spill**
(MC: spills every 1.2 s in `t_event`; vertex times spread over ~10 µs around
it; `charge/raw_events` window 1..2400 ticks = 240 µs, triggered by the
external beam trigger on io_group 1).

`charge/events/data` fields: `id, nhit, ADC, ts_start, ts_end, n_ext_trigs,
unix_ts, unix_ts_usec`. Rows of events, raw_events, ext_trigs, combined/t0 and
light/events are 1:1 in this file (refs are identity).

Links from an event (all via `charge/events/ref/...`): `charge/calib_final_hits`,
`charge/calib_prompt_hits`, `charge/raw_hits`, `charge/raw_events`,
`charge/ext_trigs`, `combined/t0`, `light/events`.

Hits per event (final hits): median 258, 75% 586, max 3469; 112/187 events
have > 100 hits, 139 have >= 10. Many events are dominated by rock muons and
out-of-LAr interactions (see 5.1).

## 4. Charge hits (the point cloud)

`charge/calib_final_hits/data` (recommended input) and
`charge/calib_prompt_hits/data` have the same fields:

| field | type | meaning |
|---|---|---|
| `id` | u4 | row id |
| `x, y, z` | f8 | 3D position, **cm**, detector frame (below) |
| `t_drift` | f8 | drift time in **ticks of 0.1 µs** (`run_info.crs_ticks`), relative to the event t0 |
| `ts_pps` | u8 | raw timestamp (ticks) |
| `io_group` | u8 | **TPC index 1..8** (see geometry) |
| `io_channel, chip_id, channel_id` | u8 | LArPix electronics address |
| `Q` | f8 | charge in **ke⁻** (median ~15) |
| `Q_raw` | f8 | identical to `Q` here (`adc_droop_calibration=False`) |
| `E` | f8 | energy in **MeV**, `E ≈ 0.0337·Q` (W_ion = 23.6 eV, constant recombination) |
| `is_disabled` | bool | hit on a channel in the disabled list (2.5 % of hits) |

* prompt vs final: prompt hits are one per LArPix packet; final hits merge the
  consecutive hits on the same pixel (102586 → 79593, ΣQ 1.47M → 1.35M ke⁻).
  `charge/calib_final_hits/ref/charge/calib_prompt_hits` links them.
* `x` is computed from drift time: `x = x_anode ∓ v_drift·t_drift`,
  `v_drift = 0.1596 cm/µs` (`lar_info.v_drift`), i.e. 0.016 cm/tick.
  Hits that are not from the triggered interaction time can be placed
  beyond the cathode (e.g. io_group 1 hits reach x = 31.6 while its cathode
  is at 33.5).
* `charge/raw_hits` has pixel-plane positions only (`x_pix, y_pix, z_pix`) and
  8-bit ADC.

## 5. Monte Carlo truth (`mc_truth/`)

All MC truth positions are in **cm** in the same frame as the hits; times in µs.
`event_id` everywhere in mc_truth is the **MC spill id** (starts at 1, 191
distinct spills in this file vs 187 charge events: spills without a trigger
have no charge event).

### 5.1 `interactions` (one per generated vertex)
`event_id, vertex_id, x_vert, y_vert, z_vert, t_vert, t_event, target,
reaction, isCC, isQES, isMEC, isRES, isDIS, isCOH, Enu (MeV), nu_4mom, nu_pdg,
Elep, lep_mom, lep_ang, lep_pdg, q0, q3, Q2, x, y` (+ padding fields `f2,f7,…`).

* 1–9 interactions per spill (mostly 2–4). Only **3 %** of vertices are
  inside the LAr active volume. `vertex_id` ≥ 1e15 (397/616) are rock
  interactions (all outside, median 22 m away); small `vertex_id` (219) are
  in the detector hall / surrounding detector (median 1.2 m outside the LAr)
  and include all 20 in-LAr vertices. Treat a spill as pile-up of several
  interactions plus rock muons.
* `charge/raw_events/ref/mc_truth/interactions` links a charge event to the
  interactions of its spill. **Do not assume** `mc event_id = charge row + 1`;
  it is true for the first rows but breaks later.

### 5.2 `trajectories` (one per Geant4 track)
`event_id, vertex_id, traj_id, file_traj_id, parent_id, primary, E_start,
pxyz_start, xyz_start, t_start, E_end, pxyz_end, xyz_end, t_end, KE_start,
KE_end, pdg_id, start_process, start_subprocess, end_process, end_subprocess,
dist_travel`. Energies MeV, momenta MeV/c.

* `file_traj_id` is **unique in the file** → use it as the trajectory key.
  It is not the row number; look rows up by value.
* `traj_id` is **not unique within a spill**: it restarts per vertex
  (e.g. traj_id 43 exists for vertex 6 and vertex 1000000000001049 in spill 1).
  `parent_id` refers to `traj_id` in the same (event_id, vertex_id); -1 = primary.
* Only start and end points are stored; for the true path inside the
  detector use the segments.
* `start_process` contains garbage values for some rows (large/negative ints);
  `end_process` looks sane (1,2,4,6,7). Don't rely on process codes without
  checking.

### 5.3 `segments` (energy-deposit steps, input to larnd-sim)
`event_id, vertex_id, segment_id, traj_id, file_traj_id, pdg_id,
x_start,y_start,z_start, x_end,y_end,z_end, x,y,z (midpoint), t_start,t_end,t,
t0_start,t0_end,t0, dE, dx, dEdx, dE_secondary, n_electrons, n_photons,
tran_diff, long_diff, pixel_plane`.

* `segment_id` is unique but **not the row number** (look up by value).
* Median segment length ≈ 2.9 cm. Segments exist only in the LAr.
* `pdg_id` is the depositing particle (photons never appear directly: their
  energy shows up as e± segments).
* Links: `trajectories/ref/mc_truth/segments` (stored forward) and
  `segments/ref/charge/packets`.

### 5.4 Hit backtracking (`calib_final_hit_backtrack`)
Row-aligned with `charge/calib_final_hits`. Fields, each padded to 20 with -1/0:
`event_ids (1)`, `segment_ids (20)`, `fraction (20)`, `file_traj_ids (20)`,
`fraction_traj (20)`.

* `segment_ids` are **`segment_id` values**. `fraction` is the fraction of the
  hit's charge from that segment.
* **Caveat (MiniRun6.5):** `file_traj_ids` here are *not* trajectories'
  `file_traj_id`; they match the per-spill `traj_id` (which is ambiguous
  across vertices). `fraction_traj` can be slightly negative / >1 (e.g.
  1.0004, -0.0004). The robust path, used by the reader, is
  **hit → argmax `fraction` → `segment_id` → segment row →
  `file_traj_id` (+ `vertex_id`, `pdg_id`) → trajectory row**.
* 99.9 % of final hits have at least one contributing segment.
* Check: hit position vs its best segment, distance to the segment line is
  0.77 cm median, 1.5 cm at 90 % (diffusion + pixel pitch + drift timing).

### 5.5 Others
* `stack`: GENIE particle stack per vertex (`part_4mom, part_pdg,
  part_status`; `traj_id=-999` for non-tracked entries such as the incoming nu
  and the nucleus).
* `packet_fraction`, `calib_prompt_hit_backtrack`: same as above for packets
  and prompt hits.
* `light`: `(n_segments, 8, 64)` photons per segment per light channel.

## 6. Geometry (`geometry_info` attrs)

* Frame: drift along **x**, beam along **z**, **y** up. Origin at the center
  of the 2x2.
* `lar_detector_bounds` = [[-64.09, -62.08, -64.54], [64.09, 62.08, 64.54]] cm.
* 4 modules (`module_RO_bounds`, (min,max) in cm):
  0: x[2.91,64.09] z[2.46,64.54];  1: x[2.91,64.09] z[-64.54,-2.46];
  2: x[-64.09,-2.91] z[2.46,64.54]; 3: x[-64.09,-2.91] z[-64.54,-2.46]; all y[-62.08,62.08].
* Each module = 2 drift volumes split by a central cathode
  (x = ±33.5, thickness 0.3175 cm), anodes at x = ±2.91 and ±64.09,
  `max_drift_distance` 30.43 cm.
* **io_group → TPC**: module m ↔ io_groups (2m+1, 2m+2); the odd io_group is
  the half at larger x. Hit x ranges confirm: io_group 1 x∈[31.6,63.8] z>0,
  2 x∈[3.4,35.2] z>0, 3/4 same at z<0, 5 x∈[-35,-3.4] z>0, 6 x∈[-63.8,-32] z>0,
  7/8 same at z<0. `NDLArFlowReader.geometry()['tpcs']` returns the 8 boxes in
  this order.
* Pixel pitch 0.4434 cm (0.388 for one tile layout); `pixel_coordinates_2D`,
  `tile_id`, `anode_drift_coordinate`, `drift_dir` are h5flow lookup tables
  (`data` + `filled`, indexed via the `meta` attr).
* `disabled_channels` (30392) and `disabled_chips` (176) lists are stored.

`lar_info`: density 1.38 g/cm³, W_ion 23.6 eV, electron lifetime 2200 µs,
v_drift 0.1596 cm/µs. `run_info`: `is_mc=True`, `e_field=0.05` (h5flow units,
0.5 kV/cm), charge tick 0.1 µs, light tick 0.016 µs.

## 7. Light (brief, not used yet)
8 ADCs × 64 channels × 1000 samples per event (`light/wvfm` raw int16,
`cwvfm` calibrated, `swvfm` summed to 16 detectors per TPC, `stpc_wvfm` summed
per TPC). Hit finding at three levels (`sipm_hits`, `sum_hits`,
`sum_tpc_hits`) and `light/flash` (1609 flashes). Linked to charge events
through `charge/events/ref/light/events`.

## 8. NDLArFlowDataset (Pointcept)

```python
data = dict(train=dict(
    type="NDLArFlowDataset", split="train", data_root="data/2x2",
    data_list_file="/path/flow_files.txt",   # or data_root/train.txt, or glob data_root/train/**.hdf5
    hit_dset="charge/calib_final_hits", strength_key="Q",  # or "E"
    coord_scale=1.0, min_hits=10, drop_disabled=False,
    label_mode="pid", data_only="auto", transform=[...]))
```

* One sample = one charge event; the index `(file, event)` is built at init
  from the hit ref regions (cheap). ~20 ms per event with truth.
* `get_data()` returns `coord (N,3) cm`, `strength (N,1)`, `segment`
  (pid class: electron, muon, pion, proton, other; -1 = no truth), `instance`
  (contiguous per-trajectory id), `interaction` (index into the spill's
  interactions), `origin` (1 = vertex inside LAr, 2 = outside/rock, 0 = no
  truth), `nu_vertices`, `mc_event_id`, `file`, `event`, and with
  `return_truth=True` the per-hit `truth_*` arrays and `hit_rows`.
* `index_valid_keys` includes `interaction` and `origin` so crops/GridSample
  keep them aligned.
* Label counts over the 139 events: muon 39.6k, electron 24.4k, proton 7.8k,
  pion 7.3k, other 0.3k, no-truth 71.
* On data files (no `mc_truth`) labels are -1.

## 9. Event display

`tools/viz/ndlar_flow_evd.py` writes a standalone plotly HTML per event:
hits (dropdown: log charge / pid class / trajectory / interaction), true
particle paths drawn from the segments (one line per trajectory with
≥ `--min-edep` MeV deposited, coloured by PDG, hover shows ids and energies;
the rest grouped in a hidden trace), interaction vertices within 50 cm of the
active volume, and the 8 TPC boxes plus cathode planes.
