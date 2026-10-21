# lartpc/detinfo: moved to pysbn-detinfo

This directory is a **compatibility shim**. The detector-constants code (geometry, clocks,
detector/LAr properties, space charge, photon libraries, conventions, the extractor, the
validation tests and the plotly review page) now lives in the standalone package

- repo: https://github.com/NuTufts/pysbn-detinfo (private), import name `pysbn_detinfo`
- Tufts clone: `/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/pysbn-detinfo`
- its `README.md`, `SCHEMA.md`, `docs/DETECTOR_NOTES.md` and `extract/README.md` replace the
  documents that used to be here.

`from lartpc.detinfo import load` still works (with a `DeprecationWarning`) and returns the
package's `DetInfo`; new code should `from pysbn_detinfo import load`. The shim also sets
`$PYSBN_DETINFO_PATH` to the Tufts cache `/cluster/tufts/wongjiradlab/larbys/detinfo` when
unset. Put the package on `PYTHONPATH` with `source scripts/pysbn_env.sh`.

Data files (one HDF5 per experiment code version, plus the converted photon library) are not
in either repo; on Tufts they are in the cache above (`sbnd/sbndcode_v10_14_02`,
`uboone/uboonecode_v10_04_07_13`, `icarus/icaruscode_v10_25_00`).
