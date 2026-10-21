"""Shim: pysbn_detinfo.io, plus the legacy Tufts default search root.

pysbn_detinfo searches $PYSBN_DETINFO_PATH, then $DETINFO_ROOT, then ~/.cache/pysbn_detinfo.
Importing this module (or lartpc.detinfo) sets $PYSBN_DETINFO_PATH to DEFAULT_DETINFO_ROOT
if it is unset, which restores the old behaviour of finding the shared Tufts cache by default."""
import os as _os

DEFAULT_DETINFO_ROOT = "/cluster/tufts/wongjiradlab/larbys/detinfo"
_os.environ.setdefault("PYSBN_DETINFO_PATH", DEFAULT_DETINFO_ROOT)

from pysbn_detinfo.io import *  # noqa: E402,F401,F403
from pysbn_detinfo.io import (PATH_ENV, LEGACY_ENV, cache_subdir, find_detinfo_file,  # noqa: E402,F401
                              read_attrs, read_table, read_tree, search_roots, user_cache_dir)
