"""
lartpc.detinfo -- compatibility shim over the standalone **pysbn-detinfo** package.

The code moved to https://github.com/NuTufts/pysbn-detinfo (import name ``pysbn_detinfo``;
same modules, classes and functions). New code should import ``pysbn_detinfo`` directly.
This shim keeps existing ``lartpc.detinfo`` imports working and emits a DeprecationWarning.

    from lartpc.detinfo import load          # == from pysbn_detinfo import load
    di = load("sbnd")

Site default: the package has no built-in search path. ``lartpc.detinfo.io`` sets
$PYSBN_DETINFO_PATH to the Tufts shared cache (``DEFAULT_DETINFO_ROOT``) when it is unset,
so ``load()`` finds the files with no environment set up, as before. The package sources
are put on PYTHONPATH by scripts/pysbn_env.sh.
"""
import warnings as _warnings

from . import io as _io  # noqa: F401  (sets the PYSBN_DETINFO_PATH default before anything loads)
from .io import DEFAULT_DETINFO_ROOT  # noqa: F401
from pysbn_detinfo import DetInfo, load  # noqa: F401
from pysbn_detinfo import __version__ as pysbn_detinfo_version  # noqa: F401

_warnings.warn("lartpc.detinfo is a compatibility shim; import pysbn_detinfo instead",
               DeprecationWarning, stacklevel=2)

__all__ = ["load", "DetInfo", "DEFAULT_DETINFO_ROOT"]
