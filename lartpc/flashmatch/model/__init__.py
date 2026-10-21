"""
lartpc.flashmatch.model -- compatibility shim over the standalone **pysbn-flashmodel** package.

The per-detector flash models moved to https://github.com/NuTufts/pysbn-flashmodel (import
name ``pysbn_flashmodel``; it depends on ``pysbn_detinfo``). New code should import
``pysbn_flashmodel`` directly; this shim keeps existing imports working, emits a
DeprecationWarning, and keeps one piece of MicroBooNE DL-chain behaviour that stays in this
repo:

    from lartpc.flashmatch.model import make_flash_model
    fm = make_flash_model("uboone")                       # legacy MicroBooNE behaviour (below)
    fm = make_flash_model("sbnd", detectors="all")        # == pysbn_flashmodel.make_flash_model
    fm = make_flash_model("icarus")
    pe = fm.predict(pos_cm, charge, cluster_id, n_clusters, flash_t0_us, light_yield=G)
    chi2 = fm.chi2(pe[0], obs_pe, mask=fm.channel_mask(obs_pe, run))

``make_flash_model("uboone")`` returns detectors/uboone.py's UBooNEFlashModel: the package's
FlashModel arithmetic over this repo's Enhanced photon-library LUT (flash_predict), gamma
calibration (flash_calib), dead-channel table and saturation mask. It is bit-identical to
the legacy flash_predict / flash_chi2 code (tests/test_uboone_regression.py) and accepts
``photonlib_cache=``, ``device=`` and ``score=``. The package's own MicroBooNE model (official
library x ScintPreScale, LArSoft or DL frame) is ``pysbn_flashmodel.make_flash_model("uboone")``.

Environment: scripts/pysbn_env.sh puts both packages on PYTHONPATH.
"""
import warnings as _warnings

import lartpc.detinfo  # noqa: F401  (sets the PYSBN_DETINFO_PATH default for the sbnd/icarus models)
from pysbn_flashmodel import FlashModel, ScoreConfig, normalized_chi2  # noqa: F401
from pysbn_flashmodel import make_flash_model as _pkg_make_flash_model

_warnings.warn("lartpc.flashmatch.model is a compatibility shim; import pysbn_flashmodel instead "
               "(MicroBooNE DL-chain behaviour: lartpc.flashmatch.model.detectors.uboone)",
               DeprecationWarning, stacklevel=2)


def make_flash_model(detector, **kw):
    detector = detector.lower()
    if detector in ("uboone", "microboone"):
        from .detectors.uboone import UBooNEFlashModel
        return UBooNEFlashModel(**kw)
    return _pkg_make_flash_model(detector, **kw)
