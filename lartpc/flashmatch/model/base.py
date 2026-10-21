"""Shim: the FlashModel base class now lives in pysbn_flashmodel.base (numpy API unchanged,
plus a differentiable torch forward/loss). detectors/uboone.py subclasses it from here."""
from pysbn_flashmodel.base import FlashModel, ScoreConfig, normalized_chi2  # noqa: F401
