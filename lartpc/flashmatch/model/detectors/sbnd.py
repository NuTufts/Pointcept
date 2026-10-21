"""Shim: the SBND flash model moved to pysbn_flashmodel.detectors.sbnd (bit-identical to the
version that lived here, plus outside_interpolation=, chunk_size=, checkpoint=)."""
from pysbn_flashmodel.detectors.sbnd import ALL_TYPES, PMT_TYPES, SBNDFlashModel  # noqa: F401
