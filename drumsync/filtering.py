"""Backward-compatible imports for the repository's shared filter profile."""

from fingerprint_core.filtering import (
    FINGERPRINT_FILTER_PROFILE,
    DrumRobustAnalyzer,
    harmonic_emphasis,
)

__all__ = [
    "FINGERPRINT_FILTER_PROFILE",
    "DrumRobustAnalyzer",
    "harmonic_emphasis",
]
