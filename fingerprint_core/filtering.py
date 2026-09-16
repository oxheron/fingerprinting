"""Shared spectral preprocessing for drum-robust fingerprints.

Database creation and live queries must use :class:`DrumRobustAnalyzer` so
that audfprint sees the same transformed waveform on both sides.  The filter
changes the input waveform, not audfprint's landmark or database formats.
"""

import numpy as np
from scipy import ndimage, signal

from .audfprint_runtime import audfprint_analyze


FINGERPRINT_FILTER_PROFILE = "harmonic-v1"

_N_FFT = 512
_HOP = 256
_HARMONIC_MEDIAN_SEC = 0.40
_PERCUSSIVE_MEDIAN_HZ = 350.0
_MASK_POWER = 2.0
_PERCUSSIVE_FLOOR = 0.18


def _odd_at_least(value, minimum=3):
    value = max(int(round(value)), int(minimum))
    return value if value % 2 else value + 1


def harmonic_emphasis(samples, sample_rate):
    """Return a phase-preserving, softly harmonic-emphasized waveform."""
    samples = np.asarray(samples, np.float32).ravel()
    if not len(samples):
        return samples.copy()

    sample_rate = float(sample_rate)
    padded_len = max(len(samples), _N_FFT)
    padded = np.pad(samples, (0, padded_len - len(samples)))
    _, _, spectrum = signal.stft(
        padded,
        fs=sample_rate,
        window="hann",
        nperseg=_N_FFT,
        noverlap=_N_FFT - _HOP,
        nfft=_N_FFT,
        boundary="zeros",
        padded=True,
    )

    magnitude = np.abs(spectrum)
    time_frames = _odd_at_least(
        _HARMONIC_MEDIAN_SEC * sample_rate / float(_HOP))
    freq_bins = _odd_at_least(
        _PERCUSSIVE_MEDIAN_HZ * _N_FFT / sample_rate)
    harmonic = ndimage.median_filter(
        magnitude, size=(1, time_frames), mode="nearest")
    percussive = ndimage.median_filter(
        magnitude, size=(freq_bins, 1), mode="nearest")

    harmonic_power = harmonic ** _MASK_POWER
    percussive_power = percussive ** _MASK_POWER
    mask = harmonic_power / (
        harmonic_power + percussive_power + np.finfo(np.float32).eps)
    mask = _PERCUSSIVE_FLOOR + (1.0 - _PERCUSSIVE_FLOOR) * mask

    _, reconstructed = signal.istft(
        spectrum * mask,
        fs=sample_rate,
        window="hann",
        nperseg=_N_FFT,
        noverlap=_N_FFT - _HOP,
        nfft=_N_FFT,
        input_onesided=True,
        boundary=True,
    )
    if len(reconstructed) < len(samples):
        reconstructed = np.pad(
            reconstructed, (0, len(samples) - len(reconstructed)))
    return np.asarray(reconstructed[:len(samples)], np.float32)


class DrumRobustAnalyzer(audfprint_analyze.Analyzer):
    """Audfprint Analyzer using the shared drum-robust filter profile."""

    filter_profile = FINGERPRINT_FILTER_PROFILE

    def preprocess_samples(self, samples, sample_rate):
        return harmonic_emphasis(samples, sample_rate)

    def find_peaks_preprocessed(self, samples, sample_rate):
        """Analyze samples that have already passed through this profile."""
        # Upstream emits a plain-text warning to stdout for all-zero input.
        # Silence has no peaks, and returning directly preserves the service's
        # machine-readable stdout protocol.
        if not len(samples) or not np.any(samples):
            return []
        return super().find_peaks(samples, sample_rate)

    def find_peaks(self, samples, sample_rate):
        return self.find_peaks_preprocessed(
            self.preprocess_samples(samples, sample_rate), sample_rate)


def samples_to_hashes(analyzer, samples, sample_rate, shifts=1):
    """Fingerprint an in-memory waveform, optionally at sub-frame shifts.

    Preprocessing is applied once before shifted query passes.  This keeps
    LibraryTranscribe and DrumSync on one hash-generation path.
    """
    samples = np.asarray(samples, np.float32).ravel()
    find_peaks = analyzer.find_peaks
    if (hasattr(analyzer, "preprocess_samples") and
            hasattr(analyzer, "find_peaks_preprocessed")):
        samples = analyzer.preprocess_samples(samples, sample_rate)
        find_peaks = analyzer.find_peaks_preprocessed

    hash_arrays = []
    shift_count = max(1, int(shifts))
    for shift in range(shift_count):
        shift_samples = int(shift * analyzer.n_hop / shift_count)
        peaks = find_peaks(samples[shift_samples:], sample_rate)
        landmarks = analyzer.peaks2landmarks(peaks)
        hashes = audfprint_analyze.landmarks2hashes(landmarks)
        if len(hashes):
            hash_arrays.append(np.asarray(hashes, dtype=np.int32))
    if not hash_arrays:
        return np.zeros((0, 2), np.int32)
    return np.unique(np.concatenate(hash_arrays), axis=0)
