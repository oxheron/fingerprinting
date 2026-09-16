import collections
import os
import sys
import threading

import numpy as np

from fingerprint_core.filtering import harmonic_emphasis

from .capture import TARGET_SR
from .pathmap import PathRemap

WINDOW_SEC = 1.0
INTERVAL_SEC = 0.5
ACQUIRE_SEARCH_MARGIN_SEC = 0.30
TRACK_SEARCH_MARGIN_SEC = 0.04
# Backward-compatible name for callers that imported the old fixed margin.
SEARCH_MARGIN_SEC = ACQUIRE_SEARCH_MARGIN_SEC
MIN_PEAK_RATIO = 1.35
MIN_PEAK_STRENGTH = 0.02
SINGLE_CHANNEL_MIN_PEAK_RATIO = 1.75
CHANNEL_DOMINANCE_RATIO = 1.5
PEAK_EXCLUSION_SEC = 0.01
PEAK_EDGE_SEC = 0.004
MAX_DRIFT_PPM = 2000.0
MULTIBAND_MAX_SPREAD_SEC = 0.008
CHANNEL_MAX_SPREAD_SEC = 0.008
TEMPORAL_SLICES = 3
MIN_TEMPORAL_SLICES = 2
TEMPORAL_MAX_SPREAD_SEC = 0.015
CONSECUTIVE_MIN_GAP_SEC = 0.25
CONSECUTIVE_MAX_GAP_SEC = 1.25
CONSECUTIVE_MAX_DELTA_SEC = 0.015
DEFAULT_CORRELATION_BANDS = (
    (90.0, 500.0),
    (350.0, 1200.0),
    (900.0, 2600.0),
    (2200.0, 5000.0),
)


def _log(message):
    print(message, file=sys.stderr, flush=True)


CorrelationPeak = collections.namedtuple(
    "CorrelationPeak", "lag strength ratio at_edge")
MultibandPeak = collections.namedtuple(
    "MultibandPeak", "lag strength ratio at_edge bands lag_spread")
TrackingPeak = collections.namedtuple(
    "TrackingPeak",
    "lag strength ratio at_edge bands lag_spread channel "
    "channel_lag_spread")
SliceEstimate = collections.namedtuple(
    "SliceEstimate", "index offset correction peak")
TemporalConsensus = collections.namedtuple(
    "TemporalConsensus",
    "accepted offset correction strength ratio bands band_lag_spread "
    "valid_slices consensus_slices correction_spread estimates")


def _frequency_mask(n_fft, sample_rate, frequency_band):
    """Raised-cosine FFT mask for band-limited GCC without an IIR delay."""
    frequencies = np.fft.rfftfreq(n_fft, 1.0 / float(sample_rate))
    low, high = map(float, frequency_band)
    nyquist = float(sample_rate) / 2.0
    low = max(0.0, low)
    high = min(nyquist, high)
    if low >= high:
        return np.zeros(len(frequencies), np.float64)

    # A small overlap taper avoids the long time-domain ringing caused by a
    # hard rectangular band while leaving most of each analysis band intact.
    roll = min(120.0, max(30.0, 0.15 * (high - low)))
    mask = np.zeros(len(frequencies), np.float64)
    core = (frequencies >= low) & (frequencies <= high)
    mask[core] = 1.0
    if low > 0.0:
        rising = (frequencies >= max(0.0, low - roll)) & (frequencies < low)
        phase = (frequencies[rising] - (low - roll)) / roll
        mask[rising] = 0.5 - 0.5 * np.cos(np.pi * phase)
    if high < nyquist:
        falling = (frequencies > high) & (frequencies <= high + roll)
        phase = (frequencies[falling] - high) / roll
        mask[falling] = 0.5 + 0.5 * np.cos(np.pi * phase)
    return mask


def gcc_phat_metrics(sig, ref, min_shift, max_shift,
                     exclusion_samples=1, edge_samples=0,
                     frequency_band=None, sample_rate=TARGET_SR):
    """Return the strongest GCC-PHAT peak within an explicit lag range.

    `sig` is expected to occur wholly inside `ref`. Restricting the lags to
    that full-overlap range avoids the large edge peaks produced by partial
    overlap. Peak strength alone is not comparable across all material, so
    `ratio` compares it with the strongest sidelobe outside a small exclusion
    region. A fractional-sample parabolic interpolation refines valid peaks.
    """
    sig = np.asarray(sig, np.float32).ravel()
    ref = np.asarray(ref, np.float32).ravel()
    if not len(sig) or not len(ref) or min_shift > max_shift:
        return CorrelationPeak(0.0, 0.0, 0.0, True)

    n_fft = 1 << int(np.ceil(np.log2(len(sig) + len(ref) - 1)))
    cross = (np.fft.rfft(sig, n=n_fft) *
             np.conj(np.fft.rfft(ref, n=n_fft)))
    cross /= np.abs(cross) + 1e-15
    if frequency_band is not None:
        cross *= _frequency_mask(n_fft, sample_rate, frequency_band)
    cc = np.fft.irfft(cross, n=n_fft)

    lag_values = np.arange(int(min_shift), int(max_shift) + 1)
    values = np.abs(cc[lag_values % n_fft])
    peak_i = int(np.argmax(values))
    strength = float(values[peak_i])

    keep = np.ones(len(values), dtype=bool)
    lo = max(0, peak_i - max(1, int(exclusion_samples)))
    hi = min(len(values), peak_i + max(1, int(exclusion_samples)) + 1)
    keep[lo:hi] = False
    sidelobe = float(np.max(values[keep])) if np.any(keep) else 0.0
    ratio = strength / (sidelobe + 1e-15)

    lag = float(lag_values[peak_i])
    if 0 < peak_i < len(values) - 1:
        left, center, right = values[peak_i - 1:peak_i + 2]
        denom = left - 2.0 * center + right
        if abs(denom) > 1e-15:
            lag += float(np.clip(0.5 * (left - right) / denom,
                                 -0.5, 0.5))

    edge_samples = max(0, int(edge_samples))
    at_edge = (peak_i <= edge_samples or
               peak_i >= len(values) - 1 - edge_samples)
    return CorrelationPeak(lag, strength, ratio, at_edge)


def multiband_gcc_phat_metrics(
        sig, ref, min_shift, max_shift,
        exclusion_samples=1, edge_samples=0,
        sample_rate=TARGET_SR, bands=DEFAULT_CORRELATION_BANDS,
        min_bands=2, min_peak_ratio=MIN_PEAK_RATIO,
        min_peak_strength=MIN_PEAK_STRENGTH,
        max_lag_spread_sec=MULTIBAND_MAX_SPREAD_SEC):
    """Return a lag only when independent frequency bands agree.

    A robot strike may dominate one portion of the spectrum. Treating bands as
    separate position estimators prevents that contaminated band from moving
    the scheduler: at least ``min_bands`` trustworthy estimates must form a
    tight lag cluster.  Narrow-band periodic ambiguity is also rejected by the
    peak-to-sidelobe test before clustering.
    """
    candidates = []
    for band in bands:
        result = gcc_phat_metrics(
            sig, ref, min_shift, max_shift,
            exclusion_samples=exclusion_samples,
            edge_samples=edge_samples,
            frequency_band=band,
            sample_rate=sample_rate)
        if (not result.at_edge and
                result.strength >= float(min_peak_strength) and
                result.ratio >= float(min_peak_ratio)):
            candidates.append((band, result))

    max_spread = float(max_lag_spread_sec) * float(sample_rate)
    best = []
    best_score = None
    ordered = sorted(candidates, key=lambda item: item[1].lag)
    for left in range(len(ordered)):
        cluster = []
        for item in ordered[left:]:
            if item[1].lag - ordered[left][1].lag > max_spread:
                break
            cluster.append(item)
        score = (len(cluster), sum(np.log(max(item[1].ratio, 1.0))
                                   for item in cluster))
        if best_score is None or score > best_score:
            best, best_score = cluster, score

    if len(best) < int(min_bands):
        return MultibandPeak(0.0, 0.0, 0.0, True, len(best), 0.0)

    lags = np.asarray([item[1].lag for item in best], np.float64)
    strengths = np.asarray([item[1].strength for item in best], np.float64)
    ratios = np.asarray([item[1].ratio for item in best], np.float64)
    lag_spread = float(np.ptp(lags)) if len(lags) > 1 else 0.0
    return MultibandPeak(
        float(np.median(lags)),
        float(np.median(strengths)),
        float(np.median(ratios)),
        False,
        len(best),
        lag_spread)


def dual_channel_gcc_phat_metrics(
        raw_sig, raw_ref, harmonic_sig, harmonic_ref,
        min_shift, max_shift,
        exclusion_samples=1, edge_samples=0,
        sample_rate=TARGET_SR, bands=DEFAULT_CORRELATION_BANDS,
        min_bands=2, min_peak_ratio=MIN_PEAK_RATIO,
        min_peak_strength=MIN_PEAK_STRENGTH,
        single_channel_min_ratio=SINGLE_CHANNEL_MIN_PEAK_RATIO,
        channel_dominance_ratio=CHANNEL_DOMINANCE_RATIO,
        max_channel_spread_sec=CHANNEL_MAX_SPREAD_SEC):
    """Combine raw and harmonic-emphasized waveform position estimates.

    Normal-strength estimates are accepted when both channels agree. A single
    channel may stand alone only with stronger peak separation, and must
    clearly dominate when the other channel disagrees. This retains
    percussion-led material through the raw channel while giving sustained
    song content an independent vote when live drums contaminate the capture.
    """
    common = dict(
        min_shift=min_shift,
        max_shift=max_shift,
        exclusion_samples=exclusion_samples,
        edge_samples=edge_samples,
        sample_rate=sample_rate,
        bands=bands,
        min_bands=min_bands,
        min_peak_ratio=min_peak_ratio,
        min_peak_strength=min_peak_strength,
    )
    candidates = []
    raw = multiband_gcc_phat_metrics(raw_sig, raw_ref, **common)
    if not raw.at_edge:
        candidates.append(("raw", raw))
    harmonic = multiband_gcc_phat_metrics(
        harmonic_sig, harmonic_ref, **common)
    if not harmonic.at_edge:
        candidates.append(("harmonic", harmonic))

    if len(candidates) == 2:
        channel_spread = abs(raw.lag - harmonic.lag)
        if channel_spread <= max_channel_spread_sec * float(sample_rate):
            return TrackingPeak(
                float(np.median([raw.lag, harmonic.lag])),
                float(np.median([raw.strength, harmonic.strength])),
                float(np.median([raw.ratio, harmonic.ratio])),
                False,
                min(raw.bands, harmonic.bands),
                max(raw.lag_spread, harmonic.lag_spread),
                "raw+harmonic",
                float(channel_spread),
            )

    strong = [
        (channel, peak) for channel, peak in candidates
        if peak.ratio >= float(single_channel_min_ratio)
    ]
    if strong:
        channel, peak = max(strong, key=lambda item: item[1].ratio)
        other_ratio = (min(item[1].ratio for item in candidates)
                       if len(candidates) == 2 else 0.0)
        if (len(candidates) == 1 or
                peak.ratio >= float(channel_dominance_ratio) * other_ratio):
            channel_spread = (abs(raw.lag - harmonic.lag)
                              if len(candidates) == 2 else 0.0)
            return TrackingPeak(
                peak.lag, peak.strength, peak.ratio, False,
                peak.bands, peak.lag_spread, channel, channel_spread)

    best = (max(candidates, key=lambda item: item[1].ratio)[1]
            if candidates else None)
    return TrackingPeak(
        0.0,
        0.0 if best is None else best.strength,
        0.0 if best is None else best.ratio,
        True,
        0 if best is None else best.bands,
        0.0 if best is None else best.lag_spread,
        "none",
        0.0,
    )


def temporal_consensus(estimates, min_slices=MIN_TEMPORAL_SLICES,
                       max_spread_sec=TEMPORAL_MAX_SPREAD_SEC):
    """Cluster slice estimates by stream-to-reference offset.

    Estimates need only be close, not identical. Comparing affine offsets
    rather than raw corrections keeps the test stable after the precise clock
    has already absorbed an earlier correction.
    """
    estimates = list(estimates)
    ordered = sorted(estimates, key=lambda estimate: estimate.offset)
    best = []
    best_score = None
    for left in range(len(ordered)):
        cluster = []
        for estimate in ordered[left:]:
            if estimate.offset - ordered[left].offset > max_spread_sec:
                break
            cluster.append(estimate)
        score = (len(cluster), sum(np.log(max(item.peak.ratio, 1.0))
                                   for item in cluster))
        if best_score is None or score > best_score:
            best, best_score = cluster, score

    if len(best) < int(min_slices):
        return TemporalConsensus(
            False, None, None, 0.0, 0.0, 0, 0.0,
            len(estimates), len(best), 0.0, best)

    offsets = np.asarray([item.offset for item in best], np.float64)
    corrections = np.asarray([item.correction for item in best], np.float64)
    strengths = np.asarray([item.peak.strength for item in best], np.float64)
    ratios = np.asarray([item.peak.ratio for item in best], np.float64)
    bands = np.asarray([item.peak.bands for item in best], np.int64)
    band_spreads = np.asarray(
        [item.peak.lag_spread for item in best], np.float64)
    correction_spread = (float(np.ptp(corrections))
                         if len(corrections) > 1 else 0.0)
    return TemporalConsensus(
        True,
        float(np.median(offsets)),
        float(np.median(corrections)),
        float(np.median(strengths)),
        float(np.median(ratios)),
        int(np.min(bands)),
        float(np.max(band_spreads)),
        len(estimates),
        len(best),
        correction_spread,
        best)


def gcc_phat(sig, ref, max_shift):
    """Backward-compatible symmetric GCC-PHAT helper.

    New tracking code uses `gcc_phat_metrics` so it can validate sidelobe
    separation and constrain the physically valid lag interval.
    """
    result = gcc_phat_metrics(sig, ref, -max_shift, max_shift)
    return result.lag, result.strength


class ClockDriftEstimator(object):
    """Robust bounded affine map from stream time to reference time.

        reference_position = rate * stream_time + intercept

    A rate other than 1 compensates for the small difference between the
    capture device/ring sample clock and the clock of the reference audio.
    The fit only changes rate after several accepted anchors spanning enough
    time, and is bounded so a bad correlation cannot imply tempo changes.
    """

    def __init__(self, max_drift_ppm=MAX_DRIFT_PPM, history=60,
                 min_rate_anchors=6, min_rate_span=8.0):
        self.max_drift = float(max_drift_ppm) * 1e-6
        self.anchors = collections.deque(maxlen=history)
        self.min_rate_anchors = int(min_rate_anchors)
        self.min_rate_span = float(min_rate_span)
        self.rate = 1.0
        self.intercept = None

    def reset(self, offset=None, rate=1.0, at_time=0.0):
        self.anchors.clear()
        self.rate = self._bounded_rate(rate)
        self.intercept = (None if offset is None else
                          float(offset) - (self.rate - 1.0) * float(at_time))

    def _bounded_rate(self, rate):
        return float(np.clip(rate, 1.0 - self.max_drift,
                            1.0 + self.max_drift))

    def set_prior(self, offset, rate=1.0, at_time=0.0):
        """Refresh the coarse prior until precise anchors take ownership."""
        if self.anchors:
            return
        self.rate = self._bounded_rate(rate)
        self.intercept = (float(offset) -
                          (self.rate - 1.0) * float(at_time))

    def add_anchor(self, stream_time, reference_position):
        self.anchors.append((float(stream_time), float(reference_position)))
        ts = np.asarray([a[0] for a in self.anchors], np.float64)
        ps = np.asarray([a[1] for a in self.anchors], np.float64)

        target_rate = self.rate
        if (len(ts) >= self.min_rate_anchors and
                float(np.ptp(ts)) >= self.min_rate_span):
            # Pairwise slopes over well-separated anchors are resistant to an
            # isolated bad correlation and avoid unstable short-baseline
            # estimates. The acceptance gate upstream provides the first line
            # of defense; this robust median is the second.
            slopes = []
            for i in range(len(ts) - 1):
                dt = ts[i + 1:] - ts[i]
                use = dt >= self.min_rate_span / 2.0
                if np.any(use):
                    slopes.extend(((ps[i + 1:][use] - ps[i]) /
                                   dt[use]).tolist())
            if slopes:
                target_rate = self._bounded_rate(float(np.median(slopes)))
                # Do not let a single fit move immediately to the bound.
                self.rate = self._bounded_rate(
                    0.75 * self.rate + 0.25 * target_rate)

        residual_offsets = ps - self.rate * ts
        center = float(np.median(residual_offsets))
        deviations = np.abs(residual_offsets - center)
        mad = float(np.median(deviations))
        limit = max(0.003, 4.0 * 1.4826 * mad)
        inliers = deviations <= limit
        if np.any(inliers):
            self.intercept = float(np.median(residual_offsets[inliers]))
        else:
            self.intercept = center

    def position_at(self, stream_time):
        if self.intercept is None:
            return None
        return self.rate * float(stream_time) + self.intercept

    def effective_offset(self, stream_time):
        position = self.position_at(stream_time)
        return None if position is None else position - float(stream_time)

    def drift_ppm(self):
        return (self.rate - 1.0) * 1e6

    def n_anchors(self):
        return len(self.anchors)


def _load_reference(path):
    import audio_read
    d, sr = audio_read.audio_read(path, sr=TARGET_SR, channels=1)
    return np.asarray(d, np.float32).ravel()


class PositionTracker(threading.Thread):
    """Validate and refine the locked track's position against its waveform."""

    def __init__(self, audio_queue, publish, interval=INTERVAL_SEC,
                 window=WINDOW_SEC, path_remap=None,
                 acquire_search_margin=ACQUIRE_SEARCH_MARGIN_SEC,
                 track_search_margin=TRACK_SEARCH_MARGIN_SEC,
                 min_peak_ratio=MIN_PEAK_RATIO,
                 min_peak_strength=MIN_PEAK_STRENGTH,
                 single_channel_min_peak_ratio=SINGLE_CHANNEL_MIN_PEAK_RATIO,
                 correlation_bands=DEFAULT_CORRELATION_BANDS,
                 min_correlation_bands=2,
                 temporal_slices=TEMPORAL_SLICES,
                 min_temporal_slices=MIN_TEMPORAL_SLICES,
                 temporal_max_spread=TEMPORAL_MAX_SPREAD_SEC,
                 consecutive_max_delta=CONSECUTIVE_MAX_DELTA_SEC):
        threading.Thread.__init__(self, daemon=True, name="position")
        self.q = audio_queue
        self.publish = publish
        self.remap = path_remap or PathRemap()
        self.interval = interval
        self.window_samples = int(window * TARGET_SR)
        self.acquire_margin_samples = int(
            float(acquire_search_margin) * TARGET_SR)
        self.track_margin_samples = int(
            float(track_search_margin) * TARGET_SR)
        if self.acquire_margin_samples < self.track_margin_samples:
            raise ValueError(
                "acquire_search_margin must be >= track_search_margin")
        self.min_peak_ratio = float(min_peak_ratio)
        self.min_peak_strength = float(min_peak_strength)
        self.single_channel_min_peak_ratio = float(
            single_channel_min_peak_ratio)
        self.correlation_bands = tuple(correlation_bands)
        self.min_correlation_bands = int(min_correlation_bands)
        self.temporal_slices = int(temporal_slices)
        self.min_temporal_slices = int(min_temporal_slices)
        self.temporal_max_spread = float(temporal_max_spread)
        self.consecutive_max_delta = float(consecutive_max_delta)

        self._buf = np.zeros(0, np.float32)
        self._buf_t0 = None
        self._next_t = None

        self._ref_audio = None
        self._ref_harmonic = None
        self._harmonic_thread = None
        self._ref_name = None
        self._failed_ref_name = None
        self._clock = ClockDriftEstimator()
        self._previous_candidate = None  # (live_center, affine offset)
        self._rejected_cycles = 0
        self._generation = 0
        self.last_audio_ms = None  # end timestamp of the newest block used
        self._lock = threading.Lock()
        self.stop_flag = threading.Event()

    def _emit(self, event):
        """Publish an event stamped at the newest sample behind it."""
        event["audio_ms"] = (None if self.last_audio_ms is None else
                             int(round(self.last_audio_ms)))
        self.publish(event)

    def _pretty(self, track_name):
        parts = self.remap.relparts(track_name)
        base = "/".join(parts) if parts else track_name.replace("\\", "/")
        return os.path.splitext(base)[0]

    def _emit_diagnostic(self, track_name, status, reason, **fields):
        event = {
            "event": "precise_diagnostic",
            "track": self._pretty(track_name),
            "status": status,
            "reason": reason,
        }
        event.update(fields)
        self._emit(event)

    @staticmethod
    def _slice_diagnostics(slice_results):
        diagnostics = []
        for result in slice_results:
            item = {
                "slice": result["index"],
                "status": result["status"],
                "reason": result["reason"],
            }
            estimate = result.get("estimate")
            peak = result.get("peak")
            if estimate is not None:
                item["correction_ms"] = round(
                    1000.0 * estimate.correction, 3)
                peak = estimate.peak
            if peak is not None:
                item.update({
                    "confidence": round(peak.ratio, 3),
                    "correlation_peak": round(peak.strength, 4),
                    "correlation_bands": peak.bands,
                    "band_lag_spread_ms": round(
                        1000.0 * peak.lag_spread / TARGET_SR, 3),
                })
                channel = getattr(peak, "channel", None)
                if channel is not None:
                    item["correlation_channel"] = channel
                    item["channel_lag_spread_ms"] = round(
                        1000.0 * peak.channel_lag_spread / TARGET_SR, 3)
            diagnostics.append(item)
        return diagnostics

    def _confirm_consecutive(self, live_center, candidate_offset):
        """Require a nearby candidate from the preceding correlation cycle."""
        previous = self._previous_candidate
        self._previous_candidate = (float(live_center), float(candidate_offset))
        if previous is None:
            return False, None, "consecutive_warmup", None

        gap = float(live_center) - previous[0]
        delta = abs(float(candidate_offset) - previous[1])
        if gap < CONSECUTIVE_MIN_GAP_SEC or gap > CONSECUTIVE_MAX_GAP_SEC:
            return False, delta, "consecutive_gap", previous[1]
        if delta > self.consecutive_max_delta:
            return False, delta, "consecutive_disagreement", previous[1]
        return True, delta, "accepted", previous[1]

    def _clear_consecutive(self, generation, rejected=False):
        """Break the confirmation chain, optionally widening reacquisition."""
        with self._lock:
            if generation == self._generation:
                self._previous_candidate = None
                if rejected:
                    self._rejected_cycles += 1

    def _margin_samples(self):
        """Use a narrow lag search only while precise tracking is settled."""
        if self._clock.n_anchors() and not self._rejected_cycles:
            return self.track_margin_samples
        return self.acquire_margin_samples

    def set_lock(self, track_name, rough_offset, rate=1.0, at_time=0.0,
                 capture_time=None):
        """Set a coarse stream->track mapping supplied by the recognizer.

        Return True only when the reference waveform was loaded successfully.
        The lock itself remains valid when this returns False; only precise
        tracking (and consumers that require it) should be disabled.

        ``rough_offset`` is effective at the recognizer's sample-counted
        ``at_time``. When ``capture_time`` is supplied, translate that anchor
        onto the physical monotonic capture clock used by precise tracking.
        """
        with self._lock:
            # Verification refreshes the coarse prior every few seconds. Do
            # not retry a known-missing/corrupt reference on every refresh;
            # set_lost() clears this so a later, fresh lock may try again.
            if track_name == self._failed_ref_name:
                return False
            if track_name != self._ref_name:
                self._previous_candidate = None
                self._rejected_cycles = 0
                path = self.remap.resolve(track_name)
                try:
                    self._ref_audio = _load_reference(path)
                    self._ref_harmonic = None
                except Exception as e:
                    _log("position: cannot load reference %s (-> %s): %r"
                         % (track_name, path, e))
                    self._ref_audio = None
                    self._ref_harmonic = None
                    self._ref_name = None
                    self._failed_ref_name = track_name
                    self._clock.reset()
                    self._generation += 1
                    return False
                self._ref_name = track_name
                self._failed_ref_name = None
                self._generation += 1
                clock_time, clock_offset = self._physical_prior(
                    rough_offset, at_time, capture_time)
                self._clock.reset(
                    clock_offset, rate=rate, at_time=clock_time)
                _log("position: loaded reference (%d samples, %.1f s)"
                     % (len(self._ref_audio),
                        len(self._ref_audio) / float(TARGET_SR)))
                # Whole-track harmonic preprocessing can take a few seconds.
                # Raw precise tracking is immediately usable while a daemon
                # prepares the independent harmonic channel in the background.
                self._harmonic_thread = threading.Thread(
                    target=self._prepare_harmonic_reference,
                    args=(self._ref_audio, track_name),
                    daemon=True,
                    name="position-harmonic-reference",
                )
                self._harmonic_thread.start()
            else:
                # Fingerprint follow anchors remain a useful prior until the
                # first validated waveform anchor arrives. Afterwards the
                # higher-resolution affine model is left undisturbed.
                clock_time, clock_offset = self._physical_prior(
                    rough_offset, at_time, capture_time)
                self._clock.set_prior(
                    clock_offset, rate=rate, at_time=clock_time)
            return self._ref_audio is not None

    def _prepare_harmonic_reference(self, reference, track_name):
        try:
            harmonic = harmonic_emphasis(reference, TARGET_SR)
        except Exception as error:
            _log("position: cannot prepare harmonic reference %s: %r" %
                 (track_name, error))
            return
        with self._lock:
            if (track_name == self._ref_name and
                    reference is self._ref_audio):
                self._ref_harmonic = harmonic

    @staticmethod
    def _physical_prior(rough_offset, stream_time, capture_time):
        """Translate an effective stream offset to the capture clock."""
        if capture_time is None:
            return float(stream_time), float(rough_offset)
        reference_position = float(stream_time) + float(rough_offset)
        capture_time = float(capture_time)
        return capture_time, reference_position - capture_time

    def set_lost(self):
        with self._lock:
            self._failed_ref_name = None
            self._clock.reset()
            self._previous_candidate = None
            self._rejected_cycles = 0
            self._generation += 1

    def run(self):
        while not self.stop_flag.is_set():
            try:
                t, block, t_audio = self.q.get(timeout=1.0)
            except Exception:
                continue
            self._ingest(t, block, t_audio)

    def stop(self):
        """Invalidate in-flight work and release session-owned references."""
        self.stop_flag.set()
        with self._lock:
            self._generation += 1
            self._ref_audio = None
            self._ref_harmonic = None
            self._ref_name = None
            self._failed_ref_name = None
            self._previous_candidate = None

    def join_background(self):
        """Wait for session-owned preprocessing after the tracker exits."""
        thread = self._harmonic_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def _ingest(self, t, block, t_audio):
        self.last_audio_ms = t_audio
        if self._buf_t0 is None:
            self._buf_t0 = t
            self._next_t = t + self.window_samples / float(TARGET_SR)
        self._buf = np.concatenate([self._buf, block])
        max_buf = self.window_samples + TARGET_SR
        if len(self._buf) > max_buf:
            drop = len(self._buf) - max_buf
            self._buf = self._buf[drop:]
            self._buf_t0 += drop / float(TARGET_SR)
        t_end = self._buf_t0 + len(self._buf) / float(TARGET_SR)
        if t_end >= self._next_t:
            self._correlate(t_end)
            self._next_t = t_end + self.interval

    def _correlate(self, now):
        with self._lock:
            ref = self._ref_audio
            ref_harmonic = self._ref_harmonic
            track_name = self._ref_name
            generation = self._generation

        if ref is None or track_name is None:
            return

        n = min(self.window_samples, len(self._buf))
        if n < self.window_samples:
            return
        live = self._buf[len(self._buf) - n:]
        live_rms = float(np.sqrt(np.mean(live ** 2)))
        if live_rms < 1e-5:
            self._clear_consecutive(generation, rejected=True)
            self._emit_diagnostic(
                track_name, "rejected", "silence",
                window_seconds=round(n / float(TARGET_SR), 3),
                rms=round(live_rms, 6))
            return
        live_harmonic = (None if ref_harmonic is None else
                         harmonic_emphasis(live, TARGET_SR))

        # The fine clock is deliberately based on the physical capture epoch,
        # not the nominal/sample-counted DSP stream. This is the same clock
        # consumers use when projecting an event forward to schedule output.
        capture_end = (float(self.last_audio_ms) / 1000.0
                       if self.last_audio_ms is not None else float(now))
        live_t0 = capture_end - n / float(TARGET_SR)
        live_center = live_t0 + n / (2.0 * TARGET_SR)

        boundaries = np.linspace(
            0, n, self.temporal_slices + 1, dtype=np.int64)
        slice_centers = [
            live_t0 + (int(boundaries[i]) + int(boundaries[i + 1])) /
            (2.0 * TARGET_SR)
            for i in range(self.temporal_slices)
        ]
        with self._lock:
            if generation != self._generation:
                return
            margin_samples = self._margin_samples()
            rough_center = self._clock.position_at(live_center)
            rough_slices = [self._clock.position_at(center)
                            for center in slice_centers]
        if rough_center is None:
            self._clear_consecutive(generation, rejected=True)
            self._emit_diagnostic(
                track_name, "rejected", "no_rough_position",
                window_seconds=round(n / float(TARGET_SR), 3))
            return

        estimates = []
        slice_results = []
        for index in range(self.temporal_slices):
            start = int(boundaries[index])
            end = int(boundaries[index + 1])
            chunk = live[start:end]
            harmonic_chunk = (None if live_harmonic is None else
                              live_harmonic[start:end])
            rough_position = rough_slices[index]
            result_info = {
                "index": index,
                "status": "rejected",
                "reason": "no_rough_position",
            }
            if rough_position is None:
                slice_results.append(result_info)
                continue

            chunk_n = len(chunk)
            ref_center = int(round(rough_position * TARGET_SR))
            ref_start = ref_center - chunk_n // 2 - margin_samples
            ref_len = chunk_n + 2 * margin_samples
            ref_end = ref_start + ref_len
            if ref_start < 0 or ref_end > len(ref):
                result_info["reason"] = "reference_boundary"
                slice_results.append(result_info)
                continue

            raw_ref = ref[ref_start:ref_end]
            common = dict(
                min_shift=-2 * margin_samples,
                max_shift=0,
                exclusion_samples=int(PEAK_EXCLUSION_SEC * TARGET_SR),
                edge_samples=int(PEAK_EDGE_SEC * TARGET_SR),
                bands=self.correlation_bands,
                min_bands=self.min_correlation_bands,
                min_peak_ratio=self.min_peak_ratio,
                min_peak_strength=self.min_peak_strength,
            )
            if ref_harmonic is None:
                raw_peak = multiband_gcc_phat_metrics(
                    chunk, raw_ref, **common)
                peak = TrackingPeak(
                    raw_peak.lag, raw_peak.strength, raw_peak.ratio,
                    raw_peak.at_edge, raw_peak.bands, raw_peak.lag_spread,
                    "raw", 0.0)
            else:
                peak = dual_channel_gcc_phat_metrics(
                    chunk, raw_ref,
                    harmonic_chunk, ref_harmonic[ref_start:ref_end],
                    single_channel_min_ratio=(
                        self.single_channel_min_peak_ratio),
                    **common)
            result_info["peak"] = peak
            if peak.at_edge:
                result_info["reason"] = "multiband_rejected"
                slice_results.append(result_info)
                continue

            # The chunk begins `margin + position_error` samples into its
            # reference segment, so the GCC lag is the negative of that value.
            correction = -(peak.lag + margin_samples) / float(TARGET_SR)
            observed_position = rough_position + correction
            estimate = SliceEstimate(
                index, observed_position - slice_centers[index],
                correction, peak)
            estimates.append(estimate)
            result_info.update({
                "status": "valid",
                "reason": "candidate",
                "estimate": estimate,
            })
            slice_results.append(result_info)

        consensus = temporal_consensus(
            estimates,
            min_slices=self.min_temporal_slices,
            max_spread_sec=self.temporal_max_spread)
        diagnostic_fields = {
            "window_seconds": round(n / float(TARGET_SR), 3),
            "search_margin_ms": round(
                1000.0 * margin_samples / TARGET_SR, 3),
            "rms": round(live_rms, 6),
            "temporal_slices": self.temporal_slices,
            "valid_slices": consensus.valid_slices,
            "consensus_slices": consensus.consensus_slices,
            "required_consensus_slices": self.min_temporal_slices,
            "temporal_tolerance_ms": round(
                1000.0 * self.temporal_max_spread, 3),
            "slices": self._slice_diagnostics(slice_results),
        }
        if not consensus.accepted:
            self._clear_consecutive(generation, rejected=True)
            self._emit_diagnostic(
                track_name, "rejected", "temporal_consensus",
                **diagnostic_fields)
            return

        channels = sorted({
            getattr(estimate.peak, "channel", "raw")
            for estimate in consensus.estimates
        })

        correction = ((live_center + consensus.offset) - rough_center)
        diagnostic_fields.update({
            "candidate_correction_ms": round(1000.0 * correction, 3),
            "temporal_spread_ms": round(
                1000.0 * consensus.correction_spread, 3),
            "confidence": round(consensus.ratio, 3),
            "correlation_peak": round(consensus.strength, 4),
            "correlation_bands": consensus.bands,
            "correlation_channels": channels,
            "band_lag_spread_ms": round(
                1000.0 * consensus.band_lag_spread / TARGET_SR, 3),
            "consecutive_tolerance_ms": round(
                1000.0 * self.consecutive_max_delta, 3),
        })

        with self._lock:
            # A correlation started under an old/lost track must never update
            # or emit against a newer lock.
            if generation != self._generation:
                return
            (confirmed, consecutive_delta, reason,
             previous_offset) = self._confirm_consecutive(
                 live_center, consensus.offset)
            if not confirmed:
                diagnostic_fields["consecutive_delta_ms"] = (
                    None if consecutive_delta is None else
                    round(1000.0 * consecutive_delta, 3))
                diagnostic_status = ("pending" if reason in
                                     ("consecutive_warmup", "consecutive_gap")
                                     else "rejected")
            else:
                # Average the two agreeing affine offsets. This smooths their
                # remaining jitter without delaying another correlation cycle.
                observed_center = live_center + 0.5 * (
                    consensus.offset + previous_offset)
                self._clock.add_anchor(live_center, observed_center)
                self._rejected_cycles = 0
                song_pos = self._clock.position_at(capture_end)
                position_rate = self._clock.rate
                drift_ppm = self._clock.drift_ppm()
                anchor_count = self._clock.n_anchors()

        if not confirmed:
            if reason == "consecutive_disagreement":
                self._clear_consecutive(generation, rejected=True)
            self._emit_diagnostic(
                track_name, diagnostic_status, reason, **diagnostic_fields)
            return

        diagnostic_fields["consecutive_delta_ms"] = round(
            1000.0 * consecutive_delta, 3)
        self._emit_diagnostic(
            track_name, "accepted", "accepted", **diagnostic_fields)

        self._emit({
            "event": "precise_tracking",
            "track": self._pretty(track_name),
            "position": round(song_pos, 4),
            "confidence": round(consensus.ratio, 3),
            "correlation_peak": round(consensus.strength, 4),
            "correlation_bands": consensus.bands,
            "correlation_channels": channels,
            "band_lag_spread_ms": round(
                1000.0 * consensus.band_lag_spread / TARGET_SR, 3),
            "temporal_slices": consensus.consensus_slices,
            "temporal_spread_ms": round(
                1000.0 * consensus.correction_spread, 3),
            "consecutive_delta_ms": round(
                1000.0 * consecutive_delta, 3),
            "drift_ppm": round(drift_ppm, 2),
            "position_rate": round(position_rate, 9),
            "anchors": anchor_count,
        })
