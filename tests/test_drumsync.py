import io
import json
import queue
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from drumsync.capture import (BLOCK, TARGET_SR, Fanout, LiveSource,
                              _StreamingResampler, _TimedBlockAssembler,
                              _ring_capture_interval)
from drumsync.filtering import (FINGERPRINT_FILTER_PROFILE,
                                DrumRobustAnalyzer, harmonic_emphasis)
from drumsync.position import (ClockDriftEstimator, PositionTracker,
                               MultibandPeak, SliceEstimate,
                               dual_channel_gcc_phat_metrics,
                               gcc_phat_metrics,
                               multiband_gcc_phat_metrics,
                               temporal_consensus)
from drumsync.recognize import (Recognizer, SkewEstimator,
                                distinct_runner_up_count, load_hash_table)
from drumsync.pathmap import PathRemap, infer_strip, resolved_count
from drumsync.service import (DrumSyncService, RecognitionSession,
                              _argument_parser)


class RecordingFanout(object):
    def __init__(self):
        self.items = []

    def push(self, *item):
        self.items.append(item)


class PathMapTests(unittest.TestCase):
    names = [
        r"D:\fingerprints\library\Artist\Album\One.afpt",
        r"D:\fingerprints\library\Artist\Album\Two.afpt",
    ]

    def test_partial_audio_infers_strip_even_when_first_track_is_missing(self):
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "Artist" / "Album" / "Two.flac"
            audio.parent.mkdir(parents=True)
            audio.touch()

            strip = infer_strip(root, self.names)

            self.assertEqual(2, strip)
            remap = PathRemap(root=root, strip=strip)
            self.assertEqual(1, resolved_count(remap, self.names))
            self.assertEqual(str(audio), remap.resolve(self.names[1]))

    def test_no_matching_audio_has_no_strip(self):
        with tempfile.TemporaryDirectory() as root:
            unrelated = Path(root) / "Other" / "Unrelated.flac"
            unrelated.parent.mkdir(parents=True)
            unrelated.touch()

            self.assertIsNone(infer_strip(root, self.names))


class CaptureTimingTests(unittest.TestCase):
    def test_assembler_stamps_each_block_at_its_own_end(self):
        fanout = RecordingFanout()
        assembler = _TimedBlockAssembler(fanout)
        duration = 2 * BLOCK / float(TARGET_SR)
        assembler.feed(np.zeros(2 * BLOCK, np.float32), 100.0, duration)

        self.assertEqual(2, len(fanout.items))
        first_t, _, first_ms = fanout.items[0]
        second_t, _, second_ms = fanout.items[1]
        self.assertAlmostEqual(100.0, first_t, places=7)
        self.assertAlmostEqual(100.0 + BLOCK / float(TARGET_SR),
                               second_t, places=7)
        self.assertAlmostEqual(1000.0 * BLOCK / TARGET_SR,
                               second_ms - first_ms, places=5)

    def test_streaming_resampler_matches_one_shot_across_chunk_boundaries(self):
        from scipy.signal import resample_poly

        rng = np.random.default_rng(31)
        source = rng.normal(size=48000).astype(np.float32)
        resampler = _StreamingResampler(48000, TARGET_SR)
        chunks = []
        indices = []
        cursor = 0
        sizes = (137, 480, 911, 53, 2048)
        for index in range(1000):
            if cursor >= len(source):
                break
            size = sizes[index % len(sizes)]
            output, output_indices = resampler.feed(
                source[cursor:cursor + size])
            chunks.append(output)
            indices.append(output_indices)
            cursor += size

        streamed = np.concatenate(chunks)
        streamed_indices = np.concatenate(indices)
        expected = resample_poly(source, 147, 640)
        self.assertTrue(np.array_equal(
            streamed_indices, np.arange(len(streamed))))
        self.assertLess(len(expected) - len(streamed), 12)
        np.testing.assert_allclose(
            streamed, expected[:len(streamed)], atol=2e-6, rtol=2e-6)

    def test_portaudio_clock_mapping_ignores_callback_jitter(self):
        source = LiveSource(RecordingFanout())
        first = {"currentTime": 10.0, "inputBufferAdcTime": 9.8}
        second = {"currentTime": 11.0, "inputBufferAdcTime": 10.8}
        with mock.patch("drumsync.capture.time.monotonic",
                        side_effect=[100.0, 101.025]):
            start1, _ = source._capture_interval(first, 1024, TARGET_SR)
            start2, _ = source._capture_interval(second, 1024, TARGET_SR)
        self.assertAlmostEqual(99.8, start1)
        self.assertAlmostEqual(100.8, start2)

    def test_ring_interval_ends_at_writer_timestamp(self):
        start, duration = _ring_capture_interval(4800, 200000, 48000)
        self.assertAlmostEqual(0.1, duration)
        self.assertAlmostEqual(199.9, start)
        self.assertAlmostEqual(200.0, start + duration)


class ServiceLifecycleTests(unittest.TestCase):
    @staticmethod
    def _args():
        return _argument_parser().parse_args(
            ["--dbase", "test.pklz", "--ring"])

    def test_session_stops_and_joins_source_before_consumers(self):
        calls = []

        class FakeRecognizer:
            def __init__(self, *args, **kwargs):
                self.ht = kwargs["ht"]
                self.cache = kwargs["hashdict_cache"]

            def start(self):
                calls.append("recognizer-start")

            def stop(self):
                calls.append("recognizer-stop")

            def join(self):
                calls.append("recognizer-join")

        class FakeTracker:
            def __init__(self, *args, **kwargs):
                pass

            def start(self):
                calls.append("tracker-start")

            def stop(self):
                calls.append("tracker-stop")

            def join(self):
                calls.append("tracker-join")

            def join_background(self):
                calls.append("tracker-background-join")

        class FakeSource:
            def start(self):
                calls.append("source-start")

            def stop(self):
                calls.append("source-stop")

            def join(self):
                calls.append("source-join")

            def close(self):
                calls.append("source-close")

        table = object()
        cache = {}
        with mock.patch("drumsync.service.Recognizer", FakeRecognizer), \
                mock.patch("drumsync.service.PositionTracker", FakeTracker):
            session = RecognitionSession(
                7, self._args(), table, cache, PathRemap(),
                source_factory=lambda args, fanout: FakeSource())
            session.start()
            calls.clear()
            session.stop()

        self.assertIs(table, session.recognizer.ht)
        self.assertIs(cache, session.recognizer.cache)
        self.assertEqual([
            "source-stop", "source-join",
            "recognizer-stop", "tracker-stop",
            "recognizer-join", "tracker-join",
            "tracker-background-join", "source-close",
        ], calls)

    def test_process_reuses_database_but_recreates_every_session_object(self):
        events = []
        table = SimpleNamespace(names=[])
        made = []

        class FakeSession:
            def __init__(self, session_id, args, ht, cache, remap, **kwargs):
                self.session_id = session_id
                self.ht = ht
                self.cache = cache
                self.started = False
                self.stopped = False
                made.append(self)

            def start(self):
                self.started = True

            def stop(self):
                self.stopped = True

        commands = io.StringIO(
            '{"command":"start","session":1}\n'
            '{"command":"pause","session":1}\n'
            '{"command":"start","session":2}\n'
            '{"command":"shutdown"}\n')
        with mock.patch("drumsync.service.load_hash_table",
                        return_value=table) as load, mock.patch(
                            "drumsync.service.RecognitionSession",
                            FakeSession):
            service = DrumSyncService(self._args(), event_publish=events.append)
            result = service.run(commands)

        self.assertEqual(0, result)
        load.assert_called_once_with("test.pklz")
        self.assertEqual([
            {"event": "ready"},
            {"event": "started", "session": 1},
            {"event": "paused", "session": 1},
            {"event": "started", "session": 2},
        ], events)
        self.assertEqual(2, len(made))
        self.assertIsNot(made[0], made[1])
        self.assertTrue(made[0].stopped)
        self.assertTrue(made[1].stopped)
        self.assertIs(table, made[0].ht)
        self.assertIs(table, made[1].ht)
        self.assertIs(made[0].cache, made[1].cache)

    def test_invalid_commands_do_not_end_the_control_loop(self):
        events = []
        table = SimpleNamespace(names=[])
        service = DrumSyncService(
            self._args(), event_publish=events.append, database=table)

        self.assertTrue(service.handle_line("not json"))
        self.assertTrue(service.handle_line('{"command":"start"}'))
        self.assertTrue(service.handle_line('{"command":"wat"}'))
        self.assertFalse(service.handle_line('{"command":"shutdown"}'))

        self.assertEqual(["error", "error", "error"],
                         [event["event"] for event in events])

    def test_database_loader_keeps_upstream_text_off_stdout(self):
        table = SimpleNamespace(
            params={"filter_profile": FINGERPRINT_FILTER_PROFILE},
            names=["one"], counts=np.array([3]))

        def noisy_loader(path):
            print("upstream load message")
            return table

        stdout = io.StringIO()
        with mock.patch("drumsync.recognize.hash_table.HashTable",
                        side_effect=noisy_loader), mock.patch(
                            "sys.stdout", stdout):
            loaded = load_hash_table("test.pklz")

        self.assertIs(table, loaded)
        self.assertEqual("", stdout.getvalue())


class MatchingTests(unittest.TestCase):
    def test_runner_up_is_a_different_track(self):
        results = np.asarray([
            [4, 40, 100, 0, 0, 0, 0],
            [4, 37, 500, 0, 0, 0, 0],
            [2, 11, 200, 0, 0, 0, 0],
        ], np.int32)
        self.assertEqual(11, distinct_runner_up_count(results))

    def test_lock_is_reported_when_precise_reference_cannot_load(self):
        events = []
        tracker = mock.Mock()
        tracker.set_lock.return_value = False
        recognizer = object.__new__(Recognizer)
        recognizer.ht = SimpleNamespace(names=[
            r"D:\fingerprints\library\Artist\Album\Song.afpt"
        ])
        recognizer._track_hashdict = lambda tid: {1: np.array([10])}
        recognizer.remap = PathRemap(root="/library", strip=2)
        recognizer.tracker = tracker
        recognizer.skew = SkewEstimator(380.0)
        recognizer.last_audio_ms = 123456
        recognizer.publish = events.append

        recognizer._lock(0, 20, 10.0, 30.0, 100, 200)

        self.assertEqual(1, len(events))
        self.assertEqual("locked", events[0]["event"])
        self.assertFalse(events[0]["precise_tracking_available"])
        self.assertEqual(123456, events[0]["audio_ms"])
        self.assertEqual("locked", recognizer.state)
        self.assertAlmostEqual(
            123.456, tracker.set_lock.call_args.kwargs["capture_time"])

    def test_gcc_peak_has_correct_fractional_lag_and_separation(self):
        rng = np.random.default_rng(8)
        n, margin, start = 4096, 512, 700
        ref = rng.normal(size=n + 2 * margin).astype(np.float32)
        sig = ref[start:start + n]
        peak = gcc_phat_metrics(sig, ref, -2 * margin, 0,
                                exclusion_samples=20, edge_samples=5)
        self.assertAlmostEqual(-start, peak.lag, delta=0.01)
        self.assertGreater(peak.strength, 0.7)
        self.assertGreater(peak.ratio, 10.0)
        self.assertFalse(peak.at_edge)

        noise = rng.normal(size=n).astype(np.float32)
        noise_peak = gcc_phat_metrics(noise, ref, -2 * margin, 0,
                                      exclusion_samples=20, edge_samples=5)
        self.assertLess(noise_peak.ratio, 1.35)

    def test_multiband_gcc_ignores_one_contaminated_band(self):
        rng = np.random.default_rng(22)
        n, margin = 8192, 1400
        correct_start, contaminant_start = 1800, 400
        ref = rng.normal(size=n + 2 * margin).astype(np.float32)

        # Add a much louder, wrongly aligned low-frequency copy. It makes the
        # low band vote for the robot-contaminated lag while the other three
        # bands still describe the actual song position.
        contaminant = ref[contaminant_start:contaminant_start + n]
        spectrum = np.fft.rfft(contaminant)
        frequencies = np.fft.rfftfreq(n, 1.0 / TARGET_SR)
        spectrum[(frequencies < 90.0) | (frequencies > 500.0)] = 0.0
        contaminant = np.fft.irfft(spectrum, n).astype(np.float32)
        live = (ref[correct_start:correct_start + n] +
                8.0 * contaminant)

        peak = multiband_gcc_phat_metrics(
            live, ref, -2 * margin, 0,
            exclusion_samples=60, edge_samples=5)

        self.assertFalse(peak.at_edge)
        self.assertGreaterEqual(peak.bands, 3)
        self.assertAlmostEqual(-correct_start, peak.lag, delta=0.1)

    def test_dual_channel_gcc_uses_agreeing_raw_and_harmonic_estimates(self):
        rng = np.random.default_rng(23)
        n, margin, start = 4096, 700, 900
        ref = rng.normal(size=n + 2 * margin).astype(np.float32)
        live = ref[start:start + n]

        peak = dual_channel_gcc_phat_metrics(
            live, ref, live, ref, -2 * margin, 0,
            exclusion_samples=40, edge_samples=5)

        self.assertFalse(peak.at_edge)
        self.assertEqual("raw+harmonic", peak.channel)
        self.assertAlmostEqual(-start, peak.lag, delta=0.1)

    def test_dual_channel_gcc_rejects_similarly_strong_disagreement(self):
        raw = MultibandPeak(-200.0, 0.2, 2.4, False, 3, 2.0)
        harmonic = MultibandPeak(-500.0, 0.2, 2.2, False, 3, 2.0)
        empty = np.zeros(1000, np.float32)
        with mock.patch(
                "drumsync.position.multiband_gcc_phat_metrics",
                side_effect=[raw, harmonic]):
            peak = dual_channel_gcc_phat_metrics(
                empty, empty, empty, empty, -600, 0)

        self.assertTrue(peak.at_edge)
        self.assertEqual("none", peak.channel)

    def test_temporal_consensus_accepts_two_nearby_slices(self):
        peak = MultibandPeak(-100.0, 0.2, 3.0, False, 3, 2.0)
        estimates = [
            SliceEstimate(0, -10.000, -0.040, peak),
            SliceEstimate(1, -9.994, -0.034, peak),
            SliceEstimate(2, -9.910, 0.050, peak),
        ]

        result = temporal_consensus(estimates)

        self.assertTrue(result.accepted)
        self.assertEqual(3, result.valid_slices)
        self.assertEqual(2, result.consensus_slices)
        self.assertAlmostEqual(-9.997, result.offset, places=6)
        self.assertAlmostEqual(0.006, result.correction_spread, places=6)


class FilteringTests(unittest.TestCase):
    def test_queries_follow_database_filter_profile(self):
        for params, expected in [
            ({}, "none"),
            ({"filter_profile": "none"}, "none"),
            ({"filter_profile": "harmonic-v1"}, "harmonic-v1"),
        ]:
            with self.subTest(params=params):
                table = SimpleNamespace(params=params, hashbits=4, maxtimebits=8)
                rec = Recognizer(None, None, None, ht=table)
                self.assertEqual(rec.analyzer.filter_profile, expected)
        table = SimpleNamespace(params={"filter_profile": "unknown"})
        with self.assertRaisesRegex(ValueError, "filter profile"):
            Recognizer(None, None, None, ht=table)

    def test_harmonic_profile_preserves_tone_and_attenuates_strikes(self):
        seconds = 2.0
        count = int(seconds * TARGET_SR)
        timeline = np.arange(count) / float(TARGET_SR)
        tone = np.sin(2.0 * np.pi * 440.0 * timeline).astype(np.float32)
        strikes = np.zeros(count, np.float32)
        strikes[::TARGET_SR // 4] = 1.0

        filtered_tone = harmonic_emphasis(tone, TARGET_SR)
        filtered_strikes = harmonic_emphasis(strikes, TARGET_SR)
        tone_retained = np.linalg.norm(filtered_tone) / np.linalg.norm(tone)
        strikes_retained = (np.linalg.norm(filtered_strikes) /
                            np.linalg.norm(strikes))

        self.assertGreater(tone_retained, 0.9)
        self.assertLess(strikes_retained, 0.5)

    def test_builder_analyzer_exposes_versioned_filter_profile(self):
        analyzer = DrumRobustAnalyzer(density=70.0)
        self.assertEqual(FINGERPRINT_FILTER_PROFILE,
                         analyzer.filter_profile)


class DriftTests(unittest.TestCase):
    def test_robust_drift_fit_converges_and_rejects_outlier(self):
        rng = np.random.default_rng(12)
        clock = ClockDriftEstimator()
        clock.reset(offset=-3.0)
        rate = 1.0006
        for t in np.arange(0.0, 61.0, 0.5):
            position = rate * t - 3.0 + rng.normal(0.0, 0.0007)
            if t == 30.0:
                position += 0.08
            clock.add_anchor(t, position)

        self.assertAlmostEqual(600.0, clock.drift_ppm(), delta=50.0)
        self.assertAlmostEqual(rate * 75.0 - 3.0,
                               clock.position_at(75.0), delta=0.005)

    def test_drift_is_bounded(self):
        clock = ClockDriftEstimator(max_drift_ppm=2000)
        clock.reset(offset=0.0)
        for t in np.arange(0.0, 31.0):
            clock.add_anchor(t, 1.02 * t)
        self.assertLessEqual(clock.drift_ppm(), 2000.0001)

    def test_fingerprint_skew_estimator_uses_drift_model(self):
        skew = SkewEstimator(wrap_period_sec=380.0, history=20)
        for t in np.arange(0.0, 31.0, 2.0):
            skew.add_anchor(t, 1.0005 * t + 4.0)
        self.assertAlmostEqual(500.0, (skew.rate() - 1.0) * 1e6,
                               delta=75.0)
        self.assertAlmostEqual(1.0005 * 40.0 + 4.0,
                               skew.position_at(40.0), delta=0.005)

    def test_position_tracker_accepts_strong_peak(self):
        rng = np.random.default_rng(19)
        ref = rng.normal(size=30 * TARGET_SR).astype(np.float32)
        live = ref[10 * TARGET_SR:11 * TARGET_SR].copy()
        events = []
        tracker = PositionTracker(queue.Queue(), events.append)
        tracker._ref_audio = ref
        tracker._ref_name = "test.wav"
        # The nominal DSP stream [1000,1001] and physical capture interval
        # [500,501] both contain reference [10,11]. The precise clock is keyed
        # to the physical interval and its coarse prior is deliberately 50 ms
        # late so correlation has something to correct.
        tracker._clock.reset(offset=-489.95, at_time=500.0)
        tracker._buf = live
        tracker._buf_t0 = 1000.0
        tracker.last_audio_ms = 501000
        tracker._correlate(1001.0)

        self.assertEqual("precise_diagnostic", events[0]["event"])
        self.assertEqual("pending", events[0]["status"])
        self.assertEqual("consecutive_warmup", events[0]["reason"])
        self.assertEqual(3, events[0]["consensus_slices"])

        # The next half-second window proposes the same affine offset, so it
        # confirms the pending candidate and is allowed to move the clock.
        tracker._buf = ref[int(10.5 * TARGET_SR):int(11.5 * TARGET_SR)].copy()
        tracker._buf_t0 = 1000.5
        tracker.last_audio_ms = 501500
        tracker._correlate(1001.5)

        diagnostics = [event for event in events
                       if event["event"] == "precise_diagnostic"]
        tracking = [event for event in events
                    if event["event"] == "precise_tracking"]
        self.assertEqual("accepted", diagnostics[-1]["status"])
        self.assertLess(diagnostics[-1]["consecutive_delta_ms"], 1.0)
        self.assertEqual(1, len(tracking))
        self.assertAlmostEqual(11.5, tracking[0]["position"], delta=0.001)
        self.assertEqual(1, tracking[0]["anchors"])
        self.assertIn("position_rate", tracking[0])
        json.dumps(events)  # The service publishes these dictionaries directly.

    def test_precise_prior_is_translated_to_physical_capture_clock(self):
        clock_time, offset = PositionTracker._physical_prior(
            rough_offset=-990.0,
            stream_time=1000.0,
            capture_time=500.0)
        clock = ClockDriftEstimator()
        clock.reset(offset, at_time=clock_time)

        self.assertEqual(500.0, clock_time)
        self.assertAlmostEqual(10.0, clock.position_at(500.0))

    def test_precise_search_margin_narrows_and_rewidens(self):
        tracker = PositionTracker(queue.Queue(), lambda event: None)
        self.assertEqual(tracker.acquire_margin_samples,
                         tracker._margin_samples())
        tracker._clock.add_anchor(100.0, 10.0)
        self.assertEqual(tracker.track_margin_samples,
                         tracker._margin_samples())
        tracker._rejected_cycles = 1
        self.assertEqual(tracker.acquire_margin_samples,
                         tracker._margin_samples())

    def test_consecutive_confirmation_rejects_a_jump(self):
        tracker = PositionTracker(queue.Queue(), lambda event: None)
        first = tracker._confirm_consecutive(10.0, -2.000)
        matching = tracker._confirm_consecutive(10.5, -1.992)
        jump = tracker._confirm_consecutive(11.0, -1.950)

        self.assertEqual("consecutive_warmup", first[2])
        self.assertTrue(matching[0])
        self.assertEqual("consecutive_disagreement", jump[2])
        self.assertFalse(jump[0])

    def test_set_lock_reports_reference_load_success(self):
        tracker = PositionTracker(queue.Queue(), lambda event: None)
        reference = np.zeros(5 * TARGET_SR, np.float32)
        harmonic = np.ones_like(reference)
        with mock.patch("drumsync.position._load_reference",
                        return_value=reference), mock.patch(
                            "drumsync.position.harmonic_emphasis",
                            return_value=harmonic):
            loaded = tracker.set_lock("Artist/Album/Song.afpt", 3.0)
            tracker._harmonic_thread.join(timeout=1.0)

        self.assertTrue(loaded)
        self.assertIs(reference, tracker._ref_audio)
        self.assertIs(harmonic, tracker._ref_harmonic)

    def test_set_lock_reports_reference_load_failure_without_losing_lock(self):
        tracker = PositionTracker(queue.Queue(), lambda event: None)
        with mock.patch("drumsync.position._load_reference",
                        side_effect=OSError("missing")) as load:
            loaded = tracker.set_lock("Artist/Album/Song.afpt", 3.0)
            still_missing = tracker.set_lock("Artist/Album/Song.afpt", 3.1)

        self.assertFalse(loaded)
        self.assertFalse(still_missing)
        load.assert_called_once()
        self.assertIsNone(tracker._ref_audio)


if __name__ == "__main__":
    unittest.main()
