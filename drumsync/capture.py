# Audio capture and fan-out.
#
# One source (live mic, shared-memory ring, or simulated file) produces
# mono float32 blocks at 11025 Hz, each stamped with a stream-clock time
# (seconds). The Fanout copies every block to the recognizer and position
# tracker queues.
#
# Stream clock:
#   live/ring mode -> time.monotonic() domain (t0 captured at stream start)
#   simulated mode -> song-file timeline starting at 0.0

import queue
import threading
import time

import numpy as np

from fingerprint_core.profile import AUDFPRINT_SAMPLERATE

TARGET_SR = AUDFPRINT_SAMPLERATE
BLOCK = 1024  # samples per fan-out block at TARGET_SR (~93 ms)


class Fanout(object):
    """Copy (stream_time, samples, audio_ms) blocks to every registered
    consumer queue. audio_ms is a CLOCK_MONOTONIC-ms capture timestamp for
    the block (the ring's own clock in ring mode; monotonic ms otherwise).
    Slow consumers lose oldest blocks rather than stalling the capture."""

    def __init__(self):
        self._consumers = []
        self._lock = threading.Lock()

    def add_consumer(self, name, maxblocks=256):
        q = queue.Queue(maxsize=maxblocks)
        with self._lock:
            self._consumers.append((name, q))
        return q

    def push(self, t_stream, samples, t_audio):
        item = (t_stream, samples, t_audio)
        with self._lock:
            consumers = list(self._consumers)
        for _name, q in consumers:
            try:
                q.put_nowait(item)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(item)
                except queue.Full:
                    pass


class _TimedBlockAssembler(object):
    """Assemble arbitrary chunks into BLOCKs with per-block end times.

    Source callbacks/polls describe the physical capture interval occupied by
    each chunk. Keeping a timestamp beside each pending sample means two
    blocks drained from one callback no longer receive the same timestamp.
    The DSP stream clock intentionally remains nominal/sample-counted; clock
    drift is estimated downstream against the reference waveform.
    """

    def __init__(self, fanout):
        self.fanout = fanout
        self.pending = np.zeros(0, np.float32)
        self.pending_end_times = np.zeros(0, np.float64)
        self.stream_t0 = None
        self.nsamples = 0
        self.last_audio_ms = None

    def feed(self, samples, capture_start, capture_duration):
        samples = np.asarray(samples, np.float32).ravel()
        if not len(samples):
            return
        capture_start = float(capture_start)
        capture_duration = float(capture_duration)
        if self.stream_t0 is None:
            self.stream_t0 = capture_start

        # Output samples span the same physical interval as the input chunk,
        # even when a nominal-rate resampler changed the sample count.
        end_times = capture_start + (
            np.arange(1, len(samples) + 1, dtype=np.float64) *
            capture_duration / float(len(samples)))
        self.pending = np.concatenate([self.pending, samples])
        self.pending_end_times = np.concatenate(
            [self.pending_end_times, end_times])

        while len(self.pending) >= BLOCK:
            block = self.pending[:BLOCK]
            block_end = float(self.pending_end_times[BLOCK - 1])
            self.pending = self.pending[BLOCK:]
            self.pending_end_times = self.pending_end_times[BLOCK:]
            t_stream = (self.stream_t0 +
                        self.nsamples / float(TARGET_SR))
            self.nsamples += BLOCK
            self.last_audio_ms = int(round(block_end * 1000.0))
            self.fanout.push(t_stream, block, self.last_audio_ms)


def _ring_capture_interval(frame_count, write_head_ms, samplerate):
    """Physical interval occupied by the newest `frame_count` ring frames."""
    duration = int(frame_count) / float(samplerate)
    return float(write_head_ms) / 1000.0 - duration, duration


class _Decimator(object):
    """Streaming FIR low-pass + decimate-by-N with state carried across
    blocks, for devices that will not open at 11025 Hz natively."""

    def __init__(self, factor, in_sr):
        from scipy.signal import firwin, lfilter_zi
        self.factor = factor
        self.taps = firwin(96, 0.8 * (TARGET_SR / 2.0), fs=in_sr)
        self.zi = lfilter_zi(self.taps, 1.0) * 0.0
        self.phase = 0

    def feed(self, x):
        from scipy.signal import lfilter
        y, self.zi = lfilter(self.taps, 1.0, x, zi=self.zi)
        idx = np.arange(self.phase, len(y), self.factor)
        out = y[idx] if len(idx) else np.zeros(0, np.float32)
        self.phase = (self.phase - len(y)) % self.factor
        return out.astype(np.float32)


class LiveSource(object):
    """Capture from a real input device via sounddevice/PortAudio."""

    def __init__(self, fanout, device=None):
        self.fanout = fanout
        self.device = device
        self._assembler = _TimedBlockAssembler(fanout)
        self._decim = None
        self._stream = None
        self._pa_to_monotonic = None
        # Read by the service thread when --diagnose-audio is enabled.  Keep
        # the PortAudio callback non-blocking: it only updates these scalar
        # snapshots and never prints or publishes JSON itself.
        self.input_device = None
        self.input_samplerate = None
        self.received_samples = 0
        self.last_rms = 0.0
        self.last_peak = 0.0
        self.last_status = ""
        self.last_audio_ms = None

    def start(self):
        import sounddevice as sd
        try:
            self._stream = sd.InputStream(
                samplerate=TARGET_SR, channels=1, dtype='float32',
                blocksize=2048, device=self.device, callback=self._cb_native)
            self._stream.start()
            self._set_stream_info(sd, TARGET_SR)
            print("capture: device %r opened natively at %d Hz" %
                  (self.input_device, TARGET_SR))
        except Exception as native_error:
            # InputStream construction can succeed even when start() fails.
            # Release that partially-open stream before trying the fallback.
            if self._stream is not None:
                self._stream.close()
                self._stream = None
            in_sr = 44100
            self._decim = _Decimator(4, in_sr)
            try:
                self._stream = sd.InputStream(
                    samplerate=in_sr, channels=1, dtype='float32',
                    blocksize=4096, device=self.device,
                    callback=self._cb_decim)
                self._stream.start()
            except Exception as fallback_error:
                raise RuntimeError(
                    "cannot open input device %r at %d Hz (%s); fallback at "
                    "%d Hz also failed (%s)" %
                    (self.device, TARGET_SR, native_error, in_sr,
                     fallback_error)) from fallback_error
            self._set_stream_info(sd, in_sr)
            print("capture: device %r opened at 44100 Hz, decimating to %d Hz"
                  % (self.input_device, TARGET_SR))

    def _set_stream_info(self, sd, samplerate):
        """Record the concrete device selected by PortAudio for diagnostics."""
        try:
            info = sd.query_devices(self._stream.device, "input")
            self.input_device = info["name"]
        except Exception:
            # Device-name lookup is diagnostic only; never turn a working
            # stream into a failed startup because PortAudio cannot name it.
            self.input_device = str(self._stream.device)
        self.input_samplerate = samplerate

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()

    @staticmethod
    def _time_value(time_info, name):
        try:
            return float(getattr(time_info, name))
        except (AttributeError, TypeError, ValueError):
            try:
                return float(time_info[name])
            except (KeyError, TypeError, ValueError):
                return None

    def _capture_interval(self, time_info, frames, samplerate):
        """Map PortAudio's ADC clock onto CLOCK_MONOTONIC seconds."""
        now = time.monotonic()
        current = self._time_value(time_info, "currentTime")
        adc_start = self._time_value(time_info, "inputBufferAdcTime")
        if (current is not None and adc_start is not None and current > 0 and
                adc_start > 0):
            observed_offset = now - current
            # Python enters the callback shortly after PortAudio sampled
            # currentTime. The smallest observed offset best approximates the
            # actual epoch conversion without callback scheduling delay.
            if (self._pa_to_monotonic is None or
                    observed_offset < self._pa_to_monotonic):
                self._pa_to_monotonic = observed_offset
            capture_start = adc_start + self._pa_to_monotonic
        else:
            # Some host APIs do not expose ADC timestamps. Callback time minus
            # the buffer duration is the best available block-start estimate.
            capture_start = now - frames / float(samplerate)
        return capture_start, frames / float(samplerate)

    def _emit(self, samples, capture_start, capture_duration):
        if len(samples):
            self.received_samples += len(samples)
            self.last_rms = float(np.sqrt(np.mean(samples ** 2)))
            self.last_peak = float(np.max(np.abs(samples)))
        self._assembler.feed(samples, capture_start, capture_duration)
        self.last_audio_ms = self._assembler.last_audio_ms

    def _cb_native(self, indata, frames, time_info, status):
        if status:
            self.last_status = str(status)
        start, duration = self._capture_interval(
            time_info, frames, TARGET_SR)
        self._emit(indata[:, 0].copy(), start, duration)

    def _cb_decim(self, indata, frames, time_info, status):
        if status:
            self.last_status = str(status)
        start, duration = self._capture_interval(time_info, frames, 44100)
        self._emit(self._decim.feed(indata[:, 0]), start, duration)

    def diagnostics(self):
        return {
            "device": self.input_device,
            "input_samplerate": self.input_samplerate,
            "received_seconds": round(
                self.received_samples / float(TARGET_SR), 2),
            "rms": round(self.last_rms, 6),
            "peak": round(self.last_peak, 6),
            "status": self.last_status or None,
        }


class RingSource(object):
    """Read from the C++ application's shared-memory audio ring buffer.
    Resamples from the ring's native rate to TARGET_SR and pushes blocks
    through the fanout, same contract as LiveSource."""

    def __init__(self, fanout, path=None):
        from .audio_ring import AudioRing, DEFAULT_PATH
        self.fanout = fanout
        self.ring = AudioRing(path or DEFAULT_PATH)
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._last_w, _ = self.ring.state()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="ring-source")
        self._thread.start()
        print("capture: reading from shared-memory ring at %d Hz, "
              "resampling to %d Hz" % (self.ring.sample_rate, TARGET_SR))

    def stop(self):
        self._stop.set()

    def _run(self):
        from math import gcd
        from scipy.signal import resample_poly

        in_sr = self.ring.sample_rate
        need_resample = (in_sr != TARGET_SR)
        if need_resample:
            g = gcd(in_sr, TARGET_SR)
            up, down = TARGET_SR // g, in_sr // g

        cap = self.ring.capacity
        ring_buf = self.ring._ring
        assembler = _TimedBlockAssembler(self.fanout)

        while not self._stop.is_set():
            w, t_ms = self.ring.state()
            new = w - self._last_w
            if new <= 0:
                time.sleep(0.01)
                continue
            new = min(new, cap // 2)
            self._last_w = w

            end = w % cap
            start = (w - new) % cap
            if start < end:
                chunk = ring_buf[start:end].copy()
            else:
                chunk = np.concatenate(
                    [ring_buf[start:], ring_buf[:end]]).copy()
            if chunk.ndim > 1:
                chunk = chunk[:, 0]

            if need_resample:
                chunk = resample_poly(chunk, up, down).astype(np.float32)

            # The ring timestamp belongs to write head `w`. Work backwards by
            # the number of native frames copied, then let the assembler give
            # every emitted block its own end timestamp.
            capture_start, capture_duration = _ring_capture_interval(
                new, t_ms, in_sr)
            assembler.feed(chunk, capture_start, capture_duration)


class SimulatedSource(object):
    """Feed an audio file through the fan-out as if it were live capture.
    speed > 1 delivers faster than real time; stream timestamps still
    follow the file's own timeline, so downstream logic is unchanged."""

    def __init__(self, fanout, filename, speed=1.0):
        self.fanout = fanout
        self.filename = filename
        self.speed = speed
        self._thread = None
        self.done = threading.Event()

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self.done.set()

    def _run(self):
        import audio_read
        d, sr = audio_read.audio_read(self.filename, sr=TARGET_SR, channels=1)
        d = np.asarray(d, np.float32)
        print("simulate: %s (%.1f s) at %gx" %
              (self.filename, len(d) / float(TARGET_SR), self.speed))
        block_dur = BLOCK / float(TARGET_SR)
        next_wall = time.monotonic()
        for start in range(0, len(d) - BLOCK, BLOCK):
            if self.done.is_set():
                return
            self.fanout.push(start / float(TARGET_SR), d[start:start + BLOCK],
                             int(time.monotonic() * 1000))
            next_wall += block_dur / self.speed
            delay = next_wall - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        self.done.set()
        print("simulate: end of file")
