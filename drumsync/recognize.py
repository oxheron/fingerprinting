# Continuous song recognition against an in-memory audfprint database.
#
# State machine:
#   SEARCHING -> full match_hashes() against the whole database every
#                search_interval seconds of stream audio. On a strong
#                top hit, build that track's own hash dictionary straight
#                from the in-memory database and LOCK (no per-track .afpt
#                file needed).
#   LOCKED    -> every verify_interval seconds, fingerprint the recent
#                buffer and check it against ONLY the locked track's
#                hash dictionary at the expected offset (O(query hashes),
#                no database scan). Consistent -> refresh the skew anchor.
#                Repeated failures (song ended / changed / stopped)
#                -> back to SEARCHING.
#
# The SkewEstimator turns noisy per-verify anchors (stream_time,
# track_position) into one smoothed global skew value, with wraparound
# unwrapping for the hash table's 2^maxtimebits frame clock.

import collections
import contextlib
import os
import sys
import threading

import numpy as np

from fingerprint_core.audfprint_runtime import (
    hash_table,
    load_audfprint_match,
)
from fingerprint_core.filtering import (
    FINGERPRINT_FILTER_PROFILE,
    samples_to_hashes,
)
from fingerprint_core.profile import (
    AUDFPRINT_DENSITY,
    AUDFPRINT_FANOUT,
    AUDFPRINT_QUERY_SHIFTS,
)

from .capture import TARGET_SR  # noqa: E402
from .filtering import DrumRobustAnalyzer  # noqa: E402
from .pathmap import PathRemap  # noqa: E402
from .position import ClockDriftEstimator  # noqa: E402

HOP_DUR = 256.0 / TARGET_SR  # seconds per analysis frame (~23.2 ms)
audfprint_match = load_audfprint_match()


def _log(message):
    """Keep human diagnostics off the JSON-lines stdout protocol."""
    print(message, file=sys.stderr, flush=True)


def validate_hash_table(ht):
    """Reject a database built with an incompatible fingerprint profile."""
    stored_profile = ht.params.get("filter_profile")
    if stored_profile is None:
        _log("recognizer: WARNING: database has no filter-profile marker; "
             "compatibility cannot be verified")
    elif stored_profile != FINGERPRINT_FILTER_PROFILE:
        raise ValueError(
            "database filter profile %r does not match recognizer profile %r"
            % (stored_profile, FINGERPRINT_FILTER_PROFILE))


def load_hash_table(dbase):
    """Load and validate the process-owned audfprint table once."""
    _log("recognizer: loading database %s ..." % dbase)
    # Upstream audfprint reports load statistics with a plain print(). During
    # process startup no worker threads exist, so redirecting that call is safe
    # and keeps stdout a strict JSON-lines event stream.
    with contextlib.redirect_stdout(sys.stderr):
        ht = hash_table.HashTable(dbase)
    validate_hash_table(ht)
    _log("recognizer: %d tracks, %d hashes in memory" %
         (sum(name is not None for name in ht.names),
          int(np.sum(ht.counts))))
    return ht


def distinct_runner_up_count(results):
    """Return the best count belonging to a track other than the winner."""
    if len(results) == 0:
        return 0
    winner_id = int(results[0][0])
    for result in results[1:]:
        if int(result[0]) != winner_id:
            return int(result[1])
    return 0


def buffer2hashes(analyzer, samples, shifts=AUDFPRINT_QUERY_SHIFTS):
    """Fingerprint a raw mono float32 buffer at TARGET_SR.

    shifts > 1 analyzes the buffer at several sub-frame offsets and
    unions the hashes, mirroring what the audfprint CLI does for match
    queries (wavfile2peaks) - roughly `shifts`x more query hashes and
    substantially higher match counts against the database."""
    return samples_to_hashes(analyzer, samples, TARGET_SR, shifts=shifts)


class SkewEstimator(object):
    """Robust wrapped-position estimator with bounded sample-clock drift.

    Unwraps the hash-table time clock by continuity, then fits the same
    bounded affine stream->reference model used by precise following."""

    def __init__(self, wrap_period_sec, history=10):
        self.period = wrap_period_sec
        self.pairs = collections.deque(maxlen=history)
        self.wraps = 0
        self._last_unwrapped = None
        self.clock = ClockDriftEstimator(history=history)

    def reset(self):
        self.pairs.clear()
        self.wraps = 0
        self._last_unwrapped = None
        self.clock.reset()

    def add_anchor(self, t_stream, raw_pos):
        """raw_pos is the track position modulo the wrap period."""
        pos = raw_pos + self.wraps * self.period
        if self._last_unwrapped is not None:
            # If position appears to have jumped backwards by most of a
            # period, we crossed the wrap boundary.
            while pos < self._last_unwrapped - self.period / 2.0:
                self.wraps += 1
                pos += self.period
        self._last_unwrapped = pos
        self.pairs.append((t_stream, pos))
        self.clock.add_anchor(t_stream, pos)

    def offset(self, stream_time=None):
        if not self.pairs:
            return None
        if stream_time is None:
            stream_time = self.pairs[-1][0]
        return self.clock.effective_offset(stream_time)

    def position_at(self, t_stream):
        return self.clock.position_at(t_stream)

    def rate(self):
        return self.clock.rate

    def n_anchors(self):
        return len(self.pairs)


class Recognizer(threading.Thread):
    """Consume audio blocks from a fan-out queue; publish recognition
    state via the callback: cb(event_dict)."""

    def __init__(self, dbase, audio_queue, publish, tracker=None,
                 path_remap=None, search_window=20.0, search_interval=3.0,
                 verify_window=4.0, verify_interval=2.0,
                 lock_min_hashes=12, lock_min_margin=5,
                 follow_min_ratio=0.10, follow_min_hashes=5,
                 max_strikes=3, density=AUDFPRINT_DENSITY,
                 fanout=AUDFPRINT_FANOUT, ht=None, hashdict_cache=None):
        threading.Thread.__init__(self, daemon=True, name="recognizer")
        self.q = audio_queue
        self.publish = publish
        self.tracker = tracker
        self.remap = path_remap or PathRemap()
        self.search_window = search_window
        self.search_interval = search_interval
        self.verify_window = verify_window
        self.verify_interval = verify_interval
        self.lock_min_hashes = lock_min_hashes
        self.lock_min_margin = lock_min_margin
        self.follow_min_ratio = follow_min_ratio
        self.follow_min_hashes = follow_min_hashes
        self.max_strikes = max_strikes

        # A standalone Recognizer may still load a path for backwards
        # compatibility. The service injects its process-owned table so every
        # disposable session skips this expensive load.
        self.ht = load_hash_table(dbase) if ht is None else ht
        self.analyzer = DrumRobustAnalyzer(density=density)
        self.analyzer.maxpairsperpeak = fanout
        _log("recognizer: fingerprint filter profile %s" %
             self.analyzer.filter_profile)
        self.matcher = audfprint_match.Matcher()
        # Room/speaker capture introduces enough landmark timing jitter that
        # audfprint's narrow default (+/-1 frame) fragments a real match into
        # several weak adjacent modes.  Integrate +/-10 frames (~232 ms).
        self.matcher.window = 10
        # Matcher._approx_match_counts uses `<= threshcount` as its rejection
        # test, so 4 is the effective "at least 5 in the central bin" floor.
        self.matcher.threshcount = 4
        self.matcher.max_returns = 2

        self.wrap_frames = 1 << self.ht.maxtimebits
        self.hashmask = (1 << self.ht.hashbits) - 1
        self.skew = SkewEstimator(self.wrap_frames * HOP_DUR)
        # Per-track hash dicts contain no session state and may be shared by
        # every recognizer created around the same immutable hash table.
        self._hashdict_cache = (hashdict_cache if hashdict_cache is not None
                                else {})

        # Rolling audio buffer
        self._buf = np.zeros(0, np.float32)
        self._buf_t0 = None  # stream time of _buf[0]
        self._max_buf = int((self.search_window + 4.0) * TARGET_SR)
        self._next_action_t = None

        # Lock state
        self.state = "searching"
        self.track_id = None
        self.track_name = None
        self.track_hashdict = None
        self.strikes = 0
        self.last_audio_ms = None  # capture ts of the most recent block used
        self.stop_flag = threading.Event()

    # ------------------------------------------------------------------
    def _emit(self, event):
        """Publish an event, stamped with the capture timestamp of the last
        audio block consumed."""
        event["audio_ms"] = (None if self.last_audio_ms is None else
                             int(round(self.last_audio_ms)))
        self.publish(event)

    def run(self):
        while not self.stop_flag.is_set():
            try:
                t, block, t_audio = self.q.get(timeout=1.0)
            except Exception:
                continue
            self._ingest(t, block, t_audio)

    def stop(self):
        self.stop_flag.set()

    def _ingest(self, t, block, t_audio):
        self.last_audio_ms = t_audio
        if self._buf_t0 is None:
            self._buf_t0 = t
            self._next_action_t = t + self.search_window
        self._buf = np.concatenate([self._buf, block])
        if len(self._buf) > self._max_buf:
            drop = len(self._buf) - self._max_buf
            self._buf = self._buf[drop:]
            self._buf_t0 += drop / float(TARGET_SR)
        t_end = self._buf_t0 + len(self._buf) / float(TARGET_SR)
        if t_end >= self._next_action_t:
            if self.state == "searching":
                self._do_search(t_end)
                self._next_action_t = t_end + self.search_interval
            else:
                self._do_verify(t_end)
                self._next_action_t = t_end + self.verify_interval

    # ------------------------------------------------------------------
    def _window(self, dur):
        """Return (t_start, samples) for the trailing dur seconds."""
        n = min(int(dur * TARGET_SR), len(self._buf))
        samples = self._buf[len(self._buf) - n:]
        t_start = self._buf_t0 + (len(self._buf) - n) / float(TARGET_SR)
        return t_start, samples

    def _do_search(self, now):
        t_start, samples = self._window(self.search_window)
        if len(samples) < TARGET_SR * 2:
            return
        rms = float(np.sqrt(np.mean(samples ** 2)))
        peak = float(np.max(np.abs(samples)))
        if rms < 1e-4:
            self._emit({"event": "searching", "reason": "silence",
                        "query_hashes": 0, "rms": round(rms, 6),
                        "peak": round(peak, 6)})
            return  # silence; don't burn a search on it
        qhashes = buffer2hashes(self.analyzer, samples)
        if len(qhashes) < 10:
            self._emit({"event": "searching",
                        "reason": "insufficient_hashes",
                        "query_hashes": int(len(qhashes)),
                        "rms": round(rms, 6), "peak": round(peak, 6)})
            return
        results = self.matcher.match_hashes(self.ht, qhashes)
        top_count = 0 if len(results) == 0 else int(results[0][1])
        # audfprint can return several time alignments for one track. The
        # confidence margin must compare songs, not the winner's second-best
        # alignment, or a strong valid match can reject itself.
        runner_up = distinct_runner_up_count(results)
        # A modest absolute threshold works for room-recorded audio only when
        # the winner is also clearly separated from the runner-up. This lets
        # a real 14-vs-5 acoustic hit lock without accepting a crowded set of
        # chance 5/6-hash alignments.
        if (top_count < self.lock_min_hashes or
                top_count - runner_up < self.lock_min_margin):
            top_track = (None if len(results) == 0 else
                         self._pretty(self.ht.names[int(results[0][0])]))
            self._emit({"event": "searching",
                        "reason": "no_match",
                        "query_hashes": int(len(qhashes)),
                        "top_match_hashes": top_count,
                        "runner_up_hashes": runner_up,
                        "top_candidate": top_track,
                        "rms": round(rms, 6), "peak": round(peak, 6)})
            return
        tid = int(results[0][0])
        nmatch = int(results[0][1])
        skew_frames = int(results[0][2])
        self._lock(tid, nmatch, t_start, now, skew_frames, len(qhashes))

    def _track_hashdict(self, tid):
        """Build {hash -> np.array(times)} for one track directly from the
        in-memory database, so follow mode needs no per-track .afpt file.

        The hash table is an inverted index: table[hash] holds packed
        ((id + 1) << maxtimebits | time) entries. We scan it once for this
        track's id. Times come back wrapped to maxtimebits, which is exactly
        what _do_verify works in. Note this is a (near-complete) subset of
        the track's hashes: buckets are capped at `depth` entries at build
        time, so very hot buckets may have dropped a few -- fine for follow,
        which only needs a fraction of the query hashes to line up. Cached
        so re-locking a track is instant."""
        cached = self._hashdict_cache.get(tid)
        if cached is not None:
            return cached
        ht = self.ht
        maxtimemask = (1 << ht.maxtimebits) - 1
        rows, cols = np.nonzero((ht.table >> ht.maxtimebits) == (tid + 1))
        times = (ht.table[rows, cols] & maxtimemask).astype(np.int64)
        hd = {}
        for h, t in zip(rows.tolist(), times.tolist()):
            hd.setdefault(h, []).append(t)
        hd = {h: np.array(v, np.int64) for h, v in hd.items()}
        self._hashdict_cache[tid] = hd
        return hd

    def _lock(self, tid, nmatch, t_win_start, now, skew_frames, nquery):
        name = self.ht.names[tid]
        self.track_hashdict = self._track_hashdict(tid)
        if not self.track_hashdict:
            self._emit({"event": "error", "detail":
                        "no hashes in database for track %d" % tid})
            return
        self.track_id = tid
        self.track_name = name
        self.state = "locked"
        self.strikes = 0
        self.skew.reset()
        # Anchor: query frame 0 (at t_win_start) == track frame skew_frames.
        # The anchor stays at the window start (that's where the match aligns),
        # but the event reports position at the window END (`now`, the newest
        # audio) like tracking/precise_tracking, since the offset is constant.
        # Search offsets can legitimately be negative when the query window
        # begins just before the song.  Wrapping that signed result into the
        # hash table's ~380 s clock turns a small negative offset into a
        # position near 380 s (often beyond the end of the track).  Preserve
        # the signed first anchor; SkewEstimator handles genuine wraparound
        # later, by continuity.
        self.skew.add_anchor(t_win_start, skew_frames * HOP_DUR)
        # Load the waveform before announcing the lock so consumers know
        # whether precise tracking is possible before deciding to play along.
        # Failure does not invalidate recognition: the song and coarse
        # fingerprint position are still reported normally.
        precise_tracking_available = False
        if self.tracker is not None:
            capture_time = (None if self.last_audio_ms is None else
                            float(self.last_audio_ms) / 1000.0)
            precise_tracking_available = self.tracker.set_lock(
                name, self.skew.offset(now), rate=self.skew.rate(),
                at_time=now, capture_time=capture_time)

        self._emit({
            "event": "locked",
            "track_id": tid, "track": self._pretty(name),
            "audio": self.remap.resolve(name),
            "precise_tracking_available": precise_tracking_available,
            "match_hashes": nmatch, "query_hashes": nquery,
            "position": self.skew.position_at(now),
            "drift_ppm": round((self.skew.rate() - 1.0) * 1e6, 2),
        })

    def _do_verify(self, now):
        t_start, samples = self._window(self.verify_window)
        qhashes = buffer2hashes(self.analyzer, samples)
        expected_start = self.skew.position_at(t_start)
        ok = False
        if len(qhashes) >= 10 and expected_start is not None:
            # Expected track frame for query frame f in this window:
            #   track_pos(t_start) / HOP_DUR + f
            exp_base = expected_start / HOP_DUR
            deltas = []
            nhit = 0
            P = self.wrap_frames
            for f, h in qhashes:
                times = self.track_hashdict.get(int(h) & self.hashmask)
                if times is None:
                    continue
                expected = (exp_base + f) % P
                d = (times - expected + P / 2.0) % P - P / 2.0
                i = int(np.argmin(np.abs(d)))
                if abs(d[i]) <= 3:
                    nhit += 1
                    deltas.append(d[i])
            ratio = nhit / float(len(qhashes))
            if (ratio >= self.follow_min_ratio and
                    nhit >= self.follow_min_hashes):
                ok = True
                correction = float(np.median(deltas)) * HOP_DUR
                raw_pos = ((expected_start + correction) %
                           (self.wrap_frames * HOP_DUR))
                self.skew.add_anchor(t_start, raw_pos)
                self._emit({
                    "event": "tracking",
                    "track_id": self.track_id,
                    "track": self._pretty(self.track_name),
                    "position": self.skew.position_at(now),
                    "follow_ratio": round(ratio, 3),
                    "anchors": self.skew.n_anchors(),
                    "drift_ppm": round(
                        (self.skew.rate() - 1.0) * 1e6, 2),
                })
                if self.tracker is not None:
                    capture_time = (None if self.last_audio_ms is None else
                                    float(self.last_audio_ms) / 1000.0)
                    self.tracker.set_lock(self.track_name,
                                          self.skew.offset(now),
                                          rate=self.skew.rate(),
                                          at_time=now,
                                          capture_time=capture_time)
            else:
                # A room-recorded window often still has several hashes from
                # the locked track, but acoustic jitter puts them outside the
                # narrow expected-offset band. Reacquire evidence anywhere
                # within this one track to confirm identity. Do not use that
                # noisy global mode to move the scheduler anchor; GCC-PHAT
                # continues refining position independently.
                reacquired = self._track_hit_count(qhashes, tolerance=10)
                if reacquired >= self.follow_min_hashes:
                    ok = True
                    self._emit({
                        "event": "tracking",
                        "track_id": self.track_id,
                        "track": self._pretty(self.track_name),
                        "position": self.skew.position_at(now),
                        "follow_ratio": round(
                            reacquired / float(len(qhashes)), 4),
                        "follow_hashes": reacquired,
                        "reacquired": True,
                        "anchors": self.skew.n_anchors(),
                        "drift_ppm": round(
                            (self.skew.rate() - 1.0) * 1e6, 2),
                    })
        if not ok:
            self.strikes += 1
            self._emit({"event": "follow_miss",
                        "strikes": self.strikes,
                        "query_hashes": int(len(qhashes))})
            if self.strikes >= self.max_strikes:
                self._emit({"event": "lost",
                            "track": self._pretty(self.track_name)})
                self.state = "searching"
                self.track_id = None
                self.track_name = None
                self.track_hashdict = None
                self.skew.reset()
                if self.tracker is not None:
                    self.tracker.set_lost()
        else:
            self.strikes = 0

    def _track_hit_count(self, qhashes, tolerance=10):
        """Best time-consistent query-hash count anywhere in locked track.

        This is a track-local fallback used only after expected-offset follow
        fails. It can confirm that acoustic audio is still the same song
        without letting a noisy/repeated musical passage rewrite position.
        """
        P = self.wrap_frames
        deltas = []
        for f, h in qhashes:
            times = self.track_hashdict.get(int(h) & self.hashmask)
            if times is not None:
                deltas.extend(((times - int(f)) % P).tolist())
        if not deltas:
            return 0

        hist = np.bincount(np.asarray(deltas, np.int64), minlength=P)
        scores = np.zeros(P, np.int64)
        for shift in range(-tolerance, tolerance + 1):
            scores += np.roll(hist, shift)
        mode = int(np.argmax(scores))

        nhit = 0
        for f, h in qhashes:
            times = self.track_hashdict.get(int(h) & self.hashmask)
            if times is None:
                continue
            d = (times - int(f) - mode + P / 2.0) % P - P / 2.0
            if np.any(np.abs(d) <= tolerance):
                nhit += 1
        return nhit

    def _pretty(self, name):
        # Display name: the stored path's tail below the remap's inferred
        # strip point (the whole normalized path when nothing is stripped),
        # without the extension.
        parts = self.remap.relparts(name)
        base = "/".join(parts) if parts else name.replace("\\", "/")
        return os.path.splitext(base)[0]
