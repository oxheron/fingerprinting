# drumsync service: one process-owned fingerprint database, with disposable
# capture/recognition/tracking sessions controlled by JSON lines on stdin.

import argparse
import json
import queue
import sys
import threading
import time

from .capture import Fanout, LiveSource, RingSource, SimulatedSource
from .ffmpeg import configure_ffmpeg
from .pathmap import PathRemap, infer_strip, parse_exts, resolved_count
from .position import PositionTracker
from .recognize import Recognizer, load_hash_table


def publish(event):
    """Write exactly one machine-readable event to stdout."""
    print(json.dumps(event, separators=(",", ":")), flush=True)


def _log(message):
    print(message, file=sys.stderr, flush=True)


def _source_for_args(args, fanout):
    if args.simulate:
        return SimulatedSource(fanout, args.simulate, speed=args.speed)
    if args.ring:
        return RingSource(fanout, path=args.ring_path)
    device = args.device
    if device is not None and device.isdigit():
        device = int(device)
    return LiveSource(fanout, device=device)


class RecognitionSession(object):
    """All state that must be discarded at a pause boundary."""

    def __init__(self, session_id, args, ht, hashdict_cache, remap,
                 event_publish=publish, source_factory=_source_for_args):
        self.session_id = session_id
        self._stopped = False
        self._recognizer_started = False
        self._tracker_started = False
        self._source_start_attempted = False

        self.fanout = Fanout()
        rec_q = self.fanout.add_consumer("recognizer")
        pos_q = self.fanout.add_consumer("position")
        self.tracker = PositionTracker(
            pos_q, event_publish, path_remap=remap)
        self.recognizer = Recognizer(
            args.dbase, rec_q, event_publish, tracker=self.tracker,
            path_remap=remap, ht=ht, hashdict_cache=hashdict_cache)
        self.source = source_factory(args, self.fanout)

    def start(self):
        """Start consumers before capture so the first block cannot be lost."""
        try:
            self.recognizer.start()
            self._recognizer_started = True
            self.tracker.start()
            self._tracker_started = True
            self._source_start_attempted = True
            self.source.start()
        except Exception:
            self.stop()
            raise

    @staticmethod
    def _collect_error(errors, label, operation):
        try:
            operation()
        except Exception as error:
            errors.append("%s: %r" % (label, error))

    def stop(self):
        """Stop capture first, then stop and join both consumers completely."""
        if self._stopped:
            return
        errors = []

        # Once this returns, no callback/ring-reader can add another block.
        if self._source_start_attempted:
            self._collect_error(errors, "stop source", self.source.stop)
            join = getattr(self.source, "join", None)
            if join is not None:
                self._collect_error(errors, "join source", join)

        # Stop both consumers before waiting for either one, so their queue
        # timeout periods overlap rather than making pause unnecessarily slow.
        self._collect_error(errors, "stop recognizer", self.recognizer.stop)
        self._collect_error(errors, "stop position tracker", self.tracker.stop)
        if self._recognizer_started:
            self._collect_error(
                errors, "join recognizer", self.recognizer.join)
        if self._tracker_started:
            self._collect_error(
                errors, "join position tracker", self.tracker.join)
        self._collect_error(
            errors, "join position preprocessing",
            self.tracker.join_background)

        close = getattr(self.source, "close", None)
        if close is not None:
            self._collect_error(errors, "close source", close)

        if errors:
            raise RuntimeError("; ".join(errors))
        self._stopped = True

    @property
    def last_audio_ms(self):
        value = getattr(self.source, "last_audio_ms", None)
        return None if value is None else int(round(value))


class DrumSyncService(object):
    """Long-lived owner of the database and disposable active session."""

    def __init__(self, args, event_publish=publish, database=None,
                 source_factory=_source_for_args):
        self.args = args
        self.publish = event_publish
        self.source_factory = source_factory
        self.ffmpeg = None
        if args.audio_root:
            self.ffmpeg = configure_ffmpeg()
            _log("service: using ffmpeg at %s" % self.ffmpeg)
        self.ht = (load_hash_table(args.dbase)
                   if database is None else database)
        # This cache is derived solely from the immutable table, so it is safe
        # and useful to retain across otherwise-fresh recognizer sessions.
        self.hashdict_cache = {}
        self.remap = PathRemap(
            root=args.audio_root, exts=parse_exts(args.audio_ext))
        self.session = None
        self._next_audio_diagnostic = None
        self._initialize_path_remap()

    def _initialize_path_remap(self):
        # The DB/nearly-static filesystem mapping is process state, not
        # session state. Infer it once after the single database load.
        if not self.remap:
            return
        strip = infer_strip(self.remap.root, self.ht.names, self.remap.exts)
        if strip is None:
            raise ValueError(
                "no reference audio under %s maps to any track in the "
                "fingerprint database; add at least one matching audio file "
                "or check that --audio-root holds the correct library" %
                self.remap.root)
        self.remap.strip = strip
        available = resolved_count(self.remap, self.ht.names)
        total = sum(name is not None for name in self.ht.names)
        _log("service: stripping %d leading path component(s); reference "
             "audio available for %d/%d track(s)" %
             (strip, available, total))

    def _error(self, detail, session_id=None):
        event = {"event": "error", "audio_ms": None, "detail": detail}
        if session_id is not None:
            event["session"] = session_id
        self.publish(event)

    @staticmethod
    def _session_id(command):
        value = command.get("session")
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("command requires an integer session")
        return value

    def start_session(self, session_id):
        if self.session is not None:
            if self.session.session_id == session_id:
                # Make retransmission safe without resetting an active session.
                self.publish({"event": "started", "session": session_id})
            else:
                self._error(
                    "session %r is already active" %
                    self.session.session_id, session_id)
            return

        try:
            session = RecognitionSession(
                session_id, self.args, self.ht, self.hashdict_cache,
                self.remap, event_publish=self.publish,
                source_factory=self.source_factory)
            session.start()
        except Exception as error:
            self._error("cannot start session: %r" % error, session_id)
            return

        self.session = session
        self._next_audio_diagnostic = time.monotonic()
        self.publish({"event": "started", "session": session_id})

    def pause_session(self, session_id):
        session = self.session
        if session is None:
            # An idempotent acknowledgement lets the C++ side retry safely.
            self.publish({"event": "paused", "session": session_id})
            return
        if session.session_id != session_id:
            self._error(
                "cannot pause session %r while session %r is active" %
                (session_id, session.session_id), session_id)
            return

        try:
            session.stop()
        except Exception as error:
            self._error("cannot cleanly pause session: %r" % error,
                        session_id)
            return
        self.session = None
        self._next_audio_diagnostic = None
        self.publish({"event": "paused", "session": session_id})

    def shutdown(self):
        session = self.session
        self.session = None
        self._next_audio_diagnostic = None
        if session is not None:
            session.stop()

    def handle_line(self, line):
        """Handle one JSON command; return False only for shutdown."""
        try:
            command = json.loads(line)
        except (TypeError, ValueError) as error:
            self._error("invalid control JSON: %s" % error)
            return True
        if not isinstance(command, dict):
            self._error("control command must be a JSON object")
            return True

        name = command.get("command")
        if name == "shutdown":
            return False
        if name not in ("start", "pause"):
            self._error("unknown control command %r" % name)
            return True
        try:
            session_id = self._session_id(command)
        except ValueError as error:
            self._error(str(error))
            return True
        if name == "start":
            self.start_session(session_id)
        else:
            self.pause_session(session_id)
        return True

    def tick(self):
        session = self.session
        if (session is None or not self.args.diagnose_audio or
                not isinstance(session.source, LiveSource)):
            return
        now = time.monotonic()
        if now < self._next_audio_diagnostic:
            return
        event = {
            "event": "audio_level",
            "audio_ms": session.last_audio_ms,
        }
        event.update(session.source.diagnostics())
        self.publish(event)
        self._next_audio_diagnostic = now + 1.0

    def run(self, input_stream=sys.stdin):
        """Publish ready, then process stdin without blocking diagnostics."""
        commands = queue.Queue()

        def read_commands():
            try:
                for line in input_stream:
                    commands.put(("line", line))
            except Exception as error:
                commands.put(("error", error))
            finally:
                commands.put(("eof", None))

        reader = threading.Thread(
            target=read_commands, daemon=True, name="drumsync-control")
        reader.start()
        self.publish({"event": "ready"})

        exit_code = 0
        try:
            keep_running = True
            while keep_running:
                try:
                    kind, value = commands.get(timeout=0.2)
                except queue.Empty:
                    self.tick()
                    continue
                if kind == "line":
                    if value.strip():
                        keep_running = self.handle_line(value)
                elif kind == "error":
                    self._error("control input failed: %r" % value)
                    exit_code = 1
                    keep_running = False
                else:
                    keep_running = False
                self.tick()
        except KeyboardInterrupt:
            pass
        finally:
            try:
                self.shutdown()
            except Exception as error:
                self._error("shutdown failed: %r" % error)
                exit_code = 1
        return exit_code


def _argument_parser():
    ap = argparse.ArgumentParser(description="drumsync service")
    ap.add_argument("--dbase", required=True,
                    help="audfprint database (.pklz)")
    ap.add_argument("--device", default=None,
                    help="sounddevice input device index or name")
    ap.add_argument("--ring", action="store_true",
                    help="read audio from the C++ app's shared-memory ring "
                         "buffer instead of opening the mic directly")
    ap.add_argument("--ring-path", default=None,
                    help="path to the C++ shared-memory ring file "
                         "(with --ring; defaults to the legacy fixed path)")
    ap.add_argument("--simulate", default=None,
                    help="audio file to feed instead of the mic")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="simulation speed factor")
    ap.add_argument("--audio-root", default=None,
                    help="local directory holding the reference audio. "
                         "Enables remapping the paths stored in the DB onto "
                         "this root for GCC-PHAT position tracking. Without "
                         "it, position tracking is disabled unless the "
                         "stored paths happen to resolve locally.")
    ap.add_argument("--audio-ext", default=None,
                    help="comma-separated audio extensions to try in place of "
                         ".afpt (default: flac,mp3,m4a,wav,ogg,opus,aac).")
    ap.add_argument("--diagnose-audio", action="store_true",
                    help="in live-mic mode, publish an audio_level event once "
                         "per second with the selected device, received "
                         "duration, RMS, peak, and PortAudio status")
    return ap


def main(argv=None):
    args = _argument_parser().parse_args(argv)
    try:
        service = DrumSyncService(args)
    except Exception as error:
        publish({"event": "fatal", "audio_ms": None,
                 "detail": str(error)})
        return 1
    return service.run()


if __name__ == "__main__":
    sys.exit(main())
