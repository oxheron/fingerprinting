# drumsync service: audio capture -> song recognizer + position tracker,
# publishing JSON lines on stdout.
#
# Live (ring):  python -m drumsync.service --dbase library.pklz --ring
# Live (mic):   python -m drumsync.service --dbase library.pklz
# Simulated:    python -m drumsync.service --dbase library.pklz \
#                   --simulate somefile.wav --speed 4

import argparse
import json
import sys
import time

from .capture import Fanout, LiveSource, RingSource, SimulatedSource
from .pathmap import PathRemap, infer_strip, parse_exts, resolved_count
from .position import PositionTracker
from .recognize import Recognizer


def publish(event):
    line = json.dumps(event)
    print(line, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="drumsync service")
    ap.add_argument("--dbase", required=True,
                    help="audfprint database (.pklz)")
    ap.add_argument("--device", default=None,
                    help="sounddevice input device index or name")
    ap.add_argument("--ring", action="store_true",
                    help="read audio from the C++ app's shared-memory ring "
                         "buffer instead of opening the mic directly")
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
    args = ap.parse_args(argv)

    remap = PathRemap(root=args.audio_root, exts=parse_exts(args.audio_ext))

    fanout = Fanout()
    rec_q = fanout.add_consumer("recognizer")
    pos_q = fanout.add_consumer("position")

    tracker = PositionTracker(pos_q, publish, path_remap=remap)
    recognizer = Recognizer(args.dbase, rec_q, publish, tracker=tracker,
                            path_remap=remap)

    # The DB stores absolute .afpt paths from the machine that built it; how
    # much of each to keep under --audio-root is inferred from the locally
    # available subset (see pathmap.infer_strip).  A partial reference library
    # is valid: recognition and coarse tracking still use the complete DB, and
    # precise tracking is enabled only for tracks whose audio can be loaded.
    # Zero matching references is fatal because there is then no evidence from
    # which to infer the path mapping and no track can be precisely followed.
    if remap:
        strip = infer_strip(remap.root, recognizer.ht.names, remap.exts)
        if strip is None:
            publish({"event": "fatal", "audio_ms": None,
                     "detail": "no reference audio under %s maps to any "
                               "track in the fingerprint database; add at "
                               "least one matching audio file or check that "
                               "--audio-root holds the correct library" %
                               args.audio_root})
            return 1
        remap.strip = strip
        available = resolved_count(remap, recognizer.ht.names)
        total = sum(name is not None for name in recognizer.ht.names)
        print("service: stripping %d leading path component(s); reference "
              "audio available for %d/%d track(s)" %
              (strip, available, total))

    if args.simulate:
        source = SimulatedSource(fanout, args.simulate, speed=args.speed)
    elif args.ring:
        source = RingSource(fanout)
    else:
        device = args.device
        if device is not None and device.isdigit():
            device = int(device)
        source = LiveSource(fanout, device=device)

    recognizer.start()
    tracker.start()
    source.start()

    try:
        next_audio_diagnostic = time.monotonic()
        while True:
            time.sleep(0.2)
            if (args.diagnose_audio and isinstance(source, LiveSource) and
                    time.monotonic() >= next_audio_diagnostic):
                event = {"event": "audio_level",
                         "audio_ms": (None if source.last_audio_ms is None
                                      else int(round(source.last_audio_ms)))}
                event.update(source.diagnostics())
                publish(event)
                next_audio_diagnostic = time.monotonic() + 1.0
            if args.simulate and source.done.is_set():
                time.sleep(2.0)
                break
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
        recognizer.stop_flag.set()
        tracker.stop_flag.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
