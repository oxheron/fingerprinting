# drumsync

Continuous song recognition + validated fine-position tracking for the robot
drummer, built on an audfprint database generated with the repository's shared
fingerprint profile.

## Run

From the repository root:

    # Live mic (opens the input device directly via sounddevice)
    python3 -m drumsync.service --dbase /music/files/audfprint.pklz

    # Live mic with one-second input-level diagnostics. This proves which
    # device is open and whether samples are reaching DrumSync.
    python3 -m drumsync.service --dbase /music/files/audfprint.pklz \
        --diagnose-audio

    # Read from the C++ app's shared-memory audio ring instead of the mic
    python3 -m drumsync.service --dbase /music/files/audfprint.pklz --ring \
        --ring-path /path/from/coco-clapper

    # Simulated (feed an audio file as if it were the mic)
    python3 -m drumsync.service --dbase /music/files/audfprint.pklz \
        --simulate test.wav --speed 6

    # Point GCC-PHAT position tracking at a local copy of the audio
    python3 -m drumsync.service --dbase /music/files/audfprint.pklz --ring \
        --ring-path /path/from/coco-clapper \
        --audio-root /music/files

The process loads the database and path mapping once, publishes
`{"event":"ready"}`, and then waits for JSON-line commands on stdin. Starting
and pausing recognition does not restart Python:

    {"command":"start","session":1}
    {"command":"pause","session":1}
    {"command":"start","session":2}
    {"command":"shutdown"}

The controller must terminate the subprocess only on application shutdown.
For each line written to the child stdin it must append a newline and flush.
A successful start/pause is acknowledged as `started`/`paused` with the
same integer `session`. Each start creates clean capture, queue, recognition,
and position-tracking objects; only the immutable audfprint table and derived
per-track hash-dictionary cache survive a pause.

Flags: `--device` (sounddevice input index/name), `--ring`, `--ring-path`,
`--simulate <file>`, `--speed <factor>`, `--diagnose-audio`, plus the
audio-path remap flags below. List device indexes with
`python3 -m sounddevice`. Direct mic
mode captures an input device; it does not capture the computer's output
digitally. For a speaker-to-mic test, select the physical mic with `--device`
and play through speakers rather than headphones. Capturing system output
directly on macOS requires a loopback audio device.

Recognition and skew tracking need only the `.pklz` database. GCC-PHAT
position tracking additionally needs the original audio; the remap flags
turn the paths stored in the DB (absolute `.afpt` paths from the machine
that built it) into local audio files.

The audfprint decoder invokes a system-installed `ffmpeg` for those reference
files. DrumSync verifies it with `ffmpeg -version` during startup whenever
`--audio-root` is used. It searches inherited `PATH` first, followed by the
standard Homebrew locations on Intel and Apple Silicon, MacPorts, and common
Linux locations. Set `COCO_FFMPEG=/absolute/path/to/ffmpeg` for an unusual
installation. Failure is published as a fatal event, so Coco Clapper displays
the missing/broken dependency on its fingerprint page.

The remap flags are:

- `--audio-root <dir>` local directory the audio lives under. Without it,
  position tracking is effectively off (stored paths won't resolve here)
  but everything else still runs.
- `--audio-ext <list>` extensions tried in place of `.afpt`
  (default `flac,mp3,m4a,wav,ogg,opus,aac`; the first that exists wins).

How much of each stored path to keep under `--audio-root` is no longer a
flag: at startup the service scores each possible leading-strip depth against
the reference audio actually present (`pathmap.infer_strip`) and uses the
depth with the most matches. A partial reference library is valid. If no DB
track resolves to any audio under the root, the service publishes a `fatal`
event and exits (see EVENTS.md).

When a recognized track has no local reference audio, recognition, metadata,
and coarse fingerprint tracking continue normally, but precise tracking is
disabled for that lock. The `locked` event reports this through
`precise_tracking_available`; consumers that play along should require it.

Events stream as JSON lines on stdout: `ready`, `started`, `paused`,
`searching`, `locked`, `tracking`, `follow_miss`, `lost`,
`precise_diagnostic`, `precise_tracking`, `error`, `fatal`. Human-readable
diagnostics go to stderr. See "JSON events" below.

`position` is THE number for the MIDI scheduler: the song time of the newest
audio, reported on `tracking` and refined by validated waveform correlation
on `precise_tracking` (below). Pair it with `audio_ms` to project to real
time; see EVENTS.md.

## Pieces

| module        | job |
|---------------|-----|
| capture.py    | one source (live mic / shared-memory ring / file sim) -> mono float32 blocks @ 11025 Hz, each stamped with a physical capture time, fanned out to N consumer queues; ring-rate conversion uses a phase-continuous streaming FIR (slow consumers drop oldest, capture never stalls) |
| audio_ring.py | read-only reader of the C++ app's private shared-memory audio-ring file; lock-free via a single atomic u64 state word; `WavRing` test double backed by a WAV file |
| filtering.py  | shared `harmonic-v1` soft harmonic/percussive filter and `DrumRobustAnalyzer`; use this analyzer for both database construction and live queries |
| recognize.py  | accepts the process-owned DB; SEARCHING (full `match_hashes` over the whole DB) -> LOCKED (verify against ONLY the locked track's hash dict at the expected offset, cheap) -> re-search after N strikes; distinct-track confidence margin; bounded affine clock model with hash-time wrap unwrapping |
| position.py   | once locked, combines raw and harmonic-emphasized multiband GCC-PHAT across three temporal slices, narrows its lag search after acquisition, requires a nearby estimate from the preceding cycle, fits position directly against the physical capture clock, and publishes diagnostics plus accepted `precise_tracking` events |
| pathmap.py    | `PathRemap`: turns a DB-stored track name (an absolute `.afpt` path from the build machine) into a local audio file under `--audio-root`; `infer_strip` finds how many leading components to drop by scoring the locally available audio subset |
| service.py    | owns the database/path mapping/cache for the process lifetime; handles stdin commands and creates or destroys a fresh source -> `Fanout` -> `Recognizer` + `PositionTracker` session |

## JSON events

One JSON object per line on stdout. Audio-derived events carry `audio_ms`:
the CLOCK_MONOTONIC-ms timestamp at the end of the newest captured block
behind them (their real-world "when"). The process-control events
`ready`, `started`, and `paused` are not audio-derived and instead carry a
`session` where applicable.

| event         | when | additional fields |
|---------------|------|-------------------------------|
| `ready`       | database and path mapping are initialized; no session is active | none |
| `started`     | a fresh session has started successfully | `session` |
| `paused`      | capture and all session workers have stopped and joined | `session` |
| `audio_level` | once per second with `--diagnose-audio` in live-mic mode | `device`, `input_samplerate`, `received_seconds`, `rms`, `peak`, `status` |
| `searching`   | each search cycle with no strong hit | `query_hashes` |
| `locked`      | a track is first identified | `track_id`, `track` (display name), `audio` (resolved local audio path), `match_hashes`, `query_hashes`, `position` (est. song seconds, may be null), `drift_ppm` |
| `tracking`    | each verify cycle that confirms the lock | `track_id`, `track`, `position` (the scheduler number: song time of newest audio), `follow_ratio`, `anchors`, `drift_ppm` |
| `follow_miss` | a verify cycle failed to confirm | `strikes`, `query_hashes` |
| `lost`        | `max_strikes` misses in a row -> back to searching | `track` |
| `precise_diagnostic` | every attempted precise refinement once reference audio is available | `track`, `status`, `reason`, temporal/band consensus metrics, per-slice results |
| `precise_tracking` | accepted GCC-PHAT refinement (only when audio is resolvable and correlation is trustworthy) | `track`, `position`, `position_rate`, `confidence`, `correlation_peak`, `correlation_channels`, `drift_ppm`, `anchors` |
| `error`       | non-fatal problem | `detail` |
| `fatal`       | unrecoverable failure; the service exits after publishing it | `detail` |

Notes on the fields:

- `audio_ms` is the real-world capture time in milliseconds at the end of the newest block
  behind the event. Live mode derives individual block-end times from
  PortAudio's ADC clock. Ring mode derives them from the ring write-head
  timestamp and each block's distance behind that head, so blocks drained in
  one poll no longer share a timestamp. It's the only field tied to real
  time; project with
  `song_pos(now_ms) = position + position_rate * (now_ms - audio_ms)/1000`
  for `precise_tracking`. (`position_rate` is effectively 1.0 until the fine
  tracker has enough anchors to estimate physical clock drift.)
- `audio` echoes whatever the remap produced. With `--audio-root` set it's
  the local audio path; without it, it's the DB's stored name verbatim.
- `position` (song seconds of the newest audio) means the same thing on
  `locked`, `tracking`, and `precise_tracking`: the playhead at the
  `audio_ms` instant.
- `position` on `tracking` is the robust fingerprint scheduler number.
  `precise_tracking` refines it with fractional-sample correlation when the
  reference audio loaded and the result passes validation.
- `precise_tracking` can go quiet while `tracking` continues when the
  reference is absent or the acoustic correlation is weak/ambiguous. A
  missing event is safer than feeding a false correction back into position.
- `confidence` is peak-to-sidelobe ratio; `correlation_peak` is absolute GCC
  strength. Accepted precise anchors fit an affine clock model capped at
  +/-2000 ppm, reported as `drift_ppm`.

## Notes

- Query analysis uses 4 sub-frame shifts (like the audfprint CLI's match
  mode). Without them match counts drop ~4x and locking gets flaky.
- Fingerprints use the versioned `harmonic-v1` profile from `filtering.py`.
  It applies a soft harmonic/percussive mask before Audfprint analysis,
  retaining 18% of the percussive estimate so percussion-led tracks still
  produce landmarks. This is not a mel transform: it preserves the waveform's
  linear frequency grid, phase, length, and timeline.
- **The database must use the same filter profile as live queries.** A builder
  should import `fingerprint_core.filtering.DrumRobustAnalyzer` instead of
  `audfprint_analyze.Analyzer`; inherited `wavfile2hashes()` and
  `wavfile2peaks()` calls apply the profile automatically. For example:

      from fingerprint_core.filtering import DrumRobustAnalyzer
      analyzer = DrumRobustAnalyzer(density=70.0)
      analyzer.maxpairsperpeak = 8

  LibraryTranscribe uses this analyzer automatically and records the profile
  in new databases. Do not mix older unfiltered fingerprints into a
  `harmonic-v1` database.
- Track offsets wrap at ~380.4 s (hash table maxtimebits=14); the
  SkewEstimator unwraps by continuity. Rebuild the DB with a larger
  --maxtimebits if absolute offsets in very long tracks matter.
- Live search uses a 20-second window and the robust audfprint profile
  (`density=70`, `fanout=8`) used to build acoustic-recognition databases.
  The matcher integrates timing hits across +/-10 analysis frames to tolerate
  speaker/room/microphone jitter. Lock threshold: the top search hit needs
  >=12 matching hashes and a >=5-hash lead over the best *different track*
  (`lock_min_hashes`). Verify/follow first tries >=10% of query hashes
  consistent with the expected offset (+/-3 frames) and >=5 hits. For
  acoustic jitter it can instead confirm >=5 time-consistent hashes anywhere
  in the already-locked track without moving the scheduler anchor;
  3 consecutive misses (`max_strikes`) -> re-search.
- Follow mode needs no per-track `.afpt` files. On lock the recognizer
  builds the track's `{hash -> times}` dict directly from the in-memory
  hash table (`_track_hashdict`, cached per track id). This is a
  near-complete subset of the track's hashes -- buckets are capped at
  `depth` entries at build time, so some hot-bucket hashes can be missing,
  which is well within the follow threshold.
- Only GCC-PHAT position tracking still needs the original audio. Precise
  tracking computes both raw and `harmonic-v1` correlation channels and
  accepts their agreement, or one independently strong channel. It splits
  its one-second window into three temporal slices. Within each slice it
  divides 90-5000 Hz into four overlapping bands and requires at least two
  strong, unambiguous band estimates to agree within 8 ms. At least two
  slices must then agree within 15 ms, and that result must agree within
  15 ms of the preceding ~0.5-second correlation cycle. The lag search is
  +/-300 ms while acquiring or recovering and +/-40 ms once settled. A
  localized robot strike or one isolated false result therefore cannot move
  the scheduler by itself. Accepted anchors are fit against physical capture
  time rather than the nominal sample-count stream. The
  position tracker resolves the DB's stored track name to a local audio
  file via `pathmap.PathRemap` under `--audio-root`, using the strip depth
  inferred at startup; the same resolved path is echoed in the `locked`
  event's `audio` field. `_pretty()` still cleans names for display only.
- Tested end-to-end 2026-07-27 via --simulate: two-song splice; lock in
  first window, skew stable to ~1 ms, clean song-change handoff.
