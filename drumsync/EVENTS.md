# drumsync JSON events reference

`python3 -m drumsync.service ...` accepts **one JSON command per line** on
stdin and prints **one JSON event per line** on stdout. Human diagnostics are
written to stderr, so every non-empty stdout line is machine-readable JSON.

## Process and session lifecycle

The service loads the audfprint database and initializes path remapping once,
then publishes:

```json
{"event":"ready"}
```

It then accepts:

```json
{"command":"start","session":1}
{"command":"pause","session":1}
{"command":"shutdown"}
```

`session` must be an integer. A successful start publishes
`{"event":"started","session":1}`. A successful pause first stops and joins
the capture source, recognizer, position tracker, and background reference
preprocessing, then publishes `{"event":"paused","session":1}`. The next
start uses entirely fresh session objects and skips audio accumulated in the
shared ring while paused. The loaded hash table, path mapping, and derived
per-track hash-dictionary cache remain process-owned.

`start` and `pause` are idempotent for the current state/session. A
different session cannot replace an active one; pause it first. EOF on stdin
and `shutdown` both cleanly stop any active session and exit.

## Fields on audio-derived events

| field      | type        | meaning |
|------------|-------------|---------|
| `event`    | string      | which event this is (see below). |
| `audio_ms` | int \| null | CLOCK_MONOTONIC-ms timestamp at the end of the most recent audio block behind this event -- its real-world "when". Derived from PortAudio's ADC clock in mic mode and from the write-head stamp plus block distance in ring mode; `null` only before any audio has been processed. |

The lifecycle events above have no `audio_ms`; `started` and `paused`
carry their command's `session`.

`position` (on `locked`/`tracking`/`precise_tracking`) is the song time in
seconds of that newest audio -- the playhead at the instant `audio_ms` was
captured. Those two fields are all a consumer needs: `position` is *where*
in the song, `audio_ms` is *when* that was, in real time.

## Projecting `position` to real time

For a precise event, project its fitted physical-clock rate to a later
monotonic time:

    song_pos(now_mono_ms) = position + position_rate * (now_mono_ms - audio_ms) / 1000

Coarse `locked`/`tracking` events do not carry `position_rate`; use 1.0 for
them. `position_rate` is initially near 1.0 and changes only after the precise
tracker has enough accepted anchors spanning enough time.

`position` is an *in-song* time: it resets toward 0 at each song change and
always stays within the current song's `[0, length]`, even though a session
runs far longer. (Internally drumsync keeps a sample-counted stream clock
for fingerprint analysis, while accepted precise anchors are fit directly
against physical capture time. The internal sample clock is not emitted.)

---

## `searching`

No lock yet: a search cycle ran but found no strong hit (top hit had fewer
than `lock_min_hashes` matches), or the window was silent.

```json
{"event": "searching", "query_hashes": 187, "audio_ms": 58231120}
```

| field         | type | meaning |
|---------------|------|---------|
| `query_hashes`| int  | number of hashes fingerprinted from the search window |

## `locked`

A track was just identified (top search hit cleared the lock threshold).
Transition: `searching` -> `locked`.

```json
{"event": "locked", "track_id": 4213,
 "track": "10,000 Maniacs/Love Among the Ruins/01. Rainy Day",
 "audio": "/music/files/Artist/Album/01 - Song.flac",
 "precise_tracking_available": true,
 "match_hashes": 41, "query_hashes": 210, "position": 37.82,
 "drift_ppm": 0.0, "audio_ms": 58236200}
```

| field         | type          | meaning |
|---------------|---------------|---------|
| `track_id`    | int           | index of the track in the database |
| `track`       | string        | cleaned display name |
| `audio`       | string        | resolved local audio path (or the DB's stored name verbatim if `--audio-root` is unset) |
| `precise_tracking_available` | bool | true only when the reference waveform loaded successfully for this lock; false leaves recognition and coarse tracking active, but consumers should not play along |
| `match_hashes`| int           | matching hashes for the winning track |
| `query_hashes`| int           | hashes fingerprinted from the window |
| `position`    | float \| null | song seconds of the newest audio (the `audio_ms` instant); null before the first anchor |
| `drift_ppm`   | float         | current bounded fingerprint clock-rate estimate; initially 0 |

## `tracking`

Coarse, fingerprint-based follow. Emitted every `verify_interval` (~2 s)
while locked; each one both reports position **and** confirms the lock is
still valid. Needs only the `.pklz` database.

```json
{"event": "tracking", "track_id": 4213,
 "track": "10,000 Maniacs/Love Among the Ruins/01. Rainy Day",
 "position": 49.55, "follow_ratio": 0.31, "anchors": 8,
 "drift_ppm": 62.4, "audio_ms": 58248200}
```

| field         | type          | meaning |
|---------------|---------------|---------|
| `track_id`    | int           | database index |
| `track`       | string        | cleaned display name |
| `position`    | float \| null | song seconds of the newest audio (the `audio_ms` instant); **the number the MIDI scheduler uses** (pair with `audio_ms`) |
| `follow_ratio`| float         | fraction of query hashes consistent with the expected offset (>= 0.10 holds the lock) |
| `anchors`     | int           | how many recent fingerprint anchors feed the robust affine clock fit |
| `drift_ppm`   | float         | bounded fitted reference/capture clock-rate difference |

## `follow_miss`

A verify cycle failed to confirm the lock.

```json
{"event": "follow_miss", "strikes": 1, "query_hashes": 95, "audio_ms": 58250200}
```

| field         | type | meaning |
|---------------|------|---------|
| `strikes`     | int  | consecutive misses so far (`max_strikes` = 3 -> `lost`) |
| `query_hashes`| int  | hashes fingerprinted from the window |

## `lost`

`max_strikes` misses in a row -> the lock is dropped and the recognizer
returns to searching. Transition: `tracking` -> `searching`.

```json
{"event": "lost", "track": "10,000 Maniacs/Love Among the Ruins/01. Rainy Day", "audio_ms": 58254200}
```

| field   | type   | meaning |
|---------|--------|---------|
| `track` | string | cleaned display name of the track that was lost |

## `precise_diagnostic`

Emitted for every attempted precise refinement once reference audio is loaded.
The C++ application prints the complete JSON object with a
`drumsync precise diagnostic:` prefix. Diagnostics do not move the scheduler.

`status` is `pending` while waiting for a second cycle, `accepted` when the
same attempt also produces `precise_tracking`, or `rejected`. Common reasons
are `consecutive_warmup`, `consecutive_disagreement`, `temporal_consensus`,
`multiband_rejected`, `reference_boundary`, and `silence`.

```json
{"event":"precise_diagnostic", "track":"01. Rainy Day.flac",
 "status":"accepted", "reason":"accepted",
 "candidate_correction_ms":-12.4, "search_margin_ms":40.0,
 "temporal_slices":3, "valid_slices":3, "consensus_slices":2,
 "temporal_spread_ms":4.1, "consecutive_delta_ms":3.2,
 "correlation_bands":3, "correlation_channels":["raw+harmonic"],
 "band_lag_spread_ms":0.62,
 "slices":[{"slice":0,"status":"valid","reason":"candidate",
             "correction_ms":-10.3,"correlation_bands":3}],
 "audio_ms":58248700}
```

Important fields:

| field | meaning |
|-------|---------|
| `status`, `reason` | final decision for this correlation cycle and why |
| `candidate_correction_ms` | proposed movement relative to the current precise clock; absent when temporal consensus failed |
| `search_margin_ms` | active one-sided lag search: about 300 ms while acquiring/recovering and 40 ms while settled |
| `temporal_slices` | number of sections in the one-second live window (3) |
| `valid_slices` | slices that passed multiband peak validation |
| `consensus_slices` | valid slices in the best <=15 ms correction cluster; at least 2 are required |
| `temporal_spread_ms` | correction spread inside the accepted temporal cluster |
| `consecutive_delta_ms` | difference from the preceding cycle's candidate; <=15 ms is required; null during warmup |
| `correlation_channels` | raw/harmonic channel decisions represented by the consensus slices |
| `slices` | per-slice decision, correction, confidence, peak, supporting bands, and band lag spread |

## `precise_tracking`

Fine, validated GCC-PHAT cross-correlation of captured audio against the
reference waveform. Attempted every ~0.5 s once locked, **only when the
reference audio resolved** (needs `--audio-root`). An event is emitted only
after multiband, temporal-slice, and consecutive-cycle consensus. Same
`position` field as `tracking`, refined.

```json
{"event": "precise_tracking", "track": "01. Rainy Day.flac",
 "position": 49.5231, "confidence": 4.81, "correlation_peak": 0.38,
 "position_rate": 1.0000732,
 "correlation_channels": ["raw+harmonic"],
 "correlation_bands": 3, "band_lag_spread_ms": 0.62,
 "temporal_slices": 2, "temporal_spread_ms": 4.1,
 "consecutive_delta_ms": 3.2,
 "drift_ppm": 73.2, "anchors": 14, "audio_ms": 58248700}
```

| field         | type  | meaning |
|---------------|-------|---------|
| `track`       | string | reference track used for this refinement |
| `position`    | float | refined song seconds of the newest audio (the `audio_ms` instant) |
| `position_rate` | float | fitted song-seconds per physical monotonic second; use when projecting `position` beyond `audio_ms` |
| `confidence`  | float | GCC peak-to-strongest-sidelobe ratio (must be >= 1.35; higher is less ambiguous) |
| `correlation_peak` | float | absolute normalized GCC-PHAT peak strength (must be >= 0.02) |
| `correlation_bands` | int | number of trustworthy frequency-band estimates supporting the accepted lag (at least 2) |
| `correlation_channels` | list[string] | raw/harmonic channel decisions represented by the accepted temporal slices |
| `band_lag_spread_ms` | float | maximum lag disagreement among the supporting bands (at most 8 ms) |
| `temporal_slices` | int | temporal sections supporting this correction (at least 2 of 3) |
| `temporal_spread_ms` | float | correction disagreement among supporting temporal sections (at most 15 ms) |
| `consecutive_delta_ms` | float | affine-offset disagreement from the preceding cycle (at most 15 ms) |
| `drift_ppm`   | float | bounded fitted capture/reference clock-rate difference (limited to +/-2000 ppm) |
| `anchors`     | int   | accepted precise anchors currently feeding the drift model |

If you see `tracking` but never `precise_tracking`, either the reference was
not found or the waveform correlation was too weak/ambiguous to report a
trustworthy precise position. Check `--audio-root` against the `audio` field
first. Acoustic material can legitimately remain coarse-only; DrumSync does
not publish a guessed precise position.

## `error`

Non-fatal problem. Carries no `position`.

```json
{"event": "error", "detail": "no hashes in database for track 4213", "audio_ms": 58236200}
```

| field    | type   | meaning |
|----------|--------|---------|
| `detail` | string | human-readable description |

## `fatal`

Unrecoverable failure: the service publishes this once and exits -- unlike
`error`, nothing useful can follow it. Currently emitted at startup when none
of the database's stored track paths maps onto any reference audio under
`--audio-root`. Partial reference libraries are accepted as long as at least
one database track resolves.
Carries no `position`; `audio_ms` is null when no audio has been processed
yet.

```json
{"event": "fatal", "detail": "no reference audio under /music/files maps to any track in the fingerprint database; add at least one matching audio file or check that --audio-root holds the correct library", "audio_ms": null}
```

| field    | type   | meaning |
|----------|--------|---------|
| `detail` | string | human-readable description |

Consumers must treat this as terminal: stop reading events, tear the
service process down, and surface `detail` to the user.

## `audio_level` (diagnostic)

Published once per second only when standalone live-mic mode is run with
`--diagnose-audio`. It proves which input PortAudio opened and whether audio
samples are reaching DrumSync; consumers that do not need diagnostics may
ignore it.

```json
{"event": "audio_level", "device": "MacBook Air Microphone",
 "input_samplerate": 11025, "received_seconds": 8.36,
 "rms": 0.004897, "peak": 0.020992, "status": null,
 "audio_ms": 492410878}
```

`received_seconds` must keep increasing. `rms` and `peak` should rise clearly
above the room-noise baseline while the test song plays. `status` is null in
normal operation and contains the latest PortAudio callback warning otherwise.

---

## State machine

```
                 lock threshold met
   searching ───────────────────────────▶ locked
      ▲                                       │
      │                                       ▼
      │        3 consecutive misses        tracking ⇄ follow_miss   (every ~2 s)
      └───────────── lost ◀────────────────   │
                                              ├─ precise_diagnostic   (every ~0.5 s,
                                              │   if audio resolved)
                                              ├─ precise_tracking     (confirmed
                                              │   diagnostic only)
                                              ▼
                                        (stays locked)
```

- `tracking` is the robust coarse anchor that keeps the lock alive
  (DB only). `precise_tracking` is the optional sub-ms refinement layered on
  top when the reference audio is present.
- `searching` and `follow_miss` are the "nothing confirmed this cycle"
  heartbeats in each state.
