# Robot drummer fingerprinting

This repository contains the complete local song-identification pipeline:
LibraryTranscribe builds drum MIDI, SQLite metadata, and audfprint databases;
DrumSync recognizes and follows those songs in real time for the C++ robot
drummer application.

Both applications use `fingerprint_core/` for the versioned `harmonic-v1`
waveform filter and audfprint profile. `audfprint/` remains the pinned
`oxheron/audfprint` git submodule, with its upstream history intact.

## Layout

| Path | Purpose | Release boundary |
|---|---|---|
| `librarytranscribe.py` | Library scanner, transcription, MIDI, SQLite, and fingerprint database builder | Built now as the `librarytranscribe` wheel |
| `drumsync/` | Real-time capture, recognition, and precise position tracking | Frozen as the private Coco Clapper helper |
| `fingerprint_core/` | Shared audfprint loading, parameters, and filtering | Included in application wheels |
| `audfprint/` | Pinned local fork | Git submodule; included in the LibraryTranscribe wheel |
| `scripts/` | LibraryTranscribe release tooling and the DrumSync bundle builder | Not installed |
| `tests/` | Tests for both applications and their shared contract | Not installed |

## Clone and test

```sh
git submodule update --init --recursive
python -m unittest discover -s tests -v
```

The existing environment can be used directly with `.venv/bin/python` on
macOS/Linux. See [LibraryTranscribe](docs/librarytranscribe.md) for its large
ML dependency set and release process. See [DrumSync](drumsync/README.md) for
capture modes, database path mapping, and its JSON protocol.

Build the host-native, one-directory DrumSync helper from the combined
checkout with:

```sh
python3 fingerprinting/scripts/build_drumsync_bundle.py
```

The output is `../build/drumsync-service/` relative to this repository (the
top-level `coco-clapper/build/drumsync-service/` directory). Its isolated
build environment and PyInstaller work files also stay under that ignored
top-level `build/` directory. The bundle deliberately omits `sounddevice`:
Coco Clapper always supplies capture through `--ring`; source-tree direct-mic
mode remains available from the normal development environment. Precise
position tracking still invokes the native `ffmpeg` command to decode the
reference library. It remains a system prerequisite rather than part of the
bundle; DrumSync checks inherited `PATH`, the usual Homebrew/MacPorts/Linux
locations, and the explicit `COCO_FFMPEG` override before accepting an audio
root.

## Run

```sh
# Build/update the library databases and drum MIDI.
uv run librarytranscribe.py /music/files

# Run the persistent recognizer service from this repository. It publishes
# ready after loading, then accepts start/pause/shutdown JSON lines on stdin.
python -m drumsync.service --dbase /music/files/audfprint.pklz
```

A database created by the current LibraryTranscribe records
`filter_profile=harmonic-v1`. DrumSync checks that marker before matching.
Unmarked legacy databases remain readable with a warning, but should be
rebuilt to guarantee that their fingerprints use the same filter as queries.

## Releases

The root `pyproject.toml` deliberately builds only LibraryTranscribe plus its
shared runtime. This keeps its version and heavyweight model release separate
from DrumSync's private PyInstaller build, which includes `drumsync/`,
`fingerprint_core/`, and the pinned audfprint runtime without pulling the
offline transcription dependency set into Coco Clapper.

The model is not embedded in the wheel. It is published as `model.pt` with
`thresholds.json` beside the wheel in the same versioned release, then cached
on first use. This keeps ordinary wheel rebuilds small while making each
release a complete, version-matched set of assets.
