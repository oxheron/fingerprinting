# Release notes

## v0.4.0

- Combine LibraryTranscribe and DrumSync in one shallow repository while
  retaining audfprint as the pinned `oxheron/audfprint` submodule.
- Share the `harmonic-v1` analyzer and audfprint parameters between database
  generation and live recognition.
- Package the shared runtime and pinned audfprint source in the independently
  buildable LibraryTranscribe wheel.
- Add a release builder that emits the wheel, stripped `model.pt`, and
  `thresholds.json` as one version-matched asset set.
- Support staging and validating the release wheel before the matching model
  is ready, then completing the same release directory later.
- Remove the obsolete bdmusic-specific PowerShell/precompute pipeline and
  replace its remaining documentation examples with generic library paths.

## v0.3.0

- Add `--midi-dir` so MIDI output can be redirected independently of the
  source library, SQLite database, and audfprint database.
- Create parent directories automatically for redirected SQLite, MIDI, and
  audfprint outputs.
- Increase the audfprint bucket size to 256 for library-scale fingerprint
  densities.
- Checkpoint the audfprint database every 500 new fingerprints, limiting the
  amount of work lost if a long run is interrupted.
