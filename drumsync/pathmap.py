# Map a track name stored in the fingerprint DB onto a local audio file.
#
# Audfprint databases identify each track by the path used while building.
# LibraryTranscribe stores the original audio path; databases made with
# audfprint's older precompute workflow may instead store an `.afpt` path.
# To run GCC-PHAT position tracking on another machine we have to map that
# stored name onto a real local audio file. Two things may have to change:
#
#   * the leading part of the path (the old machine's root) -> a new root,
#   * the .afpt extension -> a real audio extension.
#
# The tricky part is deciding how much of the stored path to keep as the
# relative suffix under the new root ("where to splice"). A bare filename is
# usually not enough -- the same Track.mp3 can exist under many albums -- so
# a fixed number of leading components is stripped from every stored path
# and the remainder mirrors the local layout. That strip depth is not
# configured: infer_strip() finds it at startup as the depth at which the
# greatest number of locally available tracks resolve.  The local reference
# library may intentionally be only a subset of the fingerprint database.

import glob
import os
import re

DEFAULT_EXTS = (".flac", ".mp3", ".m4a", ".wav", ".ogg", ".opus", ".aac")

# Split on either separator so Windows-style stored paths work here.
_SEP = re.compile(r"[\\/]+")


def parse_exts(spec):
    """Turn a comma-separated extension list into a normalized tuple, or
    return the default set when spec is falsy."""
    if not spec:
        return DEFAULT_EXTS
    out = []
    for part in spec.split(","):
        e = part.strip().lower()
        if not e:
            continue
        if not e.startswith("."):
            e = "." + e
        out.append(e)
    return tuple(out) or DEFAULT_EXTS


def _find_audio(stem, exts):
    """Return an existing audio file with this stem, or None. Prefers the
    candidate extensions in order, then any single file sharing the stem."""
    for ext in exts:
        cand = stem + ext
        if os.path.exists(cand):
            return cand
    for cand in sorted(glob.glob(glob.escape(stem) + ".*")):
        if os.path.splitext(cand)[1].lower() in exts:
            return cand
    return None


def _resolves(root, parts, exts):
    """True when root/parts (with an audio extension in place of .afpt)
    names a real file on disk."""
    if not parts:
        return False
    stem = os.path.splitext(os.path.join(root, *parts))[0]
    return _find_audio(stem, exts) is not None


class PathRemap(object):
    """Resolve a DB-stored track name to a local audio path.

    root   -- local directory the audio lives under. When None, the stored
              name is returned verbatim (legacy behaviour; no remapping).
    strip  -- number of leading components to drop from each stored path
              (after separator normalization and drive-letter removal)
              before splicing the remainder under root. 0 keeps the whole
              path; infer_strip() finds the right depth at startup.
    exts   -- candidate audio extensions tried in order in place of .afpt.
    """

    def __init__(self, root=None, strip=0, exts=DEFAULT_EXTS):
        self.root = root
        self.strip = strip
        self.exts = tuple(exts)

    def __bool__(self):
        return self.root is not None

    __nonzero__ = __bool__  # py2 safety, harmless on py3

    def relparts(self, stored):
        # Split on either separator, drop any drive letter ("D:"), then drop
        # the first `strip` components.
        parts = [p for p in _SEP.split(stored) if p and not p.endswith(":")]
        return parts[self.strip:]

    def resolve(self, stored):
        """Return a local audio path for the stored track name. Falls back to
        a best-guess path (so the caller's error message names it) when no
        matching file is found on disk."""
        if self.root is None:
            return stored
        parts = self.relparts(stored)
        if not parts:
            return stored
        stem = os.path.splitext(os.path.join(self.root, *parts))[0]
        found = _find_audio(stem, self.exts)
        if found is not None:
            return found
        return stem + (self.exts[0] if self.exts else "")


def infer_strip(root, names, exts=DEFAULT_EXTS):
    """Infer how many leading components to strip from the DB's stored paths.

    The stored paths are absolute paths from the machine that built the
    database; only their tail mirrors the layout under `root`. Score every
    possible depth against the audio that is actually present and return the
    shallowest depth with the most matches.  This permits a full fingerprint
    database to run against a partial local reference-audio library.  Returns
    None only when no database track resolves at any depth.
    """
    tracks = [n for n in names if n]
    if root is None or not tracks:
        return None
    probe = PathRemap(root=root, exts=exts)
    track_parts = [probe.relparts(n) for n in tracks]
    max_depth = max((len(parts) for parts in track_parts), default=0)

    best_depth = None
    best_matches = 0
    for depth in range(max_depth):
        matches = sum(_resolves(root, parts[depth:], exts)
                      for parts in track_parts)
        # Strictly greater retains the shallowest depth when two candidates
        # have the same amount of evidence, matching the old preference.
        if matches > best_matches:
            best_depth = depth
            best_matches = matches
    return best_depth


def resolved_count(remap, names):
    """Count DB tracks with reference audio under a configured PathRemap."""
    if not remap:
        return 0
    return sum(_resolves(remap.root, remap.relparts(n), remap.exts)
               for n in names if n)
