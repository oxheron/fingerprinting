"""Locate the system ffmpeg used to decode reference audio."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys


def _common_locations():
    if sys.platform == "darwin":
        return (
            "/opt/homebrew/bin/ffmpeg",   # Homebrew, Apple Silicon
            "/usr/local/bin/ffmpeg",     # Homebrew, Intel
            "/opt/local/bin/ffmpeg",     # MacPorts
        )
    return (
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
        "/snap/bin/ffmpeg",
        str(Path.home() / ".local" / "bin" / "ffmpeg"),
    )


def _runnable(candidate):
    """Return a canonical path only when candidate executes successfully."""
    if not candidate:
        return None
    path = Path(candidate).expanduser()
    if not path.is_file() or not os.access(path, os.X_OK):
        return None
    try:
        result = subprocess.run(
            [str(path), "-version"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return None
    return str(path.resolve()) if result.returncode == 0 else None


def configure_ffmpeg():
    """Find ffmpeg, verify it, and make it visible to audfprint.

    GUI applications on macOS do not reliably inherit the PATH configured by
    the user's shell. Search inherited PATH first, then the standard Homebrew,
    MacPorts, and Linux locations. COCO_FFMPEG is an explicit escape hatch for
    less common system installations.
    """
    override = os.environ.get("COCO_FFMPEG")
    if override:
        override_candidate = (shutil.which(override)
                              if os.sep not in override else override)
        resolved = _runnable(override_candidate)
        if resolved is None:
            raise RuntimeError(
                "COCO_FFMPEG does not name a runnable ffmpeg executable: %s"
                % override)
        if Path(resolved).name != "ffmpeg":
            raise RuntimeError(
                "COCO_FFMPEG must point to an executable named ffmpeg: %s"
                % resolved)
    else:
        candidates = [shutil.which("ffmpeg"), *_common_locations()]
        resolved = None
        seen = set()
        for candidate in candidates:
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            resolved = _runnable(candidate)
            if resolved is not None:
                break

    if resolved is None:
        raise RuntimeError(
            "ffmpeg is required for precise position tracking, but no "
            "runnable ffmpeg executable was found. Install ffmpeg so "
            "`ffmpeg -version` succeeds, or set COCO_FFMPEG to its absolute "
            "path.")

    # audfprint invokes the command by its conventional `ffmpeg` basename.
    # Prepending the verified directory also handles GUI launches whose PATH
    # omitted the user's Homebrew/MacPorts installation.
    directory = str(Path(resolved).parent)
    path_entries = [
        entry for entry in os.environ.get("PATH", "").split(os.pathsep)
        if entry
    ]
    if not path_entries or path_entries[0] != directory:
        os.environ["PATH"] = os.pathsep.join(
            [directory, *[entry for entry in path_entries if entry != directory]])
    return resolved
