"""Load the pinned audfprint submodule without leaking path setup to apps.

The upstream project is a collection of mutually importing top-level modules,
not an installable Python package.  LibraryTranscribe includes the same pinned
source in its wheel, while a source checkout gets it from the git submodule.
This is the one place where that legacy layout is adapted for both consumers.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


AUDFPRINT_DIR = Path(__file__).resolve().parent.parent / "audfprint"
if not (AUDFPRINT_DIR / "audfprint_analyze.py").is_file():
    raise ImportError(
        "audfprint source is missing; run "
        "`git submodule update --init --recursive`"
    )

audfprint_path = str(AUDFPRINT_DIR)
if audfprint_path not in sys.path:
    sys.path.insert(0, audfprint_path)

import audfprint_analyze  # noqa: E402
import hash_table  # noqa: E402


def load_audfprint_match():
    """Load matching support only for consumers that need its dependencies."""
    return importlib.import_module("audfprint_match")


__all__ = ["audfprint_analyze", "hash_table", "load_audfprint_match"]
