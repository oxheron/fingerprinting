"""Shared fingerprinting primitives used by LibraryTranscribe and DrumSync.

Import concrete helpers from their submodules.  Keeping package import inert
lets metadata and capture-only tools load without initializing DSP modules.
"""
