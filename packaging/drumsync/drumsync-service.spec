"""PyInstaller one-directory definition for the Coco Clapper helper."""

from pathlib import Path


PACKAGE_ROOT = Path(SPEC).resolve().parents[2]
ENTRY_POINT = PACKAGE_ROOT / "packaging" / "drumsync" / "drumsync_entry.py"
AUDFPRINT_ROOT = PACKAGE_ROOT / "audfprint"

# audfprint is an upstream collection of mutually importing top-level modules,
# not a conventional package. Keep the small runtime subset as physical data
# so fingerprint_core.audfprint_runtime can add it to sys.path exactly as it
# does in a wheel/source checkout. hiddenimports makes PyInstaller analyze the
# same modules and collect their NumPy/SciPy/psutil binary dependencies.
audfprint_modules = (
    "__init__.py",
    "audfprint_analyze.py",
    "audfprint_match.py",
    "audio_read.py",
    "hash_table.py",
    "stft.py",
)

datas = [
    (str(AUDFPRINT_ROOT / name), "audfprint")
    for name in audfprint_modules
]
datas.extend([
    (str(PACKAGE_ROOT / "LICENSE-audfprint"), "licenses"),
    (str(PACKAGE_ROOT / "THIRD_PARTY_NOTICES.md"), "licenses"),
])

analysis = Analysis(
    [str(ENTRY_POINT)],
    pathex=[str(PACKAGE_ROOT), str(AUDFPRINT_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "audfprint_analyze",
        "audfprint_match",
        "audio_read",
        "hash_table",
        "stft",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Coco Clapper supplies audio through --ring. Direct microphone mode
        # remains available from a normal source environment, not this helper.
        "sounddevice",

        # Optional audfprint visualization imports and offline transcription
        # dependencies must not inflate the small real-time helper.
        "matplotlib",
        "librosa",
        "torch",
        "torchaudio",
        "demucs",
        "conformer",
        "pretty_midi",
        "mutagen",
        "numba",
        "llvmlite",
        "docopt",
        "joblib",
        "audioread",
    ],
    noarchive=False,
    optimize=1,
)

pyz = PYZ(analysis.pure)

executable = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="drumsync-service",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

bundle = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="drumsync-service",
)
