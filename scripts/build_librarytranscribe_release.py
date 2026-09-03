#!/usr/bin/env python3
"""Build and validate LibraryTranscribe GitHub release assets.

The wheel can be staged before a model is ready. A later full invocation is
idempotent for that wheel and adds the stripped checkpoint and thresholds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import zipfile
from email.parser import Parser
from pathlib import Path

from strip_checkpoint import strip_checkpoint


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "librarytranscribe.py"
CLASS_NAMES = {
    "kick", "snare", "sidestick", "hihat_closed", "hihat_open",
    "tom_low", "tom_mid", "tom_high", "crash", "ride", "perc",
}
REQUIRED_WHEEL_MEMBERS = {
    "librarytranscribe.py",
    "fingerprint_core/__init__.py",
    "fingerprint_core/audfprint_runtime.py",
    "fingerprint_core/database.py",
    "fingerprint_core/filtering.py",
    "fingerprint_core/profile.py",
    "audfprint/__init__.py",
    "audfprint/audfprint_analyze.py",
    "audfprint/audio_read.py",
    "audfprint/hash_table.py",
    "audfprint/stft.py",
}


def project_version():
    match = re.search(
        r'^__version__\s*=\s*["\']([^"\']+)["\']',
        SOURCE.read_text(),
        flags=re.MULTILINE,
    )
    if not match:
        raise RuntimeError(f"could not find __version__ in {SOURCE}")
    return match.group(1)


def validate_thresholds(path):
    try:
        values = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid thresholds file {path}: {exc}") from exc
    if not isinstance(values, dict) or not values:
        raise ValueError(f"thresholds file must contain a non-empty object: {path}")
    missing = sorted(CLASS_NAMES - values.keys())
    if missing:
        raise ValueError(
            f"thresholds file is missing model classes: {', '.join(missing)}")
    invalid = sorted(
        name for name in CLASS_NAMES
        if isinstance(values[name], bool) or
        not isinstance(values[name], (int, float)) or
        not math.isfinite(float(values[name])) or
        not 0.0 <= float(values[name]) <= 1.0
    )
    if invalid:
        raise ValueError(
            "thresholds must be numeric values from 0 to 1 for: "
            + ", ".join(invalid))


def validate_wheel(path, version):
    """Reject a wheel whose identity, entry point, or payload drifted."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            missing = sorted(REQUIRED_WHEEL_MEMBERS - names)
            if missing:
                raise ValueError(
                    "wheel is missing required files: " + ", ".join(missing))
            unexpected = sorted(
                name for name in names
                if name.startswith(("drumsync/", "tests/", "scripts/"))
            )
            if unexpected:
                raise ValueError(
                    "wheel contains non-release files: " + ", ".join(unexpected))

            metadata_files = [
                name for name in names if name.endswith(".dist-info/METADATA")
            ]
            entry_point_files = [
                name for name in names
                if name.endswith(".dist-info/entry_points.txt")
            ]
            if len(metadata_files) != 1 or len(entry_point_files) != 1:
                raise ValueError(
                    "wheel must contain exactly one METADATA and entry_points.txt")
            metadata = Parser().parsestr(
                archive.read(metadata_files[0]).decode("utf-8"))
            if metadata.get("Name") != "librarytranscribe":
                raise ValueError(
                    f"wheel project name is {metadata.get('Name')!r}, "
                    "expected 'librarytranscribe'")
            if metadata.get("Version") != version:
                raise ValueError(
                    f"wheel version is {metadata.get('Version')!r}, "
                    f"expected {version!r}")
            entry_points = archive.read(entry_point_files[0]).decode("utf-8")
            if "librarytranscribe = librarytranscribe:main" not in entry_points:
                raise ValueError("wheel is missing the librarytranscribe CLI entry point")
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError) as exc:
        raise ValueError(f"invalid wheel {path}: {exc}") from exc


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def asset_status(source, target, force=False):
    """Return the publish action, or reject a conflicting existing asset."""
    if target.exists():
        if _sha256(source) == _sha256(target):
            return "unchanged"
        if not force:
            raise FileExistsError(
                f"asset already exists with different contents: {target}; "
                "pass --force to replace it")
        return "replaced"
    return "created"


def publish_asset(source, target, force=False):
    """Atomically publish one staged asset, preserving an identical one."""
    status = asset_status(source, target, force=force)
    if status == "unchanged":
        return status
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
            prefix=f".{target.name}.", dir=target.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        shutil.copy2(source, temp_path)
        temp_path.replace(target)
    finally:
        temp_path.unlink(missing_ok=True)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a validated wheel now, optionally adding model assets.")
    parser.add_argument("checkpoint", type=Path, nargs="?",
                        help="training checkpoint to strip (for example best.pt)")
    parser.add_argument("thresholds", type=Path, nargs="?",
                        help="calibrated thresholds.json from the same run")
    parser.add_argument("--wheel-only", action="store_true",
                        help="stage and validate the wheel without model assets")
    parser.add_argument("--out-dir", type=Path,
                        help="asset directory (default: dist/librarytranscribe-vVERSION)")
    parser.add_argument("--force", action="store_true",
                        help="replace same-named assets if their contents differ")
    args = parser.parse_args(argv)

    if args.wheel_only and (args.checkpoint or args.thresholds):
        parser.error("--wheel-only does not accept checkpoint or thresholds")
    if not args.wheel_only and not (args.checkpoint and args.thresholds):
        parser.error(
            "checkpoint and thresholds are required unless --wheel-only is used")

    checkpoint = None
    thresholds = None
    if not args.wheel_only:
        checkpoint = args.checkpoint.expanduser().resolve()
        thresholds = args.thresholds.expanduser().resolve()
        if not checkpoint.is_file():
            parser.error(f"checkpoint not found: {checkpoint}")
        if not thresholds.is_file():
            parser.error(f"thresholds not found: {thresholds}")
        try:
            validate_thresholds(thresholds)
        except ValueError as exc:
            parser.error(str(exc))

    version = project_version()
    out_dir = (args.out_dir or
               ROOT / "dist" / f"librarytranscribe-v{version}").resolve()
    with tempfile.TemporaryDirectory(prefix="librarytranscribe-release-") as tmp:
        staging = Path(tmp)
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(staging), str(ROOT)],
            check=True,
        )
        wheels = list(staging.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"expected one wheel, found {len(wheels)} in {staging}")
        wheel = wheels[0]
        validate_wheel(wheel, version)

        before = after = None
        if checkpoint:
            try:
                before, after = strip_checkpoint(
                    checkpoint, staging / "model.pt",
                    expected_classes=len(CLASS_NAMES))
            except Exception as exc:
                parser.error(f"invalid checkpoint {checkpoint}: {exc}")

        wheel_target = out_dir / wheel.name
        assets = [(wheel, wheel_target)]
        if checkpoint:
            assets.extend([
                (staging / "model.pt", out_dir / "model.pt"),
                (thresholds, out_dir / "thresholds.json"),
            ])
        try:
            # Check the complete set before publishing any of it. In
            # particular, do not add model.pt and only then discover that an
            # existing thresholds file conflicts.
            for source, target in assets:
                asset_status(source, target, force=args.force)
            statuses = [
                publish_asset(source, target, force=args.force)
                for source, target in assets
            ]
        except FileExistsError as exc:
            parser.error(str(exc))
        wheel_status = statuses[0]
        if checkpoint:
            model_status, thresholds_status = statuses[1:]

    print(f"LibraryTranscribe v{version} release assets: {out_dir}")
    print(f"  {wheel_target.name} ({wheel_status})")
    if checkpoint:
        print(f"  model.pt ({model_status}; "
              f"{before:.0f} MB training -> {after:.0f} MB inference)")
        print(f"  thresholds.json ({thresholds_status})")
    else:
        print("  model.pt + thresholds.json: pending")


if __name__ == "__main__":
    main()
