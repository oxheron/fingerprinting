#!/usr/bin/env python3
"""Build the three LibraryTranscribe GitHub release assets."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from strip_checkpoint import strip_checkpoint


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "librarytranscribe.py"
CLASS_NAMES = {
    "kick", "snare", "sidestick", "hihat_closed", "hihat_open",
    "tom_low", "tom_mid", "tom_high", "crash", "ride", "perc",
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
        if not isinstance(values[name], (int, float)) or
        not 0.0 <= float(values[name]) <= 1.0
    )
    if invalid:
        raise ValueError(
            "thresholds must be numeric values from 0 to 1 for: "
            + ", ".join(invalid))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build wheel, stripped model, and thresholds release assets.")
    parser.add_argument("checkpoint", type=Path,
                        help="training checkpoint to strip (for example best.pt)")
    parser.add_argument("thresholds", type=Path,
                        help="calibrated thresholds.json from the same run")
    parser.add_argument("--out-dir", type=Path,
                        help="asset directory (default: dist/librarytranscribe-vVERSION)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite same-named assets already in the directory")
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint.expanduser().resolve()
    thresholds = args.thresholds.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")
    if not thresholds.is_file():
        parser.error(f"thresholds not found: {thresholds}")
    validate_thresholds(thresholds)

    version = project_version()
    out_dir = (args.out_dir or
               ROOT / "dist" / f"librarytranscribe-v{version}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed_assets = [out_dir / "model.pt", out_dir / "thresholds.json"]
    if not args.force:
        existing = [path for path in fixed_assets if path.exists()]
        existing.extend(out_dir.glob(f"librarytranscribe-{version}-*.whl"))
        if existing:
            parser.error(
                "release assets already exist; pass --force to replace them: "
                + ", ".join(str(path) for path in existing))

    with tempfile.TemporaryDirectory(prefix="librarytranscribe-release-") as tmp:
        staging = Path(tmp)
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(staging), str(ROOT)],
            check=True,
        )
        wheels = list(staging.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"expected one wheel, found {len(wheels)} in {staging}")
        before, after = strip_checkpoint(checkpoint, staging / "model.pt")

        wheel_target = out_dir / wheels[0].name
        shutil.copy2(wheels[0], wheel_target)
        shutil.copy2(staging / "model.pt", out_dir / "model.pt")
        shutil.copy2(thresholds, out_dir / "thresholds.json")

    print(f"LibraryTranscribe v{version} release assets: {out_dir}")
    print(f"  {wheel_target.name}")
    print(f"  model.pt ({before:.0f} MB training -> {after:.0f} MB inference)")
    print("  thresholds.json")


if __name__ == "__main__":
    main()
