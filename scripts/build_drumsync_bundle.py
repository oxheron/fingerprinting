#!/usr/bin/env python3
"""Build and smoke-test the host-native DrumSync one-directory helper."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


FINGERPRINTING_ROOT = Path(__file__).resolve().parent.parent
SUPERPROJECT_ROOT = FINGERPRINTING_ROOT.parent
BUILD_PROJECT = FINGERPRINTING_ROOT / "packaging" / "drumsync"
SPEC = BUILD_PROJECT / "drumsync-service.spec"


def helper_path(dist_dir: Path) -> Path:
    return dist_dir / "drumsync-service" / "drumsync-service"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build the frozen DrumSync helper for the current host")
    parser.add_argument(
        "--dist-dir", type=Path, default=SUPERPROJECT_ROOT / "build",
        help="parent output directory (default: coco-clapper/build)")
    parser.add_argument(
        "--work-dir", type=Path,
        help="temporary build directory (default: DIST_DIR/pyinstaller-work)")
    args = parser.parse_args(argv)

    if sys.platform not in {"darwin", "linux"}:
        parser.error("DrumSync bundles are supported only on macOS and Linux")

    uv = shutil.which("uv")
    if uv is None:
        parser.error("uv is required to create the isolated bundle environment")

    dist_dir = args.dist_dir.expanduser().resolve()
    work_dir = (args.work_dir or dist_dir / "pyinstaller-work").expanduser().resolve()
    environment_dir = dist_dir / "drumsync-build-environment"
    dist_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    environment = os.environ.copy()
    # The repository may already have its source-development .venv active.
    # uv should use only the private, reproducible bundle environment below.
    environment.pop("VIRTUAL_ENV", None)
    environment["UV_PROJECT_ENVIRONMENT"] = str(environment_dir)
    subprocess.run([
        uv, "run", "--frozen", "--project", str(BUILD_PROJECT),
        "pyinstaller", "--noconfirm", "--clean",
        "--distpath", str(dist_dir),
        "--workpath", str(work_dir),
        str(SPEC),
    ], check=True, cwd=FINGERPRINTING_ROOT, env=environment)

    helper = helper_path(dist_dir)
    if not helper.is_file():
        raise RuntimeError(f"PyInstaller did not create {helper}")

    # --help imports the complete service graph, including the dynamically
    # loaded audfprint matcher, without requiring a database or audio device.
    subprocess.run(
        [str(helper), "--help"], check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"DrumSync helper: {helper}")


if __name__ == "__main__":
    main()
