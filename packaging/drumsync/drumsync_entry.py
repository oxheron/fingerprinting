"""Executable entry point for the frozen DrumSync service."""

from drumsync.service import main


if __name__ == "__main__":
    raise SystemExit(main())
