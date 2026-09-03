#!/usr/bin/env python3
"""Strip a training checkpoint down to what inference needs.

LibraryTranscribe reads only ``checkpoint["model"]`` and the model section of
its configuration. Dropping optimizer, scheduler, and training bookkeeping
roughly halves the release download.

Usage:
  python scripts/strip_checkpoint.py <drumtranscribe>/runs/full_current/best.pt model.pt
"""

import argparse
from pathlib import Path


def strip_checkpoint(checkpoint, out):
    """Write an inference-only checkpoint and return its before/after MiB."""
    import torch

    checkpoint = Path(checkpoint)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    slim = {"model": ckpt["model"], "config": ckpt.get("config", {})}
    torch.save(slim, out)
    return checkpoint.stat().st_size / 2**20, out.stat().st_size / 2**20


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Strip a training checkpoint down to what inference needs.")
    parser.add_argument("checkpoint", help="Training checkpoint (best.pt)")
    parser.add_argument("out", help="Slim inference checkpoint to write")
    args = parser.parse_args(argv)

    before, after = strip_checkpoint(args.checkpoint, args.out)
    print(f"{args.checkpoint} ({before:.0f} MB) -> {args.out} ({after:.0f} MB)")


if __name__ == "__main__":
    main()
