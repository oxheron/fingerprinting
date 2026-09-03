#!/usr/bin/env python3
"""Strip a training checkpoint down to what inference needs.

LibraryTranscribe reads only ``checkpoint["model"]`` and the model section of
its configuration. Dropping optimizer, scheduler, and training bookkeeping
roughly halves the release download.

Usage:
  python scripts/strip_checkpoint.py <drumtranscribe>/runs/full_current/best.pt model.pt
"""

import argparse
from collections.abc import Mapping
from pathlib import Path


def strip_checkpoint(checkpoint, out, expected_classes=None):
    """Write an inference-only checkpoint and return its before/after MiB."""
    import torch

    checkpoint = Path(checkpoint)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, Mapping):
        raise ValueError("checkpoint root must be a mapping")
    model = ckpt.get("model")
    if not isinstance(model, Mapping) or not model:
        raise ValueError("checkpoint must contain a non-empty 'model' state dict")
    config = ckpt.get("config", {})
    if not isinstance(config, Mapping):
        raise ValueError("checkpoint 'config' must be a mapping")
    if expected_classes is not None:
        head_weight = model.get("head.weight")
        head_bias = model.get("head.bias")
        weight_shape = getattr(head_weight, "shape", ())
        bias_shape = getattr(head_bias, "shape", ())
        if (not weight_shape or not bias_shape or
                weight_shape[0] != expected_classes or
                bias_shape[0] != expected_classes):
            raise ValueError(
                "checkpoint output head does not match the expected "
                f"{expected_classes} model classes")
    slim = {"model": model, "config": config}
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
