"""Inference throughput of ``obssplat.upscale`` on prepared clips.

    python3 benchmarks/inference.py --weights obssplat.safetensors --input clips.npz [--output out.npy] [--warmup 1]

Input: an NPZ file with

- ``frames``: uint8 ``[K, T, H, W, 3]``, K clips of T RGB frames each
- ``scale``, ``time_scale``: ints
- ``exposure``: float32 ``[K]``, the exposure fraction of every frame of a clip, 0 when unknown

Each clip is upscaled once, end to end: from uint8 frames in host memory to uint8 output frames in host
memory. ``--warmup`` untimed passes over a mirrored copy of the first clip come first (kernel
compilation and autotuning happen there). Prints JSON with ``ms_per_frame`` (one sample per clip),
``frames`` and ``seconds``; ``--output`` writes the outputs of all clips, concatenated in clip order, as
one uint8 ``[K·N, s·H, s·W, 3]`` NPY array.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import obssplat


def run_clip(model, frames: np.ndarray, scale: int, time_scale: int, exposure: float) -> np.ndarray:
    e = float(exposure) if exposure > 0 else None
    return np.concatenate(list(obssplat.upscale(model, frames, scale, time_scale, exposure=e)))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    data = np.load(args.input)
    clips, exposures = data["frames"], data["exposure"]
    scale, time_scale = int(data["scale"]), int(data["time_scale"])
    if clips.ndim != 5 or len(exposures) != len(clips):
        raise SystemExit(f"bad input: frames {clips.shape}, exposure {exposures.shape}")

    cuda = args.device.startswith("cuda")
    if not cuda:
        threads = os.environ.get("TORCH_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")
        if threads is not None and threads.isdigit() and int(threads) > 0:
            torch.set_num_threads(int(threads))
    model = obssplat.load_model(args.weights, args.device)
    for _ in range(args.warmup):
        run_clip(model, np.ascontiguousarray(clips[0][:, :, ::-1]), scale, time_scale, exposures[0])

    outputs, ms_per_frame, seconds = [], [], []
    for frames, exposure in zip(clips, exposures, strict=True):
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = run_clip(model, frames, scale, time_scale, exposure)
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        outputs.append(out)
        seconds.append(elapsed)
        ms_per_frame.append(1000.0 * elapsed / len(out))

    if args.output:
        with open(args.output, "wb") as f:
            np.save(f, np.concatenate(outputs))
    print(
        json.dumps(
            {
                "ms_per_frame": ms_per_frame,
                "frames": [len(o) for o in outputs],
                "seconds": seconds,
                "output_shape": list(outputs[0].shape[1:]),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
