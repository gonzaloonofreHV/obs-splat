"""Spatially tiled ``ClipModel.video`` for inputs larger than one GPU pass.

One encode of a 20-input window fits this GPU up to LR ~800×450; security-camera inputs are
720p–4MP. ``tiled_video`` splits every streaming window (``ClipModel.windows``) into overlapping LR
tiles: each tile is encoded with ``halo`` extra LR pixels of context on every side, its targets are
rendered, the tile's own box is cut out of the output, and neighbouring boxes are blended with linear
ramps over ``overlap`` LR pixels (weights sum to one everywhere). Frames that fit one tile take
``ClipModel.video`` unchanged. The yielded chunks follow ``video``'s protocol: float RGB
``[n, 3, s·h, s·w]`` in output-frame order; a window's outputs are accumulated in groups of at most
``max_group_bytes`` (re-encoding the tiles per group only when a window's outputs exceed it).
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn.functional as F

from obssplat.models.clip_model import CORE_SCALE, ClipModel


def starts(length: int, tile: int, overlap: int) -> list[int]:
    """Tile origins covering [0, length): stride tile − overlap, the last flush with the end."""
    if not 0 <= overlap < tile:
        raise ValueError(f"need 0 <= overlap < tile, got {overlap}, {tile}")
    if length <= tile:
        return [0]
    out = list(range(0, length - tile + 1, tile - overlap))
    if out[-1] != length - tile:
        out.append(length - tile)
    return out


def tile_boxes(h: int, w: int, tile: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """LR boxes (y0, x0, y1, x1) of the tiles of an h × w frame."""
    return [
        (y, x, min(y + tile, h), min(x + tile, w))
        for y in starts(h, tile, overlap)
        for x in starts(w, tile, overlap)
    ]


def blend_weights(
    box: tuple[int, int, int, int], h: int, w: int, scale: int, overlap: int, device=None
) -> torch.Tensor:
    """``[s·(y1 − y0), s·(x1 − x0)]`` weights of a box's output: linear ramps over the overlap with
    the neighbouring boxes (none at the frame border); the sum over all boxes is positive everywhere."""
    axes = []
    for lo, hi, length in ((box[0], box[2], h), (box[1], box[3], w)):
        axis = torch.ones((hi - lo) * scale, device=device)
        n = min(overlap * scale, len(axis) // 2)
        if n:
            ramp = torch.arange(1, n + 1, device=device, dtype=torch.float32) / (n + 1)
            if lo > 0:
                axis[:n] = ramp
            if hi < length:
                axis[-n:] = ramp.flip(0)
        axes.append(axis)
    return axes[0][:, None] * axes[1][None, :]


@torch.no_grad()
def tiled_video(
    model: ClipModel,
    lr: torch.Tensor,
    space_scale: int,
    time_scale: int,
    exposure: torch.Tensor | None = None,
    targets: tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    tile: int = 448,
    overlap: int = 32,
    halo: int = 16,
    max_group_bytes: int = 8 << 30,
) -> Iterator[torch.Tensor]:
    """``ClipModel.video`` with spatial tiling (see the module docstring)."""
    frames = lr.float() / 255.0 if lr.dtype == torch.uint8 else lr  # [T, 3, h, w]
    num_in, _, h, w = frames.shape
    if max(h, w) <= tile:
        yield from model.video(lr, space_scale, time_scale, exposure, targets)
        return
    if halo < 0:
        raise ValueError(f"halo must be non-negative, got {halo}")
    if exposure is not None:
        if len(exposure) != num_in:
            raise ValueError(f"exposure for {len(exposure)} frames, the clip has {num_in}")
        exposure = exposure.to(frames.device, torch.float32)
    s, dev = space_scale, frames.device
    total = (num_in - 1) * time_scale + 1
    boxes = tile_boxes(h, w, tile, overlap)
    weights = [blend_weights(b, h, w, s, overlap, dev) for b in boxes]
    norm = torch.zeros(h * s, w * s, device=dev)
    for (y0, x0, y1, x1), wt in zip(boxes, weights, strict=True):
        norm[y0 * s : y1 * s, x0 * s : x1 * s] += wt
    if not bool((norm > 0).all()):
        raise RuntimeError("tile plan leaves output pixels uncovered")
    if targets is not None:
        t_int = targets[0].to(dev).long()
        t_tau = targets[1].to(dev).float()
        if t_int.numel() and (
            int(t_int.min()) < 0 or int(t_int.max()) > num_in - 2 or bool((t_int.diff() < 0).any())
        ):
            raise ValueError("target intervals must be ascending and within [0, T − 2]")
    group = max(1, int(max_group_bytes // (3 * h * s * w * s * 4)))
    # boxes by their encoded context (box + halo, clipped to the frame): boxes whose contexts coincide
    # (a frame barely wider than one tile) read the same patch, so its encode and renders are shared
    contexts: dict[tuple[int, int, int, int], list] = {}
    for (y0, x0, y1, x1), wt in zip(boxes, weights, strict=True):
        ctx = (max(0, y0 - halo), max(0, x0 - halo), min(h, y1 + halo), min(w, x1 + halo))
        contexts.setdefault(ctx, []).append(((y0, x0, y1, x1), wt))
    with model.autocast(dev):
        for w0, w1, own0, own1 in model.windows(num_in):
            if targets is None:
                n = torch.arange(own0 * time_scale, min(own1 * time_scale, total), device=dev)
                interval, tau = n // time_scale - w0, (n % time_scale).float() / time_scale
            else:
                sel = (t_int >= own0) & (t_int < own1)
                interval, tau = t_int[sel] - w0, t_tau[sel]
            for g0 in range(0, len(tau), group):
                iv, ta = interval[g0 : g0 + group], tau[g0 : g0 + group]
                out = torch.zeros(len(ta), 3, h * s, w * s, device=dev)
                for (cy0, cx0, cy1, cx1), members in contexts.items():
                    patch = frames[w0:w1, :, cy0:cy1, cx0:cx1].unsqueeze(0)
                    window = None if exposure is None else exposure[w0:w1].unsqueeze(0)
                    if hasattr(model, "stream_encode"):
                        state = model.stream_encode(patch, window)
                    elif model.uses_exposure:
                        state = model.encode(patch, exposure=window)
                    else:
                        state = model.encode(patch)
                    chunk = (
                        model.render_batch_size(cy1 - cy0, cx1 - cx0, s, len(ta))
                        if hasattr(model, "render_batch_size")
                        else model.render_chunk
                    )
                    for c0 in range(0, len(ta), chunk):
                        c1 = c0 + chunk
                        if model.renders_scale(s):
                            o = model._render_padded(state, iv[c0:c1], ta[c0:c1], time_scale, scale=s)
                        else:
                            o = model._render_padded(state, iv[c0:c1], ta[c0:c1], time_scale)
                            if s != CORE_SCALE:
                                o = F.interpolate(
                                    o,
                                    size=((cy1 - cy0) * s, (cx1 - cx0) * s),
                                    mode="bicubic",
                                    antialias=s < CORE_SCALE,
                                )
                        for (y0, x0, y1, x1), wt in members:
                            oy, ox = (y0 - cy0) * s, (x0 - cx0) * s
                            crop = o[:, :, oy : oy + (y1 - y0) * s, ox : ox + (x1 - x0) * s]
                            out[c0:c1, :, y0 * s : y1 * s, x0 * s : x1 * s] += crop.float() * wt
                    del state
                yield out / norm


@torch.no_grad()
def roi_video(
    model: ClipModel,
    lr: torch.Tensor,
    box: tuple[int, int, int, int],
    space_scale: int,
    time_scale: int,
    exposure: torch.Tensor | None = None,
    *,
    halo: int = 16,
    tile: int = 448,
    overlap: int = 32,
) -> Iterator[torch.Tensor]:
    """Region-of-interest render: the LR box (y0, x0, y1, x1) at ``space_scale`` with
    ``halo`` LR pixels of spatial context, e.g. a plate at ×8 next to a cheap full-frame ×2 pass.
    Chunks ``[n, 3, s·(y1 − y0), s·(x1 − x0)]``; boxes larger than ``tile`` are tiled."""
    _, _, h, w = lr.shape
    y0, x0, y1, x1 = box
    if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
        raise ValueError(f"ROI {box} outside the {h}×{w} frame")
    cy0, cx0, cy1, cx1 = max(0, y0 - halo), max(0, x0 - halo), min(h, y1 + halo), min(w, x1 + halo)
    s = space_scale
    oy, ox = (y0 - cy0) * s, (x0 - cx0) * s
    patch = lr[:, :, cy0:cy1, cx0:cx1]
    for out in tiled_video(model, patch, s, time_scale, exposure, tile=tile, overlap=overlap, halo=halo):
        yield out[:, :, oy : oy + (y1 - y0) * s, ox : ox + (x1 - x0) * s]
