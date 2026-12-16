"""Chunked and optionally activation-checkpointed target rendering for fine-tuning."""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


def render_targets(
    model,
    state,
    interval: torch.Tensor,
    tau: torch.Tensor,
    *,
    scale: int = 4,
    chunk: int | None = None,
    use_checkpoint: bool = False,
) -> torch.Tensor:
    """Renders per-clip targets ``interval, tau [B, M]`` → ``[B, M, 3, s·H, s·W]``.

    Splitting into chunks of ``chunk`` targets with ``use_checkpoint=True`` bounds peak render
    activation memory so fine-tuning fits comfortably on 12–24 GB consumer GPUs.
    """
    if interval.ndim != 2:
        raise ValueError(f"expected per-clip targets [B, M], got {tuple(interval.shape)}")
    b, m = interval.shape
    step = m if chunk is None else max(1, min(int(chunk), m))
    outs = []
    for start in range(0, m, step):
        iv = interval[:, start : start + step]
        ta = tau[:, start : start + step]

        def run(iv=iv, ta=ta):
            return model.render(state, iv, ta, scale=scale)

        out = checkpoint(run, use_reentrant=False) if use_checkpoint else run()
        outs.append(out.unflatten(0, (b, iv.shape[1])))
    return torch.cat(outs, dim=1)
