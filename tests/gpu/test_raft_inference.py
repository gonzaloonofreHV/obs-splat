# SPDX-License-Identifier: Apache-2.0
"""Checks for RAFT's paired, CUDA inference path."""

from __future__ import annotations

import torch


@torch.no_grad()
def test_lookup():
    from obssplat.models.flow.correlation import lookup, lookup_reference

    torch.manual_seed(4)
    n, h, w = 2, 21, 26
    pyramid = [torch.randn(n * h * w, 1, h >> i, w >> i, device="cuda") for i in range(4)]
    xy = torch.rand(n, h, w, 2, device="cuda").permute(0, 3, 1, 2) * w * 1.2 - 4
    xy[:, 0, ::3] = 0
    xy[:, 1, 1::3] = h - 1

    def run(x, levels):
        return lookup(x, levels)

    out = torch.compile(run, backend="eager", fullgraph=True)(xy, pyramid)
    ref = lookup_reference(xy, pyramid)
    assert out.is_contiguous(memory_format=torch.channels_last)
    err = (out.float() - ref.float()).abs()
    assert err.max() <= 0.016 and err.mean() < 5e-6


@torch.no_grad()
def test_recurrence():
    from obssplat.models.flow.raft import _coords_grid, load_raft
    from obssplat.models.flow.recurrence import parameters, recurrence, recurrence_reference
    from obssplat.utils.precision import use_ieee_fp32

    use_ieee_fp32()
    torch.manual_seed(8)
    block = load_raft().update_block.eval().cuda().to(memory_format=torch.channels_last)
    ws, bs = parameters(block)
    h = torch.randn(2, 128, 17, 20, device="cuda").tanh()
    ctx = torch.randn_like(h).relu()
    xy = _coords_grid(2, 17, 20, h.device)
    pyr = [torch.randn(2 * 17 * 20, 1, 17 >> i, 20 >> i, device="cuda") for i in range(4)]
    args = (h, ctx, xy, pyr, ws, bs, 3)
    old = h.clone()

    def run(*inputs):
        return recurrence(*inputs)

    out = torch.compile(run, backend="eager", fullgraph=True)(*args)
    ref = recurrence_reference(*args)
    torch.testing.assert_close(h, old, atol=0, rtol=0)
    for x, y in zip(out, ref, strict=True):
        err = (x - y).abs()
        assert err.max() < 0.01 and err.mean() < 0.0001


def test_bidirectional_chunks(monkeypatch):
    from obssplat.models.flow import raft
    from obssplat.utils.precision import use_ieee_fp32

    use_ieee_fp32()
    monkeypatch.setattr(raft, "_PRECISION", "bf16")
    torch.manual_seed(45)
    # Two clips, incomplete last chunk, and both replicate-padding and final crop.
    model = (
        raft.RAFTFlow(iters=2, max_pairs=4)
        .cuda()
        .eval()
        .requires_grad_(False)
        .to(memory_format=torch.channels_last)
    )
    frames = torch.rand(2, 4, 3, 97, 131, device="cuda")
    with torch.no_grad():
        paired = model(frames)
    first, second = frames[:, :-1].flatten(0, 1), frames[:, 1:].flatten(0, 1)
    with torch.enable_grad():
        separate = model.pair_flow(torch.cat((first, second)), torch.cat((second, first))).reshape(
            2, 2, 3, 2, 97, 131
        )
    for got, want in zip((paired.fwd, paired.bwd), separate, strict=True):
        err = (got - want).abs()
        assert err.mean() < 0.002 and err.max() < 0.02


@torch.no_grad()
def test_convex_flow():
    from obssplat.models.flow.upsampling import convex_flow, convex_reference

    def run(f, m):
        return convex_flow(f, m)

    compiled = torch.compile(run, backend="eager", fullgraph=True)
    for dtype in (torch.bfloat16, torch.float32):
        flow = torch.randn(3, 11, 17, 2, device="cuda").permute(0, 3, 1, 2)
        mask = torch.randn(3, 22, 17, 576, device="cuda", dtype=dtype)[:, ::2].permute(0, 3, 1, 2)
        torch.testing.assert_close(compiled(flow, mask), convex_reference(flow, mask), atol=5e-6, rtol=2e-6)
