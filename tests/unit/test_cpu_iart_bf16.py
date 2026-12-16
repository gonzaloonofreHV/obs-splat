from __future__ import annotations

import torch

from obssplat.cpu import modules, ops
from obssplat.models.encoders.iart_align import ImplicitWarp


def test_implicit_warp_attn_bf16_kv():
    """BF16 ky / vy: the FP32 kernel's values on the same operands converted to FP32 (exact conversion)."""
    gen = torch.Generator().manual_seed(151)
    n, h, w, c, heads = 2, 6, 7, 32, 4
    query = torch.randn(n * h * w, c, generator=gen)
    ky = torch.randn(n * h * w, c, generator=gen).bfloat16()
    vy = torch.randn(n * h * w, c, generator=gen).bfloat16()
    kc, vc = torch.randn(4, c, generator=gen), torch.randn(4, c, generator=gen)
    flow = torch.randn(n, h, w, 2, generator=gen) * 2
    offsets = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    out = ops.implicit_warp_attn(query, ky, vy, kc, vc, flow, offsets, heads)
    assert torch.equal(
        out, ops.implicit_warp_attn(query, ky.float(), vy.float(), kc, vc, flow, offsets, heads)
    )
    ref = ops.implicit_warp_attn_reference(query, ky, vy, kc, vc, flow, offsets, heads)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_implicit_warp_native_bf16_kv():
    torch.manual_seed(152)
    warp = ImplicitWarp(32, 4).eval()
    y, x = torch.randn(2, 7, 10, 32), torch.randn(2, 7, 10, 32)
    flow = torch.randn(2, 7, 10, 2) * 2
    with torch.no_grad():
        modules.use_bf16_linears(warp)
        modules.use_native_implicit_warp(warp, bf16_kv=True)
        assert warp.native["bf16_kv"]
        out = warp(y, x, flow)
        warp.native["bf16_kv"] = False
        ref = warp(y, x, flow)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
