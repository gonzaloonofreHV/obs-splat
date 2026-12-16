from __future__ import annotations

import pytest
import torch

from obssplat.cpu import ops


@pytest.mark.parametrize("want_means", [False, True])
def test_deform_attn_flow_bf16_operands(want_means):
    """BF16 q / keys / values: the FP32 kernel's values on the same operands converted to FP32 (exact conversion)."""
    gen = torch.Generator().manual_seed(141)
    n, clip, h, w, heads, kh, kw = 2, 2, 6, 9, 4, 3, 3
    c = heads * 16
    groups = 2 * heads
    q = torch.randn(n, h, w, c, generator=gen).bfloat16()
    k = torch.randn(n // clip, clip, h, w, c, generator=gen).bfloat16()
    v = torch.randn(n // clip, clip, h, w, c, generator=gen).bfloat16()
    t = torch.tanh(torch.randn(n, h, w, clip * groups * kh * kw * 2, generator=gen))
    flow = torch.randn(n, h, w, clip, 2, generator=gen) * 2
    args = (t, flow, 2.0, kh, kw, heads, groups, clip, want_means)
    out, means = ops.deform_attn_flow_nhwc(q, k, *args, v)
    ref, ref_means = ops.deform_attn_flow_nhwc(q.float(), k.float(), *args, v.float())
    assert out.dtype == torch.float32
    assert torch.equal(out, ref) and torch.equal(means, ref_means)
    rout, _ = ops.deform_attn_flow_nhwc_reference(q, k, *args, v)
    torch.testing.assert_close(out, rout, rtol=1e-4, atol=1e-4)


def test_deform_attn_flow_bf16_output():
    """out_bf16: the FP32 output rounded to BF16 (round to nearest even), as a following BF16 linear rounds it."""
    gen = torch.Generator().manual_seed(142)
    n, clip, h, w, heads, kh, kw = 2, 2, 5, 8, 4, 3, 3
    c, groups = heads * 32, 2 * heads
    q = torch.randn(n, h, w, c, generator=gen).bfloat16()
    k = torch.randn(n // clip, clip, h, w, c, generator=gen).bfloat16()
    v = torch.randn(n // clip, clip, h, w, c, generator=gen).bfloat16()
    t = torch.tanh(torch.randn(n, h, w, clip * groups * kh * kw * 2, generator=gen))
    flow = torch.randn(n, h, w, clip, 2, generator=gen)
    args = (t, flow, 2.0, kh, kw, heads, groups, clip, True, v)
    out, means = ops.deform_attn_flow_nhwc(q, k, *args, True)
    ref, ref_means = ops.deform_attn_flow_nhwc(q, k, *args)
    assert (
        out.dtype == torch.bfloat16
        and torch.equal(out, ref.to(torch.bfloat16))
        and torch.equal(means, ref_means)
    )
