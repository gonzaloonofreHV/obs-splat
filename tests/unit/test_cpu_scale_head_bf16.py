from __future__ import annotations

import pytest
import torch

from obssplat.cpu import modules, ops
from obssplat.models.decoders import scale_head as sh


def _args(ow, seed=3):
    gen = torch.Generator().manual_seed(seed)
    n, h, w, oh = 2, 5, 7, 19
    feat = torch.randn(n, h, w, 64, generator=gen)
    iy = torch.randint(0, h, (oh,), generator=gen)
    ix = torch.randint(0, w, (ow,), generator=gen)
    dy, dx = torch.rand(oh, generator=gen) - 0.5, torch.rand(ow, generator=gen) - 0.5
    pos_w, pos_b = torch.randn(64, 3, generator=gen), torch.randn(64, generator=gen)
    w1, b1 = torch.randn(64, 64, generator=gen) * 0.2, torch.randn(64, generator=gen)
    w2, b2 = torch.randn(3, 64, generator=gen) * 0.2, torch.randn(3, generator=gen)
    up = torch.rand(n, 3, oh, ow, generator=gen)
    return feat, iy, ix, dy, dx, 0.2, pos_w, pos_b, w1, b1, w2, b2, up


@pytest.mark.parametrize("ow", [16, 45, 3])  # whole tiles, a partial last tile, one partial tile
def test_scale_head_mlp_bf16_matches_reference(ow):
    args = _args(ow)
    w1 = args[8]
    packed = ops.pack_linear_bf16(w1)
    out = ops.scale_head_mlp_bf16(*args[:8], packed, *args[9:])
    ref = ops.scale_head_mlp_bf16_reference(*args)
    # the same BF16 operands up to the rounding of the hidden input (its position terms are fused differently in
    # the reference: a rare BF16 ulp) and FP32 accumulation in another order
    torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)
    # and close to the FP32 head (BF16 rounding of the hidden layer's operands)
    torch.testing.assert_close(out, ops.scale_head_mlp_reference(*args), rtol=5e-2, atol=5e-2)


def test_bf16_scale_head_module():
    torch.manual_seed(4)
    head = sh.ScaleHead(32).eval()
    for p in head.parameters():
        p.data.normal_(0, 0.2)
    feats, core = torch.randn(2, 32, 6, 9), torch.rand(2, 3, 24, 36)
    previous = sh._cpu_impl
    try:
        sh.set_cpu_impl("native")
        with torch.no_grad():
            ref = head(feats, core, (48, 72))
            modules.use_bf16_scale_head(head)
            assert head.bf16_w1 is not None and hasattr(head.proj, "fused")
            out = head(feats, core, (48, 72))
    finally:
        sh.set_cpu_impl(previous)
    torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)


def test_scale_head_mlp_bf16_fake():
    args = _args(16)
    packed = ops.pack_linear_bf16(args[8])
    with torch._subclasses.fake_tensor.FakeTensorMode() as mode:
        fargs = [mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args]
        out = ops.scale_head_mlp_bf16(*fargs[:8], mode.from_tensor(packed), *fargs[9:])
    assert out.shape == args[-1].shape
