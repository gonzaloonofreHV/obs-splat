from __future__ import annotations

import pytest
import torch

from obssplat.cpu import modules, ops
from obssplat.models.flow import raft
from obssplat.runtime import cpu_conv


@pytest.mark.parametrize(
    ("cin", "cout", "k", "stride", "act"),
    [
        (2, 128, 7, 1, ops.ACT_RELU),
        (3, 64, 7, 2, ops.ACT_NONE),
        (1, 32, 3, 1, ops.ACT_NONE),
        (4, 16, 5, 2, ops.ACT_RELU),
    ],
)
def test_conv2d_direct_matches_reference(cin, cout, k, stride, act):
    gen = torch.Generator().manual_seed(97)
    x = torch.randn(3, cin, 13, 22, generator=gen)
    w, b = torch.randn(cout, cin, k, k, generator=gen) * 0.2, torch.randn(cout, generator=gen)
    out = ops.conv2d_direct_f32(x, w, b, stride, k // 2, k // 2, act)
    ref = ops.conv2d_direct_f32_reference(x, w, b, stride, k // 2, k // 2, act)
    assert out.shape == ref.shape and out.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    # non-contiguous input, no bias
    xt = torch.randn(3, 22, 13, cin, generator=gen).permute(0, 3, 2, 1)
    torch.testing.assert_close(
        ops.conv2d_direct_f32(xt, w, None, stride, k // 2, k // 2, act),
        ops.conv2d_direct_f32_reference(xt, w, None, stride, k // 2, k // 2, act),
        rtol=1e-5,
        atol=1e-5,
    )


def test_cpu_conv_direct_module():
    torch.manual_seed(98)
    conv = torch.nn.Conv2d(3, 64, 7, stride=2, padding=3)
    x = torch.randn(2, 3, 32, 40)
    with torch.no_grad():
        ref = conv(x)
        cpu_conv.use_cpu_conv(conv)
        modules.use_native_fp32_convs(conv)
        assert conv._direct
        torch.testing.assert_close(conv(x), ref, rtol=1e-5, atol=1e-5)


def _flow() -> raft.RAFTFlow:
    torch.manual_seed(99)
    flow = raft.RAFTFlow(iters=3).eval()
    cpu_conv.use_cpu_conv(flow)
    modules.use_bf16_convs(flow)
    modules.use_native_raft_gru(flow.raft)
    modules.use_native_fp32_convs(flow)
    assert flow.raft.update_block.motion_encoder.convflow1[0]._direct
    return flow


def test_update_loop_parts_match_plain_motion_encoder(monkeypatch):
    """With the direct flow convolution the motion features as parts (ReLU in the convolution) give exactly the
    flows of torchvision's motion encoder on the same layers."""
    flow = _flow()
    frames = torch.rand(1, 3, 3, 20, 36, generator=torch.Generator().manual_seed(100))
    with torch.no_grad():
        parts = flow(frames)
        monkeypatch.setattr(modules.NativeSepConvGRU, "motion_parts", staticmethod(lambda enc, f, c: None))
        plain = flow(frames)
    assert torch.equal(parts.fwd, plain.fwd) and torch.equal(parts.bwd, plain.bwd)
