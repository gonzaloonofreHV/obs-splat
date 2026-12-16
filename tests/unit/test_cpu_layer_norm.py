from __future__ import annotations

import pytest
import torch
from torch import nn

from obssplat.cpu import modules, ops
from obssplat.models.encoders.rvrt import layers


@pytest.mark.parametrize("shape", [(5, 128), (2, 3, 7, 64), (1, 12)])
def test_layer_norm_f32_matches_reference(shape):
    g = torch.Generator().manual_seed(7)
    x = torch.randn(shape, generator=g) * 3 + 1
    w, b = torch.randn(shape[-1], generator=g), torch.randn(shape[-1], generator=g)
    res = torch.randn(shape, generator=g)
    for r in (None, res):
        out = ops.layer_norm_f32(x, w, b, 1e-5, r)
        assert out.shape == x.shape
        torch.testing.assert_close(out, ops.layer_norm_f32_reference(x, w, b, 1e-5, r), rtol=1e-5, atol=1e-5)


def test_layer_norm_f32_fake():
    x = torch.randn(2, 4, 16)
    with torch._subclasses.fake_tensor.FakeTensorMode() as mode:
        out = ops.layer_norm_f32(
            mode.from_tensor(x), mode.from_tensor(torch.ones(16)), mode.from_tensor(torch.zeros(16)), 1e-5
        )
    assert out.shape == x.shape


def test_rstb_body_native_norms_match():
    torch.manual_seed(8)
    stage = layers.RSTBWithInputConv(16, 32, 1, 2, 2, (2, 8, 8)).eval()
    with torch.no_grad():
        for n in (stage.norm_in, stage.norm_out):
            n.weight.normal_(1, 0.2)
            n.bias.normal_(0, 0.2)
    modules.use_bf16_linears(stage.blocks)
    x, res = torch.randn(1, 2, 9, 11, 32), torch.randn(1, 2, 9, 11, 32)
    previous = layers._native_norms
    try:
        with torch.no_grad():
            layers.set_native_norms(False)
            ref = stage.body(x, residual=res)
            assert torch.equal(ref, res + stage.body(x))
            layers.set_native_norms(True)
            out = stage.body(x, residual=res)
    finally:
        layers.set_native_norms(previous)
    # the norms agree to FP32 rounding; the BF16 transformer blocks in between can flip a BF16 rounding
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


def test_native_norms_skip_other_norms():
    stage = layers.RSTBWithInputConv(16, 32, 1, 2, 2, (2, 8, 8)).eval()
    stage.norm_out = nn.Identity()
    assert not stage._norms_native(torch.randn(1, 2, 8, 8, 32))
