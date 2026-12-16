from __future__ import annotations

import pytest
import torch

from obssplat.cpu import modules, ops
from obssplat.models.encoders.rvrt import layers


def _stl(dim: int, heads: int, window, shift, seed: int) -> layers.STL:
    torch.manual_seed(seed)
    stl = layers.STL(dim, heads, window, shift).eval()
    with torch.no_grad():
        stl.attn.relative_position_bias_table.normal_()
        for norm in (stl.norm1, stl.norm2):
            norm.weight.normal_(1.0, 0.2)
            norm.bias.normal_(0.0, 0.2)
    modules.use_bf16_linears(stl)
    modules.use_native_modules(stl)
    return stl


CASES = [
    ((1, 2, 16, 16), 32, 2, (2, 8, 8), (0, 0, 0)),
    ((1, 2, 20, 13), 32, 2, (2, 8, 8), (1, 4, 4)),  # padded H and W, shifted
    ((2, 3, 9, 24), 64, 2, (1, 8, 8), (0, 4, 4)),  # one-frame windows, padded H, shifted
    ((1, 2, 16, 24), 128, 4, (2, 8, 8), (1, 4, 4)),  # the encoder's width and heads
]


@pytest.mark.parametrize("case", CASES)
def test_stl_fused_matches_op_by_op(case):
    shape, dim, heads, window, shift = case
    stl = _stl(dim, heads, window, shift, 31)
    x = torch.randn(*shape, dim, generator=torch.Generator().manual_seed(32))
    d, h, w = shape[1:]
    win, sh = layers.window_size_for((d, h, w), window, shift)
    padded = tuple(-(-s // win[i]) * win[i] for i, s in enumerate((d, h, w)))
    mask = layers._shift_regions(*padded, win, sh, x.device) if any(sh) else None
    previous = layers._attention_impl
    try:
        layers.set_attention_impl("native")
        with torch.no_grad():
            assert stl._fused_native(x, mask) is not None
            fused = stl(x, mask)
            layers.set_fused_stl(False)
            unfused = stl(x, mask)
    finally:
        layers.set_fused_stl(True)
        layers.set_attention_impl(previous)
    # the same arithmetic per token as the op-by-op native path (linear_bf16, window_attention_grid, mlp_bf16)
    assert torch.equal(fused, unfused)


@pytest.mark.parametrize("case", CASES)
def test_stl_fused_matches_reference(case):
    shape, dim, heads, window, shift = case
    stl = _stl(dim, heads, window, shift, 33)
    x = torch.randn(*shape, dim, generator=torch.Generator().manual_seed(34))
    d, h, w = shape[1:]
    win, sh = layers.window_size_for((d, h, w), window, shift)
    n = win[0] * win[1] * win[2]
    padded = tuple(-(-s // win[i]) * win[i] for i, s in enumerate((d, h, w)))
    bias = stl.attn.bias(n).detach()
    if any(sh):
        mask = layers._shift_regions(*padded, win, sh, x.device)
        table = (bias.unsqueeze(0) + mask.masks.reshape(8, 1, n, n)).contiguous()
    else:
        table = bias.unsqueeze(0).contiguous()
    a, m = stl.attn, stl.mlp
    with torch.no_grad():
        out = ops.stl_fused(
            x, stl.norm1.weight, stl.norm1.bias, stl.norm1.eps, a.qkv._bf16_weight, a.qkv.bias, table, heads,
            list(win), list(sh), a.proj._bf16_weight, a.proj.bias, stl.norm2.weight, stl.norm2.bias, stl.norm2.eps,
            m.fc1._bf16_weight, m.fc1.bias, m.fc1.out_features, m.fc2._bf16_weight, m.fc2.bias,
        )  # fmt: skip
        ref = ops.stl_fused_reference(
            x, stl.norm1.weight, stl.norm1.bias, stl.norm1.eps, a.qkv.weight, a.qkv.bias, table, heads,
            list(win), list(sh), a.proj.weight, a.proj.bias, stl.norm2.weight, stl.norm2.bias, stl.norm2.eps,
            m.fc1.weight, m.fc1.bias, m.fc2.weight, m.fc2.bias,
        )  # fmt: skip
    assert out.shape == x.shape
    torch.testing.assert_close(out, ref, rtol=3e-2, atol=3e-2)


def test_stl_fused_fake():
    x = torch.randn(1, 2, 8, 8, 32)
    with torch._subclasses.fake_tensor.FakeTensorMode() as mode:
        fx = mode.from_tensor(x)
        w = torch.empty(32 * 96, dtype=torch.bfloat16)
        out = ops.stl_fused(
            fx, torch.empty(32), torch.empty(32), 1e-5, w, None, torch.empty(1, 2, 128, 128), 2, [2, 8, 8],
            [0, 0, 0], torch.empty(32 * 32, dtype=torch.bfloat16), None, torch.empty(32), torch.empty(32), 1e-5,
            torch.empty(32 * 64, dtype=torch.bfloat16), None, 64, torch.empty(64 * 32, dtype=torch.bfloat16), None,
        )  # fmt: skip
    assert out.shape == x.shape and out.dtype == x.dtype
