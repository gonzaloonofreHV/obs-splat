from __future__ import annotations

import pytest
import torch

from obssplat.cpu import modules, ops
from obssplat.models.encoders.rvrt import layers


def _stl(dim, heads, window, shift, seed):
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


def _args(stl, x, table, win, sh, mask=None):
    a, m = stl.attn, stl.mlp
    return (
        x, stl.norm1.weight, stl.norm1.bias, stl.norm1.eps, a.qkv._bf16_weight, a.qkv.bias, table, a.heads,
        list(win), list(sh), a.proj._bf16_weight, a.proj.bias, stl.norm2.weight, stl.norm2.bias, stl.norm2.eps,
        m.fc1._bf16_weight, m.fc1.bias, m.fc1.out_features, m.fc2._bf16_weight, m.fc2.bias, mask,
    )  # fmt: skip


@pytest.mark.parametrize("shape", [(1, 2, 20, 13), (1, 2, 16, 24)])
def test_stl_fused_mask_forms_the_class_tables(shape):
    """``mask`` [8, N, N] with the bias [1, heads, N, N] gives the result of the precombined tables (the same FP32
    sums), and the reference agrees."""
    window, shift = (2, 8, 8), (1, 4, 4)
    stl = _stl(128, 4, window, shift, 41)
    x = torch.randn(*shape, 128, generator=torch.Generator().manual_seed(42))
    win, sh = layers.window_size_for(shape[1:], window, shift)
    n = win[0] * win[1] * win[2]
    padded = tuple(-(-s // win[i]) * win[i] for i, s in enumerate(shape[1:]))
    masks = layers._shift_regions(*padded, win, sh, x.device).masks.reshape(8, n, n)
    bias = stl.attn.bias(n).detach().float().contiguous()
    with torch.no_grad():
        combined = ops.stl_fused(
            *_args(stl, x, (bias.unsqueeze(0) + masks.unsqueeze(1)).contiguous(), win, sh)
        )
        formed = ops.stl_fused(*_args(stl, x, bias.unsqueeze(0), win, sh, masks))
        ref = ops.stl_fused_reference(
            x, stl.norm1.weight, stl.norm1.bias, stl.norm1.eps, stl.attn.qkv.weight, stl.attn.qkv.bias,
            bias.unsqueeze(0), 4, list(win), list(sh), stl.attn.proj.weight, stl.attn.proj.bias, stl.norm2.weight,
            stl.norm2.bias, stl.norm2.eps, stl.mlp.fc1.weight, stl.mlp.fc1.bias, stl.mlp.fc2.weight,
            stl.mlp.fc2.bias, masks,
        )  # fmt: skip
    assert torch.equal(formed, combined)
    torch.testing.assert_close(formed, ref, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("shift", [(0, 0, 0), (1, 4, 4)])
def test_packed_window_bias_matches_op_by_op(shift):
    """With the bias packed at load (``use_native_window_bias``) the fused layer still equals the op-by-op path."""
    window = (2, 8, 8)
    stl = _stl(128, 4, window, shift, 43)
    modules.use_native_window_bias(stl)
    assert stl.attn.native_bias is not None and stl.attn.native_bias.is_contiguous()
    x = torch.randn(1, 2, 20, 24, 128, generator=torch.Generator().manual_seed(44))
    win, sh = layers.window_size_for(x.shape[1:4], window, shift)
    padded = tuple(-(-s // win[i]) * win[i] for i, s in enumerate(x.shape[1:4]))
    mask = layers._shift_regions(*padded, win, sh, x.device) if any(sh) else None
    previous = layers._attention_impl
    try:
        layers.set_attention_impl("native")
        with torch.no_grad():
            fused = stl(x, mask)
            layers.set_fused_stl(False)
            unfused = stl(x, mask)
    finally:
        layers.set_fused_stl(True)
        layers.set_attention_impl(previous)
    assert torch.equal(fused, unfused)


def test_stl_fused_fake_with_mask():
    x = torch.randn(1, 2, 8, 8, 32)
    with torch._subclasses.fake_tensor.FakeTensorMode() as mode:
        fx = mode.from_tensor(x)
        w = torch.empty(32 * 96, dtype=torch.bfloat16)
        out = ops.stl_fused(
            fx, torch.empty(32), torch.empty(32), 1e-5, w, None, torch.empty(1, 2, 128, 128), 2, [2, 8, 8],
            [1, 4, 4], torch.empty(32 * 32, dtype=torch.bfloat16), None, torch.empty(32), torch.empty(32), 1e-5,
            torch.empty(32 * 64, dtype=torch.bfloat16), None, 64, torch.empty(64 * 32, dtype=torch.bfloat16), None,
            torch.empty(8, 128, 128),
        )  # fmt: skip
    assert out.shape == x.shape and out.dtype == x.dtype
