"""Triton kernels against their PyTorch references (forward and, where differentiable, backward)."""

from __future__ import annotations

import pytest
import torch

from obssplat.models import fusion
from obssplat.models.encoders.rvrt import deform_attn, deform_attn_triton, layers, window_attn_triton
from obssplat.models.splat import kernels, reference
from obssplat.utils.precision import use_ieee_fp32

use_ieee_fp32()
DEV = "cuda"


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


@pytest.mark.parametrize("hw", [(24, 40), (45, 60)])
def test_splat_matches_reference(hw):
    g = torch.Generator(device="cpu").manual_seed(0)
    b, n, c = 3, hw[0] * hw[1] // 16, 20
    payload = torch.randn(b, n, c, generator=g).to(DEV).requires_grad_()
    pos = (torch.rand(b, n, 2, generator=g) * torch.tensor([hw[1], hw[0]]) - 1).to(DEV).requires_grad_()
    weight = torch.rand(b, n, generator=g).to(DEV).requires_grad_()
    x_ref, log_ref = reference.splat(payload, pos, weight, hw)
    x, log = kernels.splat(payload, pos, weight, hw)
    assert _rel(x, x_ref) < 1e-5 and _rel(log, log_ref) < 1e-5
    grads_ref = torch.autograd.grad((x_ref.sum() + log_ref.sum()), (payload, pos, weight))
    grads = torch.autograd.grad((x.sum() + log.sum()), (payload, pos, weight))
    for got, want in zip(grads, grads_ref, strict=True):
        assert _rel(got, want) < 1e-4


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_deform_attn_matches_reference(dtype):
    g = torch.Generator(device="cpu").manual_seed(0)
    b, clip, c, h, w, heads, groups = 2, 2, 256, 12, 20, 8, 16
    assert deform_attn_triton.supported(c, heads, groups)
    q = torch.randn(b * clip, 1, c, h, w, generator=g).to(DEV, dtype)
    kv = torch.randn(b, clip, 2 * c, h, w, generator=g).to(DEV, dtype)
    offset = (torch.randn(b * clip, clip * groups * 9 * 2, h, w, generator=g) * 3).to(DEV)
    out = deform_attn.deform_attn(q, kv, offset, (3, 3), heads, groups, clip)
    ref = deform_attn.deform_attn_reference(q.float(), kv.float(), offset, (3, 3), heads, groups, clip)
    assert out.dtype == torch.float32
    assert _rel(out, ref) < 1e-5


@pytest.mark.parametrize("shifted", [False, True])
def test_window_attention_matches_sdpa(shifted):
    g = torch.Generator(device="cpu").manual_seed(0)
    dim, heads, window = 128, 4, (2, 8, 8)
    shift = (1, 4, 4) if shifted else (0, 0, 0)
    stl = layers.STL(dim, heads, window, shift).to(DEV)
    x = torch.randn(1, 4, 16, 24, dim, generator=g).to(DEV)
    regions = layers._shift_regions(4, 16, 24, window, shift, x.device) if shifted else None
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        layers.set_attention_impl("sdpa")
        ref = stl(x, regions).float()
        layers.set_attention_impl("triton")
        out = stl(x, regions).float()
    assert window_attn_triton.supported(128, dim // heads)
    assert (out - ref).abs().max() < 0.05  # BF16 attention, different summation order


def test_fusion_tokens_match_aten():
    g = torch.Generator(device="cpu").manual_seed(0)
    module = fusion.SetFusion(20, 64, rgb_slice=slice(16, 19)).to(DEV)
    maps = torch.randn(3, 2, 20, 48, 64, generator=g).to(DEV)
    log_cov = (torch.randn(3, 2, 1, 48, 64, generator=g) * 4).to(DEV)
    dt = torch.rand(3, 2, generator=g).to(DEV)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        fusion.set_tokens_impl("aten")
        ref_tokens, ref_base = module(maps, log_cov, dt)
        fusion.set_tokens_impl("triton")
        tokens, base = module(maps, log_cov, dt)
    assert torch.equal(tokens.float(), ref_tokens.float())
    assert torch.equal(base, ref_base)
