# SPDX-License-Identifier: Apache-2.0
"""Check direct sm_120 FiLM convolution, TMA padding and the full stack."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="requires sm_120"
)


@pytest.mark.parametrize("modulate", [True, False])
@torch.inference_mode()
def test_sm120_conv_tiles(modulate):
    from obssplat.models.decoders.film_hopper import conv_reference, film_conv

    use_ieee_fp32()
    torch.manual_seed(21)
    x = torch.randn(2, 7, 29, 192, device="cuda", dtype=torch.bfloat16).permute(0, 3, 1, 2)
    bias = torch.randn(192, device="cuda") * 0.1
    operand = torch.randn(2, 384, device="cuda", dtype=x.dtype) if modulate else torch.randn_like(x)
    # One tap per channel: cover all kernel positions and both filter slabs
    # without any rounding differences due to accumulation order.
    w = torch.zeros(192, 192, 3, 3, device="cuda")
    c = torch.arange(192, device=x.device)
    w[c, (13 * c + 7) % 192, c // 3 % 3, c % 3] = 1.0
    args = (x, w, bias, operand, modulate)
    actual = torch.compile(film_conv, backend="eager", fullgraph=True)(*args)
    torch.testing.assert_close(actual, conv_reference(*args), atol=0, rtol=0)


@torch.inference_mode()
def test_sm120_film_stack():
    from obssplat.models.decoders.film_hopper import film_stack, stack_reference

    use_ieee_fp32()
    torch.manual_seed(12)
    x = torch.randn(3, 9, 23, 192, device="cuda", dtype=torch.bfloat16).permute(0, 3, 1, 2)
    cond = torch.randn(3, 64, device=x.device, dtype=x.dtype)
    weights = [torch.randn(192, 3, 3, 192, device=x.device).permute(0, 3, 1, 2) * 0.012 for _ in range(6)]
    biases = [torch.randn(192, device=x.device) * 0.1 for _ in weights]
    fw = [torch.randn(384, 64, device=x.device) / 16 for _ in range(3)]
    fb = [torch.randn(384, device=x.device) * 0.1 for _ in fw]
    args = (x, cond, weights, biases, fw, fb)
    saved = x.clone()
    ref = stack_reference(*args)
    run = torch.compile(film_stack, fullgraph=True, backend="eager")
    out = run(*args)
    assert out.dtype == ref.dtype and out.is_contiguous(memory_format=torch.channels_last)
    err = (out.float() - ref.float()).abs()
    assert err.mean() < 0.00025 and err.max() < 0.032
    torch.testing.assert_close(x, saved, rtol=0, atol=0)
    torch.testing.assert_close(run(*args), out, rtol=0, atol=0)
