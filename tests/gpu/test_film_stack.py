# SPDX-License-Identifier: Apache-2.0
"""Numerics of the decoder's channels-last FiLM/skip convolution epilogues."""

from __future__ import annotations

import pytest
import torch


@pytest.mark.parametrize("modulate", [True, False])
def test_epilogue(modulate):
    from obssplat.models.decoders.film import epilogue_reference, film_epilogue

    torch.manual_seed(12)
    conv = torch.randn(3, 192, 5, 17, device="cuda", dtype=torch.bfloat16).contiguous(
        memory_format=torch.channels_last
    )
    bias = torch.randn(192, device="cuda")
    operand = torch.randn(3, 384, device="cuda", dtype=torch.bfloat16) if modulate else torch.randn_like(conv)
    ref = epilogue_reference(conv, bias, operand, modulate)
    actual = torch.compile(film_epilogue, backend="eager", fullgraph=True)(conv, bias, operand, modulate)
    assert actual.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)


@pytest.mark.parametrize("modulate", [True, False])
@torch.inference_mode()
def test_direct_conv(modulate):
    from obssplat.models.decoders.film import film_conv

    if film_conv is None or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper TMA im2col")
    from obssplat.models.decoders.film_hopper import conv_reference
    from obssplat.utils.precision import use_ieee_fp32

    use_ieee_fp32()
    torch.manual_seed(31)
    x = torch.randn(2, 13, 19, 192, device="cuda", dtype=torch.bfloat16).permute(0, 3, 1, 2)
    w = torch.randn(192, 192, 3, 3, device="cuda").contiguous(memory_format=torch.channels_last) * 0.024
    b = torch.randn(192, device="cuda") * 0.1
    op = torch.randn(2, 384, device="cuda", dtype=torch.bfloat16) if modulate else torch.randn_like(x)
    args = (x, w, b, op, modulate)
    out = torch.compile(film_conv, backend="eager", fullgraph=True)(*args)
    ref = conv_reference(*args)
    diff = (out.float() - ref.float()).abs()
    assert out.dtype == ref.dtype and diff.mean() < 1e-5 and diff.max() < 0.063


@torch.inference_mode()
def test_film_stack():
    from obssplat.models.decoders.film import film_conv, film_stack

    if film_stack is None or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper TMA im2col")
    from obssplat.models.decoders.film_hopper import stack_reference
    from obssplat.utils.precision import use_ieee_fp32

    use_ieee_fp32()
    torch.manual_seed(11)
    weights = [torch.randn(192, 3, 3, 192, device="cuda").permute(0, 3, 1, 2) * 0.012 for _ in range(6)]
    biases = [torch.randn(192, device="cuda") * 0.1 for _ in weights]
    fw = [torch.randn(384, 64, device="cuda") / 16 for _ in range(3)]
    fb = [torch.randn(384, device="cuda") * 0.1 for _ in fw]
    run = torch.compile(film_stack, backend="eager", fullgraph=True)
    for _ in range(2):
        x = torch.randn(3, 9, 23, 192, device="cuda", dtype=torch.bfloat16).permute(0, 3, 1, 2)
        cond = torch.randn(3, 64, device="cuda", dtype=torch.bfloat16)
        saved = x.clone()
        args = (x, cond, weights, biases, fw, fb)
        out, ref = run(*args), stack_reference(*args)
        err = (out.float() - ref.float()).abs()
        # A direct convolution and cuDNN may differ at BF16 rounding boundaries;
        # compare after six convolutions as well as checking scratch reuse exactly.
        assert err.mean() < 0.00025 and err.max() < 0.032
        coeff = torch.nn.functional.linear(cond, torch.cat(fw).bfloat16(), torch.cat(fb).bfloat16())
        separate = x
        for i, gamma_beta in enumerate(coeff.split(384, dim=1)):
            inner = film_conv(separate, weights[2 * i], biases[2 * i], gamma_beta, True)
            separate = film_conv(inner, weights[2 * i + 1], biases[2 * i + 1], separate, False)
        torch.testing.assert_close(out, separate, atol=0, rtol=0)
        torch.testing.assert_close(x, saved, atol=0, rtol=0)
