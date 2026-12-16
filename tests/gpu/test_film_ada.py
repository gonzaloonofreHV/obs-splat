# SPDX-License-Identifier: Apache-2.0
"""Ada direct convolutions: image padding, partial row tiles and stack scratch reuse."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@torch.inference_mode()
def test_film_ada() -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.decoders.film_hopper import conv_reference, film_conv, film_stack, stack_reference

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(24)
        x = torch.randn(2, 11, 23, 192, device="cuda", dtype=torch.bfloat16).permute(0, 3, 1, 2)
        saved = x.clone()
        weights = [torch.randn(192, 3, 3, 192, device="cuda").permute(0, 3, 1, 2) * 0.012 for _ in range(4)]
        biases = [torch.randn(192, device="cuda") * 0.1 for _ in weights]
        cond = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)
        fw = [torch.randn(384, 64, device="cuda") / 16 for _ in range(2)]
        fb = [torch.randn(384, device="cuda") * 0.1 for _ in fw]
        for modulate in (True, False):
            operand = torch.randn(2, 384, device="cuda", dtype=x.dtype) if modulate else x
            args = (x, weights[0], biases[0], operand, modulate)
            actual = film_conv(*args)
            assert actual.is_contiguous(memory_format=torch.channels_last)
            error = (actual.float() - conv_reference(*args).float()).abs()
            assert error.mean() < 1e-5 and error.max() < 0.063
        params = (x, cond, weights, biases, fw, fb)
        result = torch.compile(film_stack, backend="eager", fullgraph=True)(*params)
        err = (result.float() - stack_reference(*params).float()).abs()
        assert err.mean() < 0.00025 and err.max() < 0.032
        torch.testing.assert_close(x, saved, atol=0, rtol=0)


@pytest.mark.parametrize("packed", [True, False])
@torch.inference_mode()
def test_ada_rgb(packed: bool) -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.decoders.film_ada import head_reference, rgb_head

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(53)
        x = torch.randn(2, 11, 23, 192, device="cuda", dtype=torch.bfloat16).permute(0, 3, 1, 2)
        w = torch.randn(48, 192, 3, 3, device="cuda") * 0.012
        b = torch.randn(48, device="cuda") * 0.01
        base = torch.rand((2, 11, 23, 3, 16) if packed else (2, 3, 44, 92), device="cuda")
        out = torch.compile(rgb_head, backend="eager", fullgraph=True)(x, w, b, base)
        err = (out - head_reference(x, w, b, base)).abs()
        assert out.dtype == torch.float32 and err.mean() < 1e-5 and err.max() < 0.02
