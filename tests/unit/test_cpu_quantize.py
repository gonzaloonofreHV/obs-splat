from __future__ import annotations

import numpy as np
import torch

from obssplat import api
from obssplat.cpu import ops


def test_quantize_rgb_nhwc_matches_reference():
    gen = torch.Generator().manual_seed(101)
    x = torch.rand(2, 3, 7, 37, generator=gen) * 1.4 - 0.2  # out-of-range values clamp
    x[0, 0, 0, :8] = (torch.arange(8.0) + 0.5) / 255  # exact halves round up
    out = ops.quantize_rgb_nhwc(x)
    assert out.dtype == torch.uint8 and out.shape == (2, 7, 37, 3) and out.is_contiguous()
    assert torch.equal(out, ops.quantize_rgb_nhwc_reference(x))
    assert torch.equal(out, api.quantize(x).permute(0, 2, 3, 1))
    xt = torch.rand(2, 19, 33, 3, generator=gen).permute(0, 3, 1, 2)  # channels-last input
    assert torch.equal(ops.quantize_rgb_nhwc(xt), ops.quantize_rgb_nhwc_reference(xt))


def test_output_frames_match_quantize():
    gen = torch.Generator().manual_seed(102)
    chunk = torch.rand(3, 3, 16, 48, generator=gen)
    out = api._output_frames(chunk)
    assert isinstance(out, np.ndarray) and out.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(out, api.quantize(chunk).permute(0, 2, 3, 1).numpy())
