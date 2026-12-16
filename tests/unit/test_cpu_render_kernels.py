from __future__ import annotations

import pytest
import torch

from obssplat.cpu import ops
from obssplat.models.splat import reference as splat_ref


@pytest.mark.parametrize("lr_hw", [(5, 40), (4, 37)])
def test_splat_fwd_column_chunks_match_reference(lr_hw):
    """HR widths spanning several column chunks (and a partial last one), with points straddling the chunk
    borders and the image border."""
    gen = torch.Generator().manual_seed(61)
    h, w = lr_hw
    b, c, n = 2, 20, h * w
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij"
    )
    lr = torch.stack([xs, ys], -1).reshape(1, n, 2) + torch.randn(b, n, 2, generator=gen) * 3
    pos = splat_ref.lr_to_hr(lr)
    payload = torch.randn(b, n, c, generator=gen)
    weight = torch.rand(b, n, generator=gen)
    hw = (4 * h, 4 * w)
    taps = splat_ref.gaussian_taps(1.0, 3, torch.float32)
    out = ops.splat_fwd(payload, pos, weight, hw[0], hw[1], taps, 1e-6)
    ref = ops.splat_fwd_reference(payload, pos, weight, hw[0], hw[1], taps, 1e-6)
    for o, r in zip(out, ref, strict=True):
        torch.testing.assert_close(o, r, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("ow", [64, 61, 13])
def test_scale_head_mlp_pixel_tiles_match_reference(ow):
    """Output rows of whole and partial 8-pixel tiles."""
    gen = torch.Generator().manual_seed(62)
    n, h, w, oh = 2, 4, 9, 11
    feat = torch.randn(n, h, w, 64, generator=gen)
    iy = torch.randint(0, h, (oh,), generator=gen)
    ix = torch.randint(0, w, (ow,), generator=gen)
    dy, dx = torch.rand(oh, generator=gen) - 0.5, torch.rand(ow, generator=gen) - 0.5
    pos_w, pos_b = torch.randn(64, 3, generator=gen), torch.randn(64, generator=gen)
    w1, b1 = torch.randn(64, 64, generator=gen) * 0.2, torch.randn(64, generator=gen)
    w2, b2 = torch.randn(3, 64, generator=gen) * 0.2, torch.randn(3, generator=gen)
    up = torch.rand(n, 3, oh, ow, generator=gen)
    args = (feat, iy, ix, dy, dx, 0.125, pos_w, pos_b, w1, b1, w2, b2, up)
    torch.testing.assert_close(
        ops.scale_head_mlp(*args), ops.scale_head_mlp_reference(*args), rtol=1e-5, atol=1e-5
    )
