# SPDX-License-Identifier: Apache-2.0
"""Cover cells containing zero, a partial set, and a full tile of ReLU crossings."""

from __future__ import annotations

import pytest
import torch


@pytest.mark.parametrize("mode", ["positive", "negative", "mixed", "random"])
def test_affine_scale(mode):
    from obssplat.models.decoders.affine_scale import affine_reference, affine_scale8
    from obssplat.utils.precision import use_ieee_fp32

    use_ieee_fp32()
    torch.manual_seed(119)
    n, h, w = 2, 7, 13
    f = torch.randn(n, h, w, 64, device="cuda").permute(0, 3, 1, 2)
    base = torch.randn(n, 8 * h, 8 * w, 3, device="cuda").permute(0, 3, 1, 2)
    params = [torch.randn(*s, device="cuda") * 0.15 for s in ((64, 3), (64,), (64, 64), (64,), (3, 64), (3,))]
    if mode != "random":
        f.fill_({"positive": 2.0, "negative": -2.0, "mixed": 0.0}[mode])
        params[0][:, 0] = 1.0
        params[0][:, 1:] = 0.0
        params[1].zero_()
    args = f, base, *params
    got = torch.compile(affine_scale8, backend="eager", fullgraph=True)(*args)
    torch.testing.assert_close(got, affine_reference(*args), rtol=3e-6, atol=3e-6)
