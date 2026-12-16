# SPDX-License-Identifier: Apache-2.0
"""Check the sm_120 warp-MMA convolutions inside the two registered heads."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="requires sm_120"
)


@pytest.mark.parametrize("pitch", [136, 160])
@torch.inference_mode()
def test_frame_head_routes(pitch):
    from obssplat.models.motion.convolutions import _SHAPES, head_convs, heads_reference

    use_ieee_fp32()
    torch.manual_seed(12)
    n, h, w = 2, 7, 37
    x = torch.randn(2 * n, h, w, pitch, device="cuda", dtype=torch.bfloat16)[..., :136].permute(0, 3, 1, 2)
    feat = torch.randn(n, 64, h, w, device="cuda", dtype=x.dtype)
    rgb = torch.rand(n, 3, h, w, device="cuda")
    weights = [torch.zeros(shape, device="cuda") for shape in _SHAPES]
    biases = [torch.randn(shape[0], device="cuda") * 0.1 for shape in _SHAPES]
    # Route single taps across the 128-pixel tile boundary and the last
    # eight input channels. No reduction-order differences are possible.
    for weight in weights:
        oc, ic, k, _ = weight.shape
        index = torch.arange(oc, device="cuda")
        weight[index, ic - 1 - index, index % k, index // k % k] = 1.0
    args = x, feat, rgb, weights, biases
    actual = torch.compile(head_convs, backend="eager", fullgraph=True)(*args)
    assert actual[0].dtype == torch.float32 and actual[1].dtype == torch.bfloat16
    torch.testing.assert_close(actual, heads_reference(*args), atol=0, rtol=0)


@torch.inference_mode()
def test_aligned_pack():
    from obssplat.models.motion.packed import pack_motion, pack_reference

    torch.manual_seed(55)
    feat = torch.randn(1, 4, 13, 17, 64, device="cuda", dtype=torch.bfloat16).permute(0, 1, 4, 2, 3)
    flows = [torch.randn(1, 3, 2, 13, 17, device="cuda") for _ in range(2)]
    args = feat, *flows, torch.tensor(0.3, device="cuda"), torch.tensor(0.2, device="cuda"), 0.0625, True
    aligned = torch.compile(pack_motion, backend="eager", fullgraph=True)(*args, aligned=True)
    assert aligned[0].stride(-1) == 160
    torch.testing.assert_close(aligned, pack_motion(*args), rtol=0, atol=0)
    ref = pack_reference(*args, aligned=True)
    assert (aligned[0].float() - ref[0].float()).abs().mean() < 1e-5


@pytest.mark.parametrize("h,w", [(1, 19), (13, 17)])
@torch.inference_mode()
def test_guided_hidden_convs(h, w):
    from obssplat.models.encoders.rvrt.guided_offset import offset_features, offset_features_reference

    use_ieee_fp32()
    torch.manual_seed(45)
    x = torch.randn(2, h, w, 388, device="cuda", dtype=torch.bfloat16)
    shapes = [(64, 388, 1, 1)] + [(64, 64, 3, 3)] * 4
    weights = [torch.randn(shape, device="cuda") * 0.03 for shape in shapes]
    biases = [torch.randn(64, device="cuda") * 0.1 for _ in shapes]
    args = x, weights, biases
    got = torch.compile(offset_features, backend="eager", fullgraph=True)(*args)
    ref = offset_features_reference(*args)
    err = (got.float() - ref.float()).abs()
    assert err.mean() < 1e-4 and err.max() < 0.016
