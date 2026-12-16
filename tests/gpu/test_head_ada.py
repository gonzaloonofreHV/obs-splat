# SPDX-License-Identifier: Apache-2.0
"""Check Ada's 64-channel heads against the PyTorch convolution paths."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("pitch", [136, 160])
@torch.inference_mode()
def test_ada_heads(pitch: int) -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.motion.convolutions import _SHAPES, head_convs, heads_reference

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(71)
        data = torch.randn(4, 11, 19, pitch, dtype=torch.bfloat16, device="cuda")
        data[..., 136:] = torch.nan  # Padding must never participate in an MMA.
        x = data[..., :136].permute(0, 3, 1, 2)
        feat = torch.randn(2, 64, 11, 19, dtype=x.dtype, device="cuda")
        rgb = torch.rand(2, 3, 11, 19, device="cuda")
        weights = [torch.randn(s, device="cuda") * 0.02 for s in _SHAPES]
        biases = [torch.randn(s[0], device="cuda") * 0.1 for s in _SHAPES]
        args = (x, feat, rgb, weights, biases)
        got = torch.compile(head_convs, backend="eager", fullgraph=True)(*args)
        for actual, expected in zip(got, heads_reference(*args), strict=True):
            err = (actual.float() - expected.float()).abs()
            assert actual.dtype == expected.dtype and err.max() < 0.02 and err.mean() < 0.0001


@torch.inference_mode()
def test_ada_guided_hidden() -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.encoders.rvrt.guided_offset import offset_features, offset_features_reference

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(20)
        x = torch.randn(2, 13, 17, 400, device="cuda", dtype=torch.bfloat16)[..., :388]
        shapes = [(64, 388, 1, 1)] + [(64, 64, 3, 3)] * 4
        weights = [torch.randn(s, device="cuda") * 0.025 for s in shapes]
        biases = [torch.randn(64, device="cuda") * 0.1 for _ in shapes]
        args = x, weights, biases
        got = torch.compile(offset_features, backend="eager", fullgraph=True)(*args)
        err = (got.float() - offset_features_reference(*args).float()).abs()
        assert err.max() < 0.02 and err.mean() < 0.0001


@torch.inference_mode()
def test_ada_sector_alignment() -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.motion.packed import pack_motion, pack_reference

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(35)
        feat = torch.randn(1, 4, 11, 19, 64, device="cuda", dtype=torch.bfloat16).permute(0, 1, 4, 2, 3)
        flows = [torch.randn(1, 3, 2, 11, 19, device="cuda") for _ in range(2)]
        args = feat, *flows, torch.tensor(0.3, device="cuda"), torch.tensor(0.2, device="cuda"), 0.0625, True
        packed = torch.compile(pack_motion, backend="eager", fullgraph=True)(*args, aligned=True)
        assert packed[0].stride(-1) == 160
        torch.testing.assert_close(packed, pack_motion(*args), atol=0, rtol=0)
        ref = pack_reference(*args, aligned=True)
        assert (packed[0].float() - ref[0].float()).abs().mean() < 1e-5


@torch.inference_mode()
def test_ada_frame_features() -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.encoders.rvrt.guided_offset import feature_reference, frame_features

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(19)
        x = torch.randn(2, 13, 17, 128, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(64, 128, 1, 1, device="cuda") * 0.05
        b = torch.randn(64, device="cuda") * 0.1
        actual = torch.compile(frame_features, backend="eager", fullgraph=True)(x, w, b)
        error = (actual.float() - feature_reference(x, w, b).float()).abs()
        assert actual.dtype == x.dtype and error.mean() < 1e-5 and error.max() < 0.016
