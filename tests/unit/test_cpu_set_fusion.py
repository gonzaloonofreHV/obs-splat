from __future__ import annotations

import pytest
import torch

from obssplat.cpu import modules, ops
from obssplat.models import fusion as fusion_mod
from obssplat.models.fusion import SetFusion


def _fusion(seed: int) -> SetFusion:
    torch.manual_seed(seed)
    f = SetFusion(map_ch=20, embed=64, rgb_slice=slice(16, 19)).eval()
    with torch.no_grad():  # non-trivial logits (the released init has small weights)
        f.logits.weight.mul_(4)
    return f


def _inputs(b: int, n: int, h: int, w: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    maps = torch.randn(b, n, 20, 4 * h, 4 * w, generator=gen)
    log_cov = torch.randn(b, n, 1, 4 * h, 4 * w, generator=gen) * 8  # beyond the clamp range too
    dt = torch.rand(b, n, generator=gen)
    return maps, log_cov, dt


@pytest.mark.parametrize("shape", [(2, 2, 5, 9), (3, 2, 4, 8), (1, 3, 3, 6), (2, 1, 2, 4)])
def test_set_fusion_matches_reference(shape):
    b, n, h, w = shape
    f = _fusion(41)
    maps, log_cov, dt = _inputs(b, n, h, w, 42)
    conv0, _, conv1 = f.embed
    p = ops.pack_set_fusion(
        conv0.weight, conv0.bias, conv1.weight, conv1.bias, f.logits.weight, f.logits.bias
    )
    lo, hi = fusion_mod.LOG_COVERAGE_RANGE
    with torch.no_grad():
        fused, base = ops.set_fusion(
            maps.flatten(0, 1), log_cov.flatten(0, 1), dt.flatten(), n, p["w0"], p["b0"], p["w1"], p["b1"],
            p["wl"], p["bl"], p["n_logits"], 16, lo, hi,
        )  # fmt: skip
        rf, rb = ops.set_fusion_reference(
            maps.flatten(0, 1), log_cov.flatten(0, 1), dt.flatten(), n, conv0.weight, conv0.bias, conv1.weight,
            conv1.bias, f.logits.weight, f.logits.bias, 16, lo, hi,
        )  # fmt: skip
    assert fused.shape == (b, 4 * 64, h, w) and base.shape == (b, 3, 4 * h, 4 * w)
    # FP32 throughout: only the summation order differs
    torch.testing.assert_close(fused, rf, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(base, rb, rtol=1e-5, atol=1e-5)


def test_set_fusion_module_native():
    f = _fusion(43)
    maps, log_cov, dt = _inputs(2, 2, 6, 10, 44)
    with torch.no_grad():
        ref_fused, ref_base = f(maps, log_cov, dt)
        modules.use_native_fusion(f)
        assert f.native is not None
        fused, base = f(maps, log_cov, dt)
    torch.testing.assert_close(fused, ref_fused, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(base, ref_base, rtol=1e-5, atol=1e-5)
    assert "native" not in f.state_dict()


def test_set_fusion_fake():
    maps = torch.randn(4, 20, 8, 12)
    with torch._subclasses.fake_tensor.FakeTensorMode() as mode:
        fm = mode.from_tensor(maps)
        p = ops.pack_set_fusion(
            torch.randn(64, 337, 1, 1), torch.randn(64), torch.randn(64, 64, 1, 1), torch.randn(64),
            torch.randn(17, 64, 1, 1), torch.randn(17),
        )  # fmt: skip
        fused, base = ops.set_fusion(
            fm, mode.from_tensor(torch.randn(4, 1, 8, 12)), mode.from_tensor(torch.rand(4)), 2,
            *(mode.from_tensor(p[k]) for k in ("w0", "b0", "w1", "b1", "wl", "bl")), 17, 16, -10.0, 5.0,
        )  # fmt: skip
    assert fused.shape == (2, 256, 2, 3) and base.shape == (2, 3, 8, 12)
