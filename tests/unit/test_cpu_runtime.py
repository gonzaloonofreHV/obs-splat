from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from obssplat.models.fusion import SetFusion, source_tokens
from obssplat.runtime import cpu_conv
from obssplat.runtime.tiled import tiled_video


def test_cpu_conv2d_matches_aten():
    gen = torch.Generator().manual_seed(0)
    cases = [
        ((3, 8, 13, 17), (5, 8, 3, 3), 1, 1, 1),
        ((2, 6, 16, 12), (4, 6, 1, 1), 1, 0, 1),
        ((4, 3, 20, 18), (7, 3, 7, 7), 2, 3, 1),
        ((2, 5, 11, 9), (6, 5, 1, 5), 1, (0, 2), 1),
        ((2, 4, 12, 12), (4, 4, 3, 3), 1, 2, 2),
    ]
    for xs, ws, stride, padding, dilation in cases:
        x = torch.randn(xs, generator=gen)
        w = torch.randn(ws, generator=gen)
        b = torch.randn(ws[0], generator=gen)
        for inp in (x, x.contiguous(memory_format=torch.channels_last)):
            ref = F.conv2d(inp, w, b, stride, padding, dilation)
            out = cpu_conv.conv2d(inp, w, b, stride, padding, dilation)
            assert out.shape == ref.shape
            torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_use_cpu_conv_keeps_parameters():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 2, 1))
    keys = list(model.state_dict())
    x = torch.randn(3, 3, 10, 12)
    with torch.no_grad():
        ref = model(x)
        cpu_conv.use_cpu_conv(model)
        out = model(x)
    assert all(isinstance(m, cpu_conv.CPUConv2d) for m in (model[0], model[2]))
    assert list(model.state_dict()) == keys
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_set_fusion_variance():
    torch.manual_seed(0)
    fusion = SetFusion(map_ch=6, embed=8, rgb_slice=slice(2, 5)).eval()
    maps = torch.randn(2, 3, 6, 8, 12)
    log_cov = torch.randn(2, 3, 1, 8, 12)
    dt = torch.rand(2, 3)
    with torch.no_grad():
        fused, _ = fusion(maps, log_cov, dt)
        e = fusion.embed(source_tokens(maps, log_cov, dt, 4, True)).unflatten(0, (2, 3))
    torch.testing.assert_close(fused[:, 16:24], e.var(1, unbiased=False), rtol=1e-5, atol=1e-6)


def test_source_tokens_cpu_matches_generic():
    from obssplat.models import fusion

    gen = torch.Generator().manual_seed(20)
    maps = torch.randn(2, 3, 5, 8, 12, generator=gen)
    log_cov = torch.randn(2, 3, 1, 8, 12, generator=gen) * 8
    dt = torch.rand(2, 3, generator=gen)
    x = torch.cat([maps, log_cov.clamp(*fusion.LOG_COVERAGE_RANGE)], dim=2)
    tokens = F.pixel_unshuffle(x.flatten(0, 1), 4)
    ref = torch.cat([tokens, dt.reshape(6, 1, 1, 1).expand(-1, 1, 2, 3)], dim=1)
    with torch.no_grad():
        out = fusion.source_tokens(maps, log_cov, dt, 4, True)
    assert torch.equal(out, ref)


class _Echo(nn.Module):
    """A stand-in ClipModel: encode keeps the patch; render returns it upsampled ×4."""

    render_chunk = 2
    uses_exposure = False
    encodes = 0

    def autocast(self, device):
        return torch.autocast(device.type, enabled=False)

    def windows(self, num_in):
        return [(0, num_in, 0, num_in)]

    def encode(self, patch):
        type(self).encodes += 1
        return patch

    def renders_scale(self, s):
        return False

    def _render_padded(self, state, interval, tau, time_scale):
        frames = state[0, interval] * (1 + tau.view(-1, 1, 1, 1))
        return F.interpolate(frames, scale_factor=4, mode="nearest")

    def video(self, *args):
        raise AssertionError("frames larger than one tile take the tiled path")


def test_tiled_shares_identical_contexts():
    torch.manual_seed(0)
    lr = torch.rand(3, 3, 20, 37)
    model = _Echo()
    out = torch.cat(list(tiled_video(model, lr, 4, 1, tile=32, overlap=4, halo=8)))
    # two boxes along W, both with the whole frame as context: one encode
    assert _Echo.encodes == 1
    expected = F.interpolate(lr, scale_factor=4, mode="nearest")
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)
