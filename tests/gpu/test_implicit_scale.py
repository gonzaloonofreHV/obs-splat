# SPDX-License-Identifier: Apache-2.0
"""Checks for the FP32 learned-scale MLP."""

from __future__ import annotations

import pytest
import torch


@pytest.fixture(autouse=True)
def _local_rng():
    # Random module initialization and input generation must not seed later tests.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        yield


@pytest.mark.parametrize("size", [(30, 42), (40, 56), (33, 68)])
@torch.no_grad()
def test_implicit_scale(size):
    from obssplat.models.decoders.implicit_scale import implicit_reference, implicit_scale
    from obssplat.utils.precision import use_ieee_fp32

    use_ieee_fp32()
    torch.manual_seed(13)
    n, h, w = 2, 5, 7
    oh, ow = size
    f = torch.randn(n, h, w, 64, device="cuda").permute(0, 3, 1, 2)
    base = torch.randn(n, 3, oh, ow, device="cuda")
    ys = (torch.arange(oh, device="cuda") + 0.5) * h / oh - 0.5
    xs = (torch.arange(ow, device="cuda") + 0.5) * w / ow - 0.5
    params = [
        torch.randn(*shape, device="cuda") * 0.2 for shape in [(64, 3), (64,), (64, 64), (64,), (3, 64), (3,)]
    ]
    args = (f, base, ys, xs, *params)

    def run(*args):
        return implicit_scale(*args)

    got = torch.compile(run, backend="eager", fullgraph=True)(*args)
    torch.testing.assert_close(got, implicit_reference(*args), rtol=3e-6, atol=3e-6)


def test_complete_scale_head():
    from obssplat.models.decoders.scale_head import ScaleHead
    from obssplat.utils.precision import use_ieee_fp32

    use_ieee_fp32()
    torch.manual_seed(17)
    mod = ScaleHead(192).cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
    with torch.no_grad():
        mod.mlp[-1].weight.normal_(std=0.14)
        mod.mlp[-1].bias.normal_(std=0.1)
    feat = torch.randn(3, 9, 11, 192, device="cuda").permute(0, 3, 1, 2)
    core = torch.randn(3, 36, 44, 3, device="cuda").permute(0, 3, 1, 2)
    with torch.enable_grad():
        ref = mod(feat, core, (63, 79))
    with torch.no_grad():
        out = mod(feat, core, (63, 79))
    torch.testing.assert_close(out, ref, rtol=3e-6, atol=3e-6)
