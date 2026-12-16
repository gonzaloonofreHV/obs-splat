# SPDX-License-Identifier: Apache-2.0
"""Clip layout, branch order and rounding at RVRT's input convolution."""

from __future__ import annotations

import pytest
import torch


@pytest.mark.parametrize(("branches", "flips", "bias"), [(1, 0, False), (3, 2, True), (5, 5, True)])
def test_plane_convolution(branches, flips, bias):
    hopper = pytest.importorskip("obssplat.models.encoders.rvrt.branch_hopper")
    g = torch.Generator(device="cuda").manual_seed(43)
    x = torch.randn(branches, 6, 13, 17, 128, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(128, (branches + 1) * 128, 3, 3, device="cuda", generator=g) / (branches * 1152) ** 0.5
    b = torch.randn(128, device="cuda", generator=g) if bias else None
    args = (x, w[:, : branches * 128], b, 2, flips)
    ref = hopper.planes_reference(*args)
    actual = hopper.convolve(*args)
    torch.testing.assert_close(actual, ref, atol=0.016, rtol=0.008)
    if branches == 3:

        def run(x, w, b):
            return hopper.convolve(x, w, b, 2, 2)

        torch.testing.assert_close(
            torch.compile(run, fullgraph=True, backend="eager")(*args[:3]), actual, atol=0, rtol=0
        )


@pytest.mark.parametrize(
    ("backward", "t", "h", "w"), [(False, 7, 35, 41), (True, 5, 1, 13), (True, 11, 9, 17), (True, 1, 8, 8)]
)
def test_transition_flows(backward, t, h, w):
    from obssplat.models.encoders.rvrt.branch_flows import branch_flows, flows_reference

    g = torch.Generator(device="cuda").manual_seed(38)
    f = torch.randn(2, t, 2, h, w, device="cuda", generator=g).permute(0, 1, 3, 4, 2) * 2.5
    torch.testing.assert_close(branch_flows(f, backward), flows_reference(f, backward), rtol=1e-5, atol=2e-5)
    if t == 7:

        def run(f):
            return branch_flows(f, False)

        torch.testing.assert_close(
            torch.compile(run, fullgraph=True, backend="eager")(f), branch_flows(f, False), rtol=0, atol=0
        )


@pytest.mark.parametrize(("pad", "broadcast"), [(0, False), (1, True)])
def test_shallow_input(pad, broadcast):
    from obssplat.models.encoders.rvrt.shallow_input import shallow_input, shallow_reference

    g = torch.Generator(device="cuda").manual_seed(54)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=g)

    frames = rand(2, 3, 11, 7, 3).permute(0, 1, 4, 2, 3)
    cond = rand(2, 3, 2, 1, 1).expand(2, 3, 2, 11, 7) if broadcast else rand(2, 3, 2, 11, 7)
    args = (
        frames,
        cond,
        rand(3) * 0.1,
        rand(3).abs() + 0.4,
        rand(128, 3, 3, 3) * 0.1,
        rand(128) * 0.1,
        rand(128, 2, 3, 3) * 0.1,
        rand(128) * 0.1,
        pad,
    )
    expected = shallow_reference(*args)
    actual = shallow_input(*args)
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.008)
    if pad:

        def apply(*xs):
            return shallow_input(*xs, 1)

        torch.testing.assert_close(
            torch.compile(apply, fullgraph=True, backend="eager")(*args[:-1]), actual, rtol=0, atol=0
        )


def test_convolution_operand_store():
    from obssplat.models.encoders.rvrt.layers import RSTBWithInputConv
    from obssplat.models.encoders.rvrt.norm_triton import prepare_windows
    from obssplat.models.encoders.rvrt.window_stack import window_stack, window_stack_reference

    with torch.random.fork_rng(devices=["cuda"]), torch.inference_mode():
        torch.manual_seed(76)
        shape = (1, 2, 13, 15, 128)
        block = RSTBWithInputConv(128, 128, 1, 2, 4, (2, 8, 8)).eval().cuda()
        plan = prepare_windows(block, shape[1:4])
        x, delta, post = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
        args = (x, delta, post, *plan)

        def operand(x, delta, post, gelu, params, cfg, eps):
            return window_stack(x, delta, post, gelu, params, cfg, eps, True)

        actual = torch.compile(operand, backend="eager", fullgraph=True)(*args)
        torch.testing.assert_close(actual, window_stack(*args).bfloat16(), rtol=0, atol=0)
        ref = window_stack_reference(*args, True)
        assert (actual.float() - ref.float()).abs().mean() < 0.002


def test_directional_bank_with_batched_clips(monkeypatch):
    from dataclasses import replace

    from obssplat.models.encoders.iart_triton import iart_pair
    from obssplat.models.encoders.rvrt import model as rvrt

    if torch.cuda.get_device_capability()[0] != 9 or rvrt._plane_conv is None:
        pytest.skip("requires Hopper branch-plane convolution")
    monkeypatch.setattr(rvrt, "_batched_inputs", True)
    monkeypatch.setattr(rvrt, "_iart_pair", iart_pair)
    cfg = replace(rvrt.RVRT128_IART, num_blocks=(1, 1, 1), depths=(1, 1, 1))
    with (
        torch.random.fork_rng(devices=["cuda"]),
        torch.inference_mode(),
        torch.autocast("cuda", torch.bfloat16),
    ):
        torch.manual_seed(53)
        model = rvrt.RVRT(cfg).cuda().to(memory_format=torch.channels_last).eval()
        x = torch.randn(2, 6, 11, 15, 3, device="cuda")
        f, g = (torch.randn(2, 5, 11, 15, 2, device="cuda") for _ in range(2))
        actual, states = model(x, f, g, intermediates=True)
        out = model(x, f, g)
        torch.testing.assert_close(out, actual, rtol=0, atol=0)
        # Compare the within-clip and between-clip order for every branch and both batch items.
        monkeypatch.setattr(rvrt, "_use_planes", lambda x, cfg: False)
        expected, ref = model(x, f, g, intermediates=True)
        assert states.keys() == ref.keys()
        for a, b in [(out, expected), *((states[k], ref[k]) for k in ref)]:
            err = (a.float() - b.float()).abs()
            assert err.mean() < 0.005 and err.max() < 0.06
