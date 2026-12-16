# SPDX-License-Identifier: Apache-2.0
"""Directional motion inputs at clip and image boundaries."""

from __future__ import annotations

import torch


@torch.no_grad()
def test_motion_pack():
    from obssplat.models.motion.packed import pack_motion, pack_reference

    def run(*args):
        return pack_motion(*args)

    torch.manual_seed(6)
    b, t, h, w = 2, 4, 11, 17
    feat = torch.randn(b, t + 1, h, w, 64, device="cuda", dtype=torch.bfloat16)[:, :t].permute(0, 1, 4, 2, 3)
    flows = [torch.randn(b, t - 1, 2, h, w, device="cuda") * 3.5 for _ in range(2)]
    flows[0][..., 0, :] = 0.25
    args = (feat, *flows, torch.tensor(0.4, device="cuda"), torch.tensor(0.7, device="cuda"), 0.0625, True)
    x, f, e, c = torch.compile(run, backend="eager", fullgraph=True)(*args)
    xr, fr, er, cr = pack_reference(*args)
    torch.testing.assert_close(f, fr, rtol=0, atol=0)
    torch.testing.assert_close(e, er, rtol=1e-5, atol=8e-6)
    torch.testing.assert_close(c, cr, rtol=2e-5, atol=2e-6)
    diff = (x.float() - xr.float()).abs()
    assert diff.max() <= 0.016 and diff.mean() < 1e-5


@torch.no_grad()
def test_source_maps():
    from obssplat.models.motion.source_maps import source_maps, source_reference

    def run(*args):
        return source_maps(*args)

    n, h, w, m, k, v = 6, 13, 17, 7, 16, 4
    torch.manual_seed(22)
    payload = torch.randn(n, h, w, 19, device="cuda", dtype=torch.bfloat16).permute(0, 3, 1, 2)
    maps = []
    for _ in range(2):
        flow = torch.randn(n, 2, h, w, device="cuda")
        coeff = torch.randn(n, h, w, 2, k, device="cuda").permute(0, 3, 1, 2, 4)
        vis = torch.randn(n, h, w, v + 1, device="cuda")
        c = torch.rand(n, h, w, device="cuda")
        e = torch.rand(n, 1, h, w, device="cuda")
        maps.extend([flow, coeff, vis[..., :v], vis[..., v], c, e])
    ids = torch.randint(0, n, (m, 2), device="cuda")
    dt = torch.rand(m, 2, device="cuda")
    valid = torch.ones_like(dt)
    valid[-1, 1] = 0.0
    basis = torch.randn(m, 2, k, device="cuda")
    vb = torch.randn(m, 2, v, device="cuda")
    args = (payload, maps, ids, dt, valid, basis, vb, 7.5)
    val, pos, weight = torch.compile(run, fullgraph=True, backend="eager")(*args)
    ref = source_reference(*args)
    torch.testing.assert_close(val, ref[0], rtol=0, atol=0)
    torch.testing.assert_close(pos, ref[1], rtol=2e-6, atol=1e-5)
    torch.testing.assert_close(weight, ref[2], rtol=2e-6, atol=2e-6)


@torch.no_grad()
def test_head_convs():
    from obssplat.models.motion.convolutions import head_convs, heads_reference
    from obssplat.utils.precision import use_ieee_fp32

    use_ieee_fp32()

    def run(*args):
        return head_convs(*args)

    torch.manual_seed(603)
    h, w, n = 13, 19, 3

    def inputs(n, c):
        return torch.randn(n, h, w, c, device="cuda", dtype=torch.bfloat16).permute(0, 3, 1, 2)

    ws = [
        torch.randn(o, c, k, k, device="cuda") * (1 / (c * k * k) ** 0.5)
        for o, c, k in [
            (64, 136, 3),
            (64, 64, 3),
            (64, 64, 3),
            (32, 64, 3),
            (5, 64, 3),
            (64, 64, 3),
            (16, 64, 1),
        ]
    ]
    bs = [torch.randn(a.shape[0], device="cuda") * 0.1 for a in ws]
    args = (inputs(2 * n, 136), inputs(n, 64), torch.rand(n, 3, h, w, device="cuda"), ws, bs)
    actual = torch.compile(run, backend="eager", fullgraph=True)(*args)
    ref = heads_reference(*args)
    for got, want in zip(actual, ref, strict=True):
        err = (got.float() - want.float()).abs()
        assert err.mean() < 0.0001 and err.max() < 0.016
