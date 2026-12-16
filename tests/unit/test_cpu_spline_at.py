from __future__ import annotations

import pytest
import torch

from obssplat.cpu import ops
from obssplat.models.motion.bspline import ResidualBSpline
from obssplat.models.motion.trajectory import Trajectory, displacement_at
from obssplat.models.visibility import Visibility


@pytest.mark.parametrize("layout", ["planes", "k_last"])
def test_spline_at_matches_reference(layout):
    g = torch.Generator().manual_seed(5)
    b, a, k, h, w = 4, 2, 16, 7, 13
    if layout == "planes":  # [B, A, K, H, W] memory
        coeffs = torch.randn(b, a, k, h, w, generator=g).flatten(3)
    else:  # [B, A, H, W, K] memory, viewed as maps
        coeffs = torch.randn(b, a, h, w, k, generator=g).permute(0, 1, 4, 2, 3).flatten(3)
    index = torch.tensor([3, 0, 0, 2, 1, 3])
    basis = torch.randn(len(index), k, generator=g)
    out = ops.spline_at(coeffs, index, basis)
    assert out.shape == (len(index), a, h * w)
    assert torch.equal(out, ops.spline_at_reference(coeffs, index, basis))


def test_spline_at_is_the_per_sample_spline_and_visibility_logit():
    """The trajectory residual and the visibility logit of gathered maps, as the models compute them."""
    g = torch.Generator().manual_seed(6)
    spline, vis = ResidualBSpline(16), Visibility(4)
    raw = torch.randn(3, 32, 9, 11, generator=g)
    coeffs = raw.view(3, 2, 16, 9, 11).permute(0, 1, 3, 4, 2)  # the motion head's layout
    flow = torch.randn(3, 2, 9, 11, generator=g)
    index, tau = torch.tensor([2, 0, 1, 1]), torch.tensor([0.0, 0.25, 0.5, 0.75])
    traj = Trajectory(flow=flow.index_select(0, index), coeffs=coeffs.index_select(0, index))
    ref = displacement_at(traj, tau, spline, "linear")
    out = tau.view(-1, 1, 1, 1) * flow.index_select(0, index)
    out = out + ops.spline_at(coeffs.permute(0, 1, 4, 2, 3).flatten(3), index, spline.basis(tau)).view(
        out.shape
    )
    assert torch.equal(out, ref)
    vraw = torch.randn(3, 5, 9, 11, generator=g)
    vcoeffs = vraw[:, :4].permute(0, 2, 3, 1)  # [B, H, W, K_v] view, as the motion head's output
    z, c = torch.randn(3, 9, 11, generator=g), torch.rand(3, 9, 11, generator=g)
    ref_w = vis.at(vcoeffs.index_select(0, index), z.index_select(0, index), c.index_select(0, index), tau)
    logit = ops.spline_at(
        vcoeffs.permute(0, 3, 1, 2).unsqueeze(1).flatten(3), index, vis.spline.rho_basis(tau)
    )
    w = (
        torch.sigmoid(logit.view(4, 9, 11))
        * torch.exp(z.index_select(0, index).clamp(-8, 8))
        * c.index_select(0, index)
    )
    assert torch.equal(w, ref_w)


def test_spline_at_fake():
    with torch._subclasses.fake_tensor.FakeTensorMode() as mode:
        c = mode.from_tensor(torch.empty(3, 2, 16, 20))
        out = ops.spline_at(
            c, mode.from_tensor(torch.zeros(5, dtype=torch.long)), mode.from_tensor(torch.empty(5, 16))
        )
    assert out.shape == (5, 2, 20)
