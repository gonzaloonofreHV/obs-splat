# SPDX-License-Identifier: Apache-2.0
"""Final transfer scheduling for the untiled render stream."""

from __future__ import annotations

import math

import pytest

from obssplat.models.clip_model import _pipeline_tail


@pytest.mark.parametrize("scale", [2, 4, 6, 8])
@pytest.mark.parametrize("pixels", [64 * 64, 128 * 192, 192 * 320, 432 * 448])
def test_pipeline_bounds(pixels, scale):
    budget, cap = 8 << 30, 64
    area = pixels * max(scale, 4) ** 2
    limit = min(cap, max(1, budget // (area * 512)))
    for count in range(limit + 1, 3 * limit + 2):
        batches = math.ceil(count / limit)
        balanced = math.ceil(count / batches)
        step = _pipeline_tail(count, balanced, pixels, scale, cap, budget)
        assert balanced <= step <= cap
        assert step == 1 or step * area * 384 <= budget
        assert math.ceil(count / step) == batches
        assert 0 < count - (batches - 1) * step <= count - (batches - 1) * balanced


def test_pipeline_splits_only_large_single_transfers():
    pixels = 256 * 256
    assert _pipeline_tail(12, 12, pixels, 4, 16, 8 << 30) == 10
    assert _pipeline_tail(5, 5, pixels, 4, 16, 8 << 30) == 5
    assert _pipeline_tail(12, 12, pixels, 2, 16, 8 << 30) == 12
    assert _pipeline_tail(0, 1, pixels, 4, 16, 8 << 30) == 1


def test_pipeline_shortens_uncovered_copy():
    # Three balanced chunks would leave ten RGB frames to transfer after the last render.
    step = _pipeline_tail(30, 10, 256 * 256, 4, 16, 8 << 30)
    assert step == 14
    assert [min(step, 30 - i) for i in range(0, 30, step)] == [14, 14, 2]
