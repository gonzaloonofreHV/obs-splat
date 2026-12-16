# SPDX-License-Identifier: Apache-2.0
"""Cache sizing is an optional constraint on eager core-grid batches."""

from __future__ import annotations

from obssplat.models.clip_model import ClipModel


def test_cache_sized_render_batch() -> None:
    model = ClipModel()
    model.render_byte_budget = 1 << 30
    model.render_chunk = 8
    model.pad_render_chunks = False
    model.core_cache_tokens = 4096
    assert model.render_batch_size(32, 64, 4, 7) == 2
    assert model.render_batch_size(64, 64, 2, 7) == 1
    # No complete frame fits, so only the working-set and launch limits apply.
    assert model.render_batch_size(65, 64, 4, 7) == 7
    assert model.render_batch_size(32, 64, 4, 0) == 1
    model.render_byte_budget = 32 << 20
    assert model.render_batch_size(64, 128, 4, 7) == 1
    model.pad_render_chunks = True
    assert model.render_batch_size(64, 64, 4, 7) == 8
