# SPDX-License-Identifier: Apache-2.0
"""Recorded encodes cover one tiled-video tile with its halo, not long tiled windows."""

from __future__ import annotations

from obssplat.api import HALO, TILE
from obssplat.runtime import graphs


def test_tile_frames_are_recordable():
    tile = TILE + 2 * HALO
    assert tile * tile <= graphs.MAX_FRAME_PIXELS
    # A 4-frame tile window fits the window bound; a 20-frame streaming window of tiles does not.
    assert 4 * tile * tile <= graphs.MAX_WINDOW_PIXELS < 20 * (TILE - 16) * tile
