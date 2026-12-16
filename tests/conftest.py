from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from obssplat.cpu import ext as cpu_ext

WEIGHTS = os.environ.get("OBSSPLAT_WEIGHTS")


def pytest_collection_modifyitems(config, items):
    if not torch.cuda.is_available():
        skip_cuda = pytest.mark.skip(reason="needs a CUDA GPU")
        for item in items:
            if "tests/gpu/" in str(item.fspath):
                item.add_marker(skip_cuda)
    if not cpu_ext.is_available():
        skip_arm = pytest.mark.skip(reason="needs aarch64 SVE+BF16 CPU")
        seen: dict[str, bool] = {}
        for item in items:
            path = str(item.fspath)
            if path not in seen:
                text = Path(path).read_text(encoding="utf-8", errors="ignore")
                seen[path] = (
                    "from obssplat.cpu import modules" in text or "from obssplat.cpu import ops" in text
                )
            if seen[path]:
                item.add_marker(skip_arm)


@pytest.fixture(autouse=True)
def _reset_dynamo_between_tests():
    yield
    torch._dynamo.reset()
