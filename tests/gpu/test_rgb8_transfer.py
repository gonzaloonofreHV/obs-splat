# SPDX-License-Identifier: Apache-2.0
"""Pinned RGB results are ready on return and remain valid across later transfers."""

from __future__ import annotations

import pytest
import torch


@torch.inference_mode()
def test_pinned_rgb8_lifetime():
    from obssplat.runtime.quantize import host_rgb8, rgb8_reference

    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (12, 0)):
        pytest.skip("tests Ampere/Blackwell PCIe output")
    torch.manual_seed(23)
    with torch.cuda.stream(torch.cuda.Stream()):
        frames = [torch.rand(4, 3, 243, 325, device="cuda")[:, :, 1:-1, 2:-2] for _ in range(3)]
        expected = [rgb8_reference(chunk) for chunk in frames]
        results = []
        for chunk, ref in zip(frames, expected, strict=True):
            host = host_rgb8(chunk)
            assert host.is_pinned()
            array = host.numpy()
            del host
            torch.testing.assert_close(torch.from_numpy(array.copy()), ref, atol=0, rtol=0)
            results.append(array)
        for array, ref in zip(results, expected, strict=True):
            torch.testing.assert_close(torch.from_numpy(array), ref, atol=0, rtol=0)


@torch.inference_mode()
def test_device_bytes():
    from obssplat.runtime.quantize import device_rgb8, device_rgb8_reference

    torch.manual_seed(7)
    pack = torch.compile(device_rgb8, backend="eager", fullgraph=True)
    x = torch.randn(2, 3, 45, 83, device="cuda")
    for image in (x, x.contiguous(memory_format=torch.channels_last), x[:, :, ::2, 2:70]):
        out = pack(image)
        assert out.is_contiguous()
        torch.testing.assert_close(out, device_rgb8_reference(image), rtol=0, atol=0)


@torch.inference_mode()
def test_transfer_stream_switch_and_close():
    from obssplat.api import _pipelined_frames

    compute = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    produced = []

    def chunks():
        for i in range(6):
            assert torch.cuda.current_stream() == compute
            produced.append(i)
            yield torch.full((2, 3, 53, 84), i / 255, device="cuda")

    with torch.cuda.stream(compute):
        outputs = _pipelined_frames(chunks(), compute.device)
        first = next(outputs)
        assert (first == 0).all() and produced == [0, 1]
    with torch.cuda.stream(consumer):
        second = next(outputs)
        assert torch.cuda.current_stream() == consumer
        assert (second == 1).all() and produced == [0, 1, 2]
        outputs.close()
        assert (first == 0).all()


@pytest.mark.parametrize("count", [0, 1, 5])
@torch.inference_mode()
def test_pipelined_frames(count):
    from obssplat.api import _pipelined_frames
    from obssplat.runtime.quantize import rgb8_reference

    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(17)
        inputs = [torch.rand(n % 3 + 1, 3, 243, 325, device="cuda") for n in range(count)]
        expected = [rgb8_reference(x) for x in inputs]
        device = torch.device("cuda", torch.cuda.current_device())
        arrays = []
        for i, out in enumerate(_pipelined_frames(iter(inputs), device)):
            torch.testing.assert_close(torch.from_numpy(out.copy()), expected[i], atol=0, rtol=0)
            arrays.append(out)
        for array, ref in zip(arrays, expected, strict=True):
            torch.testing.assert_close(torch.from_numpy(array), ref, atol=0, rtol=0)
