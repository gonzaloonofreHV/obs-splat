# Continuous Space and Time

ObsSplat does not upscale a video frame by frame. It renders each output frame for a requested instant and scale from what the neighboring input frames observed: every input pixel gets a sub-pixel trajectory through time, and the frames on both sides of the instant splat their colors onto the high-resolution grid along those trajectories. The same weights therefore produce ×2, ×4, ×6 and ×8 output, at the input frame rate, at a multiple of it, or at any instant you list.

This page describes the scales and instants ObsSplat can render, how output frames are scheduled, the exposure input, how scene cuts are handled, and what each output frame costs.

## How a frame is rendered

The work splits into two parts. Everything that does not depend on the output instant runs once per window of input frames; everything that does runs once per output frame:

```mermaid
flowchart LR
    IN["Input window<br/>20 frames"] --> ENC["Encode, once per window<br/>RAFT flow, RVRT + IART encoder,<br/>trajectories, visibility, payload"]
    ENC --> REN["Render, once per instant t + τ<br/>splat frames t and t + 1 (FP32),<br/>fuse, RGB base + decoder residual"]
    REN --> OUT["×4 frame<br/>resampled to ×2, or refined<br/>to ×6 / ×8 by the scale head"]
```

| Stage | Runs | Computes |
|---|---|---|
| Encode | Once per streaming window | Optical flow in both directions between consecutive frames (RAFT), features from an RVRT encoder with IART-style alignment, and per input pixel a B-spline trajectory, a visibility weight and a learned payload |
| Render | Once per output frame | The trajectories of frames $t$ and $t + 1$ evaluated at the target instant, both frames' colors and payloads splatted onto the ×4 grid in IEEE FP32, set fusion into an RGB base, and a decoder residual conditioned on τ and the exposure |
| Scale | Once per output frame, for scales other than ×4 | An antialiased downscale (×2), or a bicubic resize refined by the learned scale head (×6, ×8) |

[Model Architecture](/architecture/overview) describes each component.

## Spatial scales

`scale` (`--scale` on the command line) is one of 2, 4, 6 and 8. The model's own output grid is ×4; the other scales are derived from it:

| `scale` | How the frame is produced | Output for a 320×180 input |
|---|---|---|
| `2` | The ×4 frame, downscaled bicubically with antialiasing | 640×360 |
| `4` | The core grid, as rendered | 1280×720 |
| `6` | The ×4 frame resized bicubically to ×6, plus the learned scale head's residual | 1920×1080 |
| `8` | The ×4 frame resized bicubically to ×8, plus the learned scale head's residual | 2560×1440 |

The scale head is a small per-pixel network. For each output pixel it reads the decoder features of the nearest input-grid position, the pixel's offset from that position and the output cell size $1/s$, and adds an RGB correction to the bicubic resize. Because it takes the cell size as an input, it is continuous in the scale factor; the API accepts 6 and 8.

×2 is rendered on the ×4 grid and then downscaled, so it costs as much per frame as ×4. ×6 and ×8 cost a ×4 render plus the scale head. Any other value is rejected:

```text
ValueError: scale must be one of (2, 4, 6, 8), got 3
```

The input frame can have any size, odd dimensions included. Frames whose longer side exceeds 448 input pixels are processed in tiles; see [Tiling, ROI & Multi-GPU](/features/tiling-roi-multi-gpu).

## Time factors and the output grid

`time_scale` (`--time-scale`, `-t`) is the number of output frames per input frame interval. With $T$ input frames and time factor $r$:

- output frame $n$ is the instant $n / r$, in input-frame units, for $n = 0, 1, \dots, (T - 1) \cdot r$;
- the clip gives $(T - 1) \cdot r + 1$ output frames;
- the output frame rate is $r$ times the input frame rate, so the output covers the same span of time as the input, from its first frame to its last.

Frame $n$ is rendered at interval $\lfloor n / r \rfloor$ and position $\tau = (n \bmod r) / r$ inside it. Frames with $\tau = 0$ fall on input instants; they are rendered like every other frame, not copied from the input. The first and last output frames are the first and last input instants: nothing is extrapolated beyond the clip.

For a 5-frame clip:

| `time_scale` | Output frames | New frames per interval |
|---|---:|---:|
| `1` | 5 | 0 |
| `2` | 9 | 1 |
| `3` | 13 | 2 |
| `4` | 17 | 3 |
| `8` | 33 | 7 |

Any integer of at least 1 is valid in the Python API and the CLI. The ×1, ×2, ×4 and ×8 factors are the ones listed in the model card; the Web Studio offers those four, and the ComfyUI node accepts 1 to 8.

## Arbitrary instants

`time_scale` gives a regular grid. To render other instants, for example to resample a clip to a frame rate that is not an integer multiple of the input, call the model's `video` method with explicit targets. Each target is an interval index (the input frame before the instant) and a position τ in $[0, 1]$ inside that interval:

```python
import torch

import obssplat
from obssplat.api import quantize
from obssplat.video_io import read_video

model = obssplat.load_model()
frames = read_video("camera.mp4", max_frames=5)  # 5 input frames: instants 0 to 4
device = next(model.parameters()).device
lr = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2)  # [T, 3, h, w] uint8

times = torch.tensor([0.25, 1.5, 3.75])  # in input-frame units
interval = times.floor().long()  # the input frame before each instant
tau = times - interval  # position inside that interval, in [0, 1]
out = torch.cat(list(model.video(lr, 6, 1, targets=(interval, tau))))  # float RGB [N, 3, 6h, 6w]
rgb = quantize(out).permute(0, 2, 3, 1).cpu().numpy()  # uint8 [N, 6h, 6w, 3]
print(interval.tolist(), tau.tolist(), rgb.shape)
```

```text
[0, 1, 3] [0.25, 0.5, 0.75] (3, 1080, 1920, 3)
```

`model.video(lr, space_scale, time_scale, exposure=None, targets=None)` is the method `upscale` builds on. It takes the whole clip as a `[T, 3, h, w]` `uint8` tensor on the model's device and yields float RGB chunks in $[0, 1]$; `quantize` rounds them to `uint8` exactly as `upscale` does. With `targets`, `time_scale` no longer sets the output grid.

| Rule | Detail |
|---|---|
| Interval range | $0 \le$ interval $\le T - 2$, in ascending order; otherwise `ValueError: target intervals must be ascending and within [0, T − 2]` |
| Last instant | The instant $T - 1$ is interval $T - 2$ with $\tau = 1$. It renders from frames $T - 2$ and $T - 1$, so it is not the same image as the last frame of the regular grid, which renders from frame $T - 1$ alone. |
| Same frames as the grid | A target on the regular grid gives the same frame as `upscale`. In a test, instant 1.5 matched frame 6 of `upscale(..., time_scale=4)` exactly. |
| Large frames | `model.video` does not tile. For frames larger than one tile, `obssplat.runtime.tiled.tiled_video(model, lr, space_scale, time_scale, exposure, targets=..., tile=448, overlap=32, halo=16)` takes the same targets. |
| Exposure | A `[T, 2]` float tensor of (e, 1) per input frame, or `None` for unknown; see the next section. |

## Exposure conditioning

Real footage is blurred by the time the shutter stays open. ObsSplat takes that time as an input: the exposure $e$ is the fraction of the frame interval during which the shutter was open,

$$e = \text{shutter time} \times \text{frame rate}, \qquad 0 < e \le 1.$$

A 1/50 s shutter at 25 frames per second gives $e = 0.5$ (a 180° shutter); 1/100 s at 30 frames per second gives $e = 0.3$.

The model receives a pair $(e, \text{known})$ for every input frame. The encoder gets it as two extra input channels, and the decoder gets the pairs of the two frames around each target instant through its FiLM conditioning. When the exposure is not given, every frame gets $(0, 0)$ and the model treats the exposure as unknown. The model is meant to work in both cases, so leave the exposure unset when you do not know it.

| Interface | How to pass it |
|---|---|
| Python | `exposure=0.5` for every frame, or a sequence or tensor with one value per input frame; omit it or pass `None` when unknown |
| CLI | `--exposure 0.5` for every frame |
| ComfyUI | `exposure` on the upscale node; `0` means unknown |
| `model.video` | A `[T, 2]` tensor of $(e, 1)$ rows |

The exposure changes the output, and a single value is the same as that value repeated for every frame:

```python
import numpy as np

frames = read_video("camera.mp4", max_frames=5)
a = np.concatenate(list(obssplat.upscale(model, frames, scale=4)))
b = np.concatenate(list(obssplat.upscale(model, frames, scale=4, exposure=0.5)))
c = np.concatenate(list(obssplat.upscale(model, frames, scale=4, exposure=[0.5] * 5)))
print("unknown vs e=0.5 differ:", not np.array_equal(a, b), "| scalar == per-frame:", np.array_equal(b, c))
```

```text
unknown vs e=0.5 differ: True | scalar == per-frame: True
```

Values outside $(0, 1]$, or a per-frame list of the wrong length, are rejected:

```text
ValueError: exposure is the fraction of the frame interval the shutter was open: 0 < e ≤ 1
ValueError: exposure for 2 frames, the clip has 3
```

On real motion blur (BSD `2ms16ms`, ×4) ObsSplat reaches 32.37 dB PSNR-Y with known exposure, against 26.81 dB for bicubic; see [Real-World Results](/performance/real-world-results).

## Scene cuts

Interpolating across a hard cut blends two unrelated shots into ghosted frames. `upscale_stream`, `upscale_video` and `obssplat upscale` therefore split the input into shots and upscale each one on its own.

| Setting | Behavior |
|---|---|
| `scene_cut="auto"` (default), no flag | Split at cuts when `time_scale` is greater than 1 |
| `scene_cut=True`, `--scene-cut` | Always split, also at `time_scale` 1, so the encoder never uses frames across a cut as context |
| `scene_cut=False`, `--no-scene-cut` | Never split |
| `scene_cut_threshold=18.0`, `--scene-cut-threshold` | Minimum luma difference for a cut |

Detection runs online on the stream. Each frame is reduced to a 64-pixel-high luma thumbnail, and the difference to the previous frame is the mean absolute difference of the thumbnails (luma 0 to 255). A cut is declared before a frame whose difference exceeds both the threshold and 6 times the median difference of the surrounding frames, up to 6 frames on each side. The detector buffers at most 7 frames ahead, so it does not change the memory bound of streaming. Gradual transitions such as dissolves change little from one frame to the next and are not detected as cuts.

At a cut, the $r - 1$ output frames that fall between the last input frame of one shot and the first of the next are not interpolated. The first $\lfloor (r - 1)/2 \rfloor$ of them repeat the last output frame of the earlier shot, and the rest repeat the first output frame of the next shot. The output still has exactly $(T - 1) \cdot r + 1$ frames, so it stays in sync with the audio.

A 2-second clip made of two 1-second shots, upscaled ×2 in space and ×2 in time with and without splitting:

```python
import numpy as np

import obssplat
from obssplat.runtime.streaming import iter_shots_online
from obssplat.video_io import read_video

frames = read_video("two_shots.mp4")
print("input frames:", len(frames))
print("shots:", [len(list(shot)) for shot in iter_shots_online(iter(frames))])

model = obssplat.load_model()
on = np.concatenate(list(obssplat.upscale_stream(model, iter(frames), scale=2, time_scale=2)))
off = np.concatenate(list(obssplat.upscale_stream(model, iter(frames), scale=2, time_scale=2, scene_cut=False)))
print("frames with cuts:", len(on), "without:", len(off))
# output 49 sits at instant 24.5, between the last frame of shot 1 and the first of shot 2
print("cut-aware frame 49 == frame 50:", np.array_equal(on[49], on[50]))
print("plain frame 49 == frame 50:", np.array_equal(off[49], off[50]))
```

```text
input frames: 50
shots: [25, 25]
frames with cuts: 99 without: 99
cut-aware frame 49 == frame 50: True
plain frame 49 == frame 50: False
```

With splitting, the in-between frame is a copy of the first frame of the second shot. Without it, the frame is an interpolation between two unrelated images.

Lower the threshold when cuts between similar shots are missed. Raise it when fast motion or flashes produce false cuts: a false cut repeats frames, which shows as a stutter, and removes temporal context at that point. A shot of a single frame is upscaled from a static pair of that frame.

## Cost: encode once, render per instant

`upscale` and `upscale_stream` process the clip in streaming windows of 20 input frames. Each window keeps 2 frames of context on each side and owns the 16 frames in between: it is encoded once, and every output frame whose interval starts in its owned frames is rendered from it. For a 50-frame clip, `model.windows(50)` gives (start, stop, owned start, owned stop):

```text
[(0, 20, 0, 16), (14, 34, 16, 32), (30, 50, 32, 48), (30, 50, 48, 50)]
```

The flow, encoder and trajectory cost therefore grows with the number of input frames, and each output frame adds one render. Raising the time factor adds renders only, so the output frame rate grows much faster than the run time. End to end, host to host, ×4 from 320×180 to 1280×720, in output frames per second (from [Throughput](/performance/throughput)):

| GPU | ×1 time | ×8 time |
|---|---:|---:|
| GH200 (Hopper) | 61.5 FPS (16.26 ms/frame) | 355.9 FPS (2.81 ms/frame) |
| RTX 5090 (Blackwell) | 50.5 FPS (19.82 ms/frame) | 230.2 FPS (4.34 ms/frame) |
| RTX 4090 (Ada Lovelace) | 33.8 FPS (29.61 ms/frame) | 151.2 FPS (6.61 ms/frame) |
| A100 (Ampere `sm_80`) | 30.6 FPS (32.64 ms/frame) | 145.7 FPS (6.86 ms/frame) |
| RTX 3090 (Ampere `sm_86`) | 16.2 FPS (61.87 ms/frame) | 72.3 FPS (13.82 ms/frame) |

At ×1 every output frame carries the encode of one input frame; at ×8 that encode is shared by eight output frames. The renderer batches output frames up to a memory budget, so a window's renders run as a few large batches rather than one launch per frame.

Next: [Streaming Video I/O](/features/video-io).
