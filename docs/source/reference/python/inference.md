# Inference

The inference functions are in the top-level `obssplat` namespace and are defined in [`obssplat/api.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/api.py). Frames are `uint8` RGB arrays in `[H, W, 3]` layout, on input and on output. With `T` input frames and a temporal factor `time_scale`, the output has `(T − 1) · time_scale + 1` frames, and output frame `n` is the instant `n / time_scale`, counted in input frames: every `time_scale`-th output frame falls on an input frame and the others lie between two input frames. [Continuous Space and Time](/features/space-time-rendering) describes the rendering model.

## `load_model`

```python
obssplat.load_model(
    weights: str | os.PathLike | None = None,
    device: str | torch.device = "cuda",
    *,
    lora: (
        str
        | os.PathLike
        | tuple[str | os.PathLike, float]
        | Sequence[str | os.PathLike | tuple[str | os.PathLike, float]]
        | None
    ) = None,
    lora_scale: float = 1.0,
) -> ObsSplat
```

Reads an ObsSplat v1 weights file and returns the model on `device`, in eval mode and with gradients disabled. Before reading the file it switches every float32 backend to IEEE FP32 (`use_ieee_fp32`), and on a CUDA device it checks that float32 matmuls and convolutions do not run in TF32 (`check_fp32`). LoRA adapters are merged into the FP32 state dict before the model is built, so the runtime kernels are set up for the merged weights and an adapter adds no work at inference time. Last, it configures the runtime for the device type (see [Runtime configuration](#runtime-configuration)).

- **`weights`**: Path of a `.safetensors` weights file. With `None`, the file is resolved in this order:
  1. the path in `$OBSSPLAT_WEIGHTS`;
  2. `obssplat.safetensors` in the cache directory, if that file exists: `$OBSSPLAT_CACHE_DIR`, else `$XDG_CACHE_HOME/obssplat`, else `~/.cache/obssplat`. This is where `obssplat download` and [`download_weights`](/reference/python/evaluation-and-utilities#download-weights) save the released weights.

  A path passed here or set in `$OBSSPLAT_WEIGHTS` must name an existing file; there is no fallback to the cache.
- **`device`**: `"cuda"`, `"cuda:N"`, `"cpu"` or a `torch.device`. CUDA devices get the GPU runtime, `"cpu"` the CPU runtime with native ARM64 or x86_64 kernels where the CPU supports them.
- **`lora`**: One `obssplat_lora` adapter or a sequence of adapters, merged in order. Each adapter is a path, a `"path:scale"` string or a `(path, scale)` tuple. A `:scale` suffix is read as a scale only when the whole string is not an existing file and the suffix parses as a float. An empty sequence loads no adapter.
- **`lora_scale`**: Scale of the adapters given without one. An adapter adds `scale · (alpha / rank) · B·A` to each weight it targets, computed in FP32 ([LoRA adapter files](/reference/file-formats#lora-adapter-files)).

There is no dtype or compile option. The parameters stay in FP32 as stored; on CUDA the model runs its heavy layers under BF16 autocast and keeps coordinates, splatting and the RGB output in FP32 ([Numerics and Precision](/architecture/numerics-and-precision)).

**Returns**: an `ObsSplat` module (`obssplat.models.obssplat.ObsSplat`, a `torch.nn.Module`), described under [The model object](#the-model-object).

**Raises**:

- `FileNotFoundError`: no path was given and none was found, or the path does not exist.
- `ValueError`: the file is not an ObsSplat weights file, has another `format_version`, or its `model_config` has unknown fields; or an adapter is not an `obssplat_lora` v1 file, was trained on a different model configuration, or does not match the shapes of the weights.
- `NotImplementedError`: `model_config` selects an option this package does not implement.
- `RuntimeError`: float32 on the CUDA device is not IEEE, for example because TF32 is still enabled.

```python
import obssplat

model = obssplat.load_model()  # $OBSSPLAT_WEIGHTS or the cached download, on "cuda"
cpu_model = obssplat.load_model("obssplat.safetensors", device="cpu")
adapted = obssplat.load_model(
    "obssplat.safetensors",
    lora=["runs/camera/final.lora.safetensors:0.8", ("runs/night/final.lora.safetensors", 0.5)],
)
```

## `upscale`

```python
obssplat.upscale(
    model: ObsSplat,
    frames: np.ndarray | torch.Tensor,
    scale: int = 4,
    time_scale: int = 1,
    *,
    exposure: float | np.ndarray | torch.Tensor | None = None,
    roi: tuple[int, int, int, int] | None = None,
    tile: int = 448,
    overlap: int = 32,
    halo: int = 16,
) -> Iterator[np.ndarray]
```

Upscales a clip held in memory by `scale` in space and `time_scale` in time, and yields the output frames in chunks as they are rendered. The clip is copied to the model's device in one piece; the model then encodes it in windows of 20 input frames (`model.encode_window`), and frames whose larger side exceeds `tile` input pixels are split into overlapping tiles. `upscale` is a generator: nothing runs, and no argument is checked, until it is iterated. For videos that do not fit in memory, use [`upscale_stream`](#upscale-stream).

- **`model`**: A model from `load_model`. Rendering runs on its device.
- **`frames`**: `[T, H, W, 3]` `uint8` RGB, as a NumPy array or a tensor on any device, with `T ≥ 2`.
- **`scale`**: Spatial factor: `2`, `4`, `6` or `8`. ×4 is the model's native grid, ×2 is an antialiased bicubic downscale of the ×4 frame, and ×6 and ×8 are rendered by the learned scale head.
- **`time_scale`**: Output frames per input frame interval, an integer `≥ 1`. `1` keeps the input frame rate.
- **`exposure`**: Fraction of the frame interval during which the shutter was open, `0 < e ≤ 1`: one value for the clip or one per input frame (shape `[T]`). `None` tells the model the exposure is unknown.
- **`roi`**: `(y0, x0, y1, x1)` in input pixels, with `0 ≤ y0 < y1 ≤ H` and `0 ≤ x0 < x1 ≤ W`. Only that region is rendered, with `halo` pixels of context around it, and the output frames are `scale · (y1 − y0)` by `scale · (x1 − x0)` pixels.
- **`tile`**: Largest input side encoded in one pass. Larger frames, or a larger ROI with its halo, are split into tiles of this size.
- **`overlap`**: Input pixels over which neighboring tiles are blended with linear ramps, `0 ≤ overlap < tile`.
- **`halo`**: Input pixels of extra context encoded around each tile and around the ROI, `≥ 0`.

**Returns**: an iterator of `uint8` RGB arrays `[n, scale · H, scale · W, 3]` in output order. The chunk sizes `n` vary and add up to `(T − 1) · time_scale + 1`.

**Raises**:

- `ValueError`: `frames` is not `[T, H, W, 3]` `uint8` or has fewer than two frames; `scale` is not one of `(2, 4, 6, 8)` or `time_scale < 1`; `exposure` has the wrong length or a value outside `(0, 1]`; `roi` lies outside the frame; or `overlap` is not in `[0, tile)` for a tiled frame.

```python
import numpy as np
import obssplat

model = obssplat.load_model()
clip = np.load("clip.npy")  # [T, H, W, 3] uint8 RGB
out = np.concatenate(list(obssplat.upscale(model, clip, scale=4, time_scale=2)))
assert out.shape == ((len(clip) - 1) * 2 + 1, clip.shape[1] * 4, clip.shape[2] * 4, 3)

# ×8 on a 40 × 60 region only: chunks of [n, 320, 480, 3]
plate = np.concatenate(list(obssplat.upscale(model, clip, scale=8, roi=(10, 20, 50, 80))))
```

## `upscale_stream`

```python
obssplat.upscale_stream(
    model: ObsSplat,
    frames: Iterable[np.ndarray],
    scale: int = 4,
    time_scale: int = 1,
    *,
    exposure: float | np.ndarray | torch.Tensor | None = None,
    roi: tuple[int, int, int, int] | None = None,
    tile: int = 448,
    overlap: int = 32,
    halo: int = 16,
    scene_cut: bool | str = "auto",
    scene_cut_threshold: float = 18.0,
    on_progress: Callable[[int], None] | None = None,
) -> Iterator[np.ndarray]
```

Upscales frames from any iterable in constant memory. It reads the iterable lazily and keeps about one encoder window of input frames (20) in host and device memory, plus a few frames of lookahead when scene-cut detection is on. With scene-cut splitting off, its output is identical to `upscale` on the whole clip, for untiled, tiled and ROI rendering alike.

- **`model`**, **`scale`**, **`time_scale`**, **`roi`**, **`tile`**, **`overlap`**, **`halo`**: As in [`upscale`](#upscale).
- **`frames`**: An iterable of `[H, W, 3]` `uint8` RGB frames, all of the same size, at least two.
- **`exposure`**: As in `upscale`. A per-frame array is indexed by input frame number.
- **`scene_cut`**: `"auto"` splits the video at hard cuts when `time_scale > 1` and not otherwise; `True` or `False` forces splitting on or off.
- **`scene_cut_threshold`**: Smallest mean absolute luma difference (BT.601, 0–255) between consecutive frames, measured on 64-pixel-high thumbnails, that can mark a cut. A cut also needs the difference to exceed 6 times the median of the differences within 6 frames on either side.
- **`on_progress`**: Called after each chunk with the cumulative number of output frames emitted.

With splitting on, each shot is upscaled on its own, so no encoder window reads frames from both sides of a cut. With `time_scale > 1`, the `time_scale − 1` output frames between the last input frame of one shot and the first of the next are copies: `(time_scale − 1) // 2` copies of the last output frame of the earlier shot, then copies of the first output frame of the next one. The output keeps `(T − 1) · time_scale + 1` frames, so it stays in sync with the input's audio.

**Returns**: an iterator of `uint8` RGB arrays `[n, scale · H, scale · W, 3]`, as for `upscale`.

**Raises**:

- `ValueError`: the argument errors of `upscale`; a `scene_cut` other than `"auto"`, `True` or `False`; a frame that is not `[H, W, 3]` `uint8` or whose size differs from the first frame; or fewer than two frames in total, raised once the iterable is exhausted.

```python
import obssplat
from obssplat.video_io import FrameDirWriter, iter_frames_auto

model = obssplat.load_model()
with FrameDirWriter("camera_x4t2") as writer:
    for chunk in obssplat.upscale_stream(model, iter_frames_auto("camera.mp4"), scale=4, time_scale=2):
        for frame in chunk:
            writer.write(frame)
```

## `upscale_video`

```python
obssplat.upscale_video(
    model: ObsSplat,
    input_path: str | os.PathLike,
    out_path: str | os.PathLike,
    scale: int = 4,
    time_scale: int = 1,
    *,
    exposure: float | np.ndarray | torch.Tensor | None = None,
    roi: tuple[int, int, int, int] | None = None,
    tile: int = 448,
    overlap: int = 32,
    halo: int = 16,
    max_frames: int | None = None,
    crf: int = 14,
    codec: str = "h264",
    preset: str | None = None,
    pix_fmt: str | None = None,
    keep_audio: bool = True,
    scene_cut: bool | str = "auto",
    scene_cut_threshold: float = 18.0,
    hdr_tonemap: str = "auto",
    fps: float | Fraction | None = None,
    output_format: str = "auto",
    on_progress: Callable[[int, int | None], None] | None = None,
) -> dict
```

Decodes a video file or a directory of image frames, upscales it with `upscale_stream`, and writes an encoded video through FFmpeg or a PNG sequence, adding the input's audio to the output in the same FFmpeg pass. Video files need `ffmpeg` and `ffprobe` on `PATH`. Upright SDR videos are decoded with OpenCV (BGR converted to RGB); with `hdr_tonemap="auto"`, HDR10 (PQ) and HLG videos and videos with rotation metadata are decoded by FFmpeg, which tone-maps HDR to BT.709 SDR with the Mobius operator and applies the rotation. Frame directories are read in natural filename order. [Streaming Video I/O](/features/video-io) covers the media handling in more detail.

- **`model`**, **`scale`**, **`time_scale`**, **`exposure`**, **`roi`**, **`tile`**, **`overlap`**, **`halo`**, **`scene_cut`**, **`scene_cut_threshold`**: As in [`upscale_stream`](#upscale-stream).
- **`input_path`**: A video file or a directory of image frames (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`).
- **`out_path`**: Output video file, or output directory for a PNG sequence. Parent directories are created.
- **`max_frames`**: Read only the first `max_frames` input frames. `None` reads them all.
- **`crf`**: Encoder quality, lower is better: the CRF of `h264`, `hevc`, `h265` and `av1`, the CQ of the NVENC encoders. Not used for `prores`.
- **`codec`**: One of the codecs in the table below.
- **`preset`**: Encoder speed preset. `None` uses the codec's default.
- **`pix_fmt`**: Output pixel format, such as `"yuv420p10le"`. `None` uses the codec's default.
- **`keep_audio`**: Copy the first audio stream of the input video into the output. It has no effect for frame-directory input or PNG output.
- **`hdr_tonemap`**: `"auto"` as described above; `"on"` decodes every video file through FFmpeg, tone-mapping HDR input; `"off"` decodes with OpenCV, without tone mapping.
- **`fps`**: Input frame rate, replacing the probed one; it is converted to a fraction with a denominator of at most 10000. Frame directories default to 30 fps. The output rate is the input rate times `time_scale`.
- **`output_format`**: `"auto"` writes a PNG sequence when `out_path` is an existing directory or has no file suffix, and a video otherwise; `"png"` always writes a PNG sequence (`000000.png`, `000001.png`, …); any other value, such as `"video"`, writes a video file.
- **`on_progress`**: Called after each chunk with the number of output frames produced so far and the expected total, or `None` when the input frame count is unknown.

| `codec` | FFmpeg encoder | Default `preset` | Default `pix_fmt` | `crf` passed as |
|---|---|---|---|---|
| `h264` | `libx264` | `fast` | `yuv420p` | `-crf` |
| `hevc`, `h265` | `libx265` | `fast` | `yuv420p` | `-crf` |
| `av1` | `libsvtav1` | `6` | `yuv420p` | `-crf` |
| `prores` | `prores_ks` (profile 3) | none | `yuv422p10le` | not used |
| `h264_nvenc` | `h264_nvenc` | `p4` | `yuv420p` | `-cq` |
| `hevc_nvenc` | `hevc_nvenc` | `p4` | `yuv420p` | `-cq` |
| `av1_nvenc` | `av1_nvenc` | `p4` | `yuv420p` | `-cq` |

Encoded videos are tagged BT.709 (limited range). HEVC in `.mp4` or `.mov` is tagged `hvc1`, and `.mp4`, `.m4v` and `.mov` files are written with `+faststart`. The audio stream is copied when the container accepts it (any codec outside MP4/MOV; AAC, MP3, AC-3, E-AC-3, ALAC or FLAC inside them) and re-encoded to AAC at 192 kb/s otherwise; the output ends with the shorter of the two streams.

**Returns**: a report `dict`:

| Key | Type | Value |
|---|---|---|
| `input` | `str` | `input_path` as given |
| `input_frames` | `int` | Input frames decoded |
| `output` | `str` | `out_path` as given |
| `output_frames` | `int` | Output frames written |
| `output_size` | `[int, int]` | Output `[width, height]` in pixels |
| `output_fps` | `str` | Output frame rate as a fraction, such as `"60"` or `"60000/1001"` |
| `codec` | `str` | `codec`, or `"png"` for a PNG sequence |
| `audio_preserved` | `bool` | Whether the input's audio was added to the output |
| `hdr_tonemapped` | `bool` | Whether the input is HDR and `hdr_tonemap` is not `"off"` |
| `seconds` | `float` | Wall time of the call (decoding, inference, encoding), rounded to 3 decimals |
| `frames_per_second` | `float` | `output_frames / seconds` |
| `peak_gpu_gib` | `float` | Peak allocated CUDA memory in GiB; present only for a CUDA model |

**Raises**:

- `ValueError`: the argument errors of `upscale_stream`, a `codec` that is not in the table, or an `hdr_tonemap` other than `"auto"`, `"on"` or `"off"`.
- `RuntimeError`: `ffmpeg` or `ffprobe` is not on `PATH` for a video file, or FFmpeg fails to decode or encode.
- `OSError`: the input cannot be opened, has no video stream, or the frame directory has no readable images.

```python
import obssplat

model = obssplat.load_model()
report = obssplat.upscale_video(model, "camera.mp4", "camera_x4t2.mp4", scale=4, time_scale=2)
```

For a one-second 320 × 180 clip at 30 fps with an AAC audio track, on a GH200, the call above returned:

```json
{
  "input": "camera.mp4",
  "input_frames": 30,
  "output": "camera_x4t2.mp4",
  "output_frames": 59,
  "output_size": [1280, 720],
  "output_fps": "60",
  "codec": "h264",
  "audio_preserved": true,
  "hdr_tonemapped": false,
  "seconds": 1.824,
  "frames_per_second": 32.351,
  "peak_gpu_gib": 10.845
}
```

`seconds` is the wall time of the whole call, including decoding and encoding, so on a short clip it does not measure the model's throughput (see [Throughput](/performance/throughput)). `obssplat upscale` prints the same report, with additions described in [File Formats](/reference/file-formats#upscale-report).

## Runtime configuration

```python
obssplat.api.configure_runtime(model: ObsSplat) -> None
obssplat.api.configure_cpu_runtime(model: ObsSplat) -> None
```

Select the kernel implementations and memory layout the model runs with. `load_model` calls `configure_runtime` for a CUDA device and `configure_cpu_runtime` for `"cpu"`; call them yourself only for an `ObsSplat` you built and moved to the device without `load_model`. Most of the settings are module-level switches, so they apply to every model in the process, and the last call wins. Fine-tuning applies its own training configuration (`configure_train_runtime` in `obssplat/finetune/trainer.py`).

- **`configure_runtime`**: The model must be on a CUDA device. It switches the model to the channels-last memory format, selects the Triton kernels for attention, splatting and fusion, renders up to 64 output frames per batch (`render_chunk = 64`) within a working-set budget of a quarter of the device memory, and replays the encode of windows with small frames (at most 480 · 480 input pixels) as a CUDA graph.
- **`configure_cpu_runtime`**: Sets the PyTorch thread count from `$TORCH_NUM_THREADS`, or else `$OMP_NUM_THREADS`, when it is a positive integer. On an ARM64 CPU with SVE and BF16 it selects the native C++ kernels, which are compiled on first use; on an x86_64 CPU with AVX2 and FMA it selects the x86_64 kernels for the best available tier (AVX-512 BF16, AVX-512 or AVX2); otherwise it keeps the PyTorch reference implementations. [CPU Kernels](/architecture/cpu-kernels) describes them.

## The model object

`load_model` returns an `ObsSplat` module. Its useful attributes:

| Attribute | Value for the released weights | Meaning |
|---|---|---|
| `cfg` | `ObsSplatConfig(...)` | Architecture read from the `model_config` metadata ([Weights files](/reference/file-formats#weights-files)) |
| `uses_exposure` | `True` | The encoder and decoder take the per-frame exposure input |
| `encode_window` | `20` | Input frames encoded together |
| `halo()` | `(2, 2)` | Context frames a window keeps before and after the frames it renders |
| `owned_frames()` | `16` | Input frames a full window renders, `encode_window − sum(halo())` |
| `windows(num_in)` | for 40 frames: `[(0, 20, 0, 16), (14, 34, 16, 32), (20, 40, 32, 40)]` | Windows `(start, stop, owned_start, owned_stop)` of a clip of `num_in` frames |
| `render_chunk` | `64` on CUDA, `8` otherwise | Most output frames rendered in one batch |
| `renders_scale(scale)` | `True` for 6 and 8 | Whether the learned scale head renders `scale` itself |

Treat `encode_window` and the halo as read-only: they decide which input frames each output frame is computed from, so changing them changes the output, not only its speed. The device is `next(model.parameters()).device`.

## `ObsSplat.video`

```python
model.video(
    lr: torch.Tensor,
    space_scale: int,
    time_scale: int,
    exposure: torch.Tensor | None = None,
    targets: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> Iterator[torch.Tensor]
```

The windowed renderer under `upscale`, without spatial tiling and without conversion to `uint8`. It also renders arbitrary instants: `targets` replaces the regular grid of `time_scale`.

- **`lr`**: `[T, 3, h, w]` input frames on the model's device, `uint8` or float in `[0, 1]`.
- **`space_scale`**: `2`, `4`, `6` or `8`.
- **`time_scale`**: Output frames per input interval when `targets` is `None`.
- **`exposure`**: `[T, 2]` float tensor of `(e, known)` per input frame: `(e, 1.0)` for a known exposure fraction `e`, `(0.0, 0.0)` for an unknown one. `None` marks every frame unknown.
- **`targets`**: `(interval, tau)`: `interval` is an `[N]` integer tensor of input-frame indices, ascending and in `[0, T − 2]`, and `tau` an `[N]` float tensor in `[0, 1]`. Target `k` is the instant `interval[k] + tau[k]`.

**Returns**: an iterator of float32 `[n, 3, space_scale · h, space_scale · w]` chunks in output order. Values are not clamped to `[0, 1]`.

**Raises**: `ValueError` when `exposure` does not have `T` rows or `targets` is not ascending within `[0, T − 2]`.

`obssplat.api.quantize(x: torch.Tensor) -> torch.Tensor` converts float RGB to `uint8` with the rounding of `upscale`: clamp to `[0, 1]`, multiply by 255 and round half up. It keeps the layout, so permute the result to `[n, H, W, 3]` for the layout of `upscale`.

```python
import numpy as np
import torch
import obssplat
from obssplat.api import quantize

model = obssplat.load_model()
clip = np.load("clip.npy")  # [T, h, w, 3] uint8 RGB, T >= 5
lr = torch.from_numpy(clip).permute(0, 3, 1, 2).cuda()  # [T, 3, h, w]
targets = (torch.tensor([0, 1, 3]), torch.tensor([0.25, 0.5, 0.9]))  # t = 0.25, 1.5, 3.9
frames = np.concatenate([
    quantize(chunk).permute(0, 2, 3, 1).cpu().numpy()
    for chunk in model.video(lr, 4, 1, targets=targets)
])  # [3, 4h, 4w, 3]
```

`obssplat.api` also defines the constants `SCALES = (2, 4, 6, 8)`, `TILE = 448`, `OVERLAP = 32` and `HALO = 16`.
