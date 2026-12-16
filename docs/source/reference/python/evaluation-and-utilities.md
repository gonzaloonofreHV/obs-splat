# Evaluation and Utilities

`evaluate_weights`, `system_info` and `download_weights` are re-exported from `obssplat`. The helpers after them are in the submodules [`obssplat.eval`](https://github.com/latrixlabs/obs-splat/tree/main/obssplat/eval), [`obssplat.weights`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/weights.py), [`obssplat.utils.precision`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/utils/precision.py) and [`obssplat.video_io`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/video_io.py).

## `evaluate_weights`

```python
obssplat.evaluate_weights(
    weights: str | Path,
    data: str | Path,
    *,
    lora: str | Path | Sequence[str | Path] | None = None,
    lora_scale: float = 1.0,
    scale: int = 4,
    time_scale: int = 1,
    split: str = "val",
    degrade: str = "clean",
    lr_data: str | Path | None = None,
    exposure: float | None = None,
    compare_weights: str | Path | None = None,
    device: str = "cuda",
    max_clips: int | None = None,
    max_frames: int | None = None,
    compute_lpips: bool = False,
    save_visuals: str | Path | None = None,
    seed: int = 1,
) -> dict
```

Upscales held-out clips with a model and scores it against the ground truth, next to a bicubic baseline (OpenCV bicubic in space, linear blending between frames in time) and, optionally, a second set of weights. From HR clips it builds the LR input itself: it keeps the first `(n − 1) · time_scale + 1` frames of the clip, where `n` is the number of LR frames that fit, crops the frame to a multiple of `scale`, degrades every `time_scale`-th frame to LR with the `degrade` profile, and scores all kept HR frames, the ones between LR frames included. From paired data it takes the LR and HR clips as they are, with their own scale and frame step. `obssplat evaluate` calls this function; [Evaluation](/finetuning/evaluation) shows how to use it.

- **`weights`**: Weights file of the model to evaluate.
- **`data`**: Prepared dataset (directory or `manifest.json`), or raw HR videos or frame directories. A paired manifest is evaluated as pairs.
- **`lora`**: Adapter or adapters merged onto `weights`, as for [`load_model`](/reference/python/inference#load-model).
- **`lora_scale`**: Scale of the adapters given without one.
- **`scale`**: Spatial factor, `2`, `4`, `6` or `8`. Ignored for paired data.
- **`time_scale`**: Source frames per LR frame step. Ignored for paired data.
- **`split`**: Manifest split to evaluate. Ignored for raw clips.
- **`degrade`**: LR profile for HR data: `"clean"` (MATLAB-compatible bicubic downscale, rounded after each axis), `"camera"` (Gaussian blur with σ = 1.2 in linear light, area downscale, and a simulated camera of the `medium` tier at exposure 0.5), or `"h264"` (the clean downscale encoded with `libx264` at CRF 28, keyframe interval 30, no B-frames, preset `medium`).
- **`lr_data`**: Raw LR clips paired with `data` by name.
- **`exposure`**: Known exposure in `(0, 1]` passed to both models, or `None` for unknown.
- **`compare_weights`**: Baseline weights, evaluated without adapters, for a side-by-side comparison.
- **`device`**: Device for both models and LPIPS.
- **`max_clips`**: Evaluate at most this many clips, in name order.
- **`max_frames`**: Read at most this many frames per clip (HR frames, or LR frames for paired data).
- **`compute_lpips`**: Also compute AlexNet LPIPS; needs `obs-splat[eval]`.
- **`save_visuals`**: Directory for one PNG per clip with the middle frame of each method side by side (`Bicubic`, `Baseline`, `Model`, `GT`), named `<clip>_f<frame>.png`.
- **`seed`**: Seed of the `"camera"` profile; clip `i` uses `seed + i`.

**Returns**: the report `dict` described in [Evaluation report](/reference/file-formats#evaluation-report): the settings, a `summary` with the clip-averaged PSNR-Y, SSIM-Y and tOF (and LPIPS) of each method and their differences, and a `clips` list with the same numbers per clip.

**Raises**:

- `ValueError`: no clips were found, or `degrade` is not one of the three profiles.
- `RuntimeError`: no clip has enough frames for `time_scale`, `degrade="h264"` without `libx264` in FFmpeg, or `compute_lpips` without the `lpips` package.
- The errors of `load_model` for `weights`, `lora` and `compare_weights`.

```python
import obssplat
from obssplat.eval import format_eval_report

report = obssplat.evaluate_weights(
    "obssplat.safetensors",
    "my_dataset",
    lora="runs/my_lora/best.lora.safetensors",
    compare_weights="obssplat.safetensors",
    degrade="camera",
)
print(format_eval_report(report))
```

## Evaluation metrics

```python
from obssplat.eval import rgb_to_y, psnr_y, ssim_y, tof, psnr_rgb, ssim_rgb, LPIPSMetric, format_eval_report

rgb_to_y(img: np.ndarray) -> np.ndarray
psnr_y(pred: np.ndarray, gt: np.ndarray) -> float
ssim_y(pred: np.ndarray, gt: np.ndarray) -> float
tof(gt0: np.ndarray, gt1: np.ndarray, pred0: np.ndarray, pred1: np.ndarray) -> float
psnr_rgb(pred: np.ndarray, gt: np.ndarray) -> float
ssim_rgb(pred: np.ndarray, gt: np.ndarray) -> float
LPIPSMetric(net: str = "alex", device: str | torch.device = "cuda")
format_eval_report(report: dict) -> str
```

The metrics `evaluate_weights` computes, on `[H, W, 3]` `uint8` RGB frames.

- **`rgb_to_y`**: BT.601 luma, `(65.481 R + 128.553 G + 24.966 B + 16) / 255` with RGB in `[0, 1]`, as float32 in `[16/255, 235/255]`.
- **`psnr_y`**: PSNR of the luma in dB; `inf` for identical frames.
- **`ssim_y`**: SSIM of the luma on the 0–255 scale, with an 11 × 11 Gaussian window (σ = 1.5), averaged without a 5-pixel border.
- **`tof`**: Temporal optical-flow error: the mean distance between the Farnebäck flow of two ground-truth frames and that of the two predicted frames, computed on grayscale images decoded from lossless PNG. Lower is better.
- **`psnr_rgb`**, **`ssim_rgb`**: The same on the RGB channels.
- **`LPIPSMetric`**: Callable `(pred, gt) -> float` wrapping the `lpips` package; raises `RuntimeError` when it is not installed.
- **`format_eval_report`**: The summary table that `obssplat evaluate` prints.

`psnr_y`, `ssim_y`, `psnr_rgb` and `ssim_rgb` raise `ValueError` when the shapes differ. `obssplat.eval.runner.write_eval_report(report, out_path)` writes a report as indented JSON, creating parent directories.

## `system_info`

```python
obssplat.system_info(
    weights: str | Path | None = None,
    *,
    lora: str | Path | None = None,
) -> dict
```

Collects the software, hardware and codec information that `obssplat info` prints, without changing any state. With `weights` or `lora`, it also reads the metadata of those files.

- **`weights`**: Weights file to describe. It is read as given, without the resolution of `load_model`.
- **`lora`**: Adapter file to describe.

**Returns**: a `dict`:

| Key | Type | Value |
|---|---|---|
| `obssplat_version`, `python`, `torch` | `str` | Package, Python and PyTorch versions |
| `platform`, `machine` | `str` | `platform.platform()` and `platform.machine()` |
| `cpu_count` | `int` | Logical CPUs |
| `cuda_available` | `bool` | `torch.cuda.is_available()` |
| `triton_available`, `gluon_available` | `bool` | Whether Triton is installed, and whether it provides Gluon |
| `triton_version` | `str \| None` | Triton version |
| `tensorboard_available`, `wandb_available` | `bool` | Whether the optional loggers are installed |
| `ffmpeg_available`, `ffprobe_available` | `bool` | Whether the tools are on `PATH` |
| `ffmpeg_encoders` | `list[str]` | Which of `h264`, `h265` and `av1` FFmpeg can encode (`libx264`, `libx265`, `libsvtav1`) |
| `gpus` | `list[dict]` | Per GPU: `index`, `name`, `capability` (such as `"9.0"`), `backend` (`hopper_sm90`, `blackwell_sm120`, `ada_sm89` or `cuda_sm<NN>`) and `vram_gib` |
| `cpu_backend` | `str` | `grace_arm64_sve_neon`, `x86_64_avx512bf16`, `x86_64_avx512`, `x86_64_avx2` or `portable_pytorch` |
| `weights` | `dict` | With `weights`: `path`, `size_mb`, `name`, `version`, `format_version`, `encoder`, `scale_head`, `exposure_cond`, `decoder` (`"<width>x<blocks>"`) |
| `lora` | `dict` | With `lora`: `path`, `size_mb`, `name`, `version`, `format_version`, `rank`, `alpha`, `targets`, `modules` (count), `base_encoder` |

**Raises**: `ValueError` when `weights` or `lora` is not a file of the expected format.

```python
import json
import obssplat

print(json.dumps(obssplat.system_info("obssplat.safetensors"), indent=2))
```

## `download_weights`

```python
obssplat.download_weights(
    dest: str | os.PathLike | None = None,
    *,
    url: str | None = None,
    repo_id: str | None = None,
    filename: str = "obssplat.safetensors",
    revision: str = "main",
    sha256: str | None = None,
    verify_default: bool = True,
    force: bool = False,
) -> Path
```

Downloads a weights file, verifies it and moves it into place atomically. The source is `url`, else `$OBSSPLAT_WEIGHTS_URL`, else the Hugging Face repository `repo_id` (default `latrixlabs/obs-splat`), fetched with `huggingface_hub` when it is installed (`obs-splat[hub]`) and over HTTPS from `https://huggingface.co/<repo_id>/resolve/<revision>/<filename>` otherwise. The download goes to `<dest>.part`; its SHA-256 and ObsSplat metadata are checked before it is renamed to `dest`, and the partial file is deleted on any error. The HTTPS download prints its progress to standard error when that is a terminal. If `dest` already exists and `force` is `False`, nothing is downloaded: the existing file is verified and returned. `obssplat download` calls this function.

- **`dest`**: Target file. `None` uses `<cache dir>/<filename>` (see [Weights files](#weights-files)).
- **`url`**: Direct download URL.
- **`repo_id`**: Hugging Face repository.
- **`filename`**: File name in the repository.
- **`revision`**: Repository branch, tag or commit.
- **`sha256`**: Expected SHA-256 as hexadecimal, compared without regard to case.
- **`verify_default`**: Without `sha256`, check the digest of the v0.1.0 release (`763b6d82…671695cf`) when the download is that file: no `url` or `$OBSSPLAT_WEIGHTS_URL`, and the default `repo_id`, `filename` and `revision`. Set it to `False` to skip the check.
- **`force`**: Download again even if `dest` exists.

**Returns**: the path of the verified file.

**Raises**:

- `ValueError`: the digest does not match, or the file is not an ObsSplat v1 weights file.
- The network errors of `urllib` or `huggingface_hub`.

```python
import obssplat

path = obssplat.download_weights()  # ~/.cache/obssplat/obssplat.safetensors, SHA-256 checked
model = obssplat.load_model(path)
```

## Weights files

```python
from obssplat.weights import (
    default_cache_dir, resolve_weights, read_metadata, read_config, read_state_dict, save_weights, sha256_file,
)

default_cache_dir() -> Path
resolve_weights(path: str | os.PathLike | None) -> Path
read_metadata(path: str | os.PathLike) -> dict[str, str]
read_config(path: str | os.PathLike) -> ObsSplatConfig
read_state_dict(path: str | os.PathLike) -> dict[str, torch.Tensor]
save_weights(
    path: str | os.PathLike,
    state_dict: dict[str, torch.Tensor],
    config: ObsSplatConfig,
    *,
    name: str = "ObsSplat",
    version: str = "",
    extra_metadata: dict[str, str] | None = None,
) -> None
sha256_file(path: str | os.PathLike, chunk_bytes: int = 4194304) -> str
```

Readers and writers of the [ObsSplat v1 weights format](/reference/file-formats#weights-files).

- **`default_cache_dir`**: `$OBSSPLAT_CACHE_DIR` (with `~` expanded), else `$XDG_CACHE_HOME/obssplat`, else `~/.cache/obssplat`.
- **`resolve_weights`**: The file `load_model` would load: `path`, else `$OBSSPLAT_WEIGHTS`, else `obssplat.safetensors` in the cache directory if it exists. Raises `FileNotFoundError` otherwise, or when the chosen path does not exist.
- **`read_metadata`**: The metadata of a weights file, as strings. Raises `ValueError` unless `format` is `"obssplat"` and `format_version` is `"1"`.
- **`read_config`**: The `ObsSplatConfig` (`obssplat.models.config`) parsed from `model_config`. Raises `ValueError` for unknown fields.
- **`read_state_dict`**: All tensors, on the CPU, after checking the metadata.
- **`save_weights`**: Writes a v1 file: floating-point tensors converted to FP32, the config as `model_config`, and `name` and `version`. `extra_metadata` adds string entries but cannot replace `format`, `format_version` or `model_config`. The file is written in place; write to a temporary name and rename it for an atomic update.
- **`sha256_file`**: Hexadecimal SHA-256 of a file, read in chunks of `chunk_bytes`.

To build a model without `load_model`:

```python
from obssplat.api import configure_runtime
from obssplat.models.obssplat import ObsSplat
from obssplat.utils.precision import check_fp32, use_ieee_fp32
from obssplat.weights import read_config, read_state_dict, resolve_weights

use_ieee_fp32()
path = resolve_weights(None)
model = ObsSplat(read_config(path))
model.load_state_dict(read_state_dict(path))
model = model.to("cuda").eval().requires_grad_(False)
check_fp32("cuda")
configure_runtime(model)
```

The module constants are `FORMAT = "obssplat"`, `FORMAT_VERSION = "1"`, `DEFAULT_HF_REPO = "latrixlabs/obs-splat"`, `DEFAULT_FILENAME = "obssplat.safetensors"` and `DEFAULT_SHA256`, the digest of the released file. These environment variables are read:

| Variable | Read by | Effect |
|---|---|---|
| `OBSSPLAT_WEIGHTS` | `resolve_weights`, `load_model` and the CLI | Weights file used when none is given |
| `OBSSPLAT_CACHE_DIR` | `default_cache_dir` | Cache directory for the default weights |
| `XDG_CACHE_HOME` | `default_cache_dir` | Parent of the cache directory when `OBSSPLAT_CACHE_DIR` is unset |
| `OBSSPLAT_WEIGHTS_URL` | `download_weights` | Download URL when `url` is not given |
| `TORCH_NUM_THREADS`, `OMP_NUM_THREADS` | `configure_cpu_runtime` | PyTorch thread count for CPU inference |
| `WORLD_SIZE`, `RANK`, `LOCAL_RANK` | `finetune` | Set by `torchrun` for DDP fine-tuning |

## Precision helpers

```python
from obssplat.utils.precision import use_ieee_fp32, fp32_settings, check_fp32

use_ieee_fp32() -> None
fp32_settings() -> dict[str, str]
check_fp32(device: str | torch.device = "cuda", tol: float = 1e-05) -> dict[str, float]
```

ObsSplat keeps its geometry in IEEE FP32, and TF32 would silently lower the precision of float32 matmuls and convolutions. `load_model` and `finetune` call these functions; call them yourself in scripts that run ObsSplat modules without `load_model`. [Numerics and Precision](/architecture/numerics-and-precision) describes the policy.

- **`use_ieee_fp32`**: Sets `fp32_precision = "ieee"` on `torch.backends`, `torch.backends.cuda.matmul`, `torch.backends.cudnn.conv` and `torch.backends.cudnn.rnn` for the process. It uses only the `fp32_precision` API, never the legacy `allow_tf32` flags.
- **`fp32_settings`**: The current `fp32_precision` of those four backends, keyed `"global"`, `"cuda.matmul"`, `"cudnn.conv"` and `"cudnn.rnn"`.
- **`check_fp32`**: Runs a 256 × 256 matmul and a 3 × 3 convolution on `device` and compares them with float64. Returns the relative errors as `{"matmul": ..., "conv": ...}`, and raises `RuntimeError`, naming the current settings, when either exceeds `tol` (TF32 gives about 1e-4, IEEE about 1e-6).

```python
from obssplat.utils.precision import check_fp32, use_ieee_fp32

use_ieee_fp32()
print(check_fp32("cuda"))  # raises if TF32 is still active
```

## Video I/O

```python
from obssplat.video_io import (
    StreamInfo, probe_stream_info, iter_frames_auto, iter_frames, iter_frames_ffmpeg, iter_frame_dir,
    read_video, frame_rate, VideoWriter, FrameDirWriter, CODEC_PROFILES,
)
```

The decoders and encoders behind `upscale_video`. Frames are `[H, W, 3]` `uint8` RGB. Functions that open video files through FFmpeg raise `RuntimeError` when `ffmpeg` or `ffprobe` is not on `PATH`. [Streaming Video I/O](/features/video-io) describes the media handling.

### `probe_stream_info`

```python
probe_stream_info(path: str | Path) -> StreamInfo
```

Probes a video file with `ffprobe`, or a frame directory, and returns a frozen `StreamInfo` with `width`, `height`, `fps` (a `Fraction`), `frame_count` (`None` when unknown), `has_audio`, `audio_codec`, `is_hdr`, `color_transfer` and `rotation` (degrees). A frame directory reports the size of its first image, 30 fps and its image count. Raises `OSError` when the file has no video stream or the directory has no readable images.

### `iter_frames_auto`

```python
iter_frames_auto(
    path: str | Path,
    *,
    max_frames: int | None = None,
    hdr_tonemap: str = "auto",
    stream_info: StreamInfo | None = None,
) -> Iterator[np.ndarray]
```

Yields the frames of a video file or frame directory, one at a time. Frame directories are read with `iter_frame_dir`. Upright SDR video is decoded with OpenCV; with `hdr_tonemap="auto"`, HDR10, HLG and rotated video goes through `iter_frames_ffmpeg`. `"on"` always uses FFmpeg and `"off"` always OpenCV; another value raises `ValueError`. Pass `stream_info` to reuse an earlier probe.

### Other readers

```python
iter_frames(path: str | Path) -> Iterator[np.ndarray]
iter_frames_ffmpeg(
    path: str | Path,
    width: int,
    height: int,
    *,
    color_transfer: str | None = None,
    max_frames: int | None = None,
) -> Iterator[np.ndarray]
iter_frame_dir(dir_path: str | Path, *, max_frames: int | None = None) -> Iterator[np.ndarray]
read_video(path: str | Path, max_frames: int | None = None) -> np.ndarray
frame_rate(path: str | Path) -> Fraction
```

- **`iter_frames`**: OpenCV decoding, BGR converted to RGB. Raises `OSError` when the file cannot be opened.
- **`iter_frames_ffmpeg`**: FFmpeg decoding through a pipe, with `-fps_mode passthrough`. When `color_transfer` is `"smpte2084"` or `"arib-std-b67"`, it tone-maps to BT.709 SDR with the Mobius operator. `width` and `height` are the size of the decoded frames. Raises `RuntimeError` when FFmpeg fails before the first frame.
- **`iter_frame_dir`**: The images of a directory in natural filename order. Raises `OSError` when there are none or one cannot be read.
- **`read_video`**: All frames of a video, decoded with OpenCV, as one `[T, H, W, 3]` array. Raises `OSError` when no frame decodes.
- **`frame_rate`**: The average frame rate of the first video stream. Raises `ValueError` when it is unknown.

### `VideoWriter`

```python
VideoWriter(
    path: str | Path,
    width: int,
    height: int,
    fps: Fraction,
    crf: int = 14,
    *,
    codec: str = "h264",
    preset: str | None = None,
    pix_fmt: str | None = None,
    audio_source: str | Path | None = None,
    audio_codec: str | None = None,
    keep_audio: bool = False,
)
```

Encodes frames with FFmpeg as they are written. `codec`, `crf`, `preset` and `pix_fmt` behave as in [`upscale_video`](/reference/python/inference#upscale-video); the keys of `CODEC_PROFILES` are the valid codecs. With `keep_audio` and an `audio_source`, the first audio stream of that file is added in the same pass; `audio_codec` (the source's codec name) decides whether it can be copied into an MP4 or MOV container. For a 4:2:0 pixel format, an odd width or height is cropped by one pixel. `write(frame)` takes a `[height, width, 3]` `uint8` RGB frame and raises `ValueError` for any other shape; the `frames` attribute counts the frames written. Use it as a context manager: on a clean exit `close()` finalizes the file and raises `RuntimeError` if FFmpeg failed, and on an exception the FFmpeg process is stopped. The constructor raises `ValueError` for an unknown codec.

### `FrameDirWriter`

```python
FrameDirWriter(out_dir: str | Path, *, ext: str = "png", jpeg_quality: int = 95)
```

Writes frames as `000000.png`, `000001.png`, … (or `.jpg` with `ext="jpg"`) in `out_dir`, creating it. It has the same `write`, `frames` and context-manager interface as `VideoWriter`; `ext` other than `"png"` or `"jpg"` raises `ValueError`.

```python
from obssplat.video_io import VideoWriter, iter_frames_auto, probe_stream_info

info = probe_stream_info("in.mp4")
with VideoWriter("copy.mp4", info.width, info.height, info.fps, codec="hevc", crf=18,
                 audio_source="in.mp4", audio_codec=info.audio_codec, keep_audio=info.has_audio) as writer:
    for frame in iter_frames_auto("in.mp4", stream_info=info):
        writer.write(frame)
```
