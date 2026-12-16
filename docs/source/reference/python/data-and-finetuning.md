# Data and Fine-Tuning

Dataset inspection and preparation live in [`obssplat/data/`](https://github.com/latrixlabs/obs-splat/tree/main/obssplat/data), the fine-tuning engine in [`obssplat/finetune/`](https://github.com/latrixlabs/obs-splat/tree/main/obssplat/finetune) and LoRA adapters in [`obssplat/lora.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/lora.py). The functions and classes below are re-exported from `obssplat`. Import the other names of the fine-tuning package with `from obssplat.finetune import load_config`: after `import obssplat`, the attribute `obssplat.finetune` is the `finetune` function, not the subpackage.

`prepare_dataset` (with `workers > 1`) and `finetune` (with `workers > 0`) start worker processes with the `forkserver` method, so a script that calls them must guard its entry point with `if __name__ == "__main__":`.

## `inspect_path`

```python
obssplat.inspect_path(
    path: str | Path,
    *,
    scales: tuple[int, ...] = (4,),
    frames: int = 14,
    crop: int | None = None,
    margin: int | None = None,
    every: int = 1,
) -> InspectionReport
```

Inspects raw media or a prepared dataset and reports whether it is ready for fine-tuning. Videos are probed with `ffprobe`, or with OpenCV when `ffprobe` is missing (then without HDR, rotation or VFR detection). A video is HDR when its transfer is `smpte2084` (PQ) or `arib-std-b67` (HLG), and variable-frame-rate when its average and nominal frame rates differ by more than 3%.

`path` is classified in this order: a `manifest.json` or other `.json` file, or a directory containing `manifest.json`, is a prepared dataset; a video file is one video; a directory with images directly inside is one frame directory; otherwise the directory is searched recursively for videos (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.m4v`, `.ts`, `.mts`) and then for frame directories (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`).

- **`path`**: Video file, directory of videos or frame directories, or prepared dataset.
- **`scales`**: Spatial scales to check the frame size for, from `(2, 4, 6, 8)`.
- **`frames`**: Clip length in LR frames that training will sample.
- **`crop`**, **`margin`**: LR crop side and context margin in pixels. `None` uses the per-scale defaults of the table below.
- **`every`**: Temporal step between LR frames, in source frames.

A clip is too short when it has fewer than `(frames − 1) · every + 1` frames, and too small when its shorter display side is below `max(scale · (crop + 2 · margin))` over `scales`:

| Scale | Default `crop` | Default `margin` | Smallest side (defaults) |
|---:|---:|---:|---:|
| 2 | 64 | 32 | 256 |
| 4 | 64 | 32 | 512 |
| 6 | 40 | 32 | 624 |
| 8 | 32 | 24 | 640 |

**Returns**: an `InspectionReport` dataclass, with `to_dict()` and `format_text()`:

| Field | Type | Meaning |
|---|---|---|
| `path` | `str` | `path` as given |
| `kind` | `str` | `"manifest"`, `"videos"` or `"frame_dirs"` |
| `num_items` | `int` | Videos, frame directories or manifest segments found |
| `total_frames` | `int` | Frames over all items |
| `resolutions` | `dict[str, int]` | Item count per `"WxH"` (display size for videos) |
| `hdr_count`, `vfr_count`, `rotated_count` | `int` | Videos that are HDR, variable-frame-rate or rotated |
| `fps_range` | `tuple[float, float] \| None` | Lowest and highest frame rate |
| `too_short`, `too_small` | `list[str]` | Items below the length or size limit |
| `warnings` | `list[str]` | Human-readable findings |
| `recommendations` | `dict` | `needs_prepare` (videos with HDR, VFR or rotation), `fps_mode` (`"hfr"` when the highest rate is at least 90 fps, else `"standard"`), `suggested_every` (4 for high-frame-rate footage, else 1), `supported_scales` (the scales the smallest item supports), and `max_crop_at_margin` when the smallest item is too small |
| `items` | `list[dict]` | Per-item probe results (manifest items carry their `split`) |

**Raises**: `FileNotFoundError` when `path` does not exist, `ValueError` when it contains no supported media or the JSON file is not an ObsSplat manifest, and `OSError` or `subprocess.CalledProcessError` when a video or image cannot be read.

```python
import obssplat

report = obssplat.inspect_path("raw_videos", scales=(2, 4, 6, 8))
print(report.format_text())
```

## `PrepareConfig`

```python
obssplat.PrepareConfig(
    input_path: Path,
    out_dir: Path,
    lr_input_path: Path | None = None,
    mode: str = "hr",
    max_height: int = 0,
    align: int = 16,
    scale: int | None = None,
    every: int | None = None,
    format: str = "jpg",
    jpeg_quality: int = 95,
    segment_seconds: float = 3.0,
    stride_seconds: float = 10.0,
    min_frames: int = 32,
    eval_frames: int = 32,
    deduplicate: bool = True,
    dup_rel: float = 0.25,
    dup_floor: float = 0.03,
    rep_max: float = 0.35,
    cut_detect: bool = True,
    cut_min: float = 18.0,
    cut_k: float = 6.0,
    cut_margin: int = 3,
    quality_filter: bool = True,
    dark_threshold: float = 12.0,
    dark_max_frac: float = 0.2,
    sharp_min: float = 40.0,
    val_fraction: float = 0.1,
    test_fraction: float = 0.05,
    split_by: str = "auto",
    guard_seconds: float = 10.0,
    contact_sheet: bool = False,
    workers: int = 4,
    seed: int = 1,
    overwrite: bool = False,
)
```

Frozen dataclass with every option of `prepare_dataset`; `obssplat prepare` builds one from its flags. Pass `pathlib.Path` objects for the three path fields: they are not converted from `str`. Luma statistics for duplicate, cut and quality detection are computed on grayscale frames at most 960 pixels wide.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `input_path` | `Path` | required | Raw HR video file, or directory of videos or frame directories |
| `out_dir` | `Path` | required | Output dataset directory |
| `lr_input_path` | `Path \| None` | `None` | LR clips for paired mode, matched to `input_path` by file stem or frame-directory path |
| `mode` | `str` | `"hr"` | `"hr"` (HR footage, degraded on the fly during training) or `"paired"` (real LR–HR pairs) |
| `max_height` | `int` | `0` | Downscale taller footage to this height, keeping the aspect ratio; `0` keeps the native size. Not used in paired mode |
| `align` | `int` | `16` | Round output height and width down to a multiple of this even number `≥ 2`; in paired mode the LR side uses `max(2, align // scale)` |
| `scale` | `int \| None` | `None` | Paired mode: expected HR/LR spatial factor; `None` infers it, and all clips must agree |
| `every` | `int \| None` | `None` | Paired mode: expected HR frames per LR frame step; `None` infers it from `T_hr = (T_lr − 1) · every + 1` |
| `format` | `str` | `"jpg"` | Training frame format, `"jpg"` or `"png"`; validation and test frames are always PNG |
| `jpeg_quality` | `int` | `95` | JPEG quality (4:4:4 chroma) |
| `segment_seconds` | `float` | `3.0` | Target length of a training segment, at least `min_frames` frames |
| `stride_seconds` | `float` | `10.0` | Distance between the starts of consecutive segments in a shot |
| `min_frames` | `int` | `32` | Fewest unique frames in a segment; shorter shots are dropped (`≥ 2`) |
| `eval_frames` | `int` | `32` | Frames in each validation and test segment (`≥ 2`) |
| `deduplicate` | `bool` | `True` | Remove repeated frames, recovering the true frame rate of 24 or 30 fps footage stored at 60 fps |
| `dup_rel` | `float` | `0.25` | A frame is a repeat when its luma difference to the previous frame is below `dup_rel` times the 80th percentile of the differences within 7 frames on either side |
| `dup_floor` | `float` | `0.03` | Lower bound of that repeat threshold |
| `rep_max` | `float` | `0.35` | A shot whose repeats differ by more than `rep_max` times its real frame differences (median), at a non-standard rate, is a blended frame-rate conversion and is dropped |
| `cut_detect` | `bool` | `True` | Split recordings at shot cuts |
| `cut_min` | `float` | `18.0` | Smallest mean absolute luma difference (0–255) that can mark a cut |
| `cut_k` | `float` | `6.0` | A cut also needs a difference above `cut_k` times the median of the differences within 6 frames on either side |
| `cut_margin` | `int` | `3` | Frames dropped on each side of every cut |
| `quality_filter` | `bool` | `True` | Drop dark and blurred segments |
| `dark_threshold` | `float` | `12.0` | Mean luma (0–255) below which a frame is dark |
| `dark_max_frac` | `float` | `0.20` | Drop a segment when more than this fraction of its frames are dark |
| `sharp_min` | `float` | `40.0` | Drop a segment when the median variance of its Laplacian is below this |
| `val_fraction` | `float` | `0.10` | Fraction of sources (or segments) held out for validation, in `[0, 1)` |
| `test_fraction` | `float` | `0.05` | Fraction held out for test, in `[0, 1)`; `val_fraction + test_fraction < 1` |
| `split_by` | `str` | `"auto"` | `"video"` assigns whole sources to one split; `"segment"` splits each recording in time; `"auto"` uses `"video"` for three or more sources |
| `guard_seconds` | `float` | `10.0` | With `"segment"`, drop training segments within this many seconds of a validation or test segment |
| `contact_sheet` | `bool` | `False` | Also write `preview_<split>.png` thumbnail sheets |
| `workers` | `int` | `4` | Processes that render segments; `1` or less renders in the calling process |
| `seed` | `int` | `1` | Seed of the split assignment |
| `overwrite` | `bool` | `False` | Replace a non-empty `out_dir` |

**Raises**: `ValueError` from the constructor when `mode`, `format` or `split_by` has another value, `mode="paired"` has no `lr_input_path`, `align` is odd or below 2, `min_frames` or `eval_frames` is below 2, or the split fractions are out of range.

## `prepare_dataset`

```python
obssplat.prepare_dataset(cfg: PrepareConfig, *, log=print) -> dict
```

Builds a fine-tuning dataset in `cfg.out_dir` and writes its `manifest.json`. In `"hr"` mode it decodes every source (HDR10 and HLG are tone-mapped to BT.709 with FFmpeg `zscale` and Mobius, rotation is applied, and variable-frame-rate video is decoded frame by frame with `-fps_mode passthrough`), removes repeated frames, splits shots at cuts, samples segments, drops dark and blurred ones, assigns the splits without leakage, and resizes to the aligned size with FP32 `INTER_AREA` (or only center-crops when alignment trims a few pixels). In `"paired"` mode it matches LR and HR clips by name, checks that each pair has an integer spatial factor and an aligned frame count, assigns whole clips to splits, and writes every frame of both. Segments are written to a temporary directory and renamed when complete.

- **`cfg`**: The `PrepareConfig`.
- **`log`**: Callable that receives a one-line summary at the end, or `None` for no output.

**Returns**: the manifest as a `dict`, the same content as `manifest.json` ([Dataset manifest](/reference/file-formats#dataset-manifest)).

**Raises**:

- `FileExistsError`: `out_dir` is not empty and `overwrite` is `False`.
- `FileNotFoundError`: `input_path` does not exist.
- `ValueError`: `input_path` is already a prepared dataset or contains no supported media; in paired mode, no clip names match, a pair is not an integer spatial multiple, its frame counts do not align, or its factor disagrees with `scale`, `every` or the other pairs.
- `RuntimeError`: no segment survived the filters (the message lists the drop counts).
- `OSError`: a source cannot be decoded or a frame cannot be written.

```python
from pathlib import Path
import obssplat

def main() -> None:
    cfg = obssplat.PrepareConfig(input_path=Path("raw_videos"), out_dir=Path("my_dataset"), max_height=720)
    manifest = obssplat.prepare_dataset(cfg)
    print(manifest["stats"])

if __name__ == "__main__":
    main()
```

## `validate_dataset`

```python
obssplat.validate_dataset(
    path: str | Path,
    *,
    scales: tuple[int, ...] = (4,),
    frames: int = 14,
    crop: int | None = None,
    margin: int | None = None,
    every: int = 1,
    lr_path: str | Path | None = None,
    check_decode: bool = True,
) -> DatasetValidationReport
```

Checks a prepared dataset or raw clips before training and collects every problem instead of stopping at the first. For a manifest it checks the format and version, that `train` is not empty, that no segment name appears in two splits, that each segment directory has the listed frame count and size, that frames decode, and that training segments meet the length and size limits of `inspect_path`; for a paired manifest, that each HR segment is `scale` times its LR segment. Unless the manifest was split by segment, a source video that appears in both `train` and `val` or `test` is a warning. For raw clips it checks the length and size of each clip and warns about HDR and variable-frame-rate videos; with `lr_path`, it checks that LR and HR clip names match and that each pair is an integer spatial multiple. `finetune` runs it with `check_decode=False` before training on HR data.

- **`path`**: Prepared dataset (directory or `manifest.json`), or raw HR videos or frame directories.
- **`scales`**, **`frames`**, **`crop`**, **`margin`**, **`every`**: As in `inspect_path`.
- **`lr_path`**: Raw LR clips to validate as pairs of `path`.
- **`check_decode`**: Decode the first, middle and last frame of each segment; `False` decodes only the first.

**Returns**: a `DatasetValidationReport` dataclass with `path`, `ok` (`True` when there are no errors), `errors` and `warnings` (lists of `ValidationIssue`), `summary` (the input kind and clip counts), and `to_dict()` and `format_text()`. A `ValidationIssue` has `severity` (`"error"` or `"warning"`), `code`, `message` and `clip`:

| Severity | Codes |
|---|---|
| Error | `discovery`, `manifest_parse`, `manifest_format`, `no_train`, `split_leakage`, `missing_dir`, `empty_dir`, `frame_count`, `corrupt_frame`, `inconsistent_size`, `size_mismatch`, `paired_scale`, `too_short`, `too_small`, `no_pairs` |
| Warning | `no_val`, `source_overlap`, `unmatched_hr`, `unmatched_lr`, `hdr_input`, `vfr_input` |

Problems with the data are reported, not raised; errors from probing raw clips propagate.

```python
import obssplat

report = obssplat.validate_dataset("my_dataset", scales=(2, 4))
if not report.ok:
    raise SystemExit(report.format_text())
```

## `FinetuneConfig`

```python
obssplat.FinetuneConfig(
    weights: str,
    out_dir: str,
    data: str | None = None,
    lr_data: str | None = None,
    hr_data: str | None = None,
    val_data: str | None = None,
    val_lr_data: str | None = None,
    scales: tuple[int, ...] = (4,),
    frames: int = 14,
    every: tuple[int, ...] = (1,),
    taus_per_interval: int = 3,
    crop: int | None = None,
    margin: int | None = None,
    fps_mode: str = "auto",
    degrade: DegradeConfig = DegradeConfig(),
    paired_exposure: float | None = None,
    steps: int = 5000,
    batch: int = 8,
    micro_batch: int | None = None,
    lr: float = 3e-05,
    lr_min: float = 1e-06,
    warmup: int = 500,
    betas: tuple[float, float] = (0.9, 0.99),
    weight_decay: float = 0.0,
    grad_clip: float = 1.0,
    ema_decay: float = 0.999,
    loss_charbonnier: float = 1.0,
    loss_mse: float = 10.0,
    loss_lpips: float = 0.0,
    lpips_net: str = "alex",
    loss_impl: str = "auto",
    freeze: tuple[str, ...] = (),
    freeze_until: int | None = None,
    unfreeze_flow_at: int | None = None,
    flow_lr_scale: float = 0.1,
    lora: LoraConfig = LoraConfig(),
    logging: LoggerConfig = LoggerConfig(),
    device: str = "cuda",
    vram_preset: str = "auto",
    render_chunk: int | None = None,
    render_checkpoint: bool | None = None,
    encoder_checkpoint: bool | None = None,
    compile: bool = False,
    compile_mode: str = "default",
    static_shapes: bool = True,
    seed: int = 1,
    workers: int = 4,
    prefetch: int = 2,
    log_every: int = 50,
    val_every: int = 1000,
    val_at_start: bool = False,
    val_max_clips: int = 8,
    val_max_frames: int = 32,
    val_degrade: str = "clean",
    save_every: int = 1000,
    export_every: int = 0,
    preview_every: int = 0,
    resume: bool = False,
    max_bad_steps: int = 5,
    validate_data: bool = True,
)
```

Frozen dataclass with the complete configuration of a fine-tuning run. Build it in Python, or load a TOML or JSON recipe with [`load_config`](#load-config-and-save-config) ([Fine-tuning recipes](/reference/file-formats#fine-tuning-recipes)). Provide either `data` or both `lr_data` and `hr_data`.

Inputs and outputs:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `weights` | `str` | required | Base ObsSplat v1 weights file |
| `out_dir` | `str` | required | Run directory ([Fine-tuning run directory](/reference/file-formats#fine-tuning-run-directory)) |
| `data` | `str \| None` | `None` | Prepared dataset (directory or `manifest.json`, `train` split), or raw HR videos or frame directories; a paired manifest selects paired training |
| `lr_data`, `hr_data` | `str \| None` | `None` | Paired training from raw LR and HR clips, matched by name |
| `val_data` | `str \| None` | `None` | Held-out validation data; `None` uses the `val` split of `data` when it has one, else no validation |
| `val_lr_data` | `str \| None` | `None` | LR clips paired with `val_data` |

Sampling and degradation:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `scales` | `tuple[int, ...]` | `(4,)` | Spatial scales from `(2, 4, 6, 8)`; each step draws one with equal probability (paired data uses its own scale) |
| `frames` | `int` | `14` | LR frames per training clip, `≥ 2` |
| `every` | `tuple[int, ...]` | `(1,)` | Source frames between consecutive LR frames; each step draws one value. Above 1, frames between them become extra targets |
| `taus_per_interval` | `int` | `3` | Targets between two LR frames when `every > 1` (at most `every − 1`), drawn from strata symmetric about τ = 0.5 |
| `crop` | `int \| None` | `None` | LR crop side, a multiple of 8; `None` uses the VRAM preset's crop, else the per-scale default (64, 64, 40, 32 for ×2, ×4, ×6, ×8) |
| `margin` | `int \| None` | `None` | LR context around the crop for optical flow; `None` uses the per-scale default (32, 32, 32, 24) |
| `fps_mode` | `str` | `"auto"` | `"hfr"` synthesizes multi-frame exposure blur and passes the exposure to the model; `"standard"` keeps single frames with unknown exposure; `"auto"` uses `"hfr"` for clips at 90 fps or more (the manifest's `fps_class`, or the video's rate; raw frame directories count as standard) |
| `degrade` | `DegradeConfig` | `DegradeConfig()` | On-the-fly degradation of HR data; not used for paired data |
| `paired_exposure` | `float \| None` | `None` | Known exposure `e` in `(0, 1]` passed with paired clips; `None` leaves it unknown |

Optimization:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `steps` | `int` | `5000` | Optimizer steps, `≥ 1` |
| `batch` | `int` | `8` | Clips per step over all processes; with DDP, a multiple of the world size |
| `micro_batch` | `int \| None` | `None` | Clips per forward and backward pass (gradient accumulation); `batch` must be a multiple. `None` uses the largest divisor of `batch` not above the preset's value |
| `lr` | `float` | `3e-5` | Peak learning rate (the CLI uses `1e-4` with `--lora` when `--lr` is not given) |
| `lr_min` | `float` | `1e-6` | Final learning rate of the cosine decay, `0 ≤ lr_min ≤ lr` |
| `warmup` | `int` | `500` | Linear warmup steps, `0 ≤ warmup < steps` |
| `betas` | `tuple[float, float]` | `(0.9, 0.99)` | AdamW betas |
| `weight_decay` | `float` | `0.0` | AdamW weight decay |
| `grad_clip` | `float` | `1.0` | Largest global gradient norm |
| `ema_decay` | `float` | `0.999` | Decay of the exponential moving average that is exported, in `[0, 1)` |
| `loss_charbonnier` | `float` | `1.0` | Weight of the Charbonnier loss |
| `loss_mse` | `float` | `10.0` | Weight of the MSE loss |
| `loss_lpips` | `float` | `0.0` | Weight of a frozen LPIPS loss in FP32, `≥ 0`; above 0 it needs `obs-splat[eval]` |
| `lpips_net` | `str` | `"alex"` | LPIPS backbone, `"alex"` or `"vgg"` |
| `loss_impl` | `str` | `"auto"` | Charbonnier implementation: `"auto"` and `"triton"` use the fused Triton kernel on CUDA, `"aten"` uses PyTorch |

Freezing, LoRA and logging:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `freeze` | `tuple[str, ...]` | `()` | Modules to freeze: `encoder`, `motion`, `payload`, `fusion`, `decoder`, `scale_head`, `visibility`, `spline`, or parameter-name prefixes. With LoRA, only the adapters inside them are frozen. RAFT is controlled by `unfreeze_flow_at` instead |
| `freeze_until` | `int \| None` | `None` | Step at which the frozen modules start training; `None` keeps them frozen |
| `unfreeze_flow_at` | `int \| None` | `None` | Step at which RAFT starts training (full fine-tuning only); `None` keeps it frozen |
| `flow_lr_scale` | `float` | `0.1` | Learning-rate multiplier of the RAFT parameters |
| `lora` | `LoraConfig` | `LoraConfig()` | LoRA adapter training ([`LoraConfig`](#loraconfig)) |
| `logging` | `LoggerConfig` | `LoggerConfig()` | TensorBoard and Weights & Biases ([`LoggerConfig`](#loggerconfig)) |

Memory, hardware and compilation:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `device` | `str` | `"cuda"` | Training device; under `torchrun`, `cuda:$LOCAL_RANK` |
| `vram_preset` | `str` | `"auto"` | Memory preset (table below) for the settings left at `None` |
| `render_chunk` | `int \| None` | `None` | Targets rendered per chunk; `None` uses the preset (`gh200`: all at once) |
| `render_checkpoint` | `bool \| None` | `None` | Recompute render chunks in the backward pass; `None` uses the preset |
| `encoder_checkpoint` | `bool \| None` | `None` | Gradient checkpointing in the encoder; `None` uses the preset |
| `compile` | `bool` | `False` | `torch.compile` each encoder stage and the motion, fusion, decoder and scale-head modules (CUDA only) |
| `compile_mode` | `str` | `"default"` | `torch.compile` mode |
| `static_shapes` | `bool` | `True` | Compile for static shapes (no automatic dynamic shapes, at most 64 recompilations) |

Run control, validation and checkpoints:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `seed` | `int` | `1` | Seed of sampling, degradation and LoRA initialization; a resumed run must use the same seed |
| `workers` | `int` | `4` | Data loader processes; `0` loads in the training process |
| `prefetch` | `int` | `2` | Batches prefetched per worker |
| `log_every` | `int` | `50` | Steps per `train.jsonl` record and log line, `≥ 1` |
| `val_every` | `int` | `1000` | Steps between validations of the EMA model; `0` turns periodic validation off |
| `val_at_start` | `bool` | `False` | Also validate before the first step |
| `val_max_clips` | `int` | `8` | Validation clips used |
| `val_max_frames` | `int` | `32` | Frames read per validation clip |
| `val_degrade` | `str` | `"clean"` | Recorded in the configuration; the built-in validation always uses clean bicubic LR frames |
| `save_every` | `int` | `1000` | Steps between writes of `checkpoints/latest.pt`, `≥ 1` |
| `export_every` | `int` | `0` | Steps between exports of `step_<N>.safetensors` (or `.lora.safetensors`); `0` turns them off |
| `preview_every` | `int` | `0` | Steps between `LR \| prediction \| ground truth` PNG panels in `previews/`; `0` turns them off |
| `resume` | `bool` | `False` | Continue from `<out_dir>/checkpoints/latest.pt` if it exists |
| `max_bad_steps` | `int` | `5` | Consecutive steps with a non-finite loss or gradient (skipped) before the run stops, `≥ 1` |
| `validate_data` | `bool` | `True` | Run `validate_dataset` on HR data before training |

VRAM presets fill `micro_batch`, `render_chunk`, `render_checkpoint`, `encoder_checkpoint` and `crop` when they are `None`. `"auto"` picks the preset from the total memory of the CUDA device, and `"16gb"` for other devices:

| Preset | `"auto"` from | `micro_batch` | `render_chunk` | `render_checkpoint` | `encoder_checkpoint` | `crop` |
|---|---|---:|---:|---|---|---:|
| `gh200` | 64 GiB | 4 | all | `False` | `False` | default |
| `32gb` | 28 GiB | 4 | 12 | `True` | `True` | default |
| `24gb` | 20 GiB | 2 | 24 | `True` | `True` | default |
| `16gb` | 14 GiB | 2 | 12 | `True` | `True` | default |
| `12gb` | 10 GiB | 1 | 12 | `True` | `True` | default |
| `8gb` | below 10 GiB | 1 | 8 | `True` | `True` | 48 |

Methods: `with_resolved_vram(device)` returns a copy with the preset applied and `vram_preset` set to the chosen tier; `to_dict()` returns a JSON-compatible `dict`; `FinetuneConfig.from_dict(raw)` builds a configuration from such a `dict`, accepting a single integer for `scales` and `every`, a string for `freeze`, and a preset name or table for `degrade`.

**Raises**: `ValueError` from the constructor when neither `data` nor both `lr_data` and `hr_data` are given, only one of `lr_data` and `hr_data` is given, `steps`, `batch` or `frames` is too small, an `every` value is below 1, the learning-rate schedule or `warmup` is invalid, `ema_decay`, `paired_exposure` or `loss_lpips` is out of range, `fps_mode`, `loss_impl`, `lpips_net` or `vram_preset` has another value, `batch` is not a multiple of `micro_batch`, `log_every`, `save_every` or `max_bad_steps` is below 1, or `val_every`, `export_every` or `preview_every` is negative.

## `DegradeConfig`

```python
obssplat.DegradeConfig(
    preset: str = "real",
    clean: float = 0.30,
    exposure: float = 0.20,
    tiers: dict[str, float] = {"mild": 0.35, "medium": 0.45, "severe": 0.20},
    variable_exposure: float = 0.30,
    night: float = 0.15,
    unknown: float = 0.25,
    exposure_factor: tuple[float, float] = (0.5, 1.2),
    codec: bool = True,
    codec_on_clean: float = 0.0,
    codec_tiers: dict[str, float] | None = None,
    noise: float = 1.0,
)
```

Frozen dataclass that describes how LR clips are synthesized from HR clips during fine-tuning. Each clip takes one of three paths: clean (MATLAB-compatible bicubic downscale, rounded after each axis), exposure (an average of consecutive frames in linear light, then the bicubic downscale), or camera (linear-light average, Gaussian optical blur, a random resize kernel, and a simulated sensor and ISP: Bayer mosaic, Poisson-Gaussian noise, demosaicing, optional temporal noise reduction and sharpening). Any path can end with a real FFmpeg H.264, H.265 or AV1 round trip, depending on the encoders installed. Unless a clip is treated as high-frame-rate (`fps_mode`), the exposure average covers a single frame, because averaging frames of standard-rate footage would ghost.

| Field | Default | Meaning |
|---|---|---|
| `preset` | `"real"` | Name of the preset the values came from |
| `clean` | `0.30` | Probability of the clean path |
| `exposure` | `0.20` | Probability of the exposure path; the camera path takes the rest, `1 − clean − exposure` |
| `tiers` | `{"mild": 0.35, "medium": 0.45, "severe": 0.20}` | Severity distribution of the camera path (blur strength, noise level); must sum to 1 over these keys |
| `variable_exposure` | `0.30` | Probability that the exposure length changes during a clip |
| `night` | `0.15` | Probability that a camera clip is a night clip: longest exposure, and grayscale half of the time |
| `unknown` | `0.25` | Probability that the exposure of a high-frame-rate clip is withheld from the model |
| `exposure_factor` | `(0.5, 1.2)` | Range of a random factor applied to the exposure value passed to the model, `0 < low ≤ high` |
| `codec` | `True` | Enable codec round trips: for camera clips, and for clean and exposure clips with probability `codec_on_clean` |
| `codec_on_clean` | `0.0` | Probability of a codec round trip on a clean or exposure clip, in `[0, 1]` |
| `codec_tiers` | `None` | Codec severity distribution; `None` uses the camera tier (`"medium"` for clean and exposure clips) |
| `noise` | `1.0` | Probability that a camera clip gets sensor noise, in `[0, 1]` |

`DegradeConfig.from_preset(name, **overrides)` starts from a named preset; `DegradeConfig.from_dict(data)` accepts `None` (`"real"`), a preset name, or a `dict` with an optional `preset` key and overrides. The presets change these fields from the defaults:

| Preset | Changes |
|---|---|
| `real` | none |
| `clean` | `clean=1.0`, `exposure=0.0`, `codec=False`, `unknown=0.0`, `exposure_factor=(1.0, 1.0)`, `night=0.0`, `variable_exposure=0.0` |
| `camera` | `codec=False` |
| `mild` | `clean=0.45`, `exposure=0.20`, `tiers={"mild": 0.70, "medium": 0.25, "severe": 0.05}`, `night=0.05`, `exposure_factor=(0.7, 1.15)` |
| `heavy` | `clean=0.10`, `exposure=0.15`, `tiers={"mild": 0.15, "medium": 0.40, "severe": 0.45}`, `night=0.25`, `codec_on_clean=0.30` |

**Raises**: `ValueError` when `clean + exposure` is outside `[0, 1]`, `tiers` or `codec_tiers` does not sum to 1 over `mild`, `medium` and `severe`, `codec_on_clean`, `noise` or `unknown` is outside `[0, 1]`, `exposure_factor` is invalid, or the preset name is unknown.

```python
import obssplat

degrade = obssplat.DegradeConfig.from_preset("heavy", codec=False)
```

## `LoggerConfig`

```python
obssplat.LoggerConfig(
    tensorboard: bool = False,
    tb_dir: str | None = None,
    wandb: bool = False,
    wandb_project: str = "obssplat",
    wandb_name: str | None = None,
    wandb_entity: str | None = None,
    wandb_tags: tuple[str, ...] = (),
    wandb_mode: str = "online",
)
```

Frozen dataclass for the optional experiment loggers, which need `obs-splat[logging]`. Only the rank-0 process logs. Both backends receive the run configuration, the scalars `train/loss`, `train/lr`, `train/grad_norm`, `train/step_s`, `train/data_s` (plus `train/loss_lpips` and `train/peak_mem_gib` when available), `val/<metric>` and `val/best_psnr_y`, and the `preview/compare` image when previews are on.

- **`tensorboard`**: Write TensorBoard event files.
- **`tb_dir`**: TensorBoard directory; `None` uses `<out_dir>/tb`.
- **`wandb`**: Log to Weights & Biases. The run ID is stored in `checkpoints/latest.pt`, so a resumed run continues the same W&B run.
- **`wandb_project`**, **`wandb_name`**, **`wandb_entity`**, **`wandb_tags`**: W&B project, run name, team and tags.
- **`wandb_mode`**: `"online"`, `"offline"` or `"disabled"`; another value raises `ValueError`.

A missing `tensorboard` or `wandb` package raises `RuntimeError` when the run starts.

## `LoraConfig`

```python
obssplat.LoraConfig(
    enabled: bool = False,
    rank: int = 16,
    alpha: float = 16.0,
    dropout: float = 0.0,
    targets: tuple[str, ...] = ("default",),
    save_merged: bool = False,
)
```

Frozen dataclass for LoRA adapter training. With `enabled`, fine-tuning freezes every base parameter, wraps the targeted `Linear` and `Conv2d` layers (`groups=1`) with trainable low-rank factors `A` and `B` (`B` starts at zero), and exports `.lora.safetensors` adapters instead of full weights. [LoRA Adapters](/finetuning/lora) covers training and use.

- **`enabled`**: Train adapters instead of the full model.
- **`rank`**: Rank `r` of the factors, `≥ 1`.
- **`alpha`**: Scaling numerator, `> 0`; the update is `(alpha / rank) · B·A` (the `scaling` property).
- **`dropout`**: Dropout on the adapter input during training, in `[0, 1)`.
- **`targets`**: Presets or module selectors, not empty. Besides the presets in the table, an entry can be `"flow"` (the RAFT layers), a module-name prefix such as `"encoder.rvrt.backbone"`, or a name component such as `"conv1"`; RAFT layers are selected only by `"flow"` or a prefix starting with `"flow."`.
- **`save_merged`**: At the end of the run, also export `final.safetensors` with the adapter merged into the base weights.

| Preset | Layers | Modules | Trainable parameters | Adapter file, `rank=16` |
|---|---|---:|---:|---:|
| `default` | `Linear` layers of the encoder, and all layers of `decoder`, `fusion`, `scale_head` and `payload` | 249 | 1,750,976 | 6.76 MiB |
| `decoder` | All layers of `decoder`, `fusion`, `scale_head` and `payload` | 33 | 483,264 | 1.85 MiB |
| `attention` | `Linear` attention projections (`qkv`, `proj`, `q`, `k`, `v`) outside RAFT | 108 | 645,120 | 2.50 MiB |
| `all` | All `Linear` and `Conv2d` layers outside RAFT | 286 | 2,413,152 | 9.29 MiB |

Methods: `to_dict()` and `LoraConfig.from_dict(raw)`, which accepts a single string for `targets`.

**Raises**: `ValueError` when `rank < 1`, `alpha ≤ 0`, `dropout` is outside `[0, 1)` or `targets` is empty; fine-tuning raises `ValueError` when the targets match no layer.

## `finetune`

```python
obssplat.finetune(
    config: FinetuneConfig,
    *,
    stop_at: int | None = None,
    log: Callable[[str], None] = print,
) -> FinetuneResult
```

Runs a fine-tuning job. It loads the base weights, injects LoRA adapters when `config.lora.enabled`, applies the VRAM preset, validates HR data, and trains with AdamW, a linear-warmup cosine schedule and an EMA of the weights, in BF16 autocast with FP32 geometry and losses. It validates the EMA model on held-out clips (PSNR-Y) and exports the best and final EMA weights in the v1 weights format, or as LoRA adapters. Training batches are a function of `(seed, step)`, and `checkpoints/latest.pt` holds the model, EMA, optimizer and random-number states, so a resumed run continues exactly. `SIGINT` or `SIGTERM` finishes the current step, writes `latest.pt` and returns. Under `torchrun`, the job runs as DDP across the processes (`WORLD_SIZE`, `RANK`, `LOCAL_RANK`; NCCL on CUDA, Gloo otherwise), and only rank 0 writes files.

- **`config`**: The run configuration.
- **`stop_at`**: Stop after this step without changing the learning-rate schedule, which still runs to `config.steps`; `config.resume=True` continues later. `None` runs to `config.steps`.
- **`log`**: Callable for progress lines (rank 0 only).

**Returns**: a `FinetuneResult`.

**Raises**:

- `ValueError`: dataset validation failed, the data has no clip large or long enough for the configuration, freeze prefixes match no parameter, `stop_at` is outside `[current step, steps]`, or the checkpoint being resumed has a different seed or LoRA mode.
- `RuntimeError`: `max_bad_steps` consecutive steps were not finite, or an optional dependency (`lpips`, `tensorboard`, `wandb`) is missing.
- `FileNotFoundError`: the base weights do not exist.

```python
import obssplat

def main() -> None:
    cfg = obssplat.FinetuneConfig(
        weights="obssplat.safetensors",
        out_dir="runs/my_lora",
        data="my_dataset",
        steps=3000,
        lr=1e-4,
        warmup=300,
        lora=obssplat.LoraConfig(enabled=True, rank=16),
        logging=obssplat.LoggerConfig(tensorboard=True),
    )
    result = obssplat.finetune(cfg)
    print(result.status, result.final_weights, result.best_psnr_y)

if __name__ == "__main__":
    main()
```

## `FinetuneResult`

```python
obssplat.FinetuneResult(
    status: str,
    step: int,
    out_dir: str,
    final_weights: str | None,
    best_weights: str | None,
    best_psnr_y: float | None,
    elapsed_s: float,
    merged_weights: str | None = None,
)
```

Frozen dataclass returned by `finetune`.

| Field | Meaning |
|---|---|
| `status` | `"finished"` when the run reached `steps`, `"interrupted"` after a signal or `stop_at` |
| `step` | Last completed step |
| `out_dir` | Run directory |
| `final_weights` | `final.safetensors` or `final.lora.safetensors`; `None` unless finished |
| `best_weights` | `best.safetensors` or `best.lora.safetensors` (highest validation PSNR-Y), or `None` without validation |
| `best_psnr_y` | Best validation PSNR-Y in dB, or `None` |
| `elapsed_s` | Training time in seconds, summed over resumed sessions |
| `merged_weights` | `final.safetensors` written by `save_merged`, or `None` |

## `load_config` and `save_config`

```python
from obssplat.finetune import load_config, save_config

load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> FinetuneConfig
save_config(cfg: FinetuneConfig, path: str | Path) -> None
```

`load_config` reads a `.toml` or `.json` recipe and builds a `FinetuneConfig` with `FinetuneConfig.from_dict`. `overrides` replaces top-level keys before that, skipping `None` values. `save_config` writes `cfg.to_dict()` as JSON, creating parent directories; every run saves its resolved configuration this way to `<out_dir>/finetune_config.json`, which `load_config` reads back.

- **`path`**: Recipe file, `.toml` or `.json`.
- **`overrides`**: Top-level keys to replace, such as `{"data": "my_dataset", "steps": 1000}`.
- **`cfg`**: Configuration to save.

**Raises**: `FileNotFoundError` when the file is missing, `ValueError` for another extension or an invalid configuration, and `TypeError` for an unknown key.

```python
from obssplat.finetune import load_config

cfg = load_config("runs/my_lora/finetune_config.json", overrides={"resume": True})
```

## `merge_lora_files`

```python
obssplat.merge_lora_files(
    base_weights: str | os.PathLike,
    adapters: Sequence[str | os.PathLike | tuple[str | os.PathLike, float]],
    out_path: str | os.PathLike,
    *,
    default_scale: float = 1.0,
    version: str | None = None,
) -> Path
```

Merges one or more `obssplat_lora` adapters into a base weights file and writes a standalone v1 weights file that `load_model` reads without `lora`. The adapters are merged in order, in FP32, with the same arithmetic as `load_model(..., lora=...)`. The file is written to a temporary name and renamed, and parent directories are created. `obssplat merge-lora` calls this function.

- **`base_weights`**: Base weights file.
- **`adapters`**: Adapters as paths, `"path:scale"` strings or `(path, scale)` tuples.
- **`out_path`**: Output weights file.
- **`default_scale`**: Scale of adapters given without one.
- **`version`**: `version` metadata of the output; `None` writes the base version followed by `+lora`, such as `0.1.0+lora`.

**Returns**: the output path.

**Raises**: `ValueError` when a file has the wrong format or version, an adapter was trained on a different model configuration, or a tensor is missing or has a mismatched shape.

```python
import obssplat

obssplat.merge_lora_files(
    "obssplat.safetensors",
    ["runs/style/final.lora.safetensors:0.7", ("runs/camera/final.lora.safetensors", 0.5)],
    "merged.safetensors",
)
```

## LoRA file helpers

```python
obssplat.lora.read_lora_metadata(path: str | os.PathLike) -> dict[str, str]
obssplat.lora.read_lora_state_dict(path: str | os.PathLike) -> tuple[dict[str, torch.Tensor], dict[str, str]]
obssplat.lora.apply_lora_adapters(
    base_state: dict[str, torch.Tensor],
    base_cfg: ObsSplatConfig,
    adapters: str | os.PathLike | tuple[str | os.PathLike, float] | Sequence[str | os.PathLike | tuple[str | os.PathLike, float]],
    *,
    default_scale: float = 1.0,
) -> dict[str, torch.Tensor]
obssplat.lora.merge_lora_into_state_dict(
    base_state: dict[str, torch.Tensor],
    lora_state: dict[str, torch.Tensor],
    lora_meta: dict[str, str],
    *,
    base_cfg: ObsSplatConfig | None = None,
    scale: float = 1.0,
) -> dict[str, torch.Tensor]
```

- **`read_lora_metadata`**: The metadata of an adapter file; `ValueError` unless `format` is `"obssplat_lora"` and `format_version` is `"1"`.
- **`read_lora_state_dict`**: The adapter tensors on the CPU, and the metadata.
- **`apply_lora_adapters`**: Merges adapter files into a state dict in order and returns a new state dict; this is what `load_model` and `merge_lora_files` use.
- **`merge_lora_into_state_dict`**: Merges one adapter already in memory. With `base_cfg`, it first checks that the adapter's `base_model_config` equals it. The input tensors are not modified.

[LoRA adapter files](/reference/file-formats#lora-adapter-files) describes the format.
