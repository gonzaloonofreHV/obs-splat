# Command-Line Interface

`pip install obs-splat` installs one command, `obssplat`, with nine subcommands. It is the console-script entry point `obssplat.cli:main`, so `python -m obssplat.cli` runs the same program. Every subcommand except `ui` writes its result to stdout (JSON or a text summary) and its progress and log lines to stderr, so the result can be redirected to a file.

## Subcommands

| Command | Purpose | Result on stdout | Guide |
|---|---|---|---|
| [`upscale`](#upscale) | Upscale a video, a frame directory or a folder of videos in space and time | JSON report | [Continuous Space and Time](/features/space-time-rendering) |
| [`download`](#download) | Download the weights and verify their SHA-256 digest | JSON: path, size, digest | [Installation](/installation/install) |
| [`info`](#info) | Report the Python, PyTorch, Triton, FFmpeg, GPU and CPU backends, and optionally a weights or LoRA file | Text, or JSON with `--json` | [Installation](/installation/install) |
| [`inspect`](#inspect) | Check raw videos or a prepared dataset for fine-tuning | Text, or JSON with `--json` | [Data Preparation](/finetuning/data-preparation) |
| [`prepare`](#prepare) | Build a train / val / test dataset from raw footage | One summary line, or JSON with `--json` | [Data Preparation](/finetuning/data-preparation) |
| [`finetune`](#finetune) | Fine-tune the full model or train a LoRA adapter | JSON run summary | [Fine-Tuning Guide](/finetuning/guide) |
| [`merge-lora`](#merge-lora) | Merge LoRA adapters into a standalone weights file | JSON summary | [LoRA Adapters](/finetuning/lora) |
| [`evaluate`](#evaluate) | Score weights against ground truth, bicubic and an optional baseline | Text table, or JSON with `--json` | [Evaluation](/finetuning/evaluation) |
| [`ui`](#ui) | Start the Gradio Web Studio | (serves a web app) | [Web Studio, ComfyUI & Docker](/features/web-studio-and-comfyui) |

## Global options

The top-level command has one option, `-h` / `--help`. A subcommand is required. There is no `--version` flag: the first line of `obssplat info` shows the package version.

```text
$ obssplat --help
usage: obssplat [-h] {upscale,inspect,prepare,finetune,evaluate,merge-lora,info,ui,download} ...

ObsSplat video super-resolution

positional arguments:
  {upscale,inspect,prepare,finetune,evaluate,merge-lora,info,ui,download}
    upscale             upscale a video, frame directory, or batch folder in space and time
    inspect             inspect raw videos or a prepared dataset for fine-tuning readiness
    prepare             prepare clean train/val/test datasets from raw videos or frames
    finetune            fine-tune ObsSplat from safetensors weights
    evaluate            evaluate ObsSplat weights against ground truth and baseline
    merge-lora          merge one or more LoRA adapters into standalone weights
    info                show hardware, backend, codec, and optional weights/LoRA diagnostics
    ui                  launch the interactive Gradio Web Studio (requires obs-splat[ui])
    download            download and verify ObsSplat safetensors weights

options:
  -h, --help            show this help message and exit
```

`obssplat <command> --help` prints the options of one subcommand.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success. `finetune` also returns `0` when `SIGINT` or `SIGTERM` stops it early; its JSON then has `"status": "interrupted"`. |
| `1` | The command started but failed. An error raised by the library prints a Python traceback ending in the error message. A few checks in the CLI print only a one-line message, for example `obssplat finetune requires --weights and --out (or --config)`. `inspect --verify` also returns `1` when dataset validation fails. |
| `2` | The command line could not be parsed: a missing required option, an unknown option or a value outside its choices. The usage line and the error are printed to stderr. |

```text
$ obssplat upscale -i clip.mp4
usage: obssplat upscale [-h] --input INPUT --out OUT [--weights WEIGHTS]
...
obssplat upscale: error: the following arguments are required: --out/-o
$ echo $?
2
```

## Weights resolution

`upscale`, `merge-lora` and `ui` take an optional `--weights` (`-w`). When it is omitted, the weights file is the first of:

1. `$OBSSPLAT_WEIGHTS`.
2. `obssplat.safetensors` in the cache directory: `$OBSSPLAT_CACHE_DIR`, else `$XDG_CACHE_HOME/obssplat`, else `~/.cache/obssplat`. This is where `obssplat download` writes by default.

If neither is set or present, the command fails with `` no weights file given: pass a path, set OBSSPLAT_WEIGHTS, or run `obssplat download` ``. A path that does not exist fails with `weights file not found: <path>`. `evaluate` requires `--weights`; `finetune` requires it unless the config file sets `weights`. `info` reads a weights file only when one is passed.

## Environment variables

| Variable | Used by | Effect |
|---|---|---|
| `OBSSPLAT_WEIGHTS` | Weights resolution | Weights file used when `--weights` is omitted |
| `OBSSPLAT_CACHE_DIR` | Weights resolution, `download` | Cache directory of the default weights file |
| `XDG_CACHE_HOME` | Weights resolution, `download` | Base of the cache directory (`$XDG_CACHE_HOME/obssplat`) when `OBSSPLAT_CACHE_DIR` is not set |
| `OBSSPLAT_WEIGHTS_URL` | `download` | Download URL used when `--url` is not given |
| `OBSSPLAT_BACKEND` | GPU inference | CUDA backend: `auto` (default), `triton`, or `pytorch` (Pure PyTorch CUDA, zero Triton) |
| `OBSSPLAT_GLUON` | GPU kernels | `0` disables Gluon kernels (already off automatically on Windows and Triton < 3.8) |
| `OBSSPLAT_TMA` | GPU kernels | `0` disables TMA descriptors (already off automatically on Windows and Triton < 3.8) |
| `OBSSPLAT_CUDA_GRAPHS` | GPU encode | `0` disables encode CUDA graph capture (already off automatically on Windows and Pure PyTorch) |
| `TORCH_NUM_THREADS`, `OMP_NUM_THREADS` | Any model on `--device cpu` | Number of PyTorch CPU threads. `TORCH_NUM_THREADS` takes precedence; only a positive integer is applied. |
| `TORCH_EXTENSIONS_DIR` | Any model on `--device cpu` | PyTorch's cache for the C++ CPU extension, which is compiled on first use (see [CPU Kernels](/architecture/cpu-kernels)) |
| `WORLD_SIZE`, `RANK`, `LOCAL_RANK` | `finetune` | Set by `torchrun`. `WORLD_SIZE` greater than 1 starts distributed data-parallel training (NCCL on CUDA, Gloo otherwise); each process uses `cuda:$LOCAL_RANK`. |
| `TRITON_INTERPRET` | GPU kernels | With `1` (Triton's interpreter mode), the deformable-attention Triton kernels drop their register caps and inline assembly |

The Hugging Face Spaces entrypoint `apps/gradio_app.py` reads further variables of its own; see [Web Studio, ComfyUI & Docker](/features/web-studio-and-comfyui).

## upscale

```text
obssplat upscale -i INPUT -o OUT [-w WEIGHTS] [-s {2,4,6,8}] [-t N] [options]
```

Upscales by `--scale` in space and `--time-scale` in time. A clip of T input frames gives (T − 1) · `time_scale` + 1 output frames at `time_scale` times the input frame rate; output frame n is the instant n / `time_scale` in input-frame units. Frames are decoded, upscaled and encoded as a stream, so memory use does not grow with the length of the video. See [Continuous Space and Time](/features/space-time-rendering) and [Streaming Video I/O](/features/video-io).

The input can be one of three things:

| Input | Detected when | Output |
|---|---|---|
| A video file | `--input` is a file. It is probed with `ffprobe`. | One video, or a PNG directory (see `--output-format`) |
| A frame directory | The directory contains image files (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`), read in natural filename order | Same as for a video file |
| A folder of videos | The directory contains no images; every file in it (not in subdirectories) with a video extension (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.m4v`, `.ts`, `.mts`) is processed in sorted order | `--out` is created as a directory holding `<stem>_x<scale>t<time_scale>.mp4` per input (`.mov` with `--codec prores`), or `<stem>/` frame directories with `--output-format png` |

### Input and output

| Option | Type / choices | Default | Meaning |
|---|---|---|---|
| `-i`, `--input` | path | required | Video file, frame directory or folder of videos |
| `-o`, `--out` | path | required | Output video, output frame directory, or output folder for a batch |
| `--output-format` | `auto`, `video`, `png` | `auto` | `auto` writes PNG frames (`000000.png`, `000001.png`, …) when `--out` is an existing directory or has no extension, and a video otherwise |
| `--max-frames` | int | all frames | Read only the first N input frames |
| `--fps` | float | probed; 30 for a frame directory | Input frame rate. Overrides the probed rate of a video file too. |
| `--hdr-tonemap` | `auto`, `on`, `off` | `auto` | `auto` decodes HDR10 / HLG and rotated videos with FFmpeg (tone-mapped to BT.709, rotation applied) and upright SDR videos with OpenCV. `on` always decodes with FFmpeg. `off` always decodes with OpenCV, without tone-mapping. |

### Scale and time

| Option | Type / choices | Default | Meaning |
|---|---|---|---|
| `-s`, `--scale` | `2`, `4`, `6`, `8` | `4` | Spatial factor |
| `-t`, `--time-scale` | int ≥ 1 | `1` | Output frames per input frame interval: `time_scale` − 1 new frames between each pair of input frames |
| `--exposure` | float in (0, 1] | unknown | Shutter time as a fraction of the frame interval, for every frame. Omit it when the exposure is not known. |
| `--scene-cut` | flag | automatic | Split the stream into shots at hard cuts, so no frame is interpolated across a cut. Automatic means on when `--time-scale` is greater than 1. |
| `--no-scene-cut` | flag | | Never split. Cannot be combined with `--scene-cut`. |
| `--scene-cut-threshold` | float | `18.0` | A cut is declared where the luma mean absolute difference between consecutive frames exceeds the larger of this value and 6 × the local median difference |

At a cut, the `time_scale` − 1 frames that fall between the two shots repeat the last frame of the first shot and the first frame of the next (half each), so the output keeps exactly (T − 1) · `time_scale` + 1 frames and stays in sync with the audio.

### Tiling and region of interest

| Option | Type | Default | Meaning |
|---|---|---|---|
| `--tile SIZE [OVERLAP HALO]` | `auto` or 1–3 ints, input pixels | `auto` (`overlap=32`, `halo=16`) | `auto` picks the largest tile in `(448, 384, 320, 256, 192, 128)` that fits live free GPU VRAM (448 on CPU and high-VRAM GPUs). Frames whose longer side is at most `SIZE` run as one tile; larger frames are tiled with `OVERLAP` blending and `HALO` context. |
| `--roi Y0 X0 Y1 X1` | 4 ints, input pixels | full frame | Render only the box rows `Y0`–`Y1`, columns `X0`–`X1` (end exclusive), with `HALO` pixels of context. The output is (`Y1` − `Y0`) · `scale` by (`X1` − `X0`) · `scale`. |

See [Tiling, ROI & Multi-GPU](/features/tiling-roi-multi-gpu).

### Codec and audio

| Option | Type / choices | Default | Meaning |
|---|---|---|---|
| `--codec` | `h264`, `hevc`, `h265`, `av1`, `prores`, `h264_nvenc`, `hevc_nvenc`, `av1_nvenc` | `h264` | Output video codec |
| `--crf` | int | `14` | Quality factor, lower is better: `-crf` for the software encoders, `-cq` for NVENC. Not used for ProRes. |
| `--preset` | string | per codec | Encoder speed preset, passed to FFmpeg as `-preset` |
| `--pix-fmt` | string | per codec | Output pixel format, for example `yuv420p10le` |
| `--no-audio` | flag | audio kept | Do not copy the audio stream of the input |

| `--codec` | FFmpeg encoder | Default preset | Default pixel format | Quality option |
|---|---|---|---|---|
| `h264` | `libx264` | `fast` | `yuv420p` | `-crf` |
| `hevc`, `h265` | `libx265` | `fast` | `yuv420p` | `-crf` |
| `av1` | `libsvtav1` | `6` | `yuv420p` | `-crf` |
| `prores` | `prores_ks` | none | `yuv422p10le` | `-profile:v 3` (ProRes 422 HQ) |
| `h264_nvenc`, `hevc_nvenc`, `av1_nvenc` | same name | `p4` | `yuv420p` | `-cq` |

The video is tagged BT.709 with limited range. HEVC in `.mp4` or `.mov` is tagged `hvc1`. With a 4:2:0 pixel format, an odd output width or height is cropped by one pixel.

Audio is kept only when the input is a video file with an audio stream and the output is a video. The first audio stream is copied when the container accepts it (in `.mp4`, `.m4v` and `.mov`: AAC, MP3, AC-3, E-AC-3, ALAC or FLAC; any codec in other containers) and re-encoded to AAC at 192 kb/s otherwise.

### Devices

| Option | Type | Default | Meaning |
|---|---|---|---|
| `--device` | string | `cuda` | PyTorch device: `cuda`, `cuda:1`, `cpu` |
| `--backend` | `auto`, `triton`, `pytorch` | `auto` | CUDA execution backend: `auto` uses Triton when available and healthy (falling back cleanly to Pure PyTorch CUDA on Windows if Triton fails), `triton` forces Triton, and `pytorch` runs Pure PyTorch CUDA without Triton. |
| `--gpus` | `0,1,…` or `all` | not set | Split the video into one segment per listed GPU and run them in parallel. `--device` is then ignored. |

With `--gpus`, each GPU process decodes four extra input frames on each side of its segment, keeps only the output frames it owns, and the segments are joined with FFmpeg's concat demuxer without re-encoding; the audio is added in the same step. The command runs on the first listed GPU alone when only one GPU is given, the output is a PNG directory, the frame count of the input is unknown, or the input has 40 frames or fewer. No progress line is printed in this mode.

### Weights and LoRA

| Option | Type | Default | Meaning |
|---|---|---|---|
| `-w`, `--weights` | path | see [Weights resolution](#weights-resolution) | ObsSplat weights file |
| `--lora` | `PATH` or `PATH:SCALE`, repeatable | none | LoRA adapter merged into the weights before inference. Several adapters are merged in the order given. |
| `--lora-scale` | float | `1.0` | Scale of adapters given without `:SCALE` |

A trailing `:SCALE` is split off only when it parses as a number and the whole argument is not an existing file. See [LoRA Adapters](/finetuning/lora).

### Reporting

| Option | Type | Default | Meaning |
|---|---|---|---|
| `--no-progress` | flag | progress shown | Do not print the progress line to stderr |

The progress line on stderr shows frames written, the estimated total, throughput and remaining time:

```text
[clip.mp4] 59/59 (100.0%) |  25.5 FPS | ETA 00:00
```

When the run ends, the report is printed to stdout:

```text
$ obssplat upscale -i clip.mp4 -o clip_x4t2.mp4 -w weights/obssplat.safetensors --scale 4 --time-scale 2
{
  "input": "clip.mp4",
  "input_frames": 30,
  "output": "clip_x4t2.mp4",
  "output_frames": 59,
  "output_size": [
    1280,
    720
  ],
  "output_fps": "60",
  "codec": "h264",
  "audio_preserved": true,
  "hdr_tonemapped": false,
  "seconds": 2.427,
  "frames_per_second": 24.311,
  "peak_gpu_gib": 10.845
}
```

`output_size` is `[width, height]` and `output_fps` an exact fraction. `seconds` and `frames_per_second` are the wall-clock time of the whole call, including decoding and encoding; see [Throughput](/performance/throughput/methodology) for speed measurements. `peak_gpu_gib` appears on CUDA only. `--lora` adds `lora`, and `--gpus` adds `gpus` (and `segments` when the video was split). A batch prints `{"batch": true, "count": N, "videos": [...]}` with one report per video.

### Examples

```bash
# ×4 in space, ×2 in time, weights from the cache
obssplat upscale -i camera.mp4 -o camera_x4t2.mp4 --scale 4 --time-scale 2

# ×8 on a region of a 1080p video, written as 10-bit HEVC
obssplat upscale -i plate.mp4 -o plate_x8.mp4 --scale 8 --roi 600 900 700 1100 \
    --codec hevc --pix-fmt yuv420p10le

# A folder of videos at ×2 with a LoRA adapter, each video split across all GPUs
obssplat upscale -i ./clips -o ./clips_x2 --scale 2 --gpus all \
    --lora ./runs/my_lora/final.lora.safetensors:0.8
```

## download

```text
obssplat download [-o OUT] [--url URL | --repo-id REPO] [--revision REV] [--sha256 HEX] [--force]
```

Downloads `obssplat.safetensors` and checks it before it is used. The file is written to `OUT.part`, its SHA-256 digest (when one is expected, see below) and its ObsSplat header are checked, and only then is it renamed to `OUT`; a failed download leaves nothing behind. If `OUT` already exists and `--force` is not given, nothing is downloaded: the existing file goes through the same checks.

| Option | Type | Default | Meaning |
|---|---|---|---|
| `-o`, `--out` | path | `<cache dir>/obssplat.safetensors` | Destination file. The cache directory is described under [Weights resolution](#weights-resolution). |
| `--url` | URL | `$OBSSPLAT_WEIGHTS_URL` | Download from this URL instead of Hugging Face |
| `--repo-id` | string | `latrixlabs/obs-splat` | Hugging Face repository |
| `--filename` | string | `obssplat.safetensors` | File name inside the repository; also the file name in the cache directory |
| `--revision` | string | `main` | Branch, tag or commit of the repository |
| `--sha256` | hex digest | built-in v0.1.0 digest for the default source, else none | Expected SHA-256 digest |
| `--no-verify` | flag | | Skip the built-in digest check |
| `--force` | flag | | Download even if the destination exists |

The source is `--url`, else `$OBSSPLAT_WEIGHTS_URL`, else the Hugging Face repository: through `huggingface_hub` when it is installed (`obs-splat[hub]`), else over HTTPS from `https://huggingface.co/<repo>/resolve/<revision>/<filename>`. The built-in digest of the v0.1.0 weights is checked when no URL is given and the repository, file name and revision are the defaults, unless `--no-verify` is passed. With any other source, only a digest passed with `--sha256` is checked.

```text
$ obssplat download -o weights/obssplat.safetensors
{
  "path": "weights/obssplat.safetensors",
  "bytes": 80977916,
  "sha256": "763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf"
}
```

```bash
# Default: Hugging Face, verified, into the cache directory
obssplat download

# A mirror, with the expected digest
obssplat download --url https://example.com/obssplat.safetensors \
    --sha256 763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf
```

## info

```text
obssplat info [-w WEIGHTS] [--lora LORA] [--json]
```

Reports the installation without changing anything: versions, the CPU backend, Triton and Gluon, the optional loggers, FFmpeg, every CUDA GPU with the backend it selects, and, when given, the metadata of a weights or adapter file.

| Option | Type | Default | Meaning |
|---|---|---|---|
| `-w`, `--weights` | path | none | Weights file to describe |
| `--lora` | path | none | LoRA adapter (`.lora.safetensors`) to describe: rank, alpha, targets and module count |
| `--json` | flag | | Print the same information as JSON |

```text
$ obssplat info -w weights/obssplat.safetensors
ObsSplat 0.1.0 | Python 3.12.3 | PyTorch 2.15.0a0+875d815502.nv26.10
CPU:     aarch64 (72 logical cores) | backend=grace_arm64_sve_neon
Triton:  3.8.0 (gluon=available)
Logging: tensorboard=available, wandb=available
FFmpeg:  available (encoders: h264, h265, av1)
GPU[0]:  NVIDIA GH200 480GB (sm_90, 95.0 GiB, backend=hopper_sm90)
Weights: weights/obssplat.safetensors (77.2 MB, v0.1.0, encoder=rvrt128_iart, scale_head=learned, exposure=global)
```

| Field | Values |
|---|---|
| CPU `backend` | `grace_arm64_sve_neon`, `x86_64_avx512bf16`, `x86_64_avx512`, `x86_64_avx2`, or `portable_pytorch` |
| GPU `backend` | `hopper_sm90`, `blackwell_sm120`, `ada_sm89`, or `cuda_sm<NN>` for other GPUs |
| `gluon` | `available`, or `unavailable (standard fallback)` |
| FFmpeg encoders | Which of `libx264`, `libx265` and `libsvtav1` FFmpeg has, listed as `h264`, `h265`, `av1` |

Without a GPU the GPU line reads `GPU:     none (CPU inference mode)`. See [GPU Backends](/architecture/gpu-backends) and [CPU Kernels](/architecture/cpu-kernels).

## inspect

```text
obssplat inspect PATH [--scales S[,S...]] [--frames N] [--crop C] [--margin M] [--every E] [--verify [--lr-path DIR]] [--json]
```

Reports resolution, frame rate, HDR, variable frame rate and rotation for raw footage or a prepared dataset, and whether it is large and long enough for fine-tuning at the given scales. `PATH` is a video file, a frame directory, a folder (searched recursively for videos, then for frame directories), or a prepared dataset (its directory or its `manifest.json`).

| Option | Type | Default | Meaning |
|---|---|---|---|
| `PATH` | path | required | What to inspect |
| `--scales` | comma-separated ints | `4` | Target scales, for example `2,4,6,8` |
| `--frames` | int | `14` | Clip window length in LR frames |
| `--crop` | int | per scale | LR crop size: 64 at ×2 and ×4, 40 at ×6, 32 at ×8 |
| `--margin` | int | per scale | LR context margin: 32 at ×2, ×4 and ×6, 24 at ×8 |
| `--every` | int | `1` | Temporal step between LR frames |
| `--verify` | flag | | Also run the dataset validation that `finetune` runs before training. Here it decodes the first, middle and last image of each frame directory instead of only the first. |
| `--lr-path` | path | none | Paired LR directory to validate with `--verify` |
| `--json` | flag | | Print JSON |

A clip is too small when its shorter side is below `scale` × (`crop` + 2 · `margin`) for the largest requirement among `--scales` (512 pixels at ×4 with the defaults), and too short when it has fewer than (`frames` − 1) · `every` + 1 frames.

```text
$ obssplat inspect raw_videos --scales 2,4 --verify
Path:        raw_videos
Kind:        videos (2 items, 360 frames)
Resolutions: 1280x720 (1), 1920x1080 (1)
FPS range:   30.00 .. 60.00
Flags:       HDR=0, VFR=0, rotated=0
Recommendations:
  - needs_prepare: False
  - fps_mode: standard
  - suggested_every: 1
  - supported_scales: [2, 4, 6, 8]

Dataset validation: PASS (raw_videos)
  kind: raw_videos
  total_clips: 2
  valid_clips: 2
```

With `--verify`, the exit code is `1` when validation fails:

```text
$ obssplat inspect clip.mp4 --verify
...
Dataset validation: FAIL (clip.mp4)
  kind: raw_videos
  total_clips: 1
  valid_clips: 0
Errors (1):
  - (too_small) [clip.mp4] 320x180 < 512px
```

## prepare

```text
obssplat prepare -i INPUT -o OUT [--max-height H] [--lr-input DIR] [options]
```

Turns raw footage into a dataset for `finetune` and `evaluate`: decodes (tone-mapping HDR and applying rotation), removes duplicated frames, splits shots at cuts, drops dark or blurry segments, cuts segments and assigns them to train, val and test splits without overlap, and writes `manifest.json`. `INPUT` is a video file, a frame directory, or a folder searched recursively for videos (then for frame directories). See [Data Preparation](/finetuning/data-preparation).

### Input and output

| Option | Type / choices | Default | Meaning |
|---|---|---|---|
| `-i`, `--input` | path | required | Raw HR footage |
| `-o`, `--out` | path | required | Dataset directory. It must be empty or absent. |
| `--overwrite` | flag | | Delete a non-empty `--out` first |
| `--lr-input` | path | none | LR footage paired with `--input`. Setting it selects `--mode paired`. |
| `--mode` | `hr`, `paired` | `hr` | `hr`: LR is synthesized during fine-tuning. `paired`: real LR/HR pairs; requires `--lr-input`. |
| `--scale` | int | inferred | Paired mode: expected HR/LR scale factor |
| `--every` | int | inferred | Paired mode: expected HR/LR temporal step |
| `--json` | flag | | Print only the statistics as JSON |

### Resolution and format

| Option | Type / choices | Default | Meaning |
|---|---|---|---|
| `--max-height` | int | `0` | Downscale taller footage to this height; `0` keeps the source height |
| `--align` | even int ≥ 2 | `16` | Round width and height down to a multiple of this value |
| `--format` | `jpg`, `png` | `jpg` | Format of training frames. Val and test frames are always PNG. |
| `--jpeg-quality` | int | `95` | JPEG quality with `--format jpg` |

### Segments and filtering

| Option | Type | Default | Meaning |
|---|---|---|---|
| `--segment-seconds` | float | `3.0` | Target length of a training segment |
| `--stride-seconds` | float | `10.0` | Distance between segment starts along a shot |
| `--min-frames` | int ≥ 2 | `32` | Minimum unique frames in a segment |
| `--eval-frames` | int ≥ 2 | `32` | Frames per val or test sequence |
| `--no-deduplicate` | flag | | Keep repeated frames |
| `--no-cut-detect` | flag | | Do not split at shot cuts |
| `--no-quality-filter` | flag | | Keep dark and blurry segments |
| `--dark-threshold` | float | `12.0` | Minimum mean luma |
| `--sharp-min` | float | `40.0` | Minimum median Laplacian variance |

### Splits

| Option | Type / choices | Default | Meaning |
|---|---|---|---|
| `--val-fraction` | float in [0, 1) | `0.10` | Fraction for validation |
| `--test-fraction` | float in [0, 1) | `0.05` | Fraction for test. `--val-fraction` + `--test-fraction` must be below 1. |
| `--split-by` | `auto`, `video`, `segment` | `auto` | `video` assigns whole videos to a split; `segment` splits each recording in time. `auto` uses `video` with three or more sources, `segment` otherwise. |
| `--guard-seconds` | float | `10.0` | With `segment` splits, training segments within this time of a val or test segment are dropped |
| `--seed` | int | `1` | Seed of the split assignment |

### Execution

| Option | Type | Default | Meaning |
|---|---|---|---|
| `--workers` | int | `4` | Parallel rendering workers |
| `--contact-sheet` | flag | | Also write `preview_<split>.png` contact sheets |

```text
$ obssplat prepare -i raw_videos -o my_dataset --max-height 720
prepared my_dataset: train=2, val=2, test=2 (dropped={})
$ obssplat prepare -i raw_videos -o my_dataset --max-height 720 --overwrite --json
{
  "train_segments": 2,
  "val_segments": 2,
  "test_segments": 2,
  "dropped": {},
  "seconds": 8.647
}
```

```bash
# Paired LR/HR footage, PNG training frames
obssplat prepare -i ./hr_videos --lr-input ./lr_videos -o ./paired_dataset --format png
```

## finetune

```text
obssplat finetune -w WEIGHTS -o OUT_DIR --data DATA [options]
obssplat finetune --config FILE [options]
```

Fine-tunes all weights, or with `--lora` trains a LoRA adapter, from a prepared dataset, raw HR footage (LR is synthesized on the fly) or paired LR/HR directories. Run logs go to stderr; the run summary is printed to stdout at the end. See the [Fine-Tuning Guide](/finetuning/guide).

Without `--config`, `--weights` and `--out` are required and every other option falls back to the default in the tables below. With `--config`, the TOML or JSON file supplies the run, any option given on the command line overrides it, and fields absent from both take the defaults of the configuration schema. Two details differ with `--config`: the learning rate defaults to `3e-5` even with `--lora` unless the file sets `lr`, and `--no-codec` takes effect only together with `--degrade`. The `examples/` directory has five TOML recipes.

### Inputs and outputs

| Option | Type | Default | Meaning |
|---|---|---|---|
| `--config` | path | none | TOML or JSON fine-tuning config |
| `-w`, `--weights` | path | required without `--config` | Base `obssplat.safetensors` |
| `-o`, `--out` | path | required without `--config` | Run directory |
| `--data` | path | none | Prepared dataset (directory or `manifest.json`), or raw HR videos or frames |
| `--lr-data`, `--hr-data` | paths | none | Paired mode: LR and HR directories; both are required together, in place of `--data` |
| `--val-data` | path | val split of `--data` | Held-out validation set. Without it and without a val split, no validation runs. |
| `--val-lr-data` | path | none | LR directory paired with `--val-data` |

### Sampling and degradation

| Option | Type / choices | Default | Meaning |
|---|---|---|---|
| `--scales` | comma-separated ints from `2,4,6,8` | `4` | Spatial scales, sampled with equal probability |
| `--frames` | int ≥ 2 | `14` | Clip length in LR frames |
| `--every` | comma-separated ints | `1` | Temporal steps between LR frames, for example `4,8` |
| `--crop` | multiple of 8 | per scale | LR crop: 64 at ×2 and ×4, 40 at ×6, 32 at ×8; 48 at every scale under the `8gb` preset |
| `--margin` | int | per scale | LR context margin for live optical flow: 32 at ×2, ×4 and ×6, 24 at ×8 |
| `--fps-mode` | `auto`, `standard`, `hfr` | `auto` | Exposure synthesis. `auto` classifies each clip by its frame rate; the other two apply to every clip. |
| `--degrade` | `real`, `clean`, `camera`, `mild`, `heavy` | `real` | Degradation preset for synthesized LR |
| `--no-codec` | flag | | Turn off the FFmpeg codec round trip in the degradation |

### Optimization

| Option | Type / choices | Default | Meaning |
|---|---|---|---|
| `--steps` | int | `5000` | Optimizer steps |
| `--batch` | int | `8` | Global batch size |
| `--micro-batch` | int dividing `--batch` | from `--preset` | Micro-batch for gradient accumulation |
| `--lr` | float | `3e-5`; `1e-4` with `--lora` | Peak learning rate |
| `--lr-min` | float | `1e-6` | Final learning rate of the cosine schedule |
| `--warmup` | int < `--steps` | `500` | Linear warm-up steps |
| `--ema-decay` | float in [0, 1) | `0.999` | Decay of the exported EMA weights |
| `--loss-mse` | float | `10.0` | MSE weight, added to the Charbonnier loss (weight 1) |
| `--loss-lpips` | float ≥ 0 | `0.0` | LPIPS weight, computed in IEEE FP32. Needs `lpips` (`obs-splat[eval]`). |
| `--lpips-net` | `alex`, `vgg` | `alex` | LPIPS backbone |

### Freezing

| Option | Type | Default | Meaning |
|---|---|---|---|
| `--freeze` | comma-separated list | nothing frozen | Modules to freeze: `encoder`, `motion`, `payload`, `fusion`, `decoder`, `scale_head`, `visibility`, `spline`, or any parameter-name prefix |
| `--freeze-until` | int | whole run | Step at which `--freeze` modules are unfrozen |
| `--unfreeze-flow-at` | int | never | Step at which RAFT optical flow starts training; it is frozen until then |

### Memory, device and compilation

| Option | Type / choices | Default | Meaning |
|---|---|---|---|
| `--preset` | `auto`, `gh200`, `32gb`, `24gb`, `16gb`, `12gb`, `8gb` | `auto` | Memory preset, below |
| `--render-chunk` | int | from `--preset` | Targets rendered per chunk |
| `--render-checkpoint` | flag | from `--preset` | Force activation checkpointing of render chunks on |
| `--encoder-checkpoint` | flag | from `--preset` | Force activation checkpointing of the encoder blocks on |
| `--compile` | flag | | `torch.compile` the heavy modules |
| `--device` | string | `cuda` | Training device |
| `--workers` | int | `4` | DataLoader worker processes |

| `--preset` | Micro-batch | Render chunk | Render / encoder checkpointing | Crop |
|---|---:|---:|---|---|
| `gh200` | 4 | all targets | off / off | per scale |
| `32gb` | 4 | 12 | on / on | per scale |
| `24gb` | 2 | 24 | on / on | per scale |
| `16gb` | 2 | 12 | on / on | per scale |
| `12gb` | 1 | 12 | on / on | per scale |
| `8gb` | 1 | 8 | on / on | 48 |

`auto` picks by the total memory of the CUDA device: `gh200` from 64 GiB, `32gb` from 28 GiB, `24gb` from 20 GiB, `16gb` from 14 GiB, `12gb` from 10 GiB, and `8gb` below that. On a non-CUDA device it picks `16gb`. A preset fills only the settings not given explicitly, and the micro-batch is the largest divisor of `--batch` not above the preset value.

### Schedule, checkpoints and resume

| Option | Type | Default | Meaning |
|---|---|---|---|
| `--seed` | int | `1` | Random seed |
| `--log-every` | int | `50` | Logging interval in steps |
| `--val-every` | int | `1000` | Validation interval; `0` turns validation off |
| `--save-every` | int | `1000` | Interval of `checkpoints/latest.pt` |
| `--export-every` | int | `0` | Interval of `step_<N>.safetensors` exports; `0` is off |
| `--preview-every` | int | `0` | Interval of `previews/step_<N>.png` panels; `0` is off |
| `--resume` | flag | | Continue from `<out>/checkpoints/latest.pt` |
| `--no-validate-data` | flag | | Skip the dataset validation before training |

### LoRA

| Option | Type | Default | Meaning |
|---|---|---|---|
| `--lora` | flag | | Train a LoRA adapter instead of all weights; exports are `.lora.safetensors` |
| `--lora-rank` | int ≥ 1 | `16` | Adapter rank r |
| `--lora-alpha` | float > 0 | `16.0` | Adapter alpha; the update is scaled by alpha / r |
| `--lora-dropout` | float in [0, 1) | `0.0` | Dropout on the adapter input |
| `--lora-targets` | comma-separated list | `default` | `default`, `decoder`, `attention`, `all`, or module-name prefixes |
| `--lora-save-merged` | flag | | Also write a merged `final.safetensors` at the end of the run |

### Experiment logging

| Option | Type / choices | Default | Meaning |
|---|---|---|---|
| `--tensorboard` | flag | | Log metrics and previews to TensorBoard (`obs-splat[logging]`) |
| `--tb-dir` | path | `<out>/tb` | TensorBoard log directory |
| `--wandb` | flag | | Log metrics and previews to Weights & Biases (`obs-splat[logging]`) |
| `--wandb-project` | string | `obssplat` | Project name |
| `--wandb-name` | string | none | Run name |
| `--wandb-entity` | string | none | Team or entity |
| `--wandb-tags` | comma-separated list | none | Tags |
| `--wandb-mode` | `online`, `offline`, `disabled` | `online` | Weights & Biases mode |

### Run directory

| File | Written |
|---|---|
| `finetune_config.json` | At the start: the resolved configuration. Pass it back with `--config ... --resume`. |
| `checkpoints/latest.pt` | Every `--save-every` steps, at the end, and when stopped by `SIGINT` or `SIGTERM` |
| `best.safetensors` | EMA weights with the best validation PSNR-Y so far |
| `final.safetensors` | EMA weights when the run completes |
| `step_<N>.safetensors` | With `--export-every` |
| `train.jsonl`, `valid.jsonl` | Training and validation logs |
| `previews/step_<N>.png` | With `--preview-every` |
| `tb/` | With `--tensorboard` |

With `--lora`, the weight files are `best.lora.safetensors`, `final.lora.safetensors` and `step_<N>.lora.safetensors`; `--lora-save-merged` adds a merged `final.safetensors`. The JSON printed at the end has `status` (`finished` or `interrupted`), `step`, `out_dir`, `final_weights`, `best_weights`, `best_psnr_y`, `elapsed_s`, and `merged_weights` when one was written.

### Examples

```bash
# LoRA adapter on a prepared dataset, with TensorBoard
obssplat finetune -w obssplat.safetensors --data ./my_dataset -o ./runs/my_lora \
    --lora --lora-rank 16 --steps 3000 --tensorboard

# A TOML recipe with overrides, then resume after an interruption
obssplat finetune --config examples/finetune_domain_standard.toml \
    -w obssplat.safetensors --data ./my_dataset -o ./runs/domain_x4
obssplat finetune --config ./runs/domain_x4/finetune_config.json --resume

# Four GPUs with distributed data parallel
torchrun --nproc_per_node=4 -m obssplat.cli finetune \
    --config examples/finetune_domain_standard.toml \
    -w obssplat.safetensors --data ./my_dataset -o ./runs/ddp_4gpu
```

## merge-lora

```text
obssplat merge-lora [-w WEIGHTS] --lora PATH[:SCALE] [--lora PATH[:SCALE] ...] -o OUT [--scale S] [--version V]
```

Adds one or more LoRA adapters to the base weights in FP32 and writes a standalone weights file that loads like the original, with no adapter at run time. Adapters are applied in the order given. Each adapter must have been trained on the same model configuration as the base weights. The output is written to a temporary file and renamed when complete. See [LoRA Adapters](/finetuning/lora).

| Option | Type | Default | Meaning |
|---|---|---|---|
| `-w`, `--weights` | path | see [Weights resolution](#weights-resolution) | Base weights |
| `--lora` | `PATH` or `PATH:SCALE`, repeatable | required | Adapter to merge |
| `--scale` | float | `1.0` | Scale of adapters given without `:SCALE` |
| `-o`, `--out` | path | required | Output `.safetensors` file |
| `--version` | string | `<base version>+lora` | Version stored in the output metadata |

The JSON summary lists `base_weights`, `adapters`, `scale`, `out` and `size_mb`.

```bash
obssplat merge-lora -w obssplat.safetensors \
    --lora ./runs/style_a/final.lora.safetensors:0.7 \
    --lora ./runs/camera_b/final.lora.safetensors:0.5 \
    -o ./merged_obssplat.safetensors
```

## evaluate

```text
obssplat evaluate -w WEIGHTS --data DATA [--compare BASELINE] [--split SPLIT] [-s {2,4,6,8}] [-t N] [options]
```

Scores weights (optionally with adapters) against ground truth, next to bicubic upscaling and, with `--compare`, a baseline weights file. The bicubic baseline blends neighboring frames linearly for the in-between instants. See [Evaluation](/finetuning/evaluation).

### Model

| Option | Type | Default | Meaning |
|---|---|---|---|
| `-w`, `--weights` | path | required | Weights to evaluate |
| `--lora` | `PATH` or `PATH:SCALE`, repeatable | none | Adapters merged onto `--weights` |
| `--lora-scale` | float | `1.0` | Scale of adapters given without `:SCALE` |
| `--compare` | path | none | Baseline weights, loaded without adapters, for a side-by-side delta |
| `--device` | string | `cuda` | Device for all models |

### Data

| Option | Type | Default | Meaning |
|---|---|---|---|
| `--data` | path | required | Prepared dataset, raw HR directory or a video |
| `--lr-data` | path | none | Paired LR directory. In paired mode, scale and time scale come from the dataset, and `--scale`, `--time-scale` and `--degrade` are not used. |
| `--split` | string | `val` | Manifest split to evaluate |
| `--max-clips` | int | all | Evaluate only the first N clips |
| `--max-frames` | int | all | Read at most N frames per clip |

### Task

| Option | Type / choices | Default | Meaning |
|---|---|---|---|
| `-s`, `--scale` | `2`, `4`, `6`, `8` | `4` | Spatial scale |
| `-t`, `--time-scale` | int | `1` | Temporal factor: every `time_scale`-th ground-truth frame is an input, and the frames between them are predicted |
| `--degrade` | `clean`, `camera`, `h264` | `clean` | How the LR input is made from the ground truth |
| `--exposure` | float in (0, 1] | unknown | Known exposure passed to the model |

| `--degrade` | LR input |
|---|---|
| `clean` | MATLAB-compatible antialiased bicubic downscaling, rounded to `uint8` after each axis |
| `camera` | Gaussian blur (σ = 1.2) in linear light, area downscaling, then the camera simulation at medium severity with exposure 0.5, seeded per clip |
| `h264` | `clean`, then an H.264 round trip at CRF 28, keyframe interval 30, no B-frames, preset `medium`. Needs FFmpeg with `libx264`. |

### Metrics and output

| Option | Type | Default | Meaning |
|---|---|---|---|
| `--lpips` | flag | | Also compute AlexNet LPIPS (`obs-splat[eval]`); reported in the JSON |
| `--save-visuals` | directory | none | Write one PNG per clip of its middle frame: Bicubic, Baseline (with `--compare`), Model, GT |
| `-o`, `--out` | path | none | Also write the full JSON report to this file |
| `--json` | flag | | Print the JSON report instead of the table |

The table lists PSNR-Y in dB, SSIM-Y and tOF for Bicubic, Baseline and Model, averaged over clips, followed by the deltas of the model against bicubic and against the baseline. The JSON report adds per-clip scores.

```bash
obssplat evaluate -w obssplat.safetensors --lora ./runs/my_lora/best.lora.safetensors \
    --compare obssplat.safetensors --data ./my_dataset --split val --lpips -o eval.json
```

## ui

```text
obssplat ui [-w WEIGHTS] [--lora LORA] [--device DEVICE] [--host HOST] [--port PORT] [--share]
```

Starts the Gradio Web Studio. It needs the `ui` extra: `pip install "obs-splat[ui]"`. See [Web Studio, ComfyUI & Docker](/features/web-studio-and-comfyui).

| Option | Type | Default | Meaning |
|---|---|---|---|
| `-w`, `--weights` | path | see [Weights resolution](#weights-resolution) | Weights loaded by default |
| `--lora` | path | none | Adapter selected by default |
| `--device` | string | `cuda` | Device for the model |
| `--host` | address | `0.0.0.0` | Bind address |
| `--port` | int | `7860` | HTTP port |
| `--share` | flag | | Create a public Gradio share link |

```bash
# Local only, on another port
obssplat ui --host 127.0.0.1 --port 8080
```

The default host `0.0.0.0` accepts connections from other machines on the network; bind to `127.0.0.1` to keep the studio local.
