# Tiling, ROI & Multi-GPU

The encoder holds a whole streaming window of frames in memory, so the memory a pass needs grows with the frame area. ObsSplat has three ways to handle frames or videos that are too large for one pass or one GPU: spatial tiles, a region of interest, and segments of the video on several GPUs. All three run the same model; they change which pixels and frames each pass sees.

## Choosing an approach

| Situation | Use | Option |
|---|---|---|
| Any resolution on 6 GB–96 GB GPUs | VRAM-aware auto-tiling (default) | `--tile auto` (default; ComfyUI `tile=0`) |
| Force a specific tile size for speed or lower VRAM | Manual tile size | `--tile 256 32 16` |
| 1080p → 4K (×2) or 1080p → 8K (×4) on 12–16 GB GPUs | Auto-tiling + automatic CPU RAM stitch canvas | `--tile auto` (stitches 8K in CPU RAM automatically) |
| Only part of the frame matters, such as a license plate, a face or a sign, at a high scale | A region of interest | `--roi Y0 X0 Y1 X1` |
| A long video and several GPUs | Segment parallelism | `--gpus 0,1` or `--gpus all` |
| Many short videos and several GPUs | One process per GPU, each on its own folder | `--device cuda:N` |

## Spatial tiling

By default (`--tile auto`, or `tile="auto"` in Python, or `tile=0` in ComfyUI), ObsSplat queries live free GPU memory (`torch.cuda.mem_get_info`) and picks the largest safe LR tile from `(448, 384, 320, 256, 192, 128)` for the active CUDA backend (`triton+gluon`, portable `triton`, or `pytorch`), keeping headroom for render batches, output stitching, and shared processes like ComfyUI. On CPU or high-VRAM GPUs (24–32+ GiB free), `auto` resolves to `448`.

A frame whose longer side is at most the resolved `SIZE` input pixels is processed in one pass. A larger frame is split into overlapping boxes; each box is encoded with extra context around it, rendered, and blended with its neighbors. `--tile SIZE [OVERLAP HALO]` (in Python, `tile=`, `overlap=` and `halo=`) sets the sizes in input pixels:

| Parameter | Default | Meaning |
|---|---|---|
| `SIZE` (`tile`) | `auto` (`448` on CPU / high-VRAM GPUs) | Edge of a box, or `auto` (`0` in ComfyUI) to scale automatically with free VRAM. Boxes start every `SIZE` − `OVERLAP` pixels; the last box in each direction is placed flush with the frame edge. |
| `OVERLAP` (`overlap`) | 32 | Pixels shared by neighboring boxes. In the overlap, the two outputs are blended with linear ramps, and the weights of all boxes sum to one at every output pixel. Clamped automatically to ≤ 25% of `SIZE` in `auto` mode. |
| `HALO` (`halo`) | 16 | Extra pixels of context read on every side of a box (clipped at the frame border). They are encoded with the box so that motion near its edge has context, and cut away after rendering. Must be at least 0. |

For a 960×540 frame, the default gives 2 rows and 3 columns of boxes, and 256-pixel tiles give 15:

```python
from obssplat.runtime.tiled import tile_boxes

for tile in (448, 256):
    boxes = tile_boxes(540, 960, tile, 32)  # (y0, x0, y1, x1) in input pixels
    print(tile, len(boxes), boxes[:3], "...")
```

```text
448 6 [(0, 0, 448, 448), (0, 416, 448, 864), (0, 512, 448, 960)] ...
256 15 [(0, 0, 256, 256), (0, 224, 256, 480), (0, 448, 256, 704)] ...
```

The columns of the default plan start at 0, 416 and 512: a stride of 448 − 32, with the last box moved to end at 960.

Tiling works inside the streaming windows: for every window, each box is encoded with its halo and its output frames are rendered, and the outputs are accumulated at the full output size in FP32 and normalized by the blend weights. Boxes whose halo-extended regions coincide share one encode. The encoder's memory is therefore set by the tile and halo size rather than by the frame size; the accumulated output frames are full size. Long videos still stream in constant memory.

### VRAM requirements by tile size and backend

Peak GPU memory is bounded by the tile patch (`(tile + 2·halo)²`) over a 20-frame sliding window, not by the total length of the video. Measured peak allocated / reserved VRAM across all three CUDA backends for a full 20-frame window encode + render (including ×8):

| Tile (`halo=16` patch) | Recommended GPU VRAM | `triton+gluon` (alloc / res) | Portable `triton` (alloc / res) | Pure `pytorch` CUDA (alloc / res) |
|---|---|---:|---:|---:|
| `128` (`160×160`) | 6 GB+ | 1.70 / 2.02 GiB | 1.13 / 2.08 GiB | 1.72 / 2.67 GiB |
| `192` (`224×224`) | 8 GB+ | 3.25 / 3.96 GiB | 2.10 / 3.44 GiB | 3.09 / 4.91 GiB |
| `256` (`288×288`) | 12–16 GB+ | 5.31 / 6.60 GiB | 3.41 / 5.43 GiB | 4.89 / 7.67 GiB |
| `320` (`352×352`) | 16–24 GB+ | 7.90 / 9.85 GiB | 5.05 / 8.15 GiB | 7.16 / 11.62 GiB |
| `384` (`416×416`) | 24 GB+ | 11.00 / 14.24 GiB | 7.01 / 11.69 GiB | 9.87 / 16.10 GiB |
| `448` (`480×480`) | 24–32 GB+ | 14.61 / 19.50 GiB | 9.30 / 15.66 GiB | 13.03 / 21.87 GiB |

### 4K and 8K tiled workflows (automatic CPU RAM stitching)

When a full-frame FP32 stitch canvas would exceed 1/8 of live free GPU VRAM or 256 MiB per frame (for example, 8K `7680×4320` is ~380 MiB per FP32 frame), ObsSplat automatically allocates the stitch canvas in CPU RAM while keeping all encoding and rendering on the GPU. End-to-end tiled measurements under a 16 GB-class render budget (`tile=256`):

| Workload | Stitch canvas | Portable `triton` (alloc / res) | Pure `pytorch` CUDA (alloc / res) |
|---|---|---:|---:|
| 720p → 1440p (`×2`, `t=2`) | GPU | 4.31 / 11.24 GiB | 5.04 / 11.24 GiB |
| 1080p → 4K (`×2`, `t=1`) | GPU | 4.71 / 11.41 GiB | 5.44 / 11.86 GiB |
| 1080p → 8K (`×4`, `t=1`) | CPU RAM (auto) | 2.73 / 7.87 GiB | 3.35 / 5.21 GiB |

### Memory, speed and output

Smaller tiles need less memory but repeat more work: every box re-encodes its halo, and its neighbors encode the overlap again. Eight frames of a 960×540 clip upscaled ×2 (to 1920×1080) on a GH200, second run of each setting:

| `--tile` | Boxes | `seconds` | `peak_gpu_gib` |
|---|---:|---:|---:|
| `256 32 16` | 15 | 1.859 | 6.049 |
| `448 32 16` (default) | 6 | 1.98 | 12.943 |
| `960 32 16` (no tiling) | 1 | 0.832 | 15.544 |

Each figure is from the second run of its setting. A new tile size changes the shapes of the kernel launches, and the first run compiles kernels for them: in separate CLI runs, the first at `--tile 256 32 16` took 97.2 s and the next 3.2 s. On a GPU with enough memory, a `SIZE` at least as large as the frame avoids tiling altogether. The default lets large frames fit on consumer GPUs: [Throughput](/performance/throughput) includes tiled ×2 from 720p to 1440p on an RTX 4090 with 24 GB.

Tiled output is close to, but not identical to, an untiled pass: each box's encoder sees only the box and its halo, not the whole frame. On six frames of the same 960×540 clip at ×2, PSNR of the tiled output against the untiled output:

| `--tile` | PSNR against untiled |
|---|---:|
| `448 32 16` | 45.19 dB |
| `256 32 16` | 44.92 dB |
| `448 32 32` | 45.09 dB |
| `448 64 16` | 45.14 dB |

## Region of interest

`--roi Y0 X0 Y1 X1` (in Python, `roi=(y0, x0, y1, x1)`) renders only the box from row `Y0` to `Y1` and column `X0` to `X1` of the input, end exclusive. Rows come first. The box is read with `HALO` pixels of context on every side (clipped at the frame border), the output is cropped back to the box, and it is (`X1` − `X0`) · `scale` pixels wide and (`Y1` − `Y0`) · `scale` high. A region larger than one tile is tiled like a full frame.

Because only the region and its halo are encoded and rendered, a region costs a fraction of a full frame at the same scale. A 128×64 region of a 960×540 video at ×8, against the full frame at ×8:

```bash
obssplat upscale -i street.mp4 -o plate_x8.mp4 --scale 8 --roi 300 400 364 528 --max-frames 8
```

```text
{
  "input": "street.mp4",
  "input_frames": 8,
  "output": "plate_x8.mp4",
  "output_frames": 8,
  "output_size": [
    1024,
    512
  ],
  "output_fps": "25",
  "codec": "h264",
  "audio_preserved": false,
  "hdr_tonemapped": false,
  "seconds": 26.359,
  "frames_per_second": 0.303,
  "peak_gpu_gib": 1.036
}
```

| Render | Output frame | `peak_gpu_gib` |
|---|---|---:|
| `--roi 300 400 364 528 --scale 8` | 1024×512 | 1.036 |
| Full frame, `--scale 8` | 7680×4320 | 11.003 |

The 26.4 s of this first run is mostly kernel compilation for the new shapes; the same command took 1.2 s on the next run.

The coordinates are in pixels of the decoded input frame, after tone mapping and rotation. A box outside the frame is rejected, for example `ValueError: ROI (0, 0, 600, 100) outside the 540x960 frame`. A common pattern is a cheap full-frame pass next to a high-scale pass on the region that matters:

```bash
obssplat upscale -i street.mp4 -o street_x2.mp4 --scale 2
obssplat upscale -i street.mp4 -o plate_x8.mp4 --scale 8 --roi 300 400 364 528
```

A region can be combined with `--time-scale`, and the Web Studio and the ComfyUI ROI node take the same four coordinates. [Web Studio, ComfyUI & Docker](/features/web-studio-and-comfyui) shows both.

> [!WARNING]
> Upscaled text is a reconstruction, not a recording. On FANVID license plates at ×4, exact plate reads on clean input rise from 10.8% with bicubic to 51.3% with ObsSplat; under heavy compression and night noise the model recovers more characters than bicubic, but can also produce confident wrong characters. Do not treat an upscaled plate or sign as evidence on its own. See [Real-World Results](/performance/real-world-results).

## Multi-GPU segment parallelism

`--gpus` splits one video into contiguous segments, one per GPU, and upscales them in parallel:

```bash
obssplat upscale -i long_1080p.mp4 -o long_x2.mp4 --scale 2 --codec hevc --gpus 0,1
```

`--gpus` takes a comma-separated list of CUDA device indices, or `all` for every visible GPU; duplicate indices are ignored and `--device` is not used. The steps are:

1. **Plan.** The input frames are divided into equal contiguous ranges, one per GPU. Each segment decodes 4 extra input frames on each side of its range, so the frames at its edges have temporal context, and owns exactly the output frames whose instants start in its range.
2. **Upscale.** Each GPU runs in its own process: it loads the model (with any `--lora` adapters), decodes the input up to the end of its range, upscales its frames with the normal streaming pipeline, drops the output frames that belong to its halo, and encodes its own frames with the requested codec into a temporary file.
3. **Stitch.** FFmpeg's concat demuxer joins the segment files without re-encoding them, and adds the audio of the input in the same step.

The plan for a 100-frame video on two GPUs at ×2 time:

```python
from obssplat.runtime.multi_gpu import plan_segments

for p in plan_segments(100, [0, 1], time_scale=2):
    print(p)
```

```text
SegmentPlan(index=0, gpu_id=0, decode_start=0, decode_stop=54, own_start=0, own_stop=50, trim_front=0, keep_count=100)
SegmentPlan(index=1, gpu_id=1, decode_start=46, decode_stop=100, own_start=50, own_stop=100, trim_front=8, keep_count=99)
```

The first GPU decodes input frames 0–53 and keeps output frames 0–99; the second decodes frames 46–99, skips the 8 output frames of its 4-frame leading halo, and keeps the remaining 99. Together they write all $(100 - 1) \cdot 2 + 1 = 199$ frames, each exactly once.

### When it falls back to one GPU

The command runs on the first listed GPU alone, through the single-GPU path, when:

- only one GPU is given, or `all` finds only one;
- the output is a PNG directory;
- the frame count of the input cannot be probed;
- the input has 40 frames or fewer (after `--max-frames`).

The report then has `"gpus"` set to that one GPU. On a machine with one GPU:

```bash
obssplat upscale -i camera.mp4 -o camera_gpus.mp4 --scale 2 --gpus all
```

```text
{
  "input": "camera.mp4",
  "input_frames": 50,
  "output": "camera_gpus.mp4",
  "output_frames": 50,
  "output_size": [
    640,
    360
  ],
  "output_fps": "25",
  "codec": "h264",
  "audio_preserved": true,
  "hdr_tonemapped": false,
  "seconds": 2.015,
  "frames_per_second": 24.808,
  "peak_gpu_gib": 6.024,
  "gpus": [
    0
  ]
}
```

When the video is split, the report has `gpus` (the devices used) and `segments` (their number), `input_frames` is the probed frame count, and there is no `hdr_tonemapped` or `peak_gpu_gib` field. No progress line is printed in either case.

### Behavior and costs

- **Output.** The result is not bit-identical to a single-GPU run. Each segment places its own streaming windows, starting at its first decoded frame, so after the first boundary the windows cover different frames than in a single pass. In a simulation of the two-segment plan above on one GPU (the same worker code, one segment after the other, on a 100-frame synthetic clip at ×2 space and ×2 time), 73 of the 199 output frames differed from the single-GPU output, at a PSNR of 38.7 dB or higher against it (median 48.0 dB).
- **Decoding.** Each process decodes the input from its start and discards the frames before its range, so later segments spend time decoding frames they do not use. Decoding usually costs much less than the model.
- **Start-up.** Every process loads the model and its kernels, so a split pays off on long videos; inputs of 40 frames or fewer are never split.
- **Scene cuts and exposure.** Each segment runs its own scene-cut detection. `--exposure` is a single value applied to all frames.
- **Batches.** With a folder of videos, each video in turn is split across the GPUs. For many short videos, separate processes with `--device cuda:0`, `--device cuda:1`, … on separate folders keep every GPU busy instead.

From Python, `obssplat.runtime.multi_gpu.upscale_video_multi_gpu(weights, input_path, out_path, gpu_ids, *, lora=None, lora_scale=1.0, **options)` takes the same options as `upscale_video` and returns the report. It starts its workers with the `spawn` method, so call it from under `if __name__ == "__main__":` in a script.

Next: [Web Studio, ComfyUI & Docker](/features/web-studio-and-comfyui).
