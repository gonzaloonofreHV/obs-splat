# Streaming Video I/O

`obssplat upscale` and `obssplat.upscale_video` read a video, upscale it and write the result as one stream: frames are decoded, passed through the model and piped to the encoder as they are produced, so memory use does not depend on the length of the video. Around that stream they handle what real footage brings with it: audio tracks, HDR10 and HLG transfer functions, rotation metadata, variable frame rates and hard cuts.

## Constant-memory streaming

`upscale_stream` is the core of the pipeline. It takes any iterable of `[H, W, 3]` `uint8` RGB frames and yields chunks of output frames in order, holding only what the current streaming window needs:

| Held in memory | Bound |
|---|---|
| Input frames | One streaming window: 20 frames, including 2 frames of context on each side |
| Scene-cut lookahead | 7 frames, when scene-cut detection is on |
| Model state | The encoding of one window, on the input grid; with tiling, of one tile at a time |
| Output frames | One render batch, or with tiling one group of accumulated output frames, handed to the writer before the next is rendered |

The window schedule is the one `upscale` uses on a whole clip in memory, so streaming computes the same frames; on CUDA, the order of the splat's atomic additions can still change a few pixels by one intensity level between runs ([Numerics & Precision](/architecture/numerics-and-precision#determinism)). Peak memory stays flat as the clip gets longer. Three 320×180 clips upscaled ×4 in space and ×2 in time with `upscale_video`, one after another in the same process on a GH200:

| Input frames | Output frames | `peak_gpu_gib` | Process peak RSS so far |
|---:|---:|---:|---:|
| 50 | 99 | 10.845 | 2.62 GiB |
| 100 | 199 | 10.299 | 2.66 GiB |
| 400 | 799 | 10.299 | 2.66 GiB |

The GPU figure is set by the frame size, the scale and the renderer's batch budget (a quarter of the GPU's memory), not by the number of frames.

```python
obssplat.upscale_stream(
    model, frames, scale=4, time_scale=1, *,
    exposure=None, roi=None, tile=448, overlap=32, halo=16,
    scene_cut="auto", scene_cut_threshold=18.0, on_progress=None,
)
```

Every frame must have the size of the first one; a different size raises `ValueError`. At least two frames are needed. `on_progress`, if given, is called with the number of output frames emitted so far after each chunk. [Python API: Inference](/reference/python/inference) documents every argument.

## Inputs

`obssplat upscale -i` accepts three kinds of input:

| Input | Recognized when | Decoded by |
|---|---|---|
| Video file | `-i` is a file. It is probed with `ffprobe` for size, frame rate, frame count, audio, transfer function and rotation. | OpenCV for upright SDR video; FFmpeg for HDR10 / HLG or rotated video (see below) |
| Frame directory | The directory contains image files: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp` | OpenCV, as 8-bit RGB, in natural filename order (`frame2` before `frame10`) |
| Folder of videos | The directory contains no images. Each file directly inside it with the extension `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.m4v`, `.ts` or `.mts` is upscaled in sorted order. | As a video file |

Upright SDR video is decoded with OpenCV (BGR converted to RGB), the same decoder the evaluation protocol uses, and the fastest path. A frame directory has no frame rate of its own: the output is written at 30 frames per second times `time_scale` unless `--fps` gives the rate. `--fps` also overrides the probed rate of a video file, for example when its metadata is wrong. `--max-frames N` reads only the first N input frames.

A folder of videos is a batch. The model is loaded once, and `--out` becomes a directory holding `<stem>_x<scale>t<time_scale>.mp4` for every input (`.mov` with `--codec prores`), or a `<stem>/` frame directory with `--output-format png`. The report wraps one report per video:

```bash
obssplat upscale -i raw_clips/ -o upscaled_clips/ --scale 2 --time-scale 2
```

```text
{
  "batch": true,
  "count": 2,
  "videos": [
    {
      "input": "raw_clips/clip_a.mp4",
      "input_frames": 10,
      "output": "upscaled_clips/clip_a_x2t2.mp4",
      "output_frames": 19,
      "output_size": [
        640,
        360
      ],
      "output_fps": "50",
      "codec": "h264",
      "audio_preserved": false,
      "hdr_tonemapped": false,
      "seconds": 5.73,
      "frames_per_second": 3.316,
      "peak_gpu_gib": 6.366
    },
    {
      "input": "raw_clips/clip_b.mov",
      "input_frames": 10,
      "output": "upscaled_clips/clip_b_x2t2.mp4",
      "output_frames": 19,
      "output_size": [
        640,
        360
      ],
      "output_fps": "50",
      "codec": "h264",
      "audio_preserved": false,
      "hdr_tonemapped": false,
      "seconds": 0.176,
      "frames_per_second": 107.679,
      "peak_gpu_gib": 6.093
    }
  ]
}
```

The first video's time includes the model's one-time warm-up. Batch folders are a feature of the CLI; `upscale_video` takes one video file or one frame directory.

## Outputs

The output is a video unless PNG frames are requested. `--output-format auto` (the default) writes PNG frames when `--out` is an existing directory or has no file extension, and a video otherwise; `video` and `png` force the choice. The container follows the extension of `--out`, for example `.mp4`, `.mkv` or `.mov`.

### Codecs

| `--codec` | FFmpeg encoder | Default `--preset` | Default `--pix-fmt` | Rate control |
|---|---|---|---|---|
| `h264` (default) | `libx264` | `fast` | `yuv420p` | `-crf` |
| `hevc`, `h265` | `libx265` | `fast` | `yuv420p` | `-crf` |
| `av1` | `libsvtav1` | `6` | `yuv420p` | `-crf` |
| `prores` | `prores_ks` | none | `yuv422p10le` | ProRes 422 HQ profile; `--crf` is not used |
| `h264_nvenc` | `h264_nvenc` | `p4` | `yuv420p` | `-cq` |
| `hevc_nvenc` | `hevc_nvenc` | `p4` | `yuv420p` | `-cq` |
| `av1_nvenc` | `av1_nvenc` | `p4` | `yuv420p` | `-cq` |

`--crf` (default 14, lower is better) is passed as `-crf` to the software encoders and as `-cq` to NVENC. `--preset` and `--pix-fmt` are passed through to FFmpeg, so any value the encoder accepts works, for example `--pix-fmt yuv420p10le` for 10-bit output. The video is tagged BT.709 with limited range. HEVC in `.mp4` or `.mov` gets the `hvc1` tag that Apple players require, and MP4 and MOV files are written with `+faststart` so playback can start before the download completes. Use a `.mov` output for ProRes.

The first 10 frames of a 320×180 clip with AAC audio, upscaled ×2 with each codec on a GH200 and read back with `ffprobe`:

| `--codec` (and `--pix-fmt`) | Video stream | Audio stream |
|---|---|---|
| `hevc` | `hevc`, Main, `hvc1`, `yuv420p` | `aac` |
| `av1` | `av1`, Main, `av01`, `yuv420p` | `aac` |
| `prores` | `prores`, HQ, `apch`, `yuv422p10le` | `aac` |
| `h264` with `yuv420p10le` | `h264`, High 10, `avc1`, `yuv420p10le` | `aac` |
| `hevc_nvenc` | Fails: `OpenEncodeSessionEx failed: unsupported device` | |

NVENC needs a GPU with a hardware video encoder and an FFmpeg build with NVENC support. The GH200, like the H100, has no NVENC encoder; use a software codec there.

### PNG frame sequences

With PNG output, frames are written as `000000.png`, `000001.png`, … into the output directory: lossless 8-bit RGB, with no audio. With a frame directory as input as well, nothing on the path is compressed lossily:

```bash
obssplat upscale -i frames_in/ -o frames_out/ --scale 2 --fps 25
```

```text
{
  "input": "frames_in",
  "input_frames": 6,
  "output": "frames_out",
  "output_frames": 6,
  "output_size": [
    640,
    360
  ],
  "output_fps": "25",
  "codec": "png",
  "audio_preserved": false,
  "hdr_tonemapped": false,
  "seconds": 5.151,
  "frames_per_second": 1.165,
  "peak_gpu_gib": 2.225
}
```

As in the batch example, the time of this six-frame run is mostly one-time warm-up.

## Audio

The audio of a video input is kept by default. It is added in the same FFmpeg process that encodes the video: the encoder reads the upscaled frames from a pipe and the original file as a second input, and maps the first audio stream of that file. There is no second pass over the output.

| Case | What happens |
|---|---|
| Video file with audio, video output | First audio stream kept |
| `--no-audio`, or `keep_audio=False` in Python | No audio |
| Frame directory input, or PNG output | No audio |
| `.mp4`, `.m4v` or `.mov` output, audio in AAC, MP3, AC-3, E-AC-3, ALAC or FLAC | Audio copied without re-encoding |
| `.mp4`, `.m4v` or `.mov` output, any other audio codec | Audio re-encoded to AAC at 192 kb/s |
| Any other container, such as `.mkv` | Audio copied |

Only the first audio stream is carried over; further audio streams, subtitles and data streams are not. The output is cut to the length of the video (`-shortest`), so `--max-frames` also shortens the audio. The output video ends at the last input instant, because nothing is extrapolated after the last input frame: with a time factor $r > 1$ it is $(r - 1)/r$ of one input frame interval shorter than the input, 20 ms for a 25 fps input at ×2. Scene-cut handling keeps the frame count, so audio stays in sync across cuts ([Scene cuts](/features/space-time-rendering#scene-cuts)).

The report's `audio_preserved` field says whether audio was written.

## HDR10 and HLG

A video whose transfer function is PQ (`smpte2084`, HDR10) or HLG (`arib-std-b67`) is decoded through FFmpeg and tone-mapped to SDR before it reaches the model:

1. `zscale` linearizes the input with a nominal peak of 100 nits and converts BT.2020 primaries to BT.709;
2. the Mobius operator (`tonemap=mobius`, no desaturation) compresses the highlights;
3. `zscale` applies the BT.709 transfer function and matrix at full range, and the result is converted to 8-bit RGB.

The model works on 8-bit SDR frames, so the output is SDR BT.709 as well; ObsSplat does not write HDR video. `--hdr-tonemap` controls the decoder:

| `--hdr-tonemap` | Decoding |
|---|---|
| `auto` (default) | FFmpeg for HDR10 / HLG and for rotated video, tone-mapping HDR; OpenCV for everything else |
| `on` | Always FFmpeg; HDR is tone-mapped, SDR is converted to RGB without tone mapping |
| `off` | Always OpenCV: no tone mapping and no rotation |

A 10-bit HEVC test clip tagged BT.2020 / PQ:

```bash
obssplat upscale -i hdr_pq.mp4 -o hdr_x2.mp4 --scale 2 --max-frames 6
```

```text
{
  "input": "hdr_pq.mp4",
  "input_frames": 6,
  "output": "hdr_x2.mp4",
  "output_frames": 6,
  "output_size": [
    640,
    360
  ],
  "output_fps": "25",
  "codec": "h264",
  "audio_preserved": false,
  "hdr_tonemapped": true,
  "seconds": 1.272,
  "frames_per_second": 4.718,
  "peak_gpu_gib": 2.225
}
```

`hdr_tonemapped` is `true` when the input was detected as HDR and `--hdr-tonemap` is not `off`. The `zscale` filter requires an FFmpeg built with zimg (`--enable-libzimg`); `ffmpeg -filters | grep zscale` shows whether yours has it.

## Rotation

Phones record portrait video as landscape frames with a rotation in the metadata (a display matrix, or the older `rotate` tag). With `--hdr-tonemap auto` or `on`, such a video is decoded through FFmpeg, which applies the rotation, so the model sees the frames as they are displayed. `obssplat inspect` lists rotated videos.

## Variable frame rate

Every decoded frame is used once, in decoding order: the OpenCV decoder returns frames as they are stored, and the FFmpeg path runs with `-fps_mode passthrough`, so no frame is duplicated or dropped. The output is written at a constant rate, the stream's average frame rate times `time_scale`. A variable-frame-rate video therefore keeps its frames and approximately its duration, but the spacing between frames becomes uniform, and interpolated instants assume equally spaced inputs. `obssplat inspect` flags a video as VFR when its average and nominal frame rates differ by more than 3%. If exact timing matters, convert the video to a constant frame rate with FFmpeg first (for example `ffmpeg -i in.mp4 -fps_mode cfr -r 30 cfr.mp4`).

## Scene cuts

With `--time-scale` greater than 1, the stream is split into shots at hard cuts by default, so no frame is interpolated between two unrelated shots and the frame count stays $(T - 1) \cdot r + 1$. Detection runs online with a 7-frame lookahead, inside the same memory bound. `--scene-cut`, `--no-scene-cut` and `--scene-cut-threshold` control it; [Scene cuts](/features/space-time-rendering#scene-cuts) describes the detector and what is written at a cut.

## Progress and the report

Unless `--no-progress` is given, a progress line on stderr is updated after every chunk of output frames:

```text
[camera.mp4] 99/99 (100.0%) |  45.1 FPS | ETA 00:00
```

It shows output frames written, the expected total, the share done, output frames per second since the start of the call and the estimated time left. The total is $(T - 1) \cdot r + 1$ for the probed frame count $T$ (capped by `--max-frames`). When the frame count cannot be probed, the line has the form `[<input name>] <frames> frames | <rate> FPS`, without a total or ETA.

In Python, `upscale_video(..., on_progress=fn)` calls `fn(done, total)`, with `total` `None` when unknown. `--gpus` runs print no progress line.

When the call finishes, `upscale_video` returns the report and `obssplat upscale` prints it as JSON on stdout:

| Field | Meaning |
|---|---|
| `input`, `output` | The paths as given |
| `input_frames` | Input frames decoded |
| `output_frames` | Output frames written |
| `output_size` | `[width, height]` of the output frames |
| `output_fps` | Output frame rate as an exact fraction, for example `"50"` or `"60000/1001"` |
| `codec` | The `--codec` value, or `png` for frame output |
| `audio_preserved` | Whether an audio stream was written |
| `hdr_tonemapped` | Whether HDR input was tone-mapped |
| `seconds` | Wall-clock time of the call, including decoding, encoding and warm-up |
| `frames_per_second` | `output_frames` / `seconds` |
| `peak_gpu_gib` | Peak GPU memory allocated by PyTorch during the call; CUDA only |
| `lora` | The `--lora` arguments, when adapters were given (CLI only) |
| `gpus`, `segments` | With `--gpus`; see [Multi-GPU segment parallelism](/features/tiling-roi-multi-gpu#multi-gpu-segment-parallelism) |

Because `seconds` includes decoding, encoding and the first call's warm-up, `frames_per_second` is a figure for the whole job, not the model's throughput; [Throughput](/performance/throughput) measures that.

Next: [Tiling, ROI & Multi-GPU](/features/tiling-roi-multi-gpu).
