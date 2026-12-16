# Data Preparation

Fine-tuning reads a prepared dataset: a directory of short frame sequences split into train, val and test, described by a `manifest.json`. Three commands build and check it:

| Step | Command | Result |
|---|---|---|
| Inspect raw footage | `obssplat inspect ./raw_videos` | Resolution, frame rate, HDR, VFR and rotation report, with recommendations |
| Prepare a dataset | `obssplat prepare -i ./raw_videos -o ./my_dataset` | Frame directories and `manifest.json` |
| Verify the dataset | `obssplat inspect ./my_dataset --verify` | `PASS` or `FAIL`, exit code `0` or `1` |

`prepare` exists because raw camera footage is rarely ready for training. HDR video decoded as SDR has the wrong colors, phone footage is stored sideways, frame-rate conversions repeat frames, edited videos contain cuts that optical flow cannot follow, and frames from the same recording in both train and val make validation scores meaningless. Each of these is handled automatically, and the result is checked before any GPU time is spent.

The examples on this page use four synthetic 12-second clips made with FFmpeg's test sources: `street.mp4` has a hard cut at 6 s, `pulldown.mp4` is 24 fps content stored at 60 fps, `phone.mp4` carries a 90° display rotation, and `drone_hdr.mp4` is 10-bit HEVC tagged as HDR10 (PQ, BT.2020).

## Inspect raw media

`obssplat inspect` accepts a video file, a frame directory, a folder (searched recursively for videos, then for frame directories) or a prepared dataset:

```text
$ obssplat inspect raw_videos
Path:        raw_videos
Kind:        videos (4 items, 1800 frames)
Resolutions: 1280x720 (3), 720x1280 (1)
FPS range:   30.00 .. 60.00
Flags:       HDR=1, VFR=0, rotated=1
Warnings:
  - 1 HDR video(s) detected (PQ/HLG): run `obssplat prepare` to tone-map to BT.709 SDR
  - 1 rotated video(s) detected: `obssplat prepare` normalizes display orientation
Recommendations:
  - needs_prepare: True
  - fps_mode: standard
  - suggested_every: 1
  - supported_scales: [2, 4, 6, 8]
```

Resolutions are display sizes, after rotation: the phone clip is stored as 1280×720 and shown as 720×1280.

| Field | Meaning |
|---|---|
| `Kind` | `videos`, `frame_dirs` or `manifest` (a prepared dataset) |
| `FPS range` | Lowest and highest average frame rate |
| `Flags` | Videos only. HDR: the transfer function is PQ (`smpte2084`) or HLG (`arib-std-b67`). VFR: the average and nominal frame rates differ by more than 3%. Rotated: the stream has a display matrix or a `rotate` tag. |
| `Too short`, `Too small` | Clips that fail the requirements below (the first five names are listed) |
| `needs_prepare` | `True` when any video is HDR, VFR or rotated |
| `fps_mode` | `hfr` when the highest frame rate is 90 fps or more, else `standard`. See [Exposure and frame rate](/finetuning/guide#exposure-and-frame-rate). |
| `suggested_every` | `4` when the highest frame rate is 90 fps or more, else `1` |
| `supported_scales` | The scales whose size requirement the smallest clip meets |
| `max_crop_at_margin` | Only when the smallest clip is too small: the largest LR crop (a multiple of 8, at least 8) that fits at the largest requested scale with the margin |

Metadata comes from `ffprobe`. Without `ffprobe` on `PATH`, OpenCV is used and HDR, VFR and rotation are not detected. `--json` prints the same report with the full probe of every item:

```text
$ obssplat inspect raw_videos/phone.mp4 --json
...
  "items": [
    {
      "path": "raw_videos/phone.mp4",
      "width": 1280,
      "height": 720,
      "display_width": 720,
      "display_height": 1280,
      "rotation": 90,
      "frames": 360,
      "avg_fps": 30.0,
      "r_fps": 30.0,
      "is_vfr": false,
      "duration_s": 12.0,
      "codec": "h264",
      "pix_fmt": "yuv420p",
      "color_transfer": "unknown",
      "color_primaries": "unknown",
      "color_space": "unknown",
      "is_hdr": false
    }
  ]
}
```

The first lines of the JSON, the summary fields, are omitted here.

### Size and length requirements

Fine-tuning cuts a window of `frames` LR frames and an LR crop of `crop` pixels from each clip, plus `margin` pixels of context on every side. The context is for the optical flow that is computed on the fly; only the crop is supervised. A clip is therefore usable when:

- its shorter side is at least `scale` × (`crop` + 2 · `margin`) pixels for the largest scale you train, and
- it has at least (`frames` − 1) · `every` + 1 frames.

`inspect` takes the same `--scales`, `--frames`, `--crop`, `--margin` and `--every` as `finetune`, with the same defaults:

| Scale | LR crop | LR margin | Minimum HR side |
|---|---:|---:|---:|
| ×2 | 64 | 32 | 256 |
| ×4 | 64 | 32 | 512 |
| ×6 | 40 | 32 | 624 |
| ×8 | 32 | 24 | 640 |

With the default 14 frames, a clip needs 14 frames at `every` 1 and 105 frames at `every` 8. The `8gb` memory preset uses a crop of 48, which lowers the ×4 requirement to 448 pixels. An explicit `--crop` or `--margin` applies to every scale.

## Prepare an HR dataset

In the default `hr` mode, `prepare` stores only high-resolution frames; `finetune` synthesizes the low-resolution input from them during training ([Degradation pipeline](/finetuning/guide#degradation-pipeline)).

```text
$ obssplat prepare -i raw_videos -o my_dataset --contact-sheet
prepared my_dataset: train=4, val=2, test=2 (dropped={})
```

```text
my_dataset/
├── manifest.json
├── preview_train.png
├── preview_val.png
├── preview_test.png
├── train/
│   ├── drone_hdr_s000_f00000/   000000.jpg … 000089.jpg
│   ├── drone_hdr_s001_f00300/   000000.jpg … 000059.jpg
│   ├── pulldown_s000_f00000/    000000.jpg … 000071.jpg
│   └── pulldown_s001_f00600/    000000.jpg … 000047.jpg
├── val/
│   ├── street_s000_f00096/      000000.png … 000031.png
│   └── street_s001_f00219/      000000.png … 000031.png
└── test/
    ├── phone_s000_f00096/       000000.png … 000031.png
    └── phone_s001_f00224/       000000.png … 000031.png
```

In this run:

- `drone_hdr.mp4` was tone-mapped from PQ to BT.709 SDR.
- `pulldown.mp4` has 720 frames at 60 fps, of which 288 are unique. Its segments are stored at the recovered rate of 23.983 fps, so a 3-second training segment has 72 frames.
- `street.mp4` was split at its cut at frame 180, and the frames next to the cut were dropped. Its two val sequences come from different shots.
- `phone.mp4` was rendered upright at 720×1280.
- With four sources, whole videos were assigned to splits: two to train, one to val, one to test.

The output directory must be empty or absent. `--overwrite` deletes a non-empty output directory before writing.

### Pipeline

`prepare` runs these steps for every source:

| Step | What it does | Turn off with |
|---|---|---|
| Probe | Reads size, rotation, frame rate and color transfer | |
| Analyze | Decodes every frame once at reduced size and records its mean luma, its mean absolute difference to the previous frame, and its Laplacian variance | |
| Remove duplicates | Drops repeated frames and recovers the true frame rate | `--no-deduplicate` |
| Split shots | Splits at hard cuts and drops the frames next to each cut | `--no-cut-detect` |
| Cut segments | Cuts training segments and evaluation sequences from each shot | |
| Filter quality | Drops dark and blurry segments | `--no-quality-filter` |
| Assign splits | Assigns segments to train, val and test without leakage | |
| Render | Decodes the selected frames at full quality, resizes, and writes JPEG or PNG | |

The decisions are made on the analysis pass; only the frames that end up in a segment are decoded at full resolution.

### Decoding: HDR, rotation and frame timing

Videos are decoded with FFmpeg into full-range BT.709 RGB:

- HDR10 (PQ) and HLG sources are converted through `zscale` to linear light with a nominal peak of 100 nits, converted to BT.709 primaries, tone-mapped with the Mobius operator (`desat=0`) and encoded with the BT.709 transfer. SDR sources are converted to RGB directly.
- The display rotation is applied, so portrait clips are stored upright.
- `-fps_mode passthrough` returns exactly the frames stored in the file. Without it, a variable-frame-rate video would be resampled to a constant rate, which inserts duplicated frames.

Frame directories are read with OpenCV in natural filename order and are assumed to be 30 fps BT.709. Without `ffmpeg` on `PATH`, videos are also read with OpenCV, without tone mapping.

### Duplicate frames

A compilation of 24 or 30 fps footage exported at 60 fps repeats frames. Repeated frames teach the model that nothing moves between two inputs, so `prepare` removes them. A frame is a duplicate when its difference to the previous frame is below the larger of 0.03 and 0.25 × the 80th percentile of the differences within 7 frames on either side. Two safeguards apply:

- If more than 85% of a clip's frames are flagged, the clip is treated as static footage and nothing is removed.
- If fewer than `--min-frames` frames would remain, the clip is kept as it is.

The effective frame rate of a shot is the number of unique frames per second of source time. Some conversions blend neighboring frames instead of repeating them. When the flagged frames still differ by more than 0.35 × the typical difference of the unique frames, and the effective rate is not within 2 fps of a standard rate (23.976, 24, 25, 29.97, 30, 47.952, 48, 50, 59.94, 60, 100, 120 or 240, or any rate of 90 fps or more), the shot is dropped and counted as `blended_fps`.

### Shot cuts

Optical flow across a cut matches unrelated content. Among the unique frames, a new shot starts where the difference to the previous frame exceeds the larger of 18 and 6 × the median difference of up to 6 frames on each side. The 3 frames on both sides of every cut are dropped. Shots are processed independently from here on.

### Segments

Each shot is cut into segments of `--segment-seconds` (default 3 s) of unique frames, but never fewer than `--min-frames` (default 32). A new segment starts every `--stride-seconds` (default 10 s) as long as at least `--min-frames` frames remain, so with the defaults consecutive training segments are 10 s apart and do not overlap. A shot shorter than `--min-frames` is dropped and counted as `too_short`.

The stride keeps the dataset compact and its segments diverse; lower it for short recordings. Segment directories are named `<source>_s<k>_f<first>`: the source file name, a counter, and the index of the segment's first frame in the source.

### Quality filter

A segment is dropped as `dark` when more than 20% of its frames have a mean luma below `--dark-threshold` (default 12, on a 0–255 scale), and as `blurry` when the median Laplacian variance of its frames is below `--sharp-min` (default 40). Both are measured on the analysis frames, which are at most 960 pixels wide. Dark and defocused frames carry little detail for the model to reconstruct and mostly teach it to blur.

### Leakage-free splits

Val and test frames must not appear in training, and should not be near-copies of training frames either. `--split-by` chooses how this is guaranteed:

| `--split-by` | Used by `auto` when | Unit assigned to a split | Guarantee |
|---|---|---|---|
| `video` | there are 3 or more sources | A whole source video | No source appears in two splits |
| `segment` | there are 1 or 2 sources | A segment of one recording | No training segment lies within `--guard-seconds` of a val or test sequence |

With `video` splits, the sources are shuffled with `--seed`. The number of test sources is `--test-fraction` × N rounded, at least 1 when the fraction is positive and N ≥ 3; the number of val sources is `--val-fraction` × N rounded, at least 1 when the fraction is positive and N ≥ 2. At least one source always stays in train. A held-out source is cut into sequences of `--eval-frames` (default 32) frames, one starting every max(`eval-frames` / fps, 1 s); when there are more than two, the ones at one third and two thirds are kept. Each val or test source therefore contributes at most two sequences, spread across the recording.

With `segment` splits, the val and test counts are computed the same way from the number of segments, the held-out segments are spread evenly over the recording and shortened to `--eval-frames`, and every training segment that overlaps a held-out sequence extended by `--guard-seconds` (default 10 s) on both sides is dropped and counted as `guard_margin`. If that would remove every training segment of a short recording, the training segments that do not overlap a held-out sequence are kept instead; they are still counted under `guard_margin`.

A single 120-second recording is split by segment:

```text
$ obssplat prepare -i walk.mp4 -o walk_dataset --max-height 360
prepared walk_dataset: train=6, val=1, test=1 (dropped={'guard_margin': 4})
```

| Segment | Source time | Split |
|---|---|---|
| `walk_s002_f00000` | 0–3 s | train |
| `walk_s003_f00300` | 10–13 s | train |
| (dropped) | 20–23 s | guard |
| `walk_s000_f00900` | 30–31 s | val |
| (dropped) | 40–43 s | guard |
| `walk_s004_f01500`, `walk_s005_f01800`, `walk_s006_f02100` | 50–53, 60–63, 70–73 s | train |
| (dropped) | 80–83 s | guard |
| `walk_s001_f02700` | 90–91 s | test |
| (dropped) | 100–103 s | guard |
| `walk_s007_f03300` | 110–113 s | train |

The fractions count videos or segments, not frames. With one or two sources, `auto` uses `segment` because a `video` split cannot fill both val and test from so few videos.

### Resizing and storage

| Setting | Default | Effect |
|---|---|---|
| `--max-height` | `0` (keep) | Footage taller than this is downscaled to this height, keeping its aspect ratio |
| `--align` | `16` | Width and height are rounded down to a multiple of this even number |
| `--format` | `jpg` | Training frames as JPEG (`--jpeg-quality`, default 95, 4:4:4 chroma) or lossless PNG |
| `--workers` | `4` | Segments rendered in parallel processes |

The resize runs in FP32 with `INTER_AREA` (`INTER_CUBIC` if a frame has to be enlarged) and rounds once to `uint8`. When only the alignment changes the size by less than 32 pixels, the frame is center-cropped instead of resampled. In the segment example above, 1280×720 frames were resized to 640×360 and center-cropped to 640×352. Val and test frames are always lossless PNG, so evaluation never scores against JPEG artifacts.

`--max-height` limits the height, also for portrait footage: at `--max-height 720` a 720×1280 phone clip becomes 400×720, too small for ×4 training at the default crop. Keep portrait sources at native resolution or train at a scale they support.

Each segment is written to a temporary directory and renamed when complete, so an interrupted run leaves no partial segment under its final name.

### Contact sheets

`--contact-sheet` writes `preview_<split>.png` for each non-empty split: the middle frame of up to 24 segments in a 4-column grid of 320×180 thumbnails, each labeled with its name, size and frame count. Look at them before training; a wrong tone mapping, a sideways clip or a black segment is obvious at a glance.

### All options

| Option | Default | Meaning |
|---|---|---|
| `-i`, `--input` | required | Video file, frame directory or folder of raw HR footage |
| `-o`, `--out` | required | Dataset directory |
| `--max-height` | `0` | Downscale taller footage to this height; `0` keeps it |
| `--align` | `16` | Round width and height down to a multiple of this even number |
| `--format` | `jpg` | `jpg` or `png` for training frames |
| `--jpeg-quality` | `95` | JPEG quality |
| `--segment-seconds` | `3.0` | Target training segment length |
| `--stride-seconds` | `10.0` | Distance between training segment starts |
| `--min-frames` | `32` | Minimum unique frames per segment |
| `--eval-frames` | `32` | Frames per val or test sequence |
| `--no-deduplicate` | | Keep repeated frames |
| `--no-cut-detect` | | Do not split at cuts |
| `--no-quality-filter` | | Keep dark and blurry segments |
| `--dark-threshold` | `12.0` | Mean luma below which a frame counts as dark |
| `--sharp-min` | `40.0` | Minimum median Laplacian variance |
| `--val-fraction` | `0.10` | Fraction of videos or segments for val |
| `--test-fraction` | `0.05` | Fraction for test; the two fractions must sum to less than 1 |
| `--split-by` | `auto` | `auto`, `video` or `segment` |
| `--guard-seconds` | `10.0` | Guard around held-out sequences in `segment` mode |
| `--seed` | `1` | Seed of the split assignment |
| `--contact-sheet` | | Write `preview_<split>.png` |
| `--workers` | `4` | Parallel rendering processes |
| `--overwrite` | | Delete a non-empty output directory first |
| `--json` | | Print only the `stats` object as JSON |

When no segment survives, `prepare` fails and prints the drop counts. Lower `--min-frames` or `--stride-seconds`, or pass `--no-quality-filter`.

## Prepare a paired LR–HR dataset

If you have real low-resolution footage aligned with high-resolution footage of the same scene (a dual-camera rig, a sensor readout mode, a renderer), train on the pairs directly. Pass the LR footage with `--lr-input`, which selects `--mode paired`:

```text
$ obssplat prepare --lr-input raw_lr -i raw_hr -o paired_dataset
prepared paired_dataset: train=1, val=1, test=1 (dropped={})
```

```text
paired_dataset/
├── manifest.json
├── train/
│   ├── hr/cam1/   000000.jpg … 000074.jpg
│   └── lr/cam1/   000000.jpg … 000074.jpg
├── val/
│   ├── hr/cam3/
│   └── lr/cam3/
└── test/
    ├── hr/cam2/
    └── lr/cam2/
```

Here `raw_hr` holds three 640×360 clips and `raw_lr` the same clips blurred and downscaled to 160×90. Paired preparation works differently from `hr` mode:

| Aspect | Paired mode |
|---|---|
| Matching | LR and HR clips are matched by file stem (videos) or relative directory path (frame directories). Clips without a partner are ignored. |
| Scale | HR width and height must be the same integer multiple of LR width and height for every pair. `--scale` asserts an expected value. |
| Time | Equal frame counts give `every` 1. Otherwise (HR frames − 1) must be an integer multiple of (LR frames − 1), which gives `every`. `--every` asserts an expected value. |
| Size | LR is aligned down to a multiple of `--align` / scale (at least 2) and HR is set to exactly scale × LR, by center crop when the change is small and by resizing otherwise. `--max-height` is not used. Here 160×90 became 160×88 and 640×360 became 640×352. |
| Content | Whole clips are rendered. There is no deduplication, cut detection, segmenting or quality filter, because any of them could break the LR–HR correspondence. |
| Splits | Always by clip, with the same counting rule and `--seed` as `video` splits |
| Formats | As in `hr` mode: training frames as `--format`, val and test as PNG |

Pass the dataset to `finetune --data ./paired_dataset`; the scale and `every` are read from the manifest. See [Paired LR and HR footage](/finetuning/guide#paired-lr-and-hr-footage).

## Verify a dataset

`--verify` runs the same pre-flight validation that `finetune` runs before it starts, and exits with code `1` when it fails:

```text
$ obssplat inspect my_dataset --verify
Path:        my_dataset
Kind:        manifest (8 items, 398 frames)
Resolutions: 1280x720 (6), 720x1280 (2)
FPS range:   23.98 .. 30.00
Recommendations:
  - needs_prepare: False
  - fps_mode: standard
  - suggested_every: 1
  - supported_scales: [2, 4, 6, 8]

Dataset validation: PASS (my_dataset)
  kind: manifest (hr)
  train: 4
  val: 2
  test: 2
  total_clips: 8
```

Pass the settings you will train with. The same dataset is too short for 14-frame windows at `every` 8:

```text
$ obssplat inspect my_dataset --verify --every 8
Path:        my_dataset
Kind:        manifest (8 items, 398 frames)
Resolutions: 1280x720 (6), 720x1280 (2)
FPS range:   23.98 .. 30.00
Too short:   8 (train/drone_hdr_s000_f00000, train/drone_hdr_s001_f00300, train/pulldown_s000_f00000, train/pulldown_s001_f00600, val/street_s000_f00096)
Warnings:
  - 8 clip(s) have fewer than 105 frames required for frames=14, every=8
Recommendations:
  - needs_prepare: False
  - fps_mode: standard
  - suggested_every: 1
  - supported_scales: [2, 4, 6, 8]

Dataset validation: FAIL (my_dataset)
  kind: manifest (hr)
  train: 4
  val: 2
  test: 2
  total_clips: 8
Errors (4):
  - (too_short) [train/drone_hdr_s000_f00000] 90 frames < required 105 (frames=14, every=8)
  - (too_short) [train/drone_hdr_s001_f00300] 60 frames < required 105 (frames=14, every=8)
  - (too_short) [train/pulldown_s000_f00000] 72 frames < required 105 (frames=14, every=8)
  - (too_short) [train/pulldown_s001_f00600] 48 frames < required 105 (frames=14, every=8)
```

The inspection summary counts every split, but only training segments must hold a full window: val and test sequences are upscaled whole, at any length.

For a prepared dataset, validation checks:

| Code | Severity | Check |
|---|---|---|
| `manifest_format` | error | `format` is `obssplat_dataset` and `format_version` is `1` |
| `no_train` | error | The train split has at least one segment |
| `no_val` | warning | The val split has at least one segment |
| `missing_dir`, `empty_dir` | error | Every segment directory exists and contains frames |
| `frame_count` | error | The number of frames matches the manifest |
| `corrupt_frame` | error | The first, middle and last frames decode |
| `inconsistent_size`, `size_mismatch` | error | Those frames have one size, the size in the manifest |
| `paired_scale` | error | Paired: HR size is exactly `scale` × LR size |
| `too_short`, `too_small` | error | Training segments meet the [size and length requirements](#size-and-length-requirements) |
| `split_leakage` | error | No segment name appears in two splits |
| `source_overlap` | warning | Unless split by segment: no source video has segments in train and in val or test |

A raw folder can be verified too. It fails on clips that are too short or too small and warns about HDR and VFR videos. With `--lr-path`, raw LR and HR folders are matched by name and checked for an integer scale.

`finetune` runs this validation automatically for HR datasets, without decoding the middle and last frames; `--no-validate-data` skips it.

## Manifest schema

`manifest.json` is version 1 of the `obssplat_dataset` format. Paths are relative to the directory that holds the manifest.

| Field | Mode | Type | Meaning |
|---|---|---|---|
| `format` | both | string | Always `"obssplat_dataset"` |
| `format_version` | both | int | Always `1` |
| `mode` | both | string | `"hr"` or `"paired"` |
| `split_by` | hr | string | `"video"` or `"segment"`, the mode actually used |
| `guard_seconds` | hr | float | The guard used; `0.0` for `video` splits |
| `scale` | paired | int | HR / LR spatial factor |
| `every` | paired | int | HR / LR temporal step |
| `created_utc` | both | string | Creation time, `YYYY-MM-DDTHH:MM:SSZ` |
| `align` | both | int | `--align` value |
| `stats` | both | object | `train_segments`, `val_segments`, `test_segments`, `dropped` (count per reason), and in `hr` mode `seconds` (run time) |
| `config` | hr | object | Every `PrepareConfig` setting except the input and output paths |
| `splits` | both | object | `train`, `val` and `test`, each a list of segment entries |

Segment entries:

| Field | Mode | Type | Meaning |
|---|---|---|---|
| `name` | both | string | Segment or clip name, unique across splits |
| `path` | hr | string | Frame directory, for example `train/pulldown_s000_f00000` |
| `hr_path`, `lr_path` | paired | string | HR and LR frame directories, for example `train/hr/cam1` |
| `frames` | both | int | Number of (HR) frames |
| `height`, `width` | both | int | (HR) frame size in pixels |
| `lr_frames`, `lr_height`, `lr_width` | paired | int | LR frame count and size |
| `fps` | both | float | Effective frame rate after deduplication, 3 decimals; in paired mode the HR frame rate |
| `fps_class` | both | string | `hfr` (90 fps or more), `hi` (45 to 90 fps) or `lo` (below 45 fps) |
| `format` | both | string | `jpg` or `png` |
| `source_video` | both | string | Source path relative to the input folder; in paired mode the clip name |

`dropped` reasons are `blended_fps`, `too_short`, `dark`, `blurry` and `guard_margin`. `finetune` reads the `train` split for training and the `val` split for validation, and uses `fps_class` when `--fps-mode` is `auto`; `evaluate` reads the split given by `--split`.

The first segment of the HR example, and of the paired example:

```json
{
  "name": "drone_hdr_s000_f00000",
  "path": "train/drone_hdr_s000_f00000",
  "frames": 90,
  "height": 720,
  "width": 1280,
  "fps": 30.0,
  "fps_class": "lo",
  "format": "jpg",
  "source_video": "drone_hdr.mp4"
}
```

```json
{
  "name": "cam1",
  "lr_path": "train/lr/cam1",
  "lr_frames": 75,
  "lr_height": 88,
  "lr_width": 160,
  "hr_path": "train/hr/cam1",
  "frames": 75,
  "height": 352,
  "width": 640,
  "fps": 25.0,
  "fps_class": "lo",
  "format": "jpg",
  "source_video": "cam1"
}
```

## From Python

The same steps are available as functions. `PrepareConfig` also exposes the thresholds that have no command-line flag: `dup_rel` (0.25), `dup_floor` (0.03), `rep_max` (0.35), `cut_min` (18.0), `cut_k` (6.0), `cut_margin` (3) and `dark_max_frac` (0.20).

```python
from pathlib import Path

from obssplat import PrepareConfig, prepare_dataset, validate_dataset

if __name__ == "__main__":
    cfg = PrepareConfig(
        input_path=Path("raw_videos"),
        out_dir=Path("my_dataset"),
        max_height=720,
        contact_sheet=True,
    )
    manifest = prepare_dataset(cfg)
    report = validate_dataset("my_dataset", scales=(4,), frames=14)
    print(report.ok, report.summary)
```

```text
prepared my_dataset: train=4, val=2, test=2 (dropped={})
True {'kind': 'manifest (hr)', 'train': 4, 'val': 2, 'test': 2, 'total_clips': 8}
```

The `if __name__ == "__main__":` guard is required in a script: with more than one worker, rendering starts `forkserver` processes, which re-import the main module. [Data and Fine-Tuning](/reference/python/data-and-finetuning) documents every function and field.

Next: [Fine-Tuning Guide](/finetuning/guide).
