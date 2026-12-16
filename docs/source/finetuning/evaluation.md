# Evaluation

`obssplat evaluate` scores a model against ground truth on your own data, next to bicubic upscaling and, optionally, a baseline model on exactly the same input. Use it to confirm that a fine-tuned model or a LoRA adapter improves on the released weights where it should, and that it does not lose quality elsewhere.

## Run an evaluation

This compares the adapter trained on [LoRA Adapters](/finetuning/lora) with the released weights, on the val split of the dataset from [Data Preparation](/finetuning/data-preparation):

```text
$ obssplat evaluate -w obssplat.safetensors --lora runs/lora_smoke/best.lora.safetensors \
    --compare obssplat.safetensors --data my_dataset --split val \
    --lpips --save-visuals eval_visuals -o eval_report.json
ObsSplat Evaluation (2 clips, 64 frames, x4 spatial / x1 temporal, profile=clean)
Method          PSNR-Y (dB)     SSIM-Y        tOF
--------------------------------------------------
Bicubic              32.148    0.96328    0.61157
Baseline             36.348    0.97666    1.18512
Model                36.351    0.97668    1.02164
Delta vs Bicubic:  PSNR-Y +4.202 dB, SSIM-Y +0.01340
Delta vs Baseline: PSNR-Y +0.003 dB, SSIM-Y +0.00002, tOF -0.16348
```

Deprecation warnings that torchvision prints on stderr when the LPIPS network loads are omitted. The clips are synthetic test patterns and the adapter was trained for six steps, so these numbers only show the format of the report.

| Option | Default | Meaning |
|---|---|---|
| `-w`, `--weights` | required | Weights to evaluate: the Model row |
| `--lora` | none | `PATH` or `PATH:SCALE`, repeatable: adapters merged onto `--weights` |
| `--lora-scale` | `1.0` | Scale of adapters given without `:SCALE` |
| `--compare` | none | Baseline weights, loaded without adapters: the Baseline row |
| `--data` | required | Prepared dataset, raw HR folder, or a single video |
| `--lr-data` | none | LR folder paired with `--data` |
| `--split` | `val` | Split of a prepared dataset |
| `-s`, `--scale` | `4` | Spatial scale: 2, 4, 6 or 8 |
| `-t`, `--time-scale` | `1` | Temporal factor |
| `--degrade` | `clean` | How the LR input is made: `clean`, `camera` or `h264` |
| `--exposure` | unknown | Exposure in (0, 1], passed to both models for every frame |
| `--max-clips` | all | Evaluate the first N clips |
| `--max-frames` | all | Read at most N frames per clip |
| `--lpips` | off | Also compute LPIPS (`obs-splat[eval]`) |
| `--save-visuals` | none | Directory for comparison PNGs |
| `-o`, `--out` | none | Write the JSON report to this file |
| `--json` | off | Print the JSON report instead of the table |
| `--device` | `cuda` | Device for every model and for LPIPS |

## What is compared

| Row | Output |
|---|---|
| Model | `--weights`, with every `--lora` adapter merged in |
| Baseline | `--compare`, without adapters; only with `--compare` |
| Bicubic | The same LR input upscaled with OpenCV's bicubic interpolation; for `--time-scale` above 1, the frames between two inputs are linear blends of the two upscaled inputs |

To evaluate an adapter, pass the base weights to both `-w` and `--compare` and the adapter with `--lora`, as above. To evaluate a full fine-tune, pass its weights to `-w` and the released weights to `--compare`:

```bash
obssplat evaluate -w ./runs/my_domain/best.safetensors --compare obssplat.safetensors \
  --data ./my_dataset --split test
```

## Input and ground truth

For a prepared HR dataset, the clips are the segments of `--split`. For a raw folder or a single video, every clip found is used and `--split` is ignored. Clips are taken in name order, the first `--max-clips` of them, and at most `--max-frames` frames of each.

For each clip, the ground truth is its HR frames, shortened to (n − 1) · `time_scale` + 1 frames for a whole number n of input frames, and cropped from the top-left corner to a multiple of `--scale`. The LR input is every `time_scale`-th ground-truth frame, made by `--degrade`:

| `--degrade` | LR input |
|---|---|
| `clean` | MATLAB-compatible antialiased bicubic downscaling, rounded to `uint8` after each axis |
| `camera` | Gaussian blur with σ = 1.2 in linear light, area downscaling, then the camera simulation of fine-tuning at medium severity with an exposure of 0.5 ([Camera simulation](/finetuning/guide#camera-simulation)), seeded per clip |
| `h264` | `clean`, then an H.264 round trip at CRF 28, keyframe interval 30, no B-frames, preset `medium`. Needs FFmpeg with `libx264`. |

The same LR input goes to every row, so the comparison isolates the weights. Each clip is upscaled in one call to [`obssplat.upscale`](/reference/python/inference), the inference path of `obssplat upscale`. With `--time-scale` above 1, every ground-truth frame is scored, both the input instants and the frames in between. A clip with fewer than `time_scale` + 1 frames is skipped.

With a paired dataset (a paired `manifest.json`, or `--lr-data`), the LR frames come from the data, and the scale and time scale are those of the pairs; `--scale`, `--time-scale` and `--degrade` are not used, and the report's profile is `paired`. `--max-frames` then counts LR frames.

## Metrics

The metric functions are those of [`obssplat/eval/metrics.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/eval/metrics.py), the definitions used on [Protocol Results](/performance/protocol-results). All take `uint8` RGB frames.

| Metric | Better | Definition |
|---|---|---|
| PSNR-Y | higher | PSNR of the BT.601 luma $Y = (65.481 R + 128.553 G + 24.966 B + 16) / 255$, with R, G, B in [0, 1], computed in FP32 with a peak of 1 and no border crop. Identical frames give infinity. |
| SSIM-Y | higher | SSIM of Y scaled to [0, 255] in FP64, with an 11×11 Gaussian window of σ = 1.5, $C_1 = (0.01 \cdot 255)^2$ and $C_2 = (0.03 \cdot 255)^2$, averaged over the valid region: the SSIM map without its 5-pixel border |
| tOF | lower | For each pair of consecutive frames, Farnebäck optical flow (pyramid scale 0.5, 3 levels, window 15, 3 iterations, polynomial size 5, σ 1.2) is computed on the ground truth and on the output; tOF is the mean end-point distance between the two flow fields. The grayscale frames are read back from a lossless PNG with OpenCV, as in V3's code. |
| LPIPS | lower | AlexNet LPIPS with the weights of the `lpips` package, on the full RGB frame scaled to [−1, 1]. Only with `--lpips`; reported in the JSON, not in the table. |

PSNR-Y and SSIM-Y measure fidelity to the ground truth, frame by frame. tOF measures temporal behavior: whether motion in the output matches motion in the ground truth, which exposes flicker and wobble that single-frame metrics miss. LPIPS measures perceptual distance and rewards plausible texture where PSNR rewards conservative averages.

### Aggregation

Each clip's score is the mean over its frames, and its tOF the mean over its consecutive frame pairs. The summary is the unweighted mean of the clip scores, rounded to 5 decimals, so every clip counts equally whatever its length. Deltas are differences of these means.

Validation during fine-tuning differs in three ways: it averages PSNR-Y over all frames rather than per clip, it runs the model with its training-time kernels, and it applies a LoRA adapter as a separate branch rather than merged. Its value can therefore differ slightly from `evaluate` on the same clips: 36.3515 dB at step 6 of the LoRA run, against 36.35075 dB above, where both clips have 32 frames. The numbers on [Protocol Results](/performance/protocol-results) use the same metric functions but different windows, frame subsets and pooling, so they are not comparable with `evaluate` output.

## Outputs

| Output | Content |
|---|---|
| stdout | The table, or the JSON report with `--json` |
| `-o FILE` | The JSON report, in addition to stdout |
| `--save-visuals DIR` | One PNG per clip |

The JSON report:

| Field | Meaning |
|---|---|
| `weights`, `lora`, `lora_scale` | The evaluated weights, the list of adapters, and the default adapter scale (`null` without adapters) |
| `compare_weights` | Baseline weights, or `null` |
| `data`, `split` | Dataset path and split |
| `scale`, `time_scale` | Scales actually used |
| `degrade` | `clean`, `camera`, `h264`, or `paired` |
| `clips_evaluated`, `total_frames` | Clips and ground-truth frames scored |
| `seconds` | Wall-clock time, including model loading |
| `summary` | `model`, `bicubic` and, with `--compare`, `baseline`: each with `psnr_y`, `ssim_y`, `tof` and with `--lpips` `lpips`. `delta_vs_bicubic` (PSNR-Y, SSIM-Y) and, with `--compare`, `delta_vs_baseline` (PSNR-Y, SSIM-Y, tOF). |
| `clips` | One entry per clip with `clip`, `frames` and the same scores and deltas |

The summary of the run above:

```json
"summary": {
  "model": {
    "psnr_y": 36.35075,
    "ssim_y": 0.97668,
    "tof": 1.02164,
    "lpips": 0.03885
  },
  "bicubic": {
    "psnr_y": 32.14831,
    "ssim_y": 0.96328,
    "tof": 0.61157,
    "lpips": 0.07469
  },
  "baseline": {
    "psnr_y": 36.34795,
    "ssim_y": 0.97666,
    "tof": 1.18512,
    "lpips": 0.03887
  },
  "delta_vs_baseline": {
    "psnr_y": 0.0028,
    "ssim_y": 2e-05,
    "tof": -0.16348
  },
  "delta_vs_bicubic": {
    "psnr_y": 4.2024,
    "ssim_y": 0.0134
  }
}
```

Each visual shows the middle ground-truth frame of a clip at full output resolution, as panels from left to right: Bicubic, Baseline (with `--compare`), Model and GT, each under its label. The files are named `<clip>_f<frame>.png`; the run above wrote `street_s000_f00096_f0016.png` and `street_s001_f00219_f0016.png`.

## From Python

`evaluate_weights` returns the JSON report as a dictionary, and `format_eval_report` renders the table. This evaluates ×4 in space and ×2 in time on the first test clip, limited to 17 frames:

```python
from obssplat import evaluate_weights
from obssplat.eval import format_eval_report

report = evaluate_weights(
    "obssplat.safetensors",
    "my_dataset",
    split="test",
    scale=4,
    time_scale=2,
    max_clips=1,
    max_frames=17,
)
print(format_eval_report(report))
print(report["clips"][0]["clip"], report["clips"][0]["frames"])
```

```text
ObsSplat Evaluation (1 clips, 17 frames, x4 spatial / x2 temporal, profile=clean)
Method          PSNR-Y (dB)     SSIM-Y        tOF
--------------------------------------------------
Bicubic              31.372    0.97288    0.21201
Model                38.187    0.98895    0.21564
Delta vs Bicubic:  PSNR-Y +6.815 dB, SSIM-Y +0.01607
phone_s000_f00096 17
```

The keyword arguments mirror the command-line options (`lora`, `lora_scale`, `compare_weights`, `degrade`, `lr_data`, `exposure`, `compute_lpips`, `save_visuals`, …), plus `seed` (default 1), the base of the per-clip seeds of the `camera` profile. `obssplat.eval` also exports the metric functions `psnr_y`, `ssim_y`, `tof`, `psnr_rgb`, `ssim_rgb`, `rgb_to_y` and `LPIPSMetric`. See [Evaluation and Utilities](/reference/python/evaluation-and-utilities).

## Reading results and avoiding regressions

- Report final numbers on the test split. `best.safetensors` was selected on the val split, so its val score is optimistic.
- Always evaluate with `--compare` against the weights you started from. The bicubic row only confirms that the pipeline works; the delta against the baseline is what fine-tuning changed.
- Evaluate the input you care about. Training validation uses clean downscaling. If your footage is compressed or noisy, use `--degrade h264` or `--degrade camera`, or better, a paired dataset of real LR footage.
- Check footage outside your domain if the model will see it. Prepare a second dataset from other material and compare the base and the fine-tuned model on it. A drop there means the model forgot something; use LoRA, a lower learning rate, fewer steps or `--freeze`, or apply the adapter at a lower scale.
- Read the per-clip entries in the JSON. An average gain can hide a clip that got worse.
- Choose the adapter strength by measurement: evaluate `--lora adapter.lora.safetensors:0.5`, `:0.75` and `:1.0` against the same baseline.
- Weigh the metrics together. A run with `--loss-lpips` is expected to trade some PSNR-Y for LPIPS. A gain in PSNR-Y together with a worse tOF means better single frames whose motion matches the ground truth less well; watch the output as video before deciding.
- Use enough clips. With a handful of clips the averages move with every clip added; evaluate on all held-out clips before comparing small differences.
- Look at the visuals. A metric gain from smoother output and a gain from recovered detail look the same in a table, not in a picture.

Next: [Python API: Evaluation and Utilities](/reference/python/evaluation-and-utilities).
