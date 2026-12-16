# Fine-Tuning Guide

`obssplat finetune` adapts the released weights to your footage. It starts from an ObsSplat v1 `obssplat.safetensors` file and exports EMA weights in the same format, so the result loads with `obssplat upscale -w` and `obssplat.load_model()` without conversion. It runs on one GPU from 8 GB upward, or on several GPUs with `torchrun`, and it can train the full model or a LoRA adapter of a few megabytes.

This page explains what happens during a run and which settings matter. Every option is listed in the [CLI reference](/reference/cli#finetune).

## A first run

Prepare a dataset first ([Data Preparation](/finetuning/data-preparation)). This run uses the dataset from that page with settings reduced so that it finishes in seconds:

```text
$ obssplat finetune -w obssplat.safetensors --data my_dataset -o runs/smoke \
    --preset 8gb --batch 2 --frames 6 --steps 6 --warmup 2 \
    --log-every 2 --val-every 3 --save-every 3 --workers 2
step 2/6: loss=0.04856, lr=3.00e-05, |g|=0.825, 1.74s (+1.49s data), 1.77 GiB, ETA 0.2m
valid @ 3: NEW BEST PSNR-Y 36.351 dB -> best.safetensors
step 4/6: loss=0.06126, lr=2.28e-05, |g|=0.948, 0.86s (+0.00s data), 11.36 GiB, ETA 0.0m
step 6/6: loss=0.07002, lr=1.00e-06, |g|=0.683, 0.89s (+0.00s data), 1.73 GiB, ETA 0.0m
valid @ 6: PSNR-Y 36.350 dB (64 frames, 4.9s)
{
  "status": "finished",
  "step": 6,
  "out_dir": "runs/smoke",
  "final_weights": "runs/smoke/final.safetensors",
  "best_weights": "runs/smoke/best.safetensors",
  "best_psnr_y": 36.35100887962852,
  "elapsed_s": 9.951
}
```

Log lines go to stderr and the JSON summary to stdout. Each `step` line averages the steps since the previous line:

| Field | Meaning |
|---|---|
| `loss` | Mean training loss |
| `lr` | Learning rate of the last step |
| `\|g\|` | Mean gradient norm, before clipping |
| `1.74s (+1.49s data)` | Mean compute time per step, and time spent waiting for the data loader |
| `1.77 GiB` | Peak allocated GPU memory since the previous line. It includes validation when validation ran in between, which is why the line after step 3 shows 11.36 GiB. |
| `ETA` | Remaining steps × current time per step |

A real run keeps the defaults: 5,000 steps, a batch of 8 clips, 14 frames per clip and the memory preset chosen from the GPU.

## Fine-tuning modes

| Mode | Data | Typical command |
|---|---|---|
| Domain adaptation | HR footage of your domain; LR is synthesized on the fly | `--data ./my_dataset` |
| Paired | Real LR footage aligned with HR footage | `--data ./paired_dataset`, or `--lr-data` and `--hr-data` |
| Selective freezing | Either of the above, with some modules fixed | `--freeze encoder` |
| LoRA | Either of the above; trains a small adapter, all weights fixed | `--lora` |

### Domain adaptation from HR footage

This is the default and the most common mode. You supply clean or high-quality footage of the target domain (security cameras, dashcams, drones, handheld footage, games), and every training sample synthesizes its own LR input from it with the [degradation pipeline](#degradation-pipeline): exposure blur, optics, sensor noise, the camera's image processing and a real video codec.

```bash
obssplat finetune \
  --weights obssplat.safetensors \
  --data ./my_dataset \
  --out ./runs/my_domain \
  --scales 4 \
  --every 1 \
  --degrade real \
  --steps 5000 \
  --lr 3e-5 \
  --preset auto
```

`--data` takes a prepared dataset (its directory or `manifest.json`). It also accepts a folder of raw HR videos or frame directories, which are then read directly with OpenCV, without the tone mapping, deduplication, cut splitting and quality filter of `prepare`, and without a val split. Validation uses the dataset's `val` split, or `--val-data` when given.

### Paired LR and HR footage

When you have real LR footage aligned with HR footage of the same scene, train on the pairs. No degradation is synthesized; the model learns your exact LR-to-HR mapping.

```bash
# A dataset prepared with obssplat prepare --lr-input
obssplat finetune -w obssplat.safetensors --data ./paired_dataset -o ./runs/paired --steps 3000

# Or two directories of matching clips
obssplat finetune -w obssplat.safetensors \
  --lr-data ./train_lr --hr-data ./train_hr \
  --val-lr-data ./val_lr --val-data ./val_hr \
  -o ./runs/paired_camera --steps 3000
```

- The scale and the temporal step come from the data: HR size must be an integer multiple of LR size, and HR frame count must equal the LR count (`every` 1) or (LR frames − 1) × `every` + 1. `--scales` and `--every` are not used.
- Clips are matched by name; videos with different extensions are matched by stem.
- Each clip needs at least `--frames` LR frames and an LR size of at least `crop` + 2 · `margin`.
- Without a val split or `--val-data` / `--val-lr-data`, no validation runs and no `best` weights are written.
- If the LR exposure is known, the TOML key `paired_exposure` (a fraction of the frame interval in (0, 1]) passes it to the model for every frame; otherwise it is unknown.
- The pre-flight dataset validation applies to HR datasets only.

### Selective freezing

`--freeze` keeps modules fixed while the rest trains. With a small dataset, fewer moving parameters mean less forgetting of what the released weights do well.

```bash
obssplat finetune -w obssplat.safetensors --data ./my_dataset -o ./runs/decoder_adapt \
  --freeze encoder --steps 2000 --lr 5e-5
```

| Alias | Parameters | Module |
|---|---:|---|
| `encoder` | 10,421,728 | RVRT feature encoder with implicit alignment |
| `decoder` | 4,275,440 | Residual decoder |
| `motion` | 173,605 | Motion head: trajectory, visibility and importance maps per input pixel |
| `payload` | 37,968 | Learned payload splatted with the observed colors |
| `fusion` | 26,897 | Set fusion of the splatted sources |
| `scale_head` | 16,963 | Learned head for ×6 and ×8 |
| `visibility` | 2 | Visibility weighting |

The remaining 5,257,536 parameters are RAFT's. The alias `spline` is also accepted, but the trajectory spline of the released model has no parameters. Any other value is used as a parameter-name prefix, and a list that matches no parameter is an error. The modules are locked at step 0 and stay locked for the whole run, or until `--freeze-until N`, when the log prints `step N: frozen modules unfrozen`. With the encoder frozen, neither its inputs nor its parameters need gradients, so it runs without recording a backward graph, which saves its activation memory and backward time.

RAFT optical flow is handled separately and is not affected by `--freeze`. It is frozen by default, and its BatchNorm statistics always stay fixed. `--unfreeze-flow-at N` starts training it at step N with 0.1 × the learning rate (`flow_lr_scale` in a config file). From then on the flow is computed with gradients on the LR crop itself instead of on the crop's context ([Training samples](#training-samples)).

With `--lora`, the base weights are already fixed; `--freeze` then fixes the adapters inside the named modules, and `--unfreeze-flow-at` has no effect.

### LoRA adapters

`--lora` trains low-rank adapters on selected layers and keeps every base weight fixed. The output is a `.lora.safetensors` file of a few megabytes that is merged into the base weights when it is loaded, so inference runs at the same speed. See [LoRA Adapters](/finetuning/lora).

## Training samples

Each optimizer step draws `--batch` clips. All clips of a step share one spatial scale and one temporal step: the scale is drawn with equal probability from `--scales`, and `every` with equal probability from `--every`. A clip is built as follows:

1. A window is drawn uniformly from all valid window positions in all training clips, so long clips are sampled more often than short ones.
2. The window holds `--frames` LR keyframes, `every` HR frames apart: (`frames` − 1) · `every` + 1 HR frames.
3. An LR crop of `crop` pixels is placed at random, with `margin` pixels of context around it, and the clip is flipped horizontally, flipped vertically and reversed in time, each with probability 0.5.
4. The LR context is synthesized from the HR frames ([Degradation pipeline](#degradation-pipeline)), or read from the LR footage in paired mode.
5. RAFT computes the optical flow on the whole context without gradients, and the flow is cropped to the crop. The context lets the flow see motion that enters the crop from outside.
6. The model renders the targets and is compared with the HR crop at those instants.

The targets of a clip are its keyframes (τ = 0 in each interval, and τ = 1 at the end of the last one). With `every` greater than 1, each interval also gets min(`taus_per_interval`, `every` − 1) intermediate HR frames, one from each of that many contiguous groups of offsets placed symmetrically about the middle of the interval. With the default `taus_per_interval` of 3 and `every` 8, the groups are offsets {1, 2}, {3, 4, 5} and {6, 7}. A clip therefore has `frames` + (`frames` − 1) · min(3, `every` − 1) targets: 14 at `every` 1 and 53 at `every` 4 or more with 14 frames.

| Setting | Default | Meaning |
|---|---|---|
| `--scales` | `4` | Spatial scales, from `2,4,6,8` |
| `--frames` | `14` | LR frames per clip |
| `--every` | `1` | HR frames between LR keyframes; several values are sampled per step |
| `--crop` | 64 at ×2 and ×4, 40 at ×6, 32 at ×8; 48 with `--preset 8gb` | LR crop size, a multiple of 8 |
| `--margin` | 32 at ×2, ×4 and ×6, 24 at ×8 | LR context around the crop |
| `--fps-mode` | `auto` | Exposure synthesis, see [Exposure and frame rate](#exposure-and-frame-rate) |
| `taus_per_interval` | `3` | Config file only: intermediate targets per interval |

`every` 1 trains spatial super-resolution only. Interpolation (`every` > 1) needs footage whose frame rate is high enough that the skipped frames are real: the HFR recipe below uses `every` 4 and 8 on 120 to 240 fps footage.

Every sample is a pure function of the seed and its global index. The number of data-loader workers and of GPUs does not change which clips a step sees, and a resumed run continues the exact sequence.

## Degradation pipeline

In domain adaptation, each clip's LR context is synthesized from its HR frames. A clip takes one of three paths:

| Path | Share with `real` | LR synthesis |
|---|---:|---|
| clean | `clean` = 0.30 | Each keyframe downscaled with the MATLAB-compatible antialiased bicubic kernel, rounded to `uint8` after each axis |
| exposure | `exposure` = 0.20 | On high-frame-rate clips, the linear-light average of several HR frames around each keyframe, then the same downscaling; on other clips the same as clean |
| camera | 1 − `clean` − `exposure` = 0.50 | Exposure average in linear light, optical blur, downscaling with a random kernel, then a simulated camera sensor and image processor |

A video codec round trip may follow any path ([Codec simulation](#codec-simulation)). Everything is a pure function of a seeded random generator, so batches are reproducible across workers and restarts.

### Presets

`--degrade` selects a preset; a `[degrade]` table in a config file can start from a preset and change any field.

| Preset | clean / exposure / camera | Camera severity mild / medium / severe | Night | Exposure factor | Codec | Codec on clean |
|---|---|---|---:|---|---|---:|
| `real` (default) | 0.30 / 0.20 / 0.50 | 0.35 / 0.45 / 0.20 | 0.15 | 0.5–1.2 | on | 0 |
| `mild` | 0.45 / 0.20 / 0.35 | 0.70 / 0.25 / 0.05 | 0.05 | 0.7–1.15 | on | 0 |
| `heavy` | 0.10 / 0.15 / 0.75 | 0.15 / 0.40 / 0.45 | 0.25 | 0.5–1.2 | on | 0.30 |
| `camera` | as `real` | as `real` | 0.15 | 0.5–1.2 | off | 0 |
| `clean` | 1.0 / 0 / 0 | (unused) | 0 | 1.0 | off | 0 |

Pick the preset that resembles your target footage: `mild` for good cameras and light compression, `heavy` for security, night or heavily compressed video, `clean` to fine-tune on bicubic downscaling only.

The Codec column is the value a preset has in a config file. On the command line, codec simulation is on for every preset unless you pass `--no-codec`; for camera simulation without a codec, use `--degrade camera --no-codec`. With `--config`, `--no-codec` takes effect only together with `--degrade`.

### Camera simulation

The camera path works in linear light on the HR context frames. One severity tier (mild, medium or severe) is drawn per clip, and each tiered parameter is drawn from the corresponding third of its range.

| Stage | Parameter | Distribution |
|---|---|---|
| Optics | Gaussian blur σ, in HR pixels | Uniform in 0.20–1.13 (mild), 1.13–2.06 (medium), 2.06–2.99 (severe) |
| Downscaling | Interpolation | Area 0.50, bicubic 0.20, bilinear 0.15, Lanczos 0.15 |
| White balance | Red and blue gains | Uniform in 1.9–2.4 and 1.5–1.9; the noise is added before the gains are reapplied |
| Sensor | Bayer pattern | RGGB mosaic, bilinear demosaic |
| Shot noise | Variance per unit signal | Log-uniform over the tier's third of 1e-4–3e-3, divided by the exposure, clipped to 1e-4–2.4e-2 |
| Read noise | Variance | exp(N(2.18 · ln(shot) + 1.2, 0.26)), so it grows with the shot noise |
| Row noise | Banding σ | Severe only, 30% of clips: uniform in 0.0005–0.003 |
| ADC | Quantization | Severe only, 30% of clips: 10 or 12 bits |
| Night | Mode | Probability `night`: the longest exposure, and grayscale (infrared mode) in half of the night clips |
| Noise reduction | Recursive temporal filter | 25% of clips: strength 0.3–0.8, motion threshold 0.02–0.06 |
| Sharpening | Unsharp mask | 60% of clips: amount 0.3–1.5, radius 0.5–1.5 |

The `noise` field (default 1.0) is the probability that a camera clip receives sensor noise at all. Shot noise is divided by the exposure because a shorter shutter collects less light, so short exposures are noisier.

### Codec simulation

A codec round trip uses real FFmpeg encoders, so the model sees genuine block, ringing and motion-compensation artifacts:

- Camera clips are encoded at the severity tier of their camera simulation. Clean and exposure clips are encoded with probability `codec_on_clean`, at medium severity. When `codec_tiers` is set, the codec tier is drawn from it instead. 10% of the selected clips then skip the codec.
- The codec is H.264 (`libx264`) with weight 0.6, H.265 (`libx265`) 0.3 or AV1 (`libsvtav1`) 0.1, among the encoders FFmpeg has. AV1 is not used when the LR context is smaller than 64 pixels.
- The quality factor is drawn from the tier's third of CRF 18–35 (H.264), 22–38 (H.265) or 31–55 (AV1).
- The keyframe interval is one of 15, 30, 32, 60, 120 or 400 frames; there are no B-frames in 70% of clips and 2 otherwise; the preset is `slow`, `medium`, `fast`, `faster` or `superfast` with probabilities 0.10, 0.50, 0.25, 0.12, 0.03 (AV1 presets 6, 8, 10, 12, 12).
- Up to 63 copies of the first frame are encoded before the clip and discarded after decoding, so the clip does not always start on a keyframe.
- Encoding is 4:2:0 BT.709 limited range, single-threaded and without scene-cut detection, which keeps it deterministic.

If FFmpeg has none of the three encoders, the codec step is skipped without a warning. `obssplat info` lists the encoders it found.

### Exposure and frame rate

On footage at 90 fps or more, averaging several consecutive HR frames in linear light reproduces the motion blur of a longer shutter. On 24 to 60 fps footage the same average produces ghosting, because consecutive frames are too far apart. `--fps-mode` controls when exposures longer than one frame are synthesized:

| `--fps-mode` | Exposure synthesis |
|---|---|
| `auto` | On clips whose `fps_class` in the manifest is `hfr` (90 fps or more). Raw videos are classified by their frame rate; frame directories count as 30 fps. |
| `standard` | Never |
| `hfr` | On every clip |

Exposure lengths are odd numbers of HR frames shorter than `every`: only 1 when `every` is 1 or 2, and 1, 3, 5 or 7 at `every` 8. On a clip without exposure synthesis every exposure is one frame, and the model is told that the exposure is unknown. On a clip with exposure synthesis, the model is told the exposure as a fraction of the frame interval, multiplied by a random factor from `exposure_factor` (0.5–1.2 in `real`) so that it learns to tolerate inexact metadata; in 25% of clips (`unknown`) it is told nothing. In exposure and camera clips, the exposure can also change every 5 or 7 frames (`variable_exposure`, 0.30), as an auto-exposure camera does.

Keep `auto` with a prepared dataset, and do not use `hfr` on 24 to 60 fps footage.

### Configuration fields

A `[degrade]` table sets these fields; the defaults are those of `real`:

| Field | Default | Meaning |
|---|---|---|
| `preset` | `"real"` | Preset to start from; the other fields override it |
| `clean` | `0.30` | Share of clean clips |
| `exposure` | `0.20` | Share of exposure clips; `clean` + `exposure` must not exceed 1 |
| `tiers` | `{mild = 0.35, medium = 0.45, severe = 0.20}` | Camera severity distribution; must sum to 1 |
| `variable_exposure` | `0.30` | Probability of a changing exposure in an exposure or camera clip |
| `night` | `0.15` | Probability of night mode in a camera clip |
| `unknown` | `0.25` | Probability that a known exposure is withheld from the model |
| `exposure_factor` | `[0.5, 1.2]` | Range of the factor applied to the exposure the model is told |
| `codec` | `true` | Enable codec simulation |
| `codec_on_clean` | `0.0` | Probability of a codec round trip on clean and exposure clips |
| `codec_tiers` | none | Codec severity distribution; when unset, the camera tier is used |
| `noise` | `1.0` | Probability of sensor noise in a camera clip |

```toml
[degrade]
preset = "mild"
night = 0.0
codec_tiers = { mild = 0.5, medium = 0.5, severe = 0.0 }
```

## Loss

The loss is computed in IEEE FP32, outside autocast, on the rendered targets $\hat y$ and the ground truth $y$ in [0, 1]:

$$
\mathcal{L} = w_c \cdot \frac{1}{N}\sum_i \sqrt{(\hat y_i - y_i)^2 + 10^{-6}} \;+\; w_m \cdot \frac{1}{N}\sum_i (\hat y_i - y_i)^2 \;+\; w_p \cdot \mathrm{LPIPS}(\hat y, y)
$$

| Term | Weight | Default | Notes |
|---|---|---:|---|
| Charbonnier | `loss_charbonnier` (config file) | 1.0 | On CUDA a fused Triton kernel reads the `uint8` targets directly (`loss_impl = "auto"`); `"aten"` uses plain PyTorch |
| MSE | `--loss-mse` | 10.0 | |
| LPIPS | `--loss-lpips` | 0.0 | `--lpips-net alex` (default) or `vgg`. Needs `lpips` (`obs-splat[eval]`). |

The defaults optimize fidelity. A perceptual term trades some PSNR for sharper perceived texture, which can be the right choice for archival or creative restoration:

```bash
obssplat finetune -w obssplat.safetensors --data ./my_dataset -o ./runs/textured \
  --loss-lpips 0.05 --lpips-net alex
```

The LPIPS network runs frozen in FP32 on frames scaled to [−1, 1], 16 frames at a time, and is never saved into the exported weights. The log then also shows `lpips=`.

## Optimizer, schedule and EMA

| Setting | Default | Notes |
|---|---|---|
| Optimizer | AdamW | Fused on CUDA. Two parameter groups: the model, and RAFT at `flow_lr_scale` (0.1) × the learning rate. |
| `--lr` | `3e-5`; `1e-4` with `--lora` | Peak learning rate |
| `betas` | `[0.9, 0.99]` | Config file only |
| `weight_decay` | `0.0` | Config file only |
| `grad_clip` | `1.0` | Global gradient-norm clipping; config file only |
| `--warmup` | `500` | Linear warm-up steps; must be below `--steps` |
| `--lr-min` | `1e-6` | Learning rate at the last step |
| `--ema-decay` | `0.999` | Decay of the exponential moving average |
| `max_bad_steps` | `5` | Consecutive non-finite steps before the run stops; config file only |

The learning rate rises linearly to `lr` over the warm-up, $\eta(s) = \eta \cdot (s + 1) / W$, then follows a cosine to `lr_min` at the last step $S - 1$:

$$
\eta(s) = \eta_{\min} + \tfrac{1}{2}(\eta - \eta_{\min})\left(1 + \cos\left(\pi \, \frac{s - W}{S - 1 - W}\right)\right)
$$

After each successful step, the EMA moves toward the current weights: $\theta_{\text{ema}} \leftarrow \theta_{\text{ema}} + (1 - d)(\theta - \theta_{\text{ema}})$. Every exported file holds EMA weights. The EMA starts at the base weights, which still make up $d^N$ of it after $N$ steps:

| Steps | 500 | 1,000 | 3,000 | 5,000 |
|---|---:|---:|---:|---:|
| Base share at $d = 0.999$ | 0.61 | 0.37 | 0.05 | 0.007 |

For short runs, lower `--ema-decay` or the export will stay close to the base weights.

A step whose loss or gradient norm is not finite is skipped: the optimizer and the EMA do not update and the `skipped` counter in `train.jsonl` increases. After 5 consecutive skipped steps the run stops with an error.

## Memory presets

Activation memory grows with the batch, the crop and the number of rendered targets. `--preset` sets four memory knobs at once:

| `--preset` | `auto` picks it for | Micro-batch | Render chunk | Render checkpointing | Encoder checkpointing | Crop |
|---|---|---:|---:|---|---|---|
| `gh200` | 64 GiB or more | 4 | all targets | off | off | per scale |
| `32gb` | 28 to 64 GiB | 4 | 12 | on | on | per scale |
| `24gb` | 20 to 28 GiB | 2 | 24 | on | on | per scale |
| `16gb` | 14 to 20 GiB | 2 | 12 | on | on | per scale |
| `12gb` | 10 to 14 GiB | 1 | 12 | on | on | per scale |
| `8gb` | below 10 GiB | 1 | 8 | on | on | 48 |

`auto` (the default) reads the total memory of the CUDA device; on any other device it picks `16gb`.

- Micro-batch: the global batch is processed in micro-batches whose gradients are accumulated before one optimizer step, so the update is that of the full batch. The micro-batch is the largest divisor of `--batch` not above the preset value; `--micro-batch` sets it directly and must divide `--batch`.
- Render chunk: targets are rendered in chunks of this many (`--render-chunk`).
- Render checkpointing: each chunk's activations are recomputed during the backward pass instead of being stored (`--render-checkpoint`).
- Encoder checkpointing: the same for the encoder's transformer blocks (`--encoder-checkpoint`).

A preset fills only what you do not set explicitly. The two checkpointing flags can only turn checkpointing on; to turn it off under a preset that enables it, set `render_checkpoint = false` or `encoder_checkpoint = false` in a config file. To measure your own configuration, read `peak_mem_gib` in `train.jsonl` from a window without validation.

## Compilation

`--compile` compiles the heavy modules with `torch.compile`: the encoder's feature extractor, each of its stages and its reconstruction block separately, and the motion head, fusion, decoder and scale head. Compiling each stage instead of the whole recurrent encoder keeps compile time short. Parameter names do not change, so checkpoints and exports are the same as without compilation.

Shapes are compiled statically (`static_shapes = true`), with up to 64 recompilations per module. Each combination of scale and `every` has its own shapes and compiles once, so the first steps of each combination are slow. `compile_mode` in a config file is passed to `torch.compile` as its mode (`"default"` uses PyTorch's default). Compilation applies on CUDA only.

## Multi-GPU training

Launch the same command with `torchrun`; the CLI module runs as the training script:

```bash
torchrun --nproc_per_node=4 -m obssplat.cli finetune \
  --config examples/finetune_domain_standard.toml \
  --weights obssplat.safetensors \
  --data ./my_dataset \
  --out ./runs/ddp_4gpu \
  --batch 8
```

- Each process uses `cuda:$LOCAL_RANK` and joins an NCCL process group (Gloo on CPU).
- The global batch must be divisible by the number of processes. Rank r takes its share of each step's global sample indices, so step s sees exactly the clips it would see on one GPU.
- Gradients are averaged across processes before clipping and the optimizer step. The micro-batch applies to each process's share.
- Logging, validation, checkpoints, exports and the TensorBoard and W&B loggers run on rank 0 only.

## Validation and best weights

Validation scores the EMA weights on held-out clips: the `val` split of the dataset, or `--val-data` (with `--val-lr-data` for pairs). It uses the first 8 clips (`val_max_clips`) in name order and the first 32 frames of each (`val_max_frames`), at the first scale of `--scales` and the first value of `--every`. For HR data, the LR input is the MATLAB-compatible bicubic downscale of every `every`-th frame, with no other degradation. The result is the PSNR-Y averaged over all scored frames.

Validation runs every `--val-every` steps (default 1,000; `0` turns it off) and once more after the last step; `val_at_start = true` in a config file adds a run at step 0. Results are appended to `valid.jsonl`. Whenever PSNR-Y improves, the EMA weights are written to `best.safetensors` and the log says `NEW BEST`.

Because validation uses clean downscaling, `best` favors fidelity on clean input. If your target footage is degraded, compare candidates with [`obssplat evaluate`](/finetuning/evaluation) and a matching `--degrade` profile.

## Checkpoints, resume and outputs

| File | Written |
|---|---|
| `finetune_config.json` | At the start: the fully resolved configuration, including the chosen preset |
| `checkpoints/latest.pt` | Every `--save-every` steps (default 1,000), at the end, and when stopped by `SIGINT` or `SIGTERM` |
| `best.safetensors` | EMA weights at the best validation PSNR-Y |
| `final.safetensors` | EMA weights when the run completes |
| `step_<N>.safetensors` | Every `--export-every` steps, when set |
| `train.jsonl` | One line per log interval: `step`, `loss`, `lr`, `grad_norm`, `step_s`, `data_s`, `scale`, `targets`, `skipped`, `elapsed_s`, `time`, and `peak_mem_gib` on CUDA and `loss_lpips` when enabled |
| `valid.jsonl` | One line per validation: `step`, `psnr_y`, `clips`, `frames`, `scale`, `time_scale`, `seconds`, `time` |
| `previews/step_<NNNNNN>.png` | Every `--preview-every` steps, when set: bicubic-upscaled LR, prediction and ground truth of the batch's first target, side by side |
| `tb/` | With `--tensorboard` |

With `--lora`, the weight files end in `.lora.safetensors` instead. The exported weights record their origin in the metadata: version `0.1.0+ft6` for the run above (`+lora<step>` for adapters), with `finetuned_steps` and `finetuned_scales`.

`latest.pt` holds the model and EMA weights, the optimizer state, the Python, NumPy, PyTorch and CUDA random states, the step, the best PSNR-Y, the elapsed time, the W&B run ID and the configuration. It is written to a temporary file and renamed, so an interruption during the write leaves the previous checkpoint intact. A LoRA checkpoint holds only the adapter tensors: in the runs on this page, `latest.pt` was 282,688,501 bytes for full fine-tuning and 28,728,263 bytes for LoRA.

`SIGINT` (Ctrl+C) or `SIGTERM` finishes the current step, writes `latest.pt` and exits with `"status": "interrupted"`. `--resume` continues from `<out>/checkpoints/latest.pt`; pass the saved configuration back so that nothing changes:

```text
$ obssplat finetune -w obssplat.safetensors --data my_dataset -o runs/resume_demo \
    --preset 8gb --batch 2 --frames 6 --steps 30 --warmup 2 \
    --log-every 5 --val-every 0 --save-every 10 --workers 2
step 5/30: loss=0.05549, lr=2.96e-05, |g|=0.810, 1.30s (+0.60s data), 1.77 GiB, ETA 0.8m
step 10/30: loss=0.05241, lr=2.55e-05, |g|=0.764, 0.92s (+0.00s data), 1.77 GiB, ETA 0.3m
step 15/30: loss=0.06425, lr=1.80e-05, |g|=0.611, 0.92s (+0.00s data), 1.77 GiB, ETA 0.2m
signal 2: stopping cleanly after current step
step 17/30: loss=1.33594, lr=1.47e-05, |g|=2.424, 0.91s (+0.00s data), 1.77 GiB, ETA 0.2m
{
  "status": "interrupted",
  "step": 17,
  "out_dir": "runs/resume_demo",
  "final_weights": null,
  "best_weights": null,
  "best_psnr_y": null,
  "elapsed_s": 20.546
}
$ obssplat finetune --config runs/resume_demo/finetune_config.json --resume
resumed from runs/resume_demo/checkpoints/latest.pt at step 17
step 20/30: loss=0.05845, lr=9.76e-06, |g|=0.684, 1.43s (+0.93s data), 1.76 GiB, ETA 0.4m
step 25/30: loss=0.34102, lr=3.39e-06, |g|=0.975, 0.90s (+0.00s data), 1.76 GiB, ETA 0.1m
step 30/30: loss=0.28408, lr=1.00e-06, |g|=0.902, 0.91s (+0.00s data), 1.76 GiB, ETA 0.0m
{
  "status": "finished",
  "step": 30,
  "out_dir": "runs/resume_demo",
  "final_weights": "runs/resume_demo/final.safetensors",
  "best_weights": null,
  "best_psnr_y": null,
  "elapsed_s": 36.679
}
```

The run was stopped with `SIGINT` after step 17. With a batch of two clips, single steps are noisy; the loss of 1.34 at step 17 is one hard sample, not a divergence.

Resume restores the optimizer, the random states and the step, and the data sequence depends only on the seed and the step, so the resumed run trains on the same batches as an uninterrupted one. The seed and the LoRA setting must match the checkpoint, or resume fails. Keep `--steps` unchanged: it defines the cosine schedule. Without a `latest.pt`, `--resume` starts from step 0.

## Configuration files

`--config` reads a TOML or JSON file whose keys are the fields of `FinetuneConfig`, with `[degrade]`, `[lora]` and `[logging]` tables. Most keys are the flag names with underscores; two differ: `--out` is `out_dir` and `--preset` is `vram_preset`. Unknown keys are rejected. Relative paths are resolved from the working directory, not from the file's location.

The `examples/` directory has five recipes:

| File | For | Settings |
|---|---|---|
| [`finetune_domain_standard.toml`](https://github.com/latrixlabs/obs-splat/blob/main/examples/finetune_domain_standard.toml) | 24 to 60 fps footage, ×4 | 5,000 steps, `lr` 3e-5, warm-up 500, validation every 1,000 steps and at the start, previews every 500, `real` degradation with codec |
| [`finetune_hfr_multiscale.toml`](https://github.com/latrixlabs/obs-splat/blob/main/examples/finetune_hfr_multiscale.toml) | 120 to 240 fps footage, ×2 / ×4 / ×6 / ×8 in space and time | `scales` [2, 4, 6, 8], `every` [4, 8], `fps_mode` `hfr`, 15,000 steps, warm-up 1,000, `compile`, 8 workers, validation every 2,500, exports every 5,000 |
| [`finetune_paired_spatial.toml`](https://github.com/latrixlabs/obs-splat/blob/main/examples/finetune_paired_spatial.toml) | Real LR/HR pairs, ×4 | `lr_data` and `hr_data`, 3,000 steps, `lr` 2e-5, warm-up 300, validation every 500 |
| [`finetune_low_vram_16gb.toml`](https://github.com/latrixlabs/obs-splat/blob/main/examples/finetune_low_vram_16gb.toml) | 12 to 16 GB GPUs | `vram_preset` `16gb`, 3,000 steps, warm-up 300, log every 25, validation every 500 |
| [`finetune_lora_domain.toml`](https://github.com/latrixlabs/obs-splat/blob/main/examples/finetune_lora_domain.toml) | LoRA adapter, ×4 | `[lora]` rank 16, alpha 16, `default` targets; 3,000 steps, `lr` 1e-4, `lr_min` 5e-6, warm-up 300, validation and checkpoints every 500, TensorBoard |

All five use 14 frames, a batch of 8, EMA decay 0.999 and Charbonnier + 10 × MSE. The paired recipe sets no validation data; add `--val-data` and `--val-lr-data` to get validation and `best` weights.

Flags given on the command line override the file:

- Any value flag replaces the file's value, for example `--steps 3000` or `--data ./other_dataset`.
- `--compile`, `--resume`, `--render-checkpoint` and `--encoder-checkpoint` can only switch a setting on; `--no-validate-data` switches validation off.
- `--degrade` replaces the whole `[degrade]` table with the named preset, including any custom fields, and `--no-codec` applies only together with it.
- `--lora`, `--lora-rank` and the other LoRA flags update `[lora]`; the logging flags update `[logging]`.
- `--freeze` replaces the file's `freeze` list.
- Without `--config`, `--lora` sets the default learning rate to 1e-4. With `--config`, the learning rate is the file's `lr`, or 3e-5 when it has none.

```bash
obssplat finetune --config examples/finetune_lora_domain.toml \
  -w obssplat.safetensors --data ./my_dataset -o ./runs/lora_domain \
  --steps 2000 --lora-rank 8 --wandb
```

Keys that have no flag: `taus_per_interval`, `paired_exposure`, `betas`, `weight_decay`, `grad_clip`, `loss_charbonnier`, `loss_impl`, `flow_lr_scale`, `compile_mode`, `static_shapes`, `prefetch` (batches each loader worker prepares ahead, default 2), `val_at_start`, `val_max_clips`, `val_max_frames` and `max_bad_steps`.

## Experiment logging

TensorBoard and Weights & Biases are optional (`pip install "obs-splat[logging]"`). Both receive the same data:

| Key | Content |
|---|---|
| `train/loss`, `train/lr`, `train/grad_norm`, `train/step_s`, `train/data_s` | Every log interval |
| `train/peak_mem_gib`, `train/loss_lpips` | On CUDA, and with `--loss-lpips` |
| `val/psnr_y`, `val/best_psnr_y`, `val/clips`, `val/frames`, `val/scale`, `val/time_scale`, `val/seconds` | Every validation |
| `preview/compare` | Every `--preview-every` steps: the preview panel |
| Configuration | TensorBoard: text `run/config`. W&B: the run config, with the trainable and total parameter counts in the summary. |

```bash
# TensorBoard: writes to <out>/tb unless --tb-dir is given
obssplat finetune -w obssplat.safetensors --data ./my_dataset -o ./runs/my_run \
  --tensorboard --preview-every 500
tensorboard --logdir ./runs/my_run/tb

# Weights & Biases
obssplat finetune -w obssplat.safetensors --data ./my_dataset -o ./runs/my_run \
  --wandb --wandb-project my-vsr --wandb-name cam-lora-r16 --wandb-tags lora,x4
```

W&B writes its local files under the run directory. `--wandb-mode offline` logs without a network connection, and `disabled` turns W&B off without removing the flag. The W&B run ID is stored in `latest.pt`, so `--resume` continues the same W&B run. `train.jsonl` and `valid.jsonl` are always written, with or without a logger.

## From Python

`finetune()` takes a `FinetuneConfig` and returns a `FinetuneResult` with the same fields as the JSON summary:

```python
from obssplat import FinetuneConfig, LoraConfig, finetune

if __name__ == "__main__":
    cfg = FinetuneConfig(
        weights="obssplat.safetensors",
        out_dir="runs/py_lora",
        data="my_dataset",
        lora=LoraConfig(enabled=True, rank=8, alpha=8.0, targets=("decoder",)),
        lr=1e-4,
        steps=4,
        batch=2,
        frames=6,
        warmup=1,
        log_every=2,
        val_every=0,
        vram_preset="8gb",
        workers=2,
    )
    result = finetune(cfg)
    print(result)
```

```text
LoRA enabled: rank=8, alpha=8, targets=decoder, modules=33, trainable=241,632/20,451,771 (1.18%)
step 2/4: loss=0.04842, lr=1.00e-04, |g|=0.104, 0.96s (+1.44s data), 0.41 GiB, ETA 0.1m
step 4/4: loss=0.06682, lr=1.00e-06, |g|=0.192, 0.28s (+0.00s data), 0.41 GiB, ETA 0.0m
FinetuneResult(status='finished', step=4, out_dir='runs/py_lora', final_weights='runs/py_lora/final.lora.safetensors', best_weights=None, best_psnr_y=None, elapsed_s=5.372, merged_weights=None)
```

Set `lr` explicitly: the 1e-4 LoRA default applies only on the command line. The data loader starts its workers with `forkserver`, which re-imports the main module, so a script needs the `if __name__ == "__main__":` guard. `load_config()` reads a TOML or JSON file into a `FinetuneConfig`. See [Data and Fine-Tuning](/reference/python/data-and-finetuning).

## Practical tips

- Run `obssplat inspect ./my_dataset --verify` with the scales, frames and `every` you will train with before starting a long run.
- Keep the learning rate at the default (3e-5 for full fine-tuning, 1e-4 for LoRA) unless you have a reason. The released weights are already trained, and a high learning rate on a small dataset erases more than it adds.
- With a few minutes of footage, prefer LoRA or `--freeze encoder` over full fine-tuning.
- Match the degradation to the footage you will upscale, not to the footage you train on: the HR training clips should be clean, the synthesized LR should look like your real input.
- Check `obssplat info` for the FFmpeg encoders before relying on codec simulation.
- If `+…s data` in the log is a large share of the step time, raise `--workers`.
- Watch `skipped` in `train.jsonl`. A skipped step changes nothing; a count that keeps growing is a reason to lower the learning rate.
- Always compare the result with the base weights on held-out data, and on footage outside your domain if the model will also see it. See [Evaluation](/finetuning/evaluation).
- Precision follows the same policy as inference: geometry, splatting, the RGB output, the losses and the optimizer state stay in IEEE FP32 with TF32 disabled, and heavy convolutions and attention run in BF16 autocast. See [Numerics & Precision](/architecture/numerics-and-precision).

Next: [LoRA Adapters](/finetuning/lora).
