# Protocol Results

This page reports ObsSplat on the clean space-time super-resolution protocol of Table 1 in the [RMS paper](https://arxiv.org/abs/2610.38499), which follows [V3](https://arxiv.org/abs/2509.26325): ×4 in space and ×8 in time on the GoPro and Adobe240 test sets, and ×4 in space and ×2 in time on Vid4. The inputs are clean bicubic downscales of the test videos, so this protocol is a reference point. Results on degraded and real camera input are on [Real-World Results](/performance/real-world-results).

In the tables, C is Center and A is Average; both are defined under [Methodology](#methodology). The V3 and RMS rows are the numbers published in the RMS paper. The ObsSplat row is one evaluation of the released weights.

## Comparison with V3 and RMS

PSNR-Y in dB, higher is better:

| Model | GoPro C | GoPro A | Adobe240 C | Adobe240 A | Vid4 |
|---|---:|---:|---:|---:|---:|
| V3 | 32.96 | 32.26 | 32.91 | 32.29 | 26.76 |
| RMS | 33.40 | 32.54 | 33.55 | 32.78 | 26.87 |
| ObsSplat | 33.63 | 32.92 | 33.56 | 32.84 | 27.04 |
| ObsSplat − V3 | +0.67 | +0.66 | +0.65 | +0.55 | +0.28 |
| ObsSplat − RMS | +0.23 | +0.38 | +0.01 | +0.06 | +0.17 |

LPIPS with AlexNet, lower is better:

| Model | GoPro C | GoPro A | Adobe240 C | Adobe240 A | Vid4 |
|---|---:|---:|---:|---:|---:|
| V3 | 0.1458 | 0.1485 | 0.1186 | 0.1223 | 0.2649 |
| RMS | 0.1261 | 0.1306 | 0.0986 | 0.1032 | 0.2760 |
| ObsSplat | 0.1245 | 0.1286 | 0.0942 | 0.0986 | 0.2285 |
| ObsSplat − V3 | −0.0213 | −0.0199 | −0.0244 | −0.0237 | −0.0364 |
| ObsSplat − RMS | −0.0016 | −0.0020 | −0.0044 | −0.0046 | −0.0475 |

<RankChart id="protocol-psnr-gain" />

ObsSplat has the higher PSNR-Y and the lower LPIPS in all five cells, against both V3 and RMS. Three things limit what these margins show:

- ObsSplat was trained on our private dataset, while V3 and RMS were trained on Adobe240, so the comparison is not like-for-like.
- On Adobe240, our protocol scores the official V3 checkpoint 0.05 dB higher than the V3 numbers published in the RMS paper. A lead over RMS on Adobe240 therefore counts only beyond +0.06 dB on Center and +0.05 dB on Average. The lead on Adobe240 Center, +0.01 dB, is inside that margin, so the two models are tied there. The lead on Adobe240 Average, +0.06 dB, is just above it. GoPro and Vid4 need no margin.
- The smallest LPIPS lead over RMS is on GoPro Center, −0.0016.

## SSIM-Y and temporal consistency

The RMS paper also reports SSIM-Y (its Table 10, three decimals) and tOF (its Table 9, lower is better). The ObsSplat values below are rounded to the paper's three decimals.

| SSIM-Y | GoPro C | GoPro A | Adobe240 C | Adobe240 A | Vid4 |
|---|---:|---:|---:|---:|---:|
| V3 | 0.923 | 0.919 | 0.922 | 0.917 | 0.819 |
| RMS | 0.929 | 0.924 | 0.931 | 0.925 | 0.826 |
| ObsSplat | 0.932 | 0.929 | 0.931 | 0.926 | 0.835 |
| ObsSplat − RMS | +0.003 | +0.005 | 0.000 | +0.001 | +0.009 |

ObsSplat's SSIM-Y equals RMS's on Adobe240 Center and is higher in the other four cells.

| tOF | GoPro | Adobe240 | Vid4 |
|---|---:|---:|---:|
| V3 | 0.370 | 0.401 | — |
| RMS | 0.377 | 0.395 | — |
| ObsSplat | 0.355 | 0.386 | 0.259 |

ObsSplat's tOF is lower than both V3's and RMS's on GoPro and Adobe240. The paper does not report tOF on Vid4. We compute tOF with V3's metric definition over the protocol windows; we have not checked that the paper's Table 9 uses the same window layout.

## All metrics of ObsSplat

The keyframe and intermediate columns split the Average subset into the frames that coincide with an input frame and the frames the model creates between input frames. SSIM-Y is given to four decimals here.

| Benchmark | PSNR-Y C | PSNR-Y A | PSNR-Y keyframes | PSNR-Y intermediate | SSIM-Y C | SSIM-Y A | LPIPS C | LPIPS A | tOF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GoPro, ×4, ×8 time | 33.63 | 32.92 | 35.94 | 32.49 | 0.9324 | 0.9285 | 0.1245 | 0.1286 | 0.355 |
| Adobe240, ×4, ×8 time | 33.56 | 32.84 | 35.04 | 32.53 | 0.9313 | 0.9256 | 0.0942 | 0.0986 | 0.386 |
| Vid4, ×4, ×2 time | 27.04 | 27.04 | 27.54 | 26.55 | 0.8350 | 0.8350 | 0.2285 | 0.2285 | 0.259 |

The intermediate frames are 3.5 dB below the keyframes on GoPro, 2.5 dB on Adobe240 and 1.0 dB on Vid4.

## Methodology

**Test sets.** The scored frames come from the full test sets:

| Benchmark | Videos | Scored frames | Windows | Space | Time |
|---|---:|---:|---:|---:|---:|
| GoPro test | 11 | 12,187 | 1,522 | ×4 | ×8 |
| Adobe240 test | 17 | 35,297 | 4,410 | ×4 | ×8 |
| Vid4 | 4 | 170 | 83 | ×4 | ×2 |

**Input generation.** The ground-truth frames are cropped to a multiple of the spatial scale. The low-resolution input is every 8th frame (every 2nd on Vid4), downscaled with the MATLAB-compatible antialiased bicubic kernel that V3 uses. The resize runs one axis at a time and rounds to `uint8` after each axis, as V3 does. Adobe240 is decoded from its videos with OpenCV 4.11 (`opencv-python-headless==4.11.0.86`, the version V3 pins) and converted from BGR to RGB. OpenCV 5 decodes different RGB values from the same videos and shifts PSNR-Y. GoPro and Vid4 are PNG frames and are not affected.

**Center and Average.** Each video is split into windows of r + 1 frames, where r is the time factor: 9 frames at ×8. Consecutive windows share a keyframe, so the last frame of one window is the first frame of the next.

- Average is the mean over the first r frames of every window: the keyframe and the r − 1 intermediate frames.
- Center is the mean over each window's keyframe and middle frame, as in V3's evaluation code. Half of the Center frames are input instants.
- The last frame of each video is not scored in either subset; it is used only for tOF.
- At ×2 time (Vid4), Center and Average cover the same frames, so one value is reported.

**Pooling.** Dataset-level values pool the windows of all videos and average them, as V3's evaluation code does. They are not the mean of per-video means. tOF pools all consecutive frame pairs of all videos.

**Metrics.** The definitions match [`obssplat/eval/metrics.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/eval/metrics.py).

| Metric | Definition |
|---|---|
| PSNR-Y | PSNR of the BT.601 luma, Y = (65.481 R + 128.553 G + 24.966 B + 16) / 255 with R, G, B in [0, 1]; no border crop. |
| SSIM-Y | SSIM on Y scaled to [0, 255], 11×11 Gaussian window with σ = 1.5, C1 = (0.01 · 255)², C2 = (0.03 · 255)², mean over the valid region. |
| LPIPS | AlexNet with the LPIPS v0.1 weights, on the full RGB frame scaled to [−1, 1]. The RMS paper does not name the network; AlexNet is the one that reproduces the V3 values it publishes. |
| tOF | Farnebäck optical flow (pyramid scale 0.5, 3 levels, window 15, 3 iterations, polynomial size 5, σ 1.2) between consecutive grayscale frames, for the output and for the ground truth; the mean end-point error between the two flows. The grayscale frames are read back from a lossless PNG, as in V3's code. |

**Model run.** The released weights, one forward pass per window, no test-time augmentation, the streaming encoder window of 20 input frames with a halo of 2, and IEEE FP32 geometry with no TF32 ([Numerics & Precision](/architecture/numerics-and-precision)). The run used one NVIDIA GH200 480GB with PyTorch 2.15 and CUDA 13.4. Outputs are quantized to `uint8` before scoring.

**Published rows.** V3 and RMS are not re-run here. The RMS paper scored V3 with V3's official code and weights; RMS has no public code or weights. Before any ObsSplat result was produced, our protocol was validated against V3's official evaluation code and checkpoint. That check is the source of the Adobe240 margin above.

**Reproducing.** The release does not include the protocol runner (test-set decoding, windows and pooling). The metric functions are in the package, and [`obssplat evaluate`](/finetuning/evaluation) scores the released weights, a fine-tuned model and bicubic on your own data with them.
