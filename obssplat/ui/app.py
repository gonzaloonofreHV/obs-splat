"""Gradio interactive Web Studio for ObsSplat (local ``obssplat ui`` and Hugging Face Spaces)."""

from __future__ import annotations

from pathlib import Path

from obssplat.ui.engine import StudioEngine
from obssplat.video_io import CODEC_PROFILES


def build_demo(engine: StudioEngine):
    """Builds the 3-tab Gradio Blocks application backed by ``engine``."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError(
            "ObsSplat Web Studio requires `gradio` (install with `pip install 'obs-splat[ui]'`)"
        ) from exc

    has_slider = hasattr(gr, "ImageSlider")

    with gr.Blocks(title="ObsSplat Studio") as demo:
        gr.Markdown(
            "# ObsSplat Studio\n"
            "Continuous space-time video super-resolution (**×2 / ×4 / ×6 / ×8** spatial, "
            "**×1–×8** temporal) with constant-memory streaming, scene-cut awareness, and LoRA adapters."
        )

        with gr.Tab("Upscale Video"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_video = gr.Video(label="Input Video")
                    with gr.Row():
                        scale = gr.Dropdown([2, 4, 6, 8], value=4, label="Spatial Scale")
                        time_scale = gr.Dropdown([1, 2, 4, 8], value=1, label="Time Scale")
                    with gr.Row():
                        codec = gr.Dropdown(sorted(CODEC_PROFILES), value="h264", label="Codec")
                        crf = gr.Slider(0, 35, value=14, step=1, label="CRF / CQ (lower = higher quality)")
                    with gr.Row():
                        keep_audio = gr.Checkbox(value=True, label="Keep Audio")
                        scene_cut = gr.Dropdown(["auto", "on", "off"], value="auto", label="Scene-Cut Split")
                        hdr_mode = gr.Dropdown(["auto", "on", "off"], value="auto", label="HDR Tone-Map")
                    with gr.Accordion("LoRA Adapter & ROI (Optional)", open=False):
                        lora_file = gr.File(
                            label="LoRA Adapter (.lora.safetensors)", file_types=[".safetensors"]
                        )
                        lora_scale = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="LoRA Strength")
                        roi_box = gr.Textbox(
                            label="ROI (Y0 X0 Y1 X1 in LR pixels, optional)",
                            placeholder="e.g. 60 120 240 440",
                        )
                        max_frames = gr.Number(
                            value=0, precision=0, label="Max Input Frames (0 = full video)"
                        )
                    run_btn = gr.Button("Upscale Video", variant="primary")
                with gr.Column(scale=1):
                    out_video = gr.Video(label="Upscaled Output")
                    out_json = gr.JSON(label="Run Telemetry")

            _progress_default = gr.Progress()

            def _run_upscale(
                vid,
                sc,
                ts,
                cod,
                crf_v,
                aud,
                cut_mode,
                hdr_m,
                lo_file,
                lo_sc,
                roi_s,
                max_f,
                progress=_progress_default,
            ):
                if not vid:
                    raise gr.Error("Please upload an input video first.")
                cut_arg: bool | str = "auto" if cut_mode == "auto" else (cut_mode == "on")
                roi_parsed = engine.parse_roi(roi_s)
                mf = int(max_f) if max_f and int(max_f) > 0 else None
                lo_path = lo_file.name if hasattr(lo_file, "name") else lo_file

                def _cb(done: int, total: int | None) -> None:
                    if total and total > 0:
                        progress(min(1.0, done / float(total)), desc=f"Rendered {done}/{total} frames")
                    else:
                        progress(0.5, desc=f"Rendered {done} frames")

                out_path, report = engine.upscale_file(
                    vid,
                    lora=lo_path,
                    lora_scale=float(lo_sc),
                    scale=int(sc),
                    time_scale=int(ts),
                    codec=str(cod),
                    crf=int(crf_v),
                    keep_audio=bool(aud),
                    scene_cut=cut_arg,
                    hdr_tonemap=str(hdr_m),
                    roi=roi_parsed,
                    max_frames=mf,
                    on_progress=_cb,
                )
                return out_path, report

            run_btn.click(
                _run_upscale,
                inputs=[
                    in_video,
                    scale,
                    time_scale,
                    codec,
                    crf,
                    keep_audio,
                    scene_cut,
                    hdr_mode,
                    lora_file,
                    lora_scale,
                    roi_box,
                    max_frames,
                ],
                outputs=[out_video, out_json],
            )

        with gr.Tab("Before / After Inspector"):
            with gr.Row():
                with gr.Column(scale=1):
                    prev_vid = gr.Video(label="Input Video")
                    prev_frame = gr.Number(value=0, precision=0, label="Frame Index")
                    prev_scale = gr.Dropdown([2, 4, 6, 8], value=4, label="Spatial Scale")
                    prev_lora = gr.File(
                        label="Optional LoRA (.lora.safetensors)", file_types=[".safetensors"]
                    )
                    prev_lora_scale = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="LoRA Strength")
                    prev_roi = gr.Textbox(label="ROI (Y0 X0 Y1 X1, optional)")
                    prev_btn = gr.Button("Render Preview", variant="primary")
                with gr.Column(scale=2):
                    if has_slider:
                        slider_out = gr.ImageSlider(label="Bicubic (Left) vs ObsSplat (Right)")
                    else:
                        with gr.Row():
                            bic_out = gr.Image(label="Bicubic")
                            obs_out = gr.Image(label="ObsSplat")
                    prev_meta = gr.JSON(label="Preview Info")

            def _run_preview(vid, idx, sc, lo_file, lo_sc, roi_s):
                if not vid:
                    raise gr.Error("Please upload a video first.")
                lo_path = lo_file.name if hasattr(lo_file, "name") else lo_file
                bic, pred, meta = engine.preview_frame(
                    vid,
                    int(idx or 0),
                    lora=lo_path,
                    lora_scale=float(lo_sc),
                    scale=int(sc),
                    roi=engine.parse_roi(roi_s),
                )
                if has_slider:
                    return (bic, pred), meta
                return bic, pred, meta

            prev_outputs = [slider_out, prev_meta] if has_slider else [bic_out, obs_out, prev_meta]
            prev_btn.click(
                _run_preview,
                inputs=[prev_vid, prev_frame, prev_scale, prev_lora, prev_lora_scale, prev_roi],
                outputs=prev_outputs,
            )

        with gr.Tab("System & Adapter Info"):
            info_box = gr.Code(value=engine.diagnostics_text(), language="shell", label="Runtime Diagnostics")
            refresh_btn = gr.Button("Refresh Diagnostics")
            refresh_btn.click(lambda: engine.diagnostics_text(), outputs=[info_box])

    return demo


def launch_ui(
    weights: str | Path | None = None,
    device: str = "cuda",
    *,
    backend: str = "auto",
    lora: str | Path | None = None,
    host: str = "0.0.0.0",
    port: int = 7860,
    share: bool = False,
) -> None:
    """Starts the Gradio Web Studio server."""
    engine = StudioEngine(weights=weights, device=device, default_lora=lora, backend=backend)
    demo = build_demo(engine)
    demo.queue().launch(server_name=host, server_port=int(port), share=bool(share))
