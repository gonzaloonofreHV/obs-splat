"""Standalone Gradio & Hugging Face Spaces entrypoint for ObsSplat Studio.

Usage:
    OBSSPLAT_WEIGHTS=/path/to/obssplat.safetensors python apps/gradio_app.py
"""

from __future__ import annotations

import os

import torch

from obssplat.ui.app import build_demo
from obssplat.ui.engine import StudioEngine


def create_app():
    weights = os.environ.get("OBSSPLAT_WEIGHTS")
    if not weights and os.environ.get("OBSSPLAT_AUTO_DOWNLOAD", "0") == "1":
        from obssplat.weights import download_weights

        weights = str(download_weights())
    device = os.environ.get("OBSSPLAT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    lora = os.environ.get("OBSSPLAT_LORA")
    engine = StudioEngine(weights=weights, device=device, default_lora=lora)
    return build_demo(engine)


if __name__ == "__main__":
    demo = create_app()
    host = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    port = int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860")))
    share = os.environ.get("OBSSPLAT_SHARE", "0") == "1"
    demo.queue().launch(server_name=host, server_port=port, share=share)
