"""
DATASCAPE - High-Resolution Export Engine
Supports ultra-high-resolution rendering (4K, 8K) for fine-art printing
with embedded cryptographic/metadata provenance in PNG text chunks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Optional
import json
import time
from PIL import PngImagePlugin, Image

from core.data_signature import DataSignature
from generators.base_generator import BaseArtGenerator
from rendering.canvas import Canvas


RESOLUTION_PRESETS = {
    "standard": (1200, 1200),
    "qhd": (2560, 2560),
    "4k": (3840, 3840),
    "8k": (7680, 7680)
}


class ArtworkExporter:
    """Handles high-resolution rendering and metadata-tagged image export."""

    @classmethod
    def render_at_resolution(
        cls,
        generator: BaseArtGenerator,
        signature: DataSignature,
        params: VisualParameters,
        resolution_key: str = "4k"
    ) -> Canvas:
        """
        Renders the artwork at the specified target resolution preset.
        Because our Canvas and Generators operate in normalized [0, 1] parametric space,
        geometry, stroke scaling, and grain textures scale proportionally.
        """
        width, height = RESOLUTION_PRESETS.get(resolution_key.lower(), (1200, 1200))
        return generator.generate(signature, params, width=width, height=height)

    @classmethod
    def export_png(
        cls,
        canvas: Canvas,
        filepath: str,
        generator_name: str,
        signature: DataSignature,
        params: VisualParameters
    ) -> str:
        """
        Saves canvas as PNG with rich generation metadata embedded in PNG text chunks.
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        meta = PngImagePlugin.PngInfo()
        meta.add_text("Software", "DATASCAPE Universal Generative Art Engine")
        meta.add_text("Author", "DATASCAPE Algorithmic Engine (No AI Image Models)")
        meta.add_text("Algorithm", generator_name)
        meta.add_text("Dataset_Source", signature.source_name)
        meta.add_text("Random_Seed", str(params.seed))
        meta.add_text("Palette", params.palette.name)
        meta.add_text("Data_Signature", json.dumps(signature.summary()))
        meta.add_text("Timestamp", str(int(time.time())))

        rgb_image = canvas.get_rgb_image()
        rgb_image.save(str(path), format="PNG", pnginfo=meta, optimize=True)
        return str(path)

    @classmethod
    def read_metadata(cls, filepath: str) -> Dict[str, Any]:
        """Reads back embedded metadata from a DATASCAPE PNG."""
        img = Image.open(filepath)
        return dict(img.info)
