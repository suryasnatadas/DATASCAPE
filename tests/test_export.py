"""
Unit tests for ArtworkExporter and High-Res Metadata Pipeline
"""

from pathlib import Path
import pytest
from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.artistic_mapper import ArtisticMapper
from generators.flow_field import FlowFieldGenerator
from rendering.export import ArtworkExporter, RESOLUTION_PRESETS


SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


def test_export_metadata_embedding(tmp_path):
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    signature = FeatureExtractor.extract(loaded)
    params = ArtisticMapper.map_to_visuals(signature, palette_choice="obsidian_gold", seed=42)

    gen = FlowFieldGenerator()
    canvas = gen.generate(signature, params, width=300, height=300)

    out_file = tmp_path / "test_artwork.png"
    ArtworkExporter.export_png(
        canvas,
        str(out_file),
        gen.name,
        signature,
        params
    )

    assert out_file.exists()

    # Read back embedded metadata
    meta = ArtworkExporter.read_metadata(str(out_file))
    assert meta["Software"] == "DATASCAPE Universal Generative Art Engine"
    assert "No AI Image Models" in meta["Author"]
    assert meta["Algorithm"] == gen.name
    assert meta["Dataset_Source"] == signature.source_name
    assert meta["Random_Seed"] == "42"
    assert "mean" in meta["Data_Signature"]


def test_resolution_presets():
    assert "standard" in RESOLUTION_PRESETS
    assert "4k" in RESOLUTION_PRESETS
    assert RESOLUTION_PRESETS["4k"] == (3840, 3840)
    assert RESOLUTION_PRESETS["8k"] == (7680, 7680)
