"""
Unit tests for ArtisticMapper
"""

from pathlib import Path
import pytest

from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.artistic_mapper import ArtisticMapper, VisualParameters


SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


def test_map_financial_data():
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    signature = FeatureExtractor.extract(loaded)

    params = ArtisticMapper.map_to_visuals(signature, palette_choice="auto")
    assert isinstance(params, VisualParameters)
    assert 500 <= params.density <= 5000
    assert 0.0 <= params.turbulence <= 1.0
    assert 0.5 <= params.line_width <= 8.0
    assert 0.01 <= params.alpha <= 1.0
    assert params.symmetry_folds in (1, 2, 4, 6, 8)
    assert params.seed == 42


def test_map_text_data():
    loaded = DataLoader.load(SAMPLE_DIR / "literature_excerpt.txt")
    signature = FeatureExtractor.extract(loaded)

    params = ArtisticMapper.map_to_visuals(signature, palette_choice="auto")
    # Text datasets map automatically to sumi_ink palette
    assert params.palette.name == "sumi_ink"


def test_manual_overrides():
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    signature = FeatureExtractor.extract(loaded)

    overrides = {
        "density": 9999,
        "turbulence": 0.88,
        "symmetry_folds": 6,
        "palette": "bioluminescence"
    }

    params = ArtisticMapper.map_to_visuals(signature, overrides=overrides)
    assert params.density == 9999
    assert params.turbulence == 0.88
    assert params.symmetry_folds == 6
    assert params.palette.name == "bioluminescence"
