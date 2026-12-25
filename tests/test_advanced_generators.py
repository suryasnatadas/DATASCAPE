"""
Unit tests for Advanced Artwork Generators (Landscape & Portrait)
"""

from pathlib import Path
import numpy as np
import pytest

from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.artistic_mapper import ArtisticMapper
from generators.landscape_generator import LandscapeGenerator
from generators.portrait_generator import PortraitGenerator


SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


@pytest.fixture
def climate_signature():
    loaded = DataLoader.load(SAMPLE_DIR / "climate_temperatures.xlsx")
    return FeatureExtractor.extract(loaded)


@pytest.fixture
def market_signature():
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    return FeatureExtractor.extract(loaded)


def test_landscape_generation(climate_signature):
    params = ArtisticMapper.map_to_visuals(climate_signature, palette_choice="nordic_aurora", seed=42)
    gen = LandscapeGenerator()
    assert gen.category == "landscape"
    assert len(gen.name) > 0

    canvas = gen.generate(climate_signature, params, width=300, height=300)
    assert canvas.width == 300
    assert canvas.height == 300
    img = canvas.get_rgb_image()
    assert img.size == (300, 300)


def test_portrait_generation(market_signature):
    params = ArtisticMapper.map_to_visuals(market_signature, palette_choice="sumi_ink", seed=42)
    gen = PortraitGenerator()
    assert gen.category == "portrait"
    assert len(gen.name) > 0

    canvas = gen.generate(market_signature, params, width=300, height=300)
    assert canvas.width == 300
    assert canvas.height == 300
    img = canvas.get_rgb_image()
    assert img.size == (300, 300)


def test_advanced_deterministic_reproducibility(climate_signature):
    params1 = ArtisticMapper.map_to_visuals(climate_signature, palette_choice="nordic_aurora", seed=77)
    params2 = ArtisticMapper.map_to_visuals(climate_signature, palette_choice="nordic_aurora", seed=77)

    gen = LandscapeGenerator()
    canvas1 = gen.generate(climate_signature, params1, width=200, height=200)
    canvas2 = gen.generate(climate_signature, params2, width=200, height=200)

    arr1 = np.array(canvas1.get_rgb_image())
    arr2 = np.array(canvas2.get_rgb_image())

    assert np.array_equal(arr1, arr2), "Landscape generation must be 100% deterministic with fixed seed!"
