"""
Unit tests for DATASCAPE Typography and Network generators.
"""

from pathlib import Path
import numpy as np
import pytest

from core.data_loader import DataLoader
from core.category_extractor import extract_with_category
from generators.typography_generator import TypographyGenerator
from generators.network_generator import NetworkGenerator
from core.artistic_mapper import ArtisticMapper

SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


@pytest.fixture
def text_signature():
    loaded = DataLoader.load(SAMPLE_DIR / "literature_excerpt.txt")
    return extract_with_category(loaded, category_key="text_conversations")


@pytest.fixture
def network_signature():
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    return extract_with_category(loaded, category_key="networks_relationships")


def test_typography_generation(text_signature):
    params = ArtisticMapper.map_to_visuals(
        text_signature, palette_choice="sumi_ink", seed=42
    )
    gen = TypographyGenerator()
    assert gen.category == "typography"
    canvas = gen.generate(text_signature, params, width=300, height=300)
    assert canvas.width == 300
    assert canvas.height == 300
    img = canvas.get_rgb_image()
    assert img.size == (300, 300)


def test_typography_deterministic(text_signature):
    params1 = ArtisticMapper.map_to_visuals(text_signature, palette_choice="sumi_ink", seed=77)
    params2 = ArtisticMapper.map_to_visuals(text_signature, palette_choice="sumi_ink", seed=77)
    gen = TypographyGenerator()
    arr1 = np.array(gen.generate(text_signature, params1, width=200, height=200).get_rgb_image())
    arr2 = np.array(gen.generate(text_signature, params2, width=200, height=200).get_rgb_image())
    assert np.array_equal(arr1, arr2), "Typography generation must be deterministic!"


def test_network_generation(network_signature):
    params = ArtisticMapper.map_to_visuals(network_signature, palette_choice="celestial_nebula", seed=42)
    gen = NetworkGenerator()
    assert gen.category == "network"
    canvas = gen.generate(network_signature, params, width=300, height=300)
    assert canvas.width == 300
    assert canvas.height == 300
    img = canvas.get_rgb_image()
    assert img.size == (300, 300)


def test_network_deterministic(network_signature):
    params1 = ArtisticMapper.map_to_visuals(network_signature, palette_choice="celestial_nebula", seed=88)
    params2 = ArtisticMapper.map_to_visuals(network_signature, palette_choice="celestial_nebula", seed=88)
    gen = NetworkGenerator()
    arr1 = np.array(gen.generate(network_signature, params1, width=200, height=200).get_rgb_image())
    arr2 = np.array(gen.generate(network_signature, params2, width=200, height=200).get_rgb_image())
    assert np.array_equal(arr1, arr2), "Network generation must be deterministic!"
