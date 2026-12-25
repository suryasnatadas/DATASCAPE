"""
Unit tests for Abstract Art Generators (FlowField, Voronoi, StrangeAttractor)
"""

from pathlib import Path
import numpy as np
import pytest

from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.artistic_mapper import ArtisticMapper
from generators.flow_field import FlowFieldGenerator
from generators.voronoi_art import VoronoiMosaicGenerator
from generators.strange_attractor import StrangeAttractorGenerator
from generators.fractal_art import FractalArtGenerator
from generators.geometric_art import GeometricArtGenerator
from generators.particle_art import ParticleArtGenerator
from generators.reaction_diffusion import ReactionDiffusionGenerator


SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


@pytest.fixture
def market_signature():
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    return FeatureExtractor.extract(loaded)


def test_flow_field_generation(market_signature):
    params = ArtisticMapper.map_to_visuals(market_signature, palette_choice="obsidian_gold", seed=42)
    # Test at preview resolution for fast unit test
    gen = FlowFieldGenerator()
    canvas = gen.generate(market_signature, params, width=300, height=300)

    assert canvas.width == 300
    assert canvas.height == 300
    img = canvas.get_rgb_image()
    assert img.size == (300, 300)


def test_voronoi_generation(market_signature):
    params = ArtisticMapper.map_to_visuals(market_signature, palette_choice="bioluminescence", seed=42)
    gen = VoronoiMosaicGenerator()
    canvas = gen.generate(market_signature, params, width=300, height=300)

    assert canvas.width == 300
    assert canvas.height == 300
    img = canvas.get_rgb_image()
    assert img.size == (300, 300)


def test_strange_attractor_generation(market_signature):
    params = ArtisticMapper.map_to_visuals(market_signature, palette_choice="solar_flare", seed=42)
    gen = StrangeAttractorGenerator()
    canvas = gen.generate(market_signature, params, width=300, height=300)

    assert canvas.width == 300
    assert canvas.height == 300
    img = canvas.get_rgb_image()
    assert img.size == (300, 300)


def test_fractal_mandelbrot_generation(market_signature):
    params = ArtisticMapper.map_to_visuals(market_signature, palette_choice="celestial_nebula", seed=42)
    gen = FractalArtGenerator()
    canvas = gen.generate(market_signature, params, width=300, height=300, fractal_type="mandelbrot")

    assert canvas.width == 300
    assert canvas.height == 300
    img = canvas.get_rgb_image()
    assert img.size == (300, 300)


def test_fractal_julia_generation(market_signature):
    params = ArtisticMapper.map_to_visuals(market_signature, palette_choice="solar_flare", seed=42)
    gen = FractalArtGenerator()
    canvas = gen.generate(market_signature, params, width=300, height=300, fractal_type="julia")

    assert canvas.width == 300
    assert canvas.height == 300
    img = canvas.get_rgb_image()
    assert img.size == (300, 300)


def test_fractal_deterministic_reproducibility(market_signature):
    params1 = ArtisticMapper.map_to_visuals(market_signature, palette_choice="obsidian_gold", seed=123)
    params2 = ArtisticMapper.map_to_visuals(market_signature, palette_choice="obsidian_gold", seed=123)

    gen = FractalArtGenerator()
    canvas1 = gen.generate(market_signature, params1, width=200, height=200, fractal_type="mandelbrot")
    canvas2 = gen.generate(market_signature, params2, width=200, height=200, fractal_type="mandelbrot")

    import numpy as np
    arr1 = np.array(canvas1.get_rgb_image())
    arr2 = np.array(canvas2.get_rgb_image())
    assert np.array_equal(arr1, arr2), "Fractal generation must be deterministic with fixed seed!"


def test_geometric_generation(market_signature):
    params = ArtisticMapper.map_to_visuals(market_signature, palette_choice="obsidian_gold", seed=42)
    gen = GeometricArtGenerator()
    canvas = gen.generate(market_signature, params, width=300, height=300)

    assert canvas.width == 300
    assert canvas.height == 300
    img = canvas.get_rgb_image()
    assert img.size == (300, 300)


def test_geometric_deterministic_reproducibility(market_signature):
    params1 = ArtisticMapper.map_to_visuals(market_signature, palette_choice="bioluminescence", seed=77)
    params2 = ArtisticMapper.map_to_visuals(market_signature, palette_choice="bioluminescence", seed=77)

    gen = GeometricArtGenerator()
    canvas1 = gen.generate(market_signature, params1, width=200, height=200)
    canvas2 = gen.generate(market_signature, params2, width=200, height=200)

    import numpy as np
    arr1 = np.array(canvas1.get_rgb_image())
    arr2 = np.array(canvas2.get_rgb_image())
    assert np.array_equal(arr1, arr2), "Geometric generation must be deterministic with fixed seed!"


def test_particle_generation(market_signature):
    params = ArtisticMapper.map_to_visuals(market_signature, palette_choice="bioluminescence", seed=42)
    gen = ParticleArtGenerator()
    canvas = gen.generate(market_signature, params, width=300, height=300)

    assert canvas.width == 300
    assert canvas.height == 300
    img = canvas.get_rgb_image()
    assert img.size == (300, 300)


def test_particle_deterministic_reproducibility(market_signature):
    params1 = ArtisticMapper.map_to_visuals(market_signature, palette_choice="solar_flare", seed=55)
    params2 = ArtisticMapper.map_to_visuals(market_signature, palette_choice="solar_flare", seed=55)

    gen = ParticleArtGenerator()
    canvas1 = gen.generate(market_signature, params1, width=200, height=200)
    canvas2 = gen.generate(market_signature, params2, width=200, height=200)

    import numpy as np
    arr1 = np.array(canvas1.get_rgb_image())
    arr2 = np.array(canvas2.get_rgb_image())
    assert np.array_equal(arr1, arr2), "Particle generation must be deterministic with fixed seed!"


def test_reaction_diffusion_generation(market_signature):
    params = ArtisticMapper.map_to_visuals(market_signature, palette_choice="bioluminescence", seed=42)
    gen = ReactionDiffusionGenerator()
    canvas = gen.generate(market_signature, params, width=300, height=300)

    assert canvas.width == 300
    assert canvas.height == 300
    img = canvas.get_rgb_image()
    assert img.size == (300, 300)


def test_reaction_diffusion_deterministic_reproducibility(market_signature):
    params1 = ArtisticMapper.map_to_visuals(market_signature, palette_choice="celestial_nebula", seed=88)
    params2 = ArtisticMapper.map_to_visuals(market_signature, palette_choice="celestial_nebula", seed=88)

    gen = ReactionDiffusionGenerator()
    canvas1 = gen.generate(market_signature, params1, width=200, height=200)
    canvas2 = gen.generate(market_signature, params2, width=200, height=200)

    import numpy as np
    arr1 = np.array(canvas1.get_rgb_image())
    arr2 = np.array(canvas2.get_rgb_image())
    assert np.array_equal(arr1, arr2), "Reaction-diffusion generation must be deterministic with fixed seed!"


def test_deterministic_reproducibility(market_signature):
    """Verify that same data + same configuration + same seed produces identical pixels."""
    params1 = ArtisticMapper.map_to_visuals(market_signature, palette_choice="obsidian_gold", seed=99)
    params2 = ArtisticMapper.map_to_visuals(market_signature, palette_choice="obsidian_gold", seed=99)

    gen = FlowFieldGenerator()
    canvas1 = gen.generate(market_signature, params1, width=200, height=200)
    canvas2 = gen.generate(market_signature, params2, width=200, height=200)

    arr1 = np.array(canvas1.get_rgb_image())
    arr2 = np.array(canvas2.get_rgb_image())

    assert np.array_equal(arr1, arr2), "Artwork generation was not 100% deterministic with fixed seed!"
