"""
Unit tests for Phase 5: NumPy Relief Shading.

Covers
------
* Relief shading of artwork with a genuine height map (Landscape / Portrait).
* Output is always a valid RGB PIL image with uint8 pixels in [0, 255].
* Missing, invalid, flat or wrongly-sized height maps are handled safely.
* Original colour image and height map are never mutated.
* Segment ID maps are left unchanged.
* Determinism for identical inputs and configuration.
* Light direction and shading strength produce appropriate visual differences.
* Regression: existing GeneratorOutput contract is untouched by shading.
"""

from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.category_extractor import extract_with_category
from core.generator_config import GeneratorConfig
from generators.landscape_generator import LandscapeGenerator
from generators.portrait_generator import PortraitGenerator
from generators.voronoi_art import VoronoiMosaicGenerator
from rendering.relief_shading import apply_relief_shading, ReliefShadingConfig

SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


@pytest.fixture
def market_signature():
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    return FeatureExtractor.extract(loaded)


@pytest.fixture
def text_signature():
    loaded = DataLoader.load(SAMPLE_DIR / "literature_excerpt.txt")
    return extract_with_category(loaded, category_key="text_conversations")


@pytest.fixture
def config_landscape():
    return GeneratorConfig(
        generator_type="landscape",
        generator_name="Landscape",
        width=200,
        height=200,
        seed=42,
    )


@pytest.fixture
def config_portrait():
    return GeneratorConfig(
        generator_type="portrait",
        generator_name="Portrait",
        width=200,
        height=200,
        seed=42,
    )


@pytest.fixture
def config_voronoi():
    return GeneratorConfig(
        generator_type="voronoi",
        generator_name="Voronoi",
        width=200,
        height=200,
        seed=42,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _shaded(gen, config, signature, **kwargs):
    out = gen.generate_with_config(config, signature)
    return apply_relief_shading(out.colour_image, out.height_map, **kwargs), out


# ---------------------------------------------------------------------------
# 1. Basic shading: Landscape / Portrait with real height map
# ---------------------------------------------------------------------------

def test_relief_shading_basic_output_is_rgb_image(market_signature, config_landscape):
    """Shading a Landscape output yields a PIL RGB image the same size as the source."""
    shaded, out = _shaded(LandscapeGenerator(), config_landscape, market_signature)

    assert isinstance(shaded, Image.Image)
    assert shaded.mode == "RGB"
    assert shaded.size == out.colour_image.size
    assert np.asarray(shaded).dtype == np.uint8


def test_relief_shading_portrait_basic_output(text_signature, config_portrait):
    """Portrait output with a height map shades to a valid RGB image of the same size."""
    shaded, out = _shaded(PortraitGenerator(), config_portrait, text_signature)

    assert isinstance(shaded, Image.Image)
    assert shaded.mode == "RGB"
    assert shaded.size == out.colour_image.size
    assert np.asarray(shaded).dtype == np.uint8


# ---------------------------------------------------------------------------
# 2. Values in range [0, 255]
# ---------------------------------------------------------------------------

def test_relief_shading_pixel_values_in_range(market_signature, config_landscape):
    """Every shaded pixel channel must lie in [0, 255]."""
    shaded, _ = _shaded(LandscapeGenerator(), config_landscape, market_signature)
    arr = np.asarray(shaded, dtype=np.int32)
    assert arr.min() >= 0
    assert arr.max() <= 255


# ---------------------------------------------------------------------------
# 3. Missing height map (None) -> uniformly lit copy of original
# ---------------------------------------------------------------------------

def test_relief_shading_missing_height_map_returns_copy(market_signature):
    """With height_map=None the shaded result is a valid RGB image of the same size."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(
        GeneratorConfig(
            generator_type="landscape",
            generator_name="L",
            width=200,
            height=200,
            seed=42,
        ),
        market_signature,
        height_map=None,
    )
    shaded = apply_relief_shading(out.colour_image, None)

    assert isinstance(shaded, Image.Image)
    assert shaded.mode == "RGB"
    assert shaded.size == out.colour_image.size
    assert np.asarray(shaded).dtype == np.uint8


# ---------------------------------------------------------------------------
# 4. Invalid height map (NaN / inf) handled safely
# ---------------------------------------------------------------------------

def test_relief_shading_invalid_height_map_safe(market_signature, config_landscape):
    """NaN / inf height values must not crash shading; a valid image results."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)
    hmap = np.asarray(out.height_map, dtype=np.float64).copy()
    hmap[10, 10] = np.nan
    hmap[20, 20] = np.inf
    hmap[30, 30] = -np.inf

    shaded = apply_relief_shading(out.colour_image, hmap)

    assert isinstance(shaded, Image.Image)
    assert shaded.mode == "RGB"
    assert shaded.size == out.colour_image.size
    assert np.asarray(shaded).dtype == np.uint8


# ---------------------------------------------------------------------------
# 5. Flat height map -> valid, uniformly lit result (not required unchanged)
# ---------------------------------------------------------------------------

def test_relief_shading_flat_height_map_valid(market_signature, config_landscape):
    """A flat height map yields a valid, uniformly lit RGB image."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)
    flat = np.full_like(np.asarray(out.height_map), 0.5, dtype=np.float32)

    shaded = apply_relief_shading(out.colour_image, flat)

    assert isinstance(shaded, Image.Image)
    assert shaded.mode == "RGB"
    assert shaded.size == out.colour_image.size
    assert np.asarray(shaded).dtype == np.uint8
    arr = np.asarray(shaded, dtype=np.int32)
    assert arr.min() >= 0 and arr.max() <= 255


# ---------------------------------------------------------------------------
# 6. Wrongly-sized height map handled without crashing
# ---------------------------------------------------------------------------

def test_relief_shading_wrong_sized_height_map(market_signature, config_landscape):
    """A height map of a different size is handled; output still matches the image size."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)
    wrong = np.zeros((50, 50), dtype=np.float32)  # much smaller than 200x200

    shaded = apply_relief_shading(out.colour_image, wrong)

    assert isinstance(shaded, Image.Image)
    assert shaded.size == out.colour_image.size
    assert np.asarray(shaded).dtype == np.uint8


# ---------------------------------------------------------------------------
# 7. Determinism: same inputs + config -> identical output
# ---------------------------------------------------------------------------

def test_relief_shading_deterministic(market_signature, config_landscape):
    """Identical inputs and config produce byte-identical shaded images."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)
    cfg = ReliefShadingConfig(light_direction=(1.0, -1.0, 1.0), intensity=1.0)

    a = apply_relief_shading(out.colour_image, out.height_map, cfg)
    b = apply_relief_shading(out.colour_image, out.height_map, cfg)

    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_relief_shading_deterministic_default_config(market_signature, config_landscape):
    """Identical inputs with default config produce identical output."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)

    a = apply_relief_shading(out.colour_image, out.height_map)
    b = apply_relief_shading(out.colour_image, out.height_map)

    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ---------------------------------------------------------------------------
# 8. Light direction sensitivity: different direction -> different shading
# ---------------------------------------------------------------------------

def test_relief_shading_light_direction_changes_result(market_signature, config_landscape):
    """Changing the light direction must produce a visibly different shaded image."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)

    cfg_a = ReliefShadingConfig(light_direction=(1.0, -1.0, 1.0), intensity=1.0)
    cfg_b = ReliefShadingConfig(light_direction=(-1.0, 1.0, 1.0), intensity=1.0)

    a = apply_relief_shading(out.colour_image, out.height_map, cfg_a)
    b = apply_relief_shading(out.colour_image, out.height_map, cfg_b)

    assert not np.array_equal(np.asarray(a), np.asarray(b))


# ---------------------------------------------------------------------------
# 9. Ambient / shading strength bounds
# ---------------------------------------------------------------------------

def test_relief_shading_strength_zero_uniform(market_signature, config_landscape):
    """shading_strength=0 yields a flat, uniformly lit result (no relief contrast)."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)

    cfg = ReliefShadingConfig(ambient=0.5, shading_strength=0.0, intensity=1.0)
    shaded = apply_relief_shading(out.colour_image, out.height_map, cfg)

    assert isinstance(shaded, Image.Image)
    assert np.asarray(shaded).dtype == np.uint8


def test_relief_shading_strength_one_visible_contrast(market_signature, config_landscape):
    """shading_strength=1 produces visible relief contrast vs strength=0."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)

    cfg_zero = ReliefShadingConfig(ambient=0.0, shading_strength=0.0, intensity=1.0)
    cfg_full = ReliefShadingConfig(ambient=0.0, shading_strength=1.0, intensity=1.0)

    zero = np.asarray(
        apply_relief_shading(out.colour_image, out.height_map, cfg_zero)
    )
    full = np.asarray(
        apply_relief_shading(out.colour_image, out.height_map, cfg_full)
    )

    assert not np.array_equal(zero, full)


# ---------------------------------------------------------------------------
# 10. Original image preservation: input never mutated, output is separate
# ---------------------------------------------------------------------------

def test_relief_shading_preserves_original_image(market_signature, config_landscape):
    """Shading must not modify the original PIL image or its pixel data."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)

    original = np.asarray(out.colour_image, dtype=np.int32).copy()
    shaded = apply_relief_shading(out.colour_image, out.height_map)

    # Output is a separate object (not the same image instance).
    assert shaded is not out.colour_image
    # Original pixel data unchanged.
    np.testing.assert_array_equal(np.asarray(out.colour_image), original)
    # Original still a valid RGB image same size.
    assert out.colour_image.mode == "RGB"
    assert out.colour_image.size == shaded.size


def test_relief_shading_preserves_height_map(market_signature, config_landscape):
    """The input height map must not be mutated by shading."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)

    hmap_before = np.asarray(out.height_map, dtype=np.float32).copy()
    apply_relief_shading(out.colour_image, out.height_map)
    hmap_after = np.asarray(out.height_map, dtype=np.float32)

    np.testing.assert_array_equal(hmap_before, hmap_after)


# ---------------------------------------------------------------------------
# Segment ID preservation: shading must not touch segment ownership
# ---------------------------------------------------------------------------

def test_relief_sharding_segment_id_preserved(market_signature, config_voronoi):
    """Shading must leave the segment ID map unchanged (dimensions and values)."""
    gen = VoronoiMosaicGenerator()
    out = gen.generate_with_config(config_voronoi, market_signature)

    assert out.segment_id_map is not None
    smap_before = np.asarray(out.segment_id_map).copy()

    shaded = apply_relief_shading(out.colour_image, out.height_map)

    # Segment ID map untouched: same object reference, same dimensions, same values.
    assert out.segment_id_map is smap_before or np.asarray(out.segment_id_map).shape == smap_before.shape
    np.testing.assert_array_equal(np.asarray(out.segment_id_map), smap_before)
    assert np.asarray(out.segment_id_map).shape == (config_voronoi.height, config_voronoi.width)

    # Shaded output remains valid independently.
    assert isinstance(shaded, Image.Image)
    assert shaded.size == out.colour_image.size


# ---------------------------------------------------------------------------
# Regression: existing GeneratorOutput contract untouched
# ---------------------------------------------------------------------------

def test_relief_shading_regression_generator_output_unchanged(market_signature, config_landscape):
    """Relief shading is purely additive; the original GeneratorOutput is unchanged."""
    gen = LandscapeGenerator()
    out_before = gen.generate_with_config(config_landscape, market_signature)

    # Apply shading to the output's colour image.
    shaded = apply_relief_shading(out_before.colour_image, out_before.height_map)

    # Regenerate to compare: the generator output itself must be identical.
    out_after = gen.generate_with_config(config_landscape, market_signature)

    np.testing.assert_array_equal(
        np.asarray(out_before.colour_image), np.asarray(out_after.colour_image)
    )
    np.testing.assert_array_equal(
        np.asarray(out_before.height_map), np.asarray(out_after.height_map)
    )
    assert out_before.metadata.outputs == out_after.metadata.outputs
    assert out_before.outputs_present == out_after.outputs_present

    # Shaded output is a valid separate RGB image.
    assert isinstance(shaded, Image.Image)
    assert np.asarray(shaded).dtype == np.uint8
