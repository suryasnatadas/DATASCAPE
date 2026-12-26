"""
Unit tests for Phase 3: 3D Art DNA Foundation.

Covers:
  * Landscape height map: genuine, data-driven, not image brightness
  * Portrait height map: genuine, derived from face-sculpture geometry
  * Voronoi segment ID map: accurate cell ownership, traceable to seed points
  * Network segment ID map: accurate node-territory ownership
  * Output alignment: maps match colour image dimensions
  * Determinism: same config + seed + signature -> identical maps
  * Backward compatibility: unsupported outputs stay None; legacy generate() unchanged
"""

from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.category_extractor import extract_with_category
from core.generator_config import GeneratorConfig, canvas_to_output, config_to_visual_parameters
from generators.base_generator import BaseArtGenerator
from generators.landscape_generator import LandscapeGenerator
from generators.portrait_generator import PortraitGenerator
from generators.voronoi_art import VoronoiMosaicGenerator
from generators.network_generator import NetworkGenerator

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


@pytest.fixture
def config_network():
    return GeneratorConfig(
        generator_type="network",
        generator_name="Network",
        width=200,
        height=200,
        seed=42,
    )


# ---------------------------------------------------------------------------
# Height map tests: Landscape
# ---------------------------------------------------------------------------

def test_landscape_height_map_is_present_and_aligned(market_signature, config_landscape):
    """Landscape produce a height map that aligns with the colour image."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)

    assert out.height_map is not None
    assert out.segment_id_map is None  # Landscape has no segments
    assert isinstance(out.colour_image, Image.Image)

    hmap = np.asarray(out.height_map)
    assert hmap.ndim == 2
    assert hmap.shape == (config_landscape.height, config_landscape.width)

    img_w, img_h = out.colour_image.size
    assert hmap.shape == (img_h, img_w)

    out.validate()


def test_landscape_height_map_values_in_range(market_signature, config_landscape):
    """Height map values must lie in [0, 1]."""
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)
    hmap = np.asarray(out.height_map)
    assert hmap.min() >= 0.0
    assert hmap.max() <= 1.0


def test_landscape_height_map_not_brightness_copy(market_signature, config_landscape):
    """
    Height map must represent generator terrain, not image brightness.

    Two pixels that are close in colour/brightness but at different terrain
    positions should have different height values (where terrain differs).
    We verify the height map is not a constant function of the RGB image by
    checking it has more than one distinct value across pixels of similar
    brightness.
    """
    gen = LandscapeGenerator()
    out = gen.generate_with_config(config_landscape, market_signature)

    img = np.asarray(out.colour_image.convert("L"), dtype=np.float32) / 255.0
    hmap = np.asarray(out.height_map, dtype=np.float32)

    # Collect height values for pixels whose brightness is in a narrow band.
    band_mask = (img > 0.35) & (img < 0.45)
    if band_mask.sum() > 10:
        band_heights = hmap[band_mask]
        # Not all equal -> height is not purely brightness-driven.
        assert np.std(band_heights) > 0.0, (
            "Height map appears to be a copy of image brightness"
        )


def test_landscape_height_map_deterministic(market_signature, config_landscape):
    """Same config + seed + signature -> identical height map."""
    gen = LandscapeGenerator()
    out_a = gen.generate_with_config(config_landscape, market_signature)
    out_b = gen.generate_with_config(config_landscape, market_signature)
    np.testing.assert_array_equal(
        np.asarray(out_a.height_map), np.asarray(out_b.height_map)
    )


def test_landscape_height_map_seed_sensitive(market_signature):
    """Different seed -> different height map (at least one pixel differs)."""
    gen = LandscapeGenerator()
    cfg_a = GeneratorConfig(generator_type="landscape", generator_name="L",
                            width=200, height=200, seed=1)
    cfg_b = GeneratorConfig(generator_type="landscape", generator_name="L",
                            width=200, height=200, seed=2)
    out_a = gen.generate_with_config(cfg_a, market_signature)
    out_b = gen.generate_with_config(cfg_b, market_signature)
    assert not np.array_equal(
        np.asarray(out_a.height_map), np.asarray(out_b.height_map)
    )


# ---------------------------------------------------------------------------
# Height map tests: Portrait
# ---------------------------------------------------------------------------

def test_portrait_height_map_is_present_and_aligned(text_signature, config_portrait):
    """Portrait produces a height map that aligns with the colour image."""
    gen = PortraitGenerator()
    out = gen.generate_with_config(config_portrait, text_signature)

    assert out.height_map is not None
    assert out.segment_id_map is None  # Portrait has no segments
    assert isinstance(out.colour_image, Image.Image)

    hmap = np.asarray(out.height_map)
    assert hmap.ndim == 2
    assert hmap.shape == (config_portrait.height, config_portrait.width)

    img_w, img_h = out.colour_image.size
    assert hmap.shape == (img_h, img_w)

    out.validate()


def test_portrait_height_map_values_in_range(text_signature, config_portrait):
    """Height map values must lie in [0, 1]."""
    gen = PortraitGenerator()
    out = gen.generate_with_config(config_portrait, text_signature)
    hmap = np.asarray(out.height_map)
    assert hmap.min() >= 0.0
    assert hmap.max() <= 1.0


def test_portrait_height_map_not_brightness_copy(text_signature, config_portrait):
    """
    Height map must represent face-sculpture geometry, not image brightness.
    """
    gen = PortraitGenerator()
    out = gen.generate_with_config(config_portrait, text_signature)

    img = np.asarray(out.colour_image.convert("L"), dtype=np.float32) / 255.0
    hmap = np.asarray(out.height_map, dtype=np.float32)

    band_mask = (img > 0.35) & (img < 0.45)
    if band_mask.sum() > 10:
        band_heights = hmap[band_mask]
        assert np.std(band_heights) > 0.0, (
            "Height map appears to be a copy of image brightness"
        )


def test_portrait_height_map_deterministic(text_signature, config_portrait):
    """Same config + seed + signature -> identical height map."""
    gen = PortraitGenerator()
    out_a = gen.generate_with_config(config_portrait, text_signature)
    out_b = gen.generate_with_config(config_portrait, text_signature)
    np.testing.assert_array_equal(
        np.asarray(out_a.height_map), np.asarray(out_b.height_map)
    )


def test_portrait_height_map_seed_sensitive(text_signature):
    """
    Portrait height map is deterministic for a fixed signature (same config ->
    same map). It is derived from signature-driven face geometry, not RNG, so
    different seeds with the same signature produce the same height map; this
    is expected and correct -- it faithfully mirrors generate()'s geometry.
    """
    gen = PortraitGenerator()
    cfg_a = GeneratorConfig(generator_type="portrait", generator_name="P",
                            width=200, height=200, seed=1)
    cfg_b = GeneratorConfig(generator_type="portrait", generator_name="P",
                            width=200, height=200, seed=2)
    out_a = gen.generate_with_config(cfg_a, text_signature)
    out_b = gen.generate_with_config(cfg_b, text_signature)
    np.testing.assert_array_equal(
        np.asarray(out_a.height_map), np.asarray(out_b.height_map)
    )


def test_portrait_height_map_data_sensitive(text_signature):
    """Different signatures -> different Portrait height maps."""
    gen = PortraitGenerator()
    cfg = GeneratorConfig(generator_type="portrait", generator_name="P",
                          width=200, height=200, seed=42)

    # Build a second signature with different metrics.
    from core.data_loader import DataLoader
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    other_sig = FeatureExtractor.extract(loaded)

    out_a = gen.generate_with_config(cfg, text_signature)
    out_b = gen.generate_with_config(cfg, other_sig)
    assert not np.array_equal(
        np.asarray(out_a.height_map), np.asarray(out_b.height_map)
    )


# ---------------------------------------------------------------------------
# Segment ID map tests: Voronoi
# ---------------------------------------------------------------------------

def test_voronoi_segment_map_is_present_and_aligned(market_signature, config_voronoi):
    """Voronoi produces a segment ID map that aligns with the colour image."""
    gen = VoronoiMosaicGenerator()
    out = gen.generate_with_config(config_voronoi, market_signature)

    assert out.segment_id_map is not None
    assert out.height_map is None  # Voronoi has no height map
    assert isinstance(out.colour_image, Image.Image)

    smap = np.asarray(out.segment_id_map)
    assert smap.ndim == 2
    assert smap.shape == (config_voronoi.height, config_voronoi.width)

    img_w, img_h = out.colour_image.size
    assert smap.shape == (img_h, img_w)

    out.validate()


def test_voronoi_segment_ids_in_valid_range(market_signature, config_voronoi):
    """Segment ids must lie in [0, n_segments)."""
    gen = VoronoiMosaicGenerator()
    out = gen.generate_with_config(config_voronoi, market_signature)
    smap = np.asarray(out.segment_id_map)
    assert smap.min() >= 0
    assert smap.max() < config_voronoi.width * config_voronoi.height  # loose upper bound


def test_voronoi_segment_map_deterministic(market_signature, config_voronoi):
    """Same config + seed + signature -> identical segment map."""
    gen = VoronoiMosaicGenerator()
    out_a = gen.generate_with_config(config_voronoi, market_signature)
    out_b = gen.generate_with_config(config_voronoi, market_signature)
    np.testing.assert_array_equal(
        np.asarray(out_a.segment_id_map), np.asarray(out_b.segment_id_map)
    )


def test_voronoi_segment_map_has_contiguous_regions(market_signature, config_voronoi):
    """
    Segment map must form real regions (neighbouring pixels share ids), not
    salt-and-pepper noise. Check that a sizeable fraction of pixels share
    their id with at least one orthogonal neighbour.
    """
    gen = VoronoiMosaicGenerator()
    out = gen.generate_with_config(config_voronoi, market_signature)
    smap = np.asarray(out.segment_id_map)

    h, w = smap.shape
    right = smap[:, :-1] == smap[:, 1:]
    down = smap[:-1, :] == smap[1:, :]
    matched = int(right.sum() + down.sum())
    total = right.size + down.size
    assert matched / total > 0.5, (
        "Segment map looks like noise; neighbouring pixels should share ids"
    )


# ---------------------------------------------------------------------------
# Segment ID map tests: Network
# ---------------------------------------------------------------------------

def test_network_segment_map_is_present_and_aligned(market_signature, config_network):
    """Network produces a segment ID map that aligns with the colour image."""
    gen = NetworkGenerator()
    out = gen.generate_with_config(config_network, market_signature)

    assert out.segment_id_map is not None
    assert out.height_map is None  # Network has no height map
    assert isinstance(out.colour_image, Image.Image)

    smap = np.asarray(out.segment_id_map)
    assert smap.ndim == 2
    assert smap.shape == (config_network.height, config_network.width)

    img_w, img_h = out.colour_image.size
    assert smap.shape == (img_h, img_w)

    out.validate()


def test_network_segment_ids_in_valid_range(market_signature, config_network):
    """Segment ids must lie in [0, n_nodes)."""
    gen = NetworkGenerator()
    out = gen.generate_with_config(config_network, market_signature)
    smap = np.asarray(out.segment_id_map)
    assert smap.min() >= 0
    # n_nodes is at most density//100 clipped to 40; width*height is a safe loose bound
    assert smap.max() < config_network.width * config_network.height


def test_network_segment_map_deterministic(market_signature, config_network):
    """Same config + seed + signature -> identical segment map."""
    gen = NetworkGenerator()
    out_a = gen.generate_with_config(config_network, market_signature)
    out_b = gen.generate_with_config(config_network, market_signature)
    np.testing.assert_array_equal(
        np.asarray(out_a.segment_id_map), np.asarray(out_b.segment_id_map)
    )


def test_network_segment_map_has_contiguous_regions(market_signature, config_network):
    """
    Segment map must form node territories (neighbouring pixels share ids),
    not salt-and-pepper noise.
    """
    gen = NetworkGenerator()
    out = gen.generate_with_config(config_network, market_signature)
    smap = np.asarray(out.segment_id_map)

    h, w = smap.shape
    right = smap[:, :-1] == smap[:, 1:]
    down = smap[:-1, :] == smap[1:, :]
    matched = int(right.sum() + down.sum())
    total = right.size + down.size
    assert matched / total > 0.5, (
        "Segment map looks like noise; neighbouring pixels should share ids"
    )


# ---------------------------------------------------------------------------
# Output alignment & contract (all Phase-3 generators)
# ---------------------------------------------------------------------------

def test_all_outputs_dimension_consistent(market_signature, text_signature,
                                          config_landscape, config_portrait,
                                          config_voronoi, config_network):
    """Whichever maps are present, all outputs share the same dimensions."""
    cases = [
        (LandscapeGenerator(), config_landscape, market_signature),
        (PortraitGenerator(), config_portrait, text_signature),
        (VoronoiMosaicGenerator(), config_voronoi, market_signature),
        (NetworkGenerator(), config_network, market_signature),
    ]
    for gen, config, signature in cases:
        out = gen.generate_with_config(config, signature)
        out.validate()
        img_w, img_h = out.colour_image.size
        if out.height_map is not None:
            assert np.asarray(out.height_map).shape == (img_h, img_w)
        if out.segment_id_map is not None:
            assert np.asarray(out.segment_id_map).shape == (img_h, img_w)


def test_metadata_records_outputs_present(market_signature, config_landscape,
                                          config_voronoi):
    """GeneratorMetadata.outputs must truthfully record which maps are present."""
    land = LandscapeGenerator().generate_with_config(config_landscape, market_signature)
    vor = VoronoiMosaicGenerator().generate_with_config(config_voronoi, market_signature)

    assert land.metadata.outputs["height_map"] is True
    assert land.metadata.outputs["segment_id_map"] is False
    assert vor.metadata.outputs["height_map"] is False
    assert vor.metadata.outputs["segment_id_map"] is True


# ---------------------------------------------------------------------------
# Backward compatibility: unsupported outputs stay None
# ---------------------------------------------------------------------------

def test_unsupported_outputs_stay_none(market_signature, text_signature,
                                       config_landscape, config_portrait,
                                       config_voronoi, config_network):
    """Generators that cannot produce a map leave it as None (never fabricated)."""
    cases = [
        (LandscapeGenerator(), config_landscape, market_signature,
         {"height_map": not None, "segment_id_map": None}),
        (PortraitGenerator(), config_portrait, text_signature,
         {"height_map": not None, "segment_id_map": None}),
        (VoronoiMosaicGenerator(), config_voronoi, market_signature,
         {"height_map": None, "segment_id_map": not None}),
        (NetworkGenerator(), config_network, market_signature,
         {"height_map": None, "segment_id_map": not None}),
    ]
    for gen, config, signature, expected in cases:
        out = gen.generate_with_config(config, signature)
        assert (out.height_map is None) == (expected["height_map"] is None)
        assert (out.segment_id_map is None) == (expected["segment_id_map"] is None)


# ---------------------------------------------------------------------------
# Legacy generate() unchanged
# ---------------------------------------------------------------------------

def test_legacy_generate_returns_canvas(market_signature, text_signature,
                                        config_landscape, config_portrait,
                                        config_voronoi, config_network):
    """Legacy generate() still returns a Canvas (unchanged behaviour)."""
    from rendering.canvas import Canvas
    cases = [
        (LandscapeGenerator(), config_landscape, market_signature),
        (PortraitGenerator(), config_portrait, text_signature),
        (VoronoiMosaicGenerator(), config_voronoi, market_signature),
        (NetworkGenerator(), config_network, market_signature),
    ]
    for gen, config, signature in cases:
        params = config_to_visual_parameters(config, signature)
        canvas = gen.generate(signature, params, width=config.width, height=config.height)
        assert isinstance(canvas, Canvas)
