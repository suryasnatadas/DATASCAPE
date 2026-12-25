"""
Unit tests for Phase 2: Unified Generator Configuration and Output Contract.

Covers:
  * GeneratorConfig defaults and validation (Part A)
  * Deterministic seeds (Part A)
  * Generator compatibility with generate_with_config (Part C)
  * GeneratorOutput structure and dimension consistency (Part B)
  * Invalid / unsupported output handling (Part B)
  * Existing generator behaviour preserved (Part C)
"""

from pathlib import Path
import json

import numpy as np
import pytest
from PIL import Image

from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.artistic_mapper import ArtisticMapper
from core.generator_config import (
    GeneratorConfig,
    GeneratorOutput,
    GeneratorMetadata,
    canvas_to_output,
    config_to_visual_parameters,
    OUTPUT_CONTRACT_SPEC,
)
from generators.base_generator import BaseArtGenerator
from generators.flow_field import FlowFieldGenerator
from generators.voronoi_art import VoronoiMosaicGenerator
from generators.strange_attractor import StrangeAttractorGenerator
from generators.fractal_art import FractalArtGenerator
from generators.geometric_art import GeometricArtGenerator
from generators.particle_art import ParticleArtGenerator
from generators.reaction_diffusion import ReactionDiffusionGenerator
from generators.landscape_generator import LandscapeGenerator
from generators.portrait_generator import PortraitGenerator
from generators.typography_generator import TypographyGenerator
from generators.network_generator import NetworkGenerator


SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"

ALL_GENERATORS = [
    FlowFieldGenerator,
    VoronoiMosaicGenerator,
    StrangeAttractorGenerator,
    FractalArtGenerator,
    GeometricArtGenerator,
    ParticleArtGenerator,
    ReactionDiffusionGenerator,
    LandscapeGenerator,
    PortraitGenerator,
    TypographyGenerator,
    NetworkGenerator,
]


@pytest.fixture
def market_signature():
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    return FeatureExtractor.extract(loaded)


@pytest.fixture
def text_signature():
    loaded = DataLoader.load(SAMPLE_DIR / "literature_excerpt.txt")
    from core.category_extractor import extract_with_category
    return extract_with_category(loaded, category_key="text_conversations")


# --------------------------------------------------------------------------- Part A: Config defaults & validation

def test_config_defaults():
    """Sensible defaults for every field."""
    cfg = GeneratorConfig()
    assert cfg.generator_type == "abstract"
    assert cfg.generator_name == "Generator"
    assert cfg.width == 1200
    assert cfg.height == 1200
    assert cfg.seed == 42
    assert cfg.palette == "obsidian_gold"
    assert cfg.palette_choice == "auto"
    assert cfg.texture_grain == 0.04
    assert cfg.vignette_strength == 0.35
    assert cfg.custom_settings == {}
    assert cfg.data_category is None
    assert cfg.feature_mapping == {}
    assert cfg.segment_processing == {}


def test_config_validation_width():
    with pytest.raises(ValueError, match="width"):
        GeneratorConfig(width=0)
    with pytest.raises(ValueError, match="width"):
        GeneratorConfig(width=99999)
    with pytest.raises(ValueError, match="width"):
        GeneratorConfig(width="1200")
    with pytest.raises(ValueError, match="width"):
        GeneratorConfig(width=True)


def test_config_validation_height():
    with pytest.raises(ValueError, match="height"):
        GeneratorConfig(height=0)
    with pytest.raises(ValueError, match="height"):
        GeneratorConfig(height=-5)
    with pytest.raises(ValueError, match="height"):
        GeneratorConfig(height=1.5)


def test_config_validation_seed():
    with pytest.raises(ValueError, match="seed"):
        GeneratorConfig(seed=-1)
    with pytest.raises(ValueError, match="seed"):
        GeneratorConfig(seed=1.5)
    with pytest.raises(ValueError, match="seed"):
        GeneratorConfig(seed=True)
    # valid
    GeneratorConfig(seed=0)
    GeneratorConfig(seed=12345)


def test_config_validation_palette_choice():
    valid = {"auto", "data_procedural"} | set(__import__("rendering.color_palette", fromlist=["PaletteManager"]).PaletteManager.list_names())
    for choice in valid:
        GeneratorConfig(palette_choice=choice)
    with pytest.raises(ValueError, match="palette_choice"):
        GeneratorConfig(palette_choice="not_a_palette")


def test_config_validation_texture_grain_and_vignette():
    with pytest.raises(ValueError, match="texture_grain"):
        GeneratorConfig(texture_grain=0.5)
    with pytest.raises(ValueError, match="texture_grain"):
        GeneratorConfig(texture_grain=-0.1)
    with pytest.raises(ValueError, match="vignette_strength"):
        GeneratorConfig(vignette_strength=1.5)
    with pytest.raises(ValueError, match="vignette_strength"):
        GeneratorConfig(vignette_strength=-0.1)


def test_config_to_dict_and_from_dict():
    cfg = GeneratorConfig(generator_type="flow_field", seed=7, width=800, height=600)
    data = cfg.to_dict()
    assert isinstance(json.dumps(data), str)
    restored = GeneratorConfig.from_dict(data)
    assert restored.generator_type == cfg.generator_type
    assert restored.seed == cfg.seed
    assert restored.width == cfg.width
    assert restored.height == cfg.height


def test_config_hash_deterministic():
    cfg1 = GeneratorConfig(seed=42, width=1200, height=1200)
    cfg2 = GeneratorConfig(seed=42, width=1200, height=1200)
    cfg3 = GeneratorConfig(seed=99, width=1200, height=1200)
    assert cfg1.config_hash() == cfg2.config_hash()
    assert cfg1.config_hash() != cfg3.config_hash()
    assert len(cfg1.config_hash()) == 16


# --------------------------------------------------------------------------- Part A: Deterministic seeds

def test_config_deterministic_output(market_signature):
    """Same seed + config + data => identical pixels."""
    cfg = GeneratorConfig(generator_type="flow_field", generator_name="Test", width=200, height=200, seed=123)
    gen = FlowFieldGenerator()
    out1 = gen.generate_with_config(cfg, market_signature)
    out2 = gen.generate_with_config(cfg, market_signature)
    assert np.array_equal(np.array(out1.colour_image), np.array(out2.colour_image))


def test_different_seed_produces_different_output(market_signature):
    """Different seed => different artwork (not a hard guarantee, but practically true)."""
    gen = FlowFieldGenerator()
    cfg_a = GeneratorConfig(seed=1, width=150, height=150)
    cfg_b = GeneratorConfig(seed=2, width=150, height=150)
    out_a = gen.generate_with_config(cfg_a, market_signature)
    out_b = gen.generate_with_config(cfg_b, market_signature)
    assert not np.array_equal(np.array(out_a.colour_image), np.array(out_b.colour_image))


# --------------------------------------------------------------------------- Part B: Output structure & dimensions

def test_output_has_colour_image_and_metadata(market_signature):
    cfg = GeneratorConfig(width=200, height=200, seed=42)
    gen = FlowFieldGenerator()
    out = gen.generate_with_config(cfg, market_signature)
    out.validate()

    assert isinstance(out.colour_image, Image.Image)
    assert out.colour_image.size == (200, 200)
    assert out.metadata is not None
    assert out.metadata.seed == 42
    assert out.metadata.width == 200
    assert out.metadata.height == 200
    assert out.metadata.config_hash == cfg.config_hash()
    assert out.outputs_present["colour_image"] is True
    assert out.outputs_present["metadata"] is True


def test_output_height_and_segment_maps_none_phase2(market_signature):
    """Phase 2: no generator fabricates height maps or segment maps."""
    cfg = GeneratorConfig(width=200, height=200, seed=42)
    gen = FlowFieldGenerator()
    out = gen.generate_with_config(cfg, market_signature)
    assert out.height_map is None
    assert out.segment_id_map is None


def test_output_validate_rejects_wrong_dimensions(market_signature):
    """Invalid maps raise ValueError."""
    cfg = GeneratorConfig(width=200, height=200, seed=42)
    gen = FlowFieldGenerator()
    out = gen.generate_with_config(cfg, market_signature)

    # height_map wrong shape -> ValueError
    bad_h = np.zeros((100, 100), dtype=np.float32)
    out.height_map = bad_h
    with pytest.raises(ValueError, match="height_map"):
        out.validate()

    # height_map wrong ndim -> ValueError
    out.height_map = np.zeros((200, 200, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="height_map"):
        out.validate()

    # segment_id_map wrong shape -> ValueError
    out.height_map = None
    bad_s = np.zeros((100, 100), dtype=np.int32)
    out.segment_id_map = bad_s
    with pytest.raises(ValueError, match="segment_id_map"):
        out.validate()

    # segment_id_map wrong ndim -> ValueError
    out.segment_id_map = np.zeros((200, 200, 1), dtype=np.int32)
    with pytest.raises(ValueError, match="segment_id_map"):
        out.validate()

    # Valid output passes
    out.height_map = None
    out.segment_id_map = None
    out.validate()  # should not raise


def test_output_validate_requires_colour_image():
    out = GeneratorOutput(colour_image=None)
    with pytest.raises(ValueError, match="colour_image"):
        out.validate()


def test_output_contract_spec_documented():
    """The contract spec documents all four outputs."""
    assert "colour_image" in OUTPUT_CONTRACT_SPEC
    assert "height_map" in OUTPUT_CONTRACT_SPEC
    assert "segment_id_map" in OUTPUT_CONTRACT_SPEC
    assert "metadata" in OUTPUT_CONTRACT_SPEC
    assert OUTPUT_CONTRACT_SPEC["colour_image"]["always_present"] is True
    assert OUTPUT_CONTRACT_SPEC["height_map"]["always_present"] is False
    assert OUTPUT_CONTRACT_SPEC["segment_id_map"]["always_present"] is False


# --------------------------------------------------------------------------- Part C: Generator compatibility

def test_all_generators_support_generate_with_config(market_signature, text_signature):
    """Every existing generator works through the single-config entry point."""
    signatures = [market_signature, text_signature]
    for gen_cls in ALL_GENERATORS:
        gen = gen_cls()
        cfg = GeneratorConfig(
            generator_type=gen.name.lower().replace(" ", "_"),
            generator_name=gen.name,
            width=150,
            height=150,
            seed=42,
        )
        for sig in signatures:
            out = gen.generate_with_config(cfg, sig)
            out.validate()
            assert isinstance(out.colour_image, Image.Image)
            assert out.colour_image.size == (150, 150)
            assert out.metadata is not None
            assert out.metadata.generator_name == gen.name
            assert out.metadata.seed == 42


def test_generate_with_config_matches_legacy_generate(market_signature):
    """generate_with_config produces the same pixels as the legacy generate path
    when given an equivalent configuration (same palette choice and seed)."""
    sig = market_signature
    palette_choice = "obsidian_gold"
    params = ArtisticMapper.map_to_visuals(sig, palette_choice=palette_choice, seed=42)

    gen = FlowFieldGenerator()
    legacy_canvas = gen.generate(sig, params, width=200, height=200)

    cfg = GeneratorConfig(
        generator_type="flow_field",
        seed=42,
        width=200,
        height=200,
        palette_choice=palette_choice,
    )
    out = gen.generate_with_config(cfg, sig)

    assert np.array_equal(np.array(legacy_canvas.get_rgb_image()), np.array(out.colour_image))


def test_legacy_generate_unchanged(market_signature):
    """Existing generate(signature, params, width, height) still returns a Canvas."""
    sig = market_signature
    params = ArtisticMapper.map_to_visuals(sig, seed=42)
    gen = FlowFieldGenerator()
    canvas = gen.generate(sig, params, width=100, height=100)
    from rendering.canvas import Canvas
    assert isinstance(canvas, Canvas)
    assert canvas.width == 100
    assert canvas.height == 100


def test_output_dimensions_match_config(market_signature):
    for w, h in [(300, 300), (400, 200), (100, 500)]:
        cfg = GeneratorConfig(width=w, height=h, seed=1)
        gen = FlowFieldGenerator()
        out = gen.generate_with_config(cfg, market_signature)
        assert out.size == (w, h)
        assert out.metadata.width == w
        assert out.metadata.height == h


# --------------------------------------------------------------------------- Part C: Existing generator behaviour preserved

def test_existing_generator_determinism(market_signature):
    """Each generator remains deterministic under the legacy path."""
    sig = market_signature
    params = ArtisticMapper.map_to_visuals(sig, seed=42)
    for gen_cls in ALL_GENERATORS:
        gen = gen_cls()
        c1 = gen.generate(sig, params, width=120, height=120)
        c2 = gen.generate(sig, params, width=120, height=120)
        assert np.array_equal(
            np.array(c1.get_rgb_image()), np.array(c2.get_rgb_image())
        ), f"{gen_cls.__name__} is not deterministic"


def test_generator_categories_and_names():
    """Generators still report sensible category/name/description."""
    expected = {
        FlowFieldGenerator: "abstract",
        VoronoiMosaicGenerator: "abstract",
        StrangeAttractorGenerator: "abstract",
        FractalArtGenerator: "abstract",
        GeometricArtGenerator: "abstract",
        ParticleArtGenerator: "abstract",
        ReactionDiffusionGenerator: "abstract",
        LandscapeGenerator: "landscape",
        PortraitGenerator: "portrait",
        TypographyGenerator: "typography",
        NetworkGenerator: "network",
    }
    for gen_cls, cat in expected.items():
        gen = gen_cls()
        assert gen.category == cat
        assert isinstance(gen.name, str) and len(gen.name) > 0
        assert isinstance(gen.description, str) and len(gen.description) > 0

