"""
Unit tests for Phase 4: Art DNA Recipe System.

Covers:
  * RecipeEntry / ArtDNARecipe construction and serialization
  * JSON save / load round-trip
  * Deterministic recipe_id: same config + signature + decisions => same id
  * Different seed or signature => different recipe_id / entries
  * Collector captures actual ArtisticMapper decisions (not reconstructed)
  * generate_with_config attaches a recipe to GeneratorOutput
  * Backward compatibility: map_to_visuals / canvas_to_output without collector
  * Extensibility: generator_specific field for future per-generator decisions
"""

from pathlib import Path
import json
import tempfile
import numpy as np
import pytest

from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.category_extractor import extract_with_category
from core.generator_config import GeneratorConfig, canvas_to_output
from core.artistic_mapper import ArtisticMapper
from core.art_dna_recipe import (
    RecipeEntry,
    ArtDNARecipe,
    RecipeCollector,
    save_recipe,
    load_recipe,
    build_recipe,
)
from generators.base_generator import BaseArtGenerator
from generators.flow_field import FlowFieldGenerator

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
def config():
    return GeneratorConfig(
        generator_type="flow_field",
        generator_name="Vector Flow Field",
        width=1200,
        height=1200,
        seed=42,
    )


# ---------------------------------------------------------------------------
# RecipeEntry / ArtDNARecipe construction & serialization
# ---------------------------------------------------------------------------

def test_recipe_entry_to_from_dict():
    entry = RecipeEntry(
        source_feature="volatility",
        actual_value=0.73,
        mapping_rule="clip(volatility * 0.75 + variance * 0.5, 0.05, 0.95)",
        target_parameter="turbulence",
        resulting_value=0.68,
        source_segment="Close column",
        source_positions=[0, 1, 2],
    )
    d = entry.to_dict()
    assert d["source_feature"] == "volatility"
    assert d["actual_value"] == 0.73
    assert d["resulting_value"] == 0.68
    assert d["source_positions"] == [0, 1, 2]

    restored = RecipeEntry.from_dict(d)
    assert restored.source_feature == "volatility"
    assert restored.resulting_value == 0.68
    assert restored.source_positions == [0, 1, 2]


def test_art_dna_recipe_to_from_dict(config, market_signature):
    recipe = build_recipe(
        config,
        market_signature,
        entries=[
            RecipeEntry(
                source_feature="entropy",
                actual_value=market_signature.entropy,
                mapping_rule="800 + entropy * 3200",
                target_parameter="density",
                resulting_value=3246,
            )
        ],
    )
    d = recipe.to_dict()
    assert d["recipe_id"]
    assert d["generator_type"] == "flow_field"
    assert d["seed"] == 42
    assert len(d["entries"]) == 1

    restored = ArtDNARecipe.from_dict(d)
    assert restored.recipe_id == recipe.recipe_id
    assert restored.generator_type == "flow_field"
    assert restored.entries[0].source_feature == "entropy"


# ---------------------------------------------------------------------------
# JSON save / load round-trip
# ---------------------------------------------------------------------------

def test_save_load_recipe_round_trip(config, market_signature):
    recipe = build_recipe(
        config,
        market_signature,
        entries=[
            RecipeEntry(
                source_feature="volatility",
                actual_value=market_signature.volatility,
                mapping_rule="clip(volatility * 0.75 + variance * 0.5, 0.05, 0.95)",
                target_parameter="turbulence",
                resulting_value=0.7,
            )
        ],
    )
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        tmp_path = f.name
    try:
        save_recipe(recipe, tmp_path)
        loaded = load_recipe(tmp_path)
        assert loaded.to_dict() == recipe.to_dict()
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_recipe_deterministic(config, market_signature):
    """Same config + signature => same recipe_id and identical entries."""
    c1 = RecipeCollector()
    ArtisticMapper.map_to_visuals(
        market_signature,
        palette_choice=config.palette_choice,
        seed=config.seed,
        recipe_collector=c1,
    )
    r1 = c1.build_recipe(config, market_signature)

    c2 = RecipeCollector()
    ArtisticMapper.map_to_visuals(
        market_signature,
        palette_choice=config.palette_choice,
        seed=config.seed,
        recipe_collector=c2,
    )
    r2 = c2.build_recipe(config, market_signature)

    assert r1.recipe_id == r2.recipe_id
    assert [e.to_dict() for e in r1.entries] == [e.to_dict() for e in r2.entries]


def test_recipe_different_seed_changes_id(config, market_signature):
    """Different seed => different recipe_id (decision inputs differ)."""
    cfg_a = GeneratorConfig(
        generator_type="flow_field",
        generator_name="Flow Field",
        width=1200,
        height=1200,
        seed=1,
    )
    cfg_b = GeneratorConfig(
        generator_type="flow_field",
        generator_name="Flow Field",
        width=1200,
        height=1200,
        seed=2,
    )

    c1 = RecipeCollector()
    ArtisticMapper.map_to_visuals(
        market_signature, palette_choice="auto", seed=cfg_a.seed,
        recipe_collector=c1,
    )
    r1 = c1.build_recipe(cfg_a, market_signature)

    c2 = RecipeCollector()
    ArtisticMapper.map_to_visuals(
        market_signature, palette_choice="auto", seed=cfg_b.seed,
        recipe_collector=c2,
    )
    r2 = c2.build_recipe(cfg_b, market_signature)

    assert r1.recipe_id != r2.recipe_id


def test_recipe_different_signature_changes_entries(config, market_signature, text_signature):
    """Different signature => different mapping entries."""
    c1 = RecipeCollector()
    ArtisticMapper.map_to_visuals(
        market_signature, palette_choice="auto", seed=config.seed,
        recipe_collector=c1,
    )
    r1 = c1.build_recipe(config, market_signature)

    c2 = RecipeCollector()
    ArtisticMapper.map_to_visuals(
        text_signature, palette_choice="auto", seed=config.seed,
        recipe_collector=c2,
    )
    r2 = c2.build_recipe(config, text_signature)

    # Same generator type, same seed, different data => different decisions.
    assert r1.recipe_id != r2.recipe_id
    assert len(r1.entries) == len(r2.entries)
    # At least one entry differs (e.g. palette or density).
    assert [e.to_dict() for e in r1.entries] != [e.to_dict() for e in r2.entries]


# ---------------------------------------------------------------------------
# Collector captures actual ArtisticMapper decisions
# ---------------------------------------------------------------------------

def test_collector_captures_mapper_decisions(market_signature, config):
    """Entries reflect real mapper decisions, including palette/turbulence/etc."""
    collector = RecipeCollector()
    ArtisticMapper.map_to_visuals(
        market_signature,
        palette_choice="auto",
        seed=config.seed,
        recipe_collector=collector,
    )
    assert len(collector.entries) > 0

    targets = {e.target_parameter for e in collector.entries}
    assert "palette" in targets
    assert "density" in targets
    assert "turbulence" in targets
    assert "symmetry_folds" in targets

    # Every entry has a mapping rule and a resulting value.
    for e in collector.entries:
        assert e.mapping_rule
        assert e.resulting_value is not None


# ---------------------------------------------------------------------------
# generate_with_config attaches a recipe
# ---------------------------------------------------------------------------

def test_generate_with_config_attaches_recipe(market_signature, config):
    gen = FlowFieldGenerator()
    out = gen.generate_with_config(config, market_signature)

    assert out.metadata.recipe is not None
    assert out.metadata.recipe.recipe_id
    assert len(out.metadata.recipe.entries) > 0
    assert out.metadata.recipe.generator_type == "flow_field"
    assert out.metadata.recipe.seed == config.seed


def test_generate_with_config_recipe_deterministic(market_signature, config):
    gen = FlowFieldGenerator()
    out_a = gen.generate_with_config(config, market_signature)
    out_b = gen.generate_with_config(config, market_signature)
    assert out_a.metadata.recipe.recipe_id == out_b.metadata.recipe.recipe_id


# ---------------------------------------------------------------------------
# Backward compatibility: no collector / no recipe
# ---------------------------------------------------------------------------

def test_map_to_visuals_without_collector_unchanged(market_signature, config):
    """Calling map_to_visuals without a collector still works and returns params."""
    params = ArtisticMapper.map_to_visuals(
        market_signature,
        palette_choice=config.palette_choice,
        seed=config.seed,
    )
    assert params.density > 0
    assert 0.0 <= params.turbulence <= 1.0


def test_canvas_to_output_without_recipe(market_signature, config):
    """canvas_to_output with recipe=None remains valid (backward compatible)."""
    from rendering.canvas import Canvas
    canvas = Canvas(width=100, height=100)
    out = canvas_to_output(canvas, config, market_signature)
    assert out.metadata.recipe is None
    out.validate()


def test_legacy_generate_unaffected(market_signature, config):
    """Legacy generate() still returns a Canvas with no recipe involvement."""
    from rendering.canvas import Canvas
    from core.artistic_mapper import VisualParameters
    params = ArtisticMapper.map_to_visuals(
        market_signature, palette_choice=config.palette_choice, seed=config.seed
    )
    canvas = FlowFieldGenerator().generate(
        market_signature, params, width=config.width, height=config.height
    )
    assert isinstance(canvas, Canvas)


# ---------------------------------------------------------------------------
# Extensibility: generator_specific field
# ---------------------------------------------------------------------------

def test_generator_specific_field_supported(config, market_signature):
    """recipe.generator_specific can hold future per-generator decisions."""
    recipe = build_recipe(
        config,
        market_signature,
        entries=[],
        generator_specific={
            "voronoi_seed_count": 450,
            "voronoi_spiral_turns": 6.5,
        },
    )
    assert recipe.generator_specific["voronoi_seed_count"] == 450
    assert recipe.generator_specific["voronoi_spiral_turns"] == 6.5

    # Survives JSON round-trip
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        tmp_path = f.name
    try:
        save_recipe(recipe, tmp_path)
        loaded = load_recipe(tmp_path)
        assert loaded.generator_specific["voronoi_seed_count"] == 450
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Source positions traced from DataSignature
# ---------------------------------------------------------------------------

def test_source_positions_preserved(market_signature, config):
    """Entries with matching source_feature carry source_positions from signature."""
    collector = RecipeCollector()
    ArtisticMapper.map_to_visuals(
        market_signature,
        palette_choice="auto",
        seed=config.seed,
        recipe_collector=collector,
    )
    # density entry is driven by entropy; entropy positions should be present.
    density_entries = [e for e in collector.entries if e.target_parameter == "density"]
    assert density_entries, "expected a density entry"
    assert density_entries[0].source_positions == market_signature.source_positions.get(
        "entropy", []
    )
