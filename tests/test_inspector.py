"""
Unit tests for Milestone 3: Art DNA Inspector.

Covers:
  * Recipe display: recipe ID, seed, generator configuration, canvas size
  * Source features and values from mapping entries
  * Mapping rules: source feature/value, mapping rule, target parameter,
    resulting value
  * Traceability: source segment references and source positions
  * Missing / incomplete / None recipes handled gracefully
  * format_value helper for display

Tests are pure data-extraction tests (no Streamlit, no browser).
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from core.data_loader import DataLoader
from core.data_signature import DataSignature
from core.feature_extractor import FeatureExtractor
from core.generator_config import GeneratorConfig, GeneratorOutput, GeneratorMetadata
from core.art_dna_recipe import RecipeEntry, ArtDNARecipe, build_recipe
from core.artistic_mapper import VisualParameters
from rendering.canvas import Canvas
from ui.inspector import (
    gather_recipe_data,
    format_value,
    render_recipe_inspector,
)

SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


# --------------------------------------------------------------------------- fixtures

@pytest.fixture
def market_signature():
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    return FeatureExtractor.extract(loaded)


@pytest.fixture
def config():
    return GeneratorConfig(
        generator_type="flow_field",
        generator_name="Vector Flow Field",
        width=1200,
        height=1200,
        seed=42,
    )


@pytest.fixture
def full_recipe(config, market_signature):
    """A complete recipe with entries, segment refs and source positions."""
    return build_recipe(
        config,
        market_signature,
        entries=[
            RecipeEntry(
                source_feature="entropy",
                actual_value=market_signature.entropy,
                mapping_rule="800 + entropy * 3200",
                target_parameter="density",
                resulting_value=3246,
                source_segment="n/a (aggregate metric)",
                source_positions=list(market_signature.source_positions.get("entropy", []))[:3],
            ),
            RecipeEntry(
                source_feature="volatility",
                actual_value=market_signature.volatility,
                mapping_rule="clip(volatility * 0.75 + variance * 0.5, 0.05, 0.95)",
                target_parameter="turbulence",
                resulting_value=0.6,
                source_segment="n/a (aggregate metric)",
                source_positions=list(market_signature.source_positions.get("volatility", []))[:3],
            ),
        ],
        generator_specific={"voronoi_seed_count": 450},
    )


# --------------------------------------------------------------------------- recipe display

def test_gather_recipe_data_identity(full_recipe):
    """Recipe ID, seed, generator config and canvas size are reported."""
    data = gather_recipe_data(recipe=full_recipe)

    assert data["available"] is True
    assert data["recipe_id"]
    assert data["generator_type"] == "flow_field"
    assert data["generator_name"] == "Vector Flow Field"
    assert data["seed"] == 42
    assert data["canvas_width"] == 1200
    assert data["canvas_height"] == 1200
    assert data["config_hash"]
    assert data["created_at"]


def test_gather_recipe_data_entries(full_recipe):
    """Mapping entries are exposed for display."""
    data = gather_recipe_data(recipe=full_recipe)

    assert len(data["entries"]) == 2
    entry = data["entries"][0]
    assert entry["source_feature"] == "entropy"
    assert entry["target_parameter"] == "density"
    assert entry["resulting_value"] == 3246
    assert entry["mapping_rule"]
    assert isinstance(entry["source_positions"], list)


# --------------------------------------------------------------------------- source features & values

def test_source_features_and_values(full_recipe, market_signature):
    """Source features carry their actual recorded values."""
    data = gather_recipe_data(recipe=full_recipe)

    features = {e["source_feature"] for e in data["entries"]}
    assert "entropy" in features
    assert "volatility" in features

    entropy_entry = next(e for e in data["entries"] if e["source_feature"] == "entropy")
    assert entropy_entry["actual_value"] == market_signature.entropy


# --------------------------------------------------------------------------- mapping rules

def test_mapping_rules_exposed(full_recipe):
    """Each entry exposes source feature/value, rule, target param, value."""
    data = gather_recipe_data(recipe=full_recipe)

    for entry in data["entries"]:
        assert entry["source_feature"]
        assert entry["actual_value"] is not None
        assert entry["mapping_rule"]
        assert entry["target_parameter"]
        assert entry["resulting_value"] is not None


# --------------------------------------------------------------------------- traceability

def test_traceability_segment_refs(full_recipe, market_signature):
    """Source segment references from the recipe are exposed."""
    data = gather_recipe_data(recipe=full_recipe)

    assert isinstance(data["segment_refs"], dict)
    assert isinstance(data["source_positions"], dict)


def test_format_value_numbers_and_none():
    """format_value formats numbers and never invents a substitute for None."""
    assert format_value(0.73) == "0.73"
    assert format_value(3246) == "3246"
    assert format_value(None) == "<em>not recorded</em>"
    assert format_value("obsidian_gold") == "obsidian_gold"


# --------------------------------------------------------------------------- missing / incomplete recipes

def test_gather_recipe_data_none_recipe():
    """No recipe supplied -> unavailable, no crash."""
    data = gather_recipe_data(recipe=None, output=None)

    assert data["available"] is False
    assert data["unavailable_note"] is not None
    assert data["recipe_id"] is None
    assert data["entries"] == []


def test_gather_recipe_data_output_without_recipe():
    """GeneratorOutput with no attached recipe -> unavailable."""
    canvas = Canvas(width=100, height=100)
    config = GeneratorConfig(generator_type="abstract", seed=7)
    signature = DataSignature(
        source_name="synthetic", data_type="tabular"
    )
    output = GeneratorOutput(colour_image=canvas.get_rgb_image(), metadata=None)

    data = gather_recipe_data(recipe=None, output=output)

    assert data["available"] is False
    assert "No Art DNA recipe" in data["unavailable_note"]


def test_gather_recipe_data_output_metadata_recipe(config, market_signature):
    """A recipe attached via GeneratorOutput.metadata.recipe is found."""
    recipe = build_recipe(config, market_signature, entries=[])
    canvas = Canvas(width=100, height=100)
    metadata = GeneratorMetadata(
        generator_name="Test",
        generator_type="abstract",
        seed=42,
        width=100,
        height=100,
        palette="obsidian_gold",
        palette_choice="auto",
        data_source="synthetic",
        data_category=None,
        signature_summary={},
        config_hash="abc",
        generated_at="2026-01-01",
        outputs={},
        recipe=recipe,
    )
    output = GeneratorOutput(
        colour_image=canvas.get_rgb_image(), metadata=metadata
    )

    data = gather_recipe_data(recipe=None, output=output)

    assert data["available"] is True
    assert data["recipe_id"] == recipe.recipe_id


def test_explicit_recipe_takes_precedence_over_output(full_recipe, config, market_signature):
    """When both are supplied, the explicit recipe wins."""
    other = build_recipe(config, market_signature, entries=[])
    canvas = Canvas(width=100, height=100)
    metadata = GeneratorMetadata(
        generator_name="Other",
        generator_type="abstract",
        seed=99,
        width=100,
        height=100,
        palette="obsidian_gold",
        palette_choice="auto",
        data_source="synthetic",
        data_category=None,
        signature_summary={},
        config_hash="xyz",
        generated_at="2026-01-01",
        outputs={},
        recipe=other,
    )
    output = GeneratorOutput(colour_image=canvas.get_rgb_image(), metadata=metadata)

    data = gather_recipe_data(recipe=full_recipe, output=output)

    assert data["available"] is True
    assert data["recipe_id"] == full_recipe.recipe_id
    assert data["seed"] == 42  # full_recipe's seed, not output's 99


# --------------------------------------------------------------------------- render (headless, Streamlit faked)

def test_render_recipe_inspector_unavailable_recipe():
    """Rendering with no recipe shows an info message without crashing."""
    calls = {"info": [], "markdown": [], "caption": []}

    class FakeCol:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def markdown(self, *a, **k):
            calls["markdown"].append((a, k))
        def info(self, *a, **k):
            calls["info"].append((a, k))
        def caption(self, *a, **k):
            calls["caption"].append((a, k))

    class FakeSt:
        def info(self, *a, **k):
            calls["info"].append((a, k))

        def markdown(self, *a, **k):
            calls["markdown"].append((a, k))

        def caption(self, *a, **k):
            calls["caption"].append((a, k))

        def columns(self, n):
            return [FakeCol() for _ in range(n)]

    fake_st = FakeSt()
    with patch.dict("sys.modules", {"streamlit": fake_st}):
        render_recipe_inspector(recipe=None, output=None)

    assert any("No Art DNA recipe" in str(a[0]) for a in calls["info"])


def test_render_recipe_inspector_available_recipe(full_recipe):
    """Rendering an available recipe does not crash and emits sections."""
    calls = {"info": [], "markdown": [], "caption": []}

    class FakeCol:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def markdown(self, *a, **k):
            calls["markdown"].append((a, k))
        def info(self, *a, **k):
            calls["info"].append((a, k))
        def caption(self, *a, **k):
            calls["caption"].append((a, k))

    class FakeSt:
        def info(self, *a, **k):
            calls["info"].append((a, k))

        def markdown(self, *a, **k):
            calls["markdown"].append((a, k))

        def caption(self, *a, **k):
            calls["caption"].append((a, k))

        def columns(self, n):
            return [FakeCol() for _ in range(n)]

    fake_st = FakeSt()
    with patch.dict("sys.modules", {"streamlit": fake_st}):
        render_recipe_inspector(recipe=full_recipe, output=None)

    # All sections rendered: recipe identity, features, mappings, traceability
    joined = "\n".join(str(a[0]) for a in calls["markdown"])
    assert "Recipe Identity" in joined
    assert "Source Features & Values" in joined
    assert "Mapping Rules Applied" in joined
    assert "Source Segment References" in joined
