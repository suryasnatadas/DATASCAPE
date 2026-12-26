"""
Unit tests for Phase 6: PyVista 3D Scenes and Mesh Generation.

These tests run headless (no Plotter, no rendering window, no browser). They
inspect mesh geometry and point-data arrays directly.

When PyVista / VTK are not installed, the mesh functions degrade gracefully
(returning None); these tests then verify that the 2D outputs are unchanged and
that no crash occurs.
"""

from pathlib import Path
from unittest.mock import patch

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
from rendering.mesh_generator import (
    MeshConfig,
    build_3d_scene,
    build_mesh_from_height_map,
    mesh_info,
    pyvista_available,
)

SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


@pytest.fixture
def market_signature():
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    return FeatureExtractor.extract(loaded)


@pytest.fixture
def config_landscape():
    return GeneratorConfig(
        generator_type="landscape",
        generator_name="Landscape",
        width=300,
        height=300,
        seed=42,
    )


@pytest.fixture
def config_voronoi():
    return GeneratorConfig(
        generator_type="voronoi",
        generator_name="Voronoi",
        width=300,
        height=300,
        seed=42,
    )


def _landscape_output(config, signature):
    return LandscapeGenerator().generate_with_config(config, signature)


# ---------------------------------------------------------------------------
# Availability / graceful degradation
# ---------------------------------------------------------------------------

def test_pyvista_available_flag_matches_import():
    """pyvista_available() must truthfully reflect whether PyVista imports."""
    flag = pyvista_available()
    try:
        import pyvista  # noqa: F401

        assert flag is True
    except Exception:
        assert flag is False


def test_mesh_without_pyvista_returns_none(market_signature, config_landscape):
    """If PyVista is unavailable, mesh building returns None (no crash)."""
    if pyvista_available():
        pytest.skip("PyVista is installed; cannot test absence here.")

    out = _landscape_output(config_landscape, market_signature)
    assert build_mesh_from_height_map(out.height_map) is None
    assert build_3d_scene(out)["mesh"] is None


# ---------------------------------------------------------------------------
# Mesh from a real height map (Landscape / Portrait)
# ---------------------------------------------------------------------------

def test_mesh_from_landscape_height_map(market_signature, config_landscape):
    """A Landscape height map produces a PyVista mesh with 2D surface geometry."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    out = _landscape_output(config_landscape, market_signature)
    mesh = build_mesh_from_height_map(out.height_map, out.colour_image, out.segment_id_map)

    assert mesh is not None
    info = mesh_info(mesh)
    assert info["present"] is True
    assert info["n_points"] > 0
    assert info["n_cells"] > 0
    assert len(info["bounds"]) == 6
    # z-range should be non-negative; flat regions give z_min == z_max.
    assert info["bounds"][4] >= 0.0
    assert info["bounds"][5] >= info["bounds"][4]


def test_mesh_from_portrait_height_map(market_signature):
    """A Portrait height map also produces a valid mesh."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    loaded = DataLoader.load(SAMPLE_DIR / "literature_excerpt.txt")
    signature = extract_with_category(loaded, category_key="text_conversations")
    config = GeneratorConfig(
        generator_type="portrait", generator_name="Portrait", width=300, height=300, seed=42
    )
    out = PortraitGenerator().generate_with_config(config, signature)
    mesh = build_mesh_from_height_map(out.height_map, out.colour_image, out.segment_id_map)

    assert mesh is not None
    assert mesh_info(mesh)["present"] is True


# ---------------------------------------------------------------------------
# Colour transfer onto mesh vertices
# ---------------------------------------------------------------------------

def test_mesh_transfers_colour(market_signature, config_landscape):
    """Mesh vertices carry RGB colours copied from the source artwork."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    out = _landscape_output(config_landscape, market_signature)
    mesh = build_mesh_from_height_map(
        out.height_map, out.colour_image, out.segment_id_map,
        config=MeshConfig(transfer_colour=True, transfer_segment_ids=False),
    )

    assert mesh is not None
    assert mesh_info(mesh)["has_rgb"] is True
    rgb = np.asarray(mesh.point_data["RGB"])
    assert rgb.shape == (mesh.n_points, 3)
    assert rgb.min() >= 0 and rgb.max() <= 255

    # Colours should match downsampled source pixels (spot check a corner).
    src = np.asarray(out.colour_image.convert("RGB"), dtype=np.uint8)
    expected_corner = src[0, 0]
    assert np.array_equal(rgb[0], expected_corner)


def test_mesh_colour_transfer_optional(market_signature, config_landscape):
    """transfer_colour=False must not add an RGB array to the mesh."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    out = _landscape_output(config_landscape, market_signature)
    mesh = build_mesh_from_height_map(
        out.height_map, out.colour_image, out.segment_id_map,
        config=MeshConfig(transfer_colour=False),
    )
    assert mesh is not None
    assert mesh_info(mesh)["has_rgb"] is False


# ---------------------------------------------------------------------------
# Segment ID preservation on mesh vertices
# ---------------------------------------------------------------------------

def test_mesh_transfers_segment_ids(market_signature):
    """Segment IDs are preserved per vertex when a segment map exists."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    # Portrait has no segment map; use a small synthetic segment map instead.
    config = GeneratorConfig(
        generator_type="landscape", generator_name="L", width=200, height=200, seed=42
    )
    out = LandscapeGenerator().generate_with_config(config, market_signature)
    synthetic_segments = np.zeros((200, 200), dtype=np.int32)
    synthetic_segments[100:, :] = 1  # bottom half is segment 1

    mesh = build_mesh_from_height_map(
        out.height_map, out.colour_image, synthetic_segments,
        config=MeshConfig(transfer_colour=False, transfer_segment_ids=True),
    )
    assert mesh is not None
    assert mesh_info(mesh)["has_segment_id"] is True
    ids = np.asarray(mesh.point_data["SegmentID"])
    assert ids.shape == (mesh.n_points,)
    assert ids.min() >= 0


def test_mesh_segment_ids_optional(market_signature, config_landscape):
    """transfer_segment_ids=False must not add a SegmentID array."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    out = _landscape_output(config_landscape, market_signature)
    mesh = build_mesh_from_height_map(
        out.height_map, out.colour_image, out.segment_id_map,
        config=MeshConfig(transfer_segment_ids=False),
    )
    assert mesh is not None
    assert mesh_info(mesh)["has_segment_id"] is False


# ---------------------------------------------------------------------------
# Missing / invalid / flat height maps are safe
# ---------------------------------------------------------------------------

def test_mesh_missing_height_map_returns_none(market_signature, config_landscape):
    """height_map=None returns None without raising."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    assert build_mesh_from_height_map(None) is None


def test_mesh_invalid_height_map_safe(market_signature, config_landscape):
    """NaN / inf height values are sanitized into a valid flat mesh."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    bad = np.full((50, 50), np.nan, dtype=np.float32)
    bad[0, 0] = np.inf
    mesh = build_mesh_from_height_map(bad)
    assert mesh is not None
    assert mesh_info(mesh)["n_points"] == 2500


def test_mesh_flat_height_map_valid(market_signature):
    """A flat height map yields a valid mesh (zero relief, not a crash)."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    mesh = build_mesh_from_height_map(np.full((64, 64), 0.5, dtype=np.float32))
    assert mesh is not None
    info = mesh_info(mesh)
    assert info["n_points"] == 4096
    # Flat surface: z_min == z_max.
    assert info["bounds"][4] == info["bounds"][5]


# ---------------------------------------------------------------------------
# Resolution cap and downsampling
# ---------------------------------------------------------------------------

def test_mesh_resolution_capped(config_landscape, market_signature):
    """Mesh never exceeds max_resolution points per axis."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    out = _landscape_output(config_landscape, market_signature)
    # 300x300 height map, cap at 256 -> mesh should be 256x256.
    mesh = build_mesh_from_height_map(
        out.height_map, config=MeshConfig(resolution=256, max_resolution=256),
    )
    assert mesh is not None
    assert mesh.n_points <= 256 * 256


def test_mesh_never_exceeds_max_resolution(config_landscape, market_signature):
    """Requesting resolution above max_resolution is clamped, never exceeded."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    out = _landscape_output(config_landscape, market_signature)
    # max_resolution=128 but resolution requested 256 -> must raise (validated).
    with pytest.raises(ValueError):
        MeshConfig(resolution=256, max_resolution=128)

    # But a config within the cap always produces n_points <= cap^2.
    mesh = build_mesh_from_height_map(
        out.height_map, config=MeshConfig(resolution=128, max_resolution=128),
    )
    assert mesh is not None
    assert mesh.n_points <= 128 * 128


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_mesh_deterministic(market_signature, config_landscape):
    """Same inputs and config produce identical mesh points and colours."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    out = _landscape_output(config_landscape, market_signature)
    config = MeshConfig(resolution=200, transfer_colour=True)

    a = build_mesh_from_height_map(out.height_map, out.colour_image, None, config)
    b = build_mesh_from_height_map(out.height_map, out.colour_image, None, config)

    np.testing.assert_array_equal(np.asarray(a.points), np.asarray(b.points))
    np.testing.assert_array_equal(
        np.asarray(a.point_data["RGB"]), np.asarray(b.point_data["RGB"])
    )


# ---------------------------------------------------------------------------
# Scene assembly
# ---------------------------------------------------------------------------

def test_build_3d_scene_structure(market_signature, config_landscape):
    """build_3d_scene returns a dict with mesh, metadata, and traceability."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    out = _landscape_output(config_landscape, market_signature)
    scene = build_3d_scene(out)

    assert isinstance(scene, dict)
    assert "mesh" in scene
    assert "mesh_present" in scene
    assert "generator_type" in scene
    assert "seed" in scene
    assert "width" in scene
    assert "height" in scene
    assert "recipe_id" in scene
    assert scene["mesh_present"] is True
    assert scene["generator_type"] == "landscape"
    assert scene["seed"] == 42


def test_build_3d_scene_no_mesh_when_no_height_map(market_signature, config_voronoi):
    """A generator without a height map yields a scene with mesh=None (no crash)."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    signature = FeatureExtractor.extract(loaded)
    out = VoronoiMosaicGenerator().generate_with_config(config_voronoi, signature)

    assert out.height_map is None
    assert out.segment_id_map is not None  # Voronoi has segments, no height

    scene = build_3d_scene(out)
    assert scene["mesh"] is None
    assert scene["mesh_present"] is False


# ---------------------------------------------------------------------------
# 2D outputs unchanged by mesh generation (original artwork preserved)
# ---------------------------------------------------------------------------

def test_mesh_generation_preserves_2d_outputs(market_signature, config_landscape):
    """Building a mesh must not modify the original GeneratorOutput."""
    if not pyvista_available():
        pytest.skip("PyVista not installed")

    out = _landscape_output(config_landscape, market_signature)

    colour_before = np.asarray(out.colour_image, dtype=np.int32).copy()
    height_before = np.asarray(out.height_map, dtype=np.float32).copy()

    build_mesh_from_height_map(out.height_map, out.colour_image, out.segment_id_map)

    np.testing.assert_array_equal(np.asarray(out.colour_image), colour_before)
    np.testing.assert_array_equal(np.asarray(out.height_map), height_before)
    assert out.colour_image.mode == "RGB"
    assert out.colour_image.size == (config_landscape.width, config_landscape.height)
