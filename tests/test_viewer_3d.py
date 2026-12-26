"""
Unit tests for Phase 7 Milestone 1: Interactive 3D Viewer (Plotly).

These tests run headless — no browser, no Plotly rendering window, no Streamlit
server. Plotly figures are inspected via their JSON serialization.

When PyVista / VTK are not installed, the viewer functions degrade gracefully
(returning None); these tests then verify no crash occurs.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import plotly.graph_objects as go
import pytest

from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.generator_config import GeneratorConfig
from generators.landscape_generator import LandscapeGenerator
from rendering.mesh_generator import MeshConfig, build_mesh_from_height_map, pyvista_available
from ui.viewer_3d import (
    MAX_VIEWER_POINTS,
    _parse_triangle_faces,
    mesh_to_plotly_figure,
    render_3d_viewer,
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


def _build_mesh(config, signature):
    """Build a mesh from a Landscape output; returns (mesh, output) or (None, output).

    ``config`` may be a MeshConfig (mesh resolution/colour settings) or a
    GeneratorConfig (used to generate the artwork); a MeshConfig is built from it
    when needed.
    """
    out = LandscapeGenerator().generate_with_config(config, signature)
    mesh_config = config if isinstance(config, MeshConfig) else MeshConfig(
        resolution=256, transfer_colour=True
    )
    mesh = build_mesh_from_height_map(
        out.height_map, out.colour_image, out.segment_id_map, config=mesh_config
    )
    return mesh, out


# ---------------------------------------------------------------------------
# Availability / graceful degradation
# ---------------------------------------------------------------------------

def test_viewer_returns_none_without_pyvista(market_signature, config_landscape):
    """mesh_to_plotly_figure returns None when PyVista is unavailable (no crash)."""
    mesh, _ = _build_mesh(config_landscape, market_signature)
    if pyvista_available():
        assert mesh is not None
    assert mesh_to_plotly_figure(None) is None

    if not pyvista_available():
        assert mesh_to_plotly_figure(mesh) is None


def test_mesh_to_plotly_figure_none_mesh():
    """A None mesh returns None, never raises."""
    assert mesh_to_plotly_figure(None) is None


# ---------------------------------------------------------------------------
# Face parsing
# ---------------------------------------------------------------------------

def test_parse_triangle_faces_two_triangles():
    """A flat PyVista faces array of two triangles parses to i, j, k."""
    # [npts, p0, p1, p2, npts, q0, q1, q2]
    faces = np.array([3, 0, 1, 2, 3, 4, 5, 6], dtype=np.int64)
    i, j, k = _parse_triangle_faces(faces, 2)
    np.testing.assert_array_equal(i, [0, 4])
    np.testing.assert_array_equal(j, [1, 5])
    np.testing.assert_array_equal(k, [2, 6])


def test_parse_triangle_faces_empty():
    """An empty faces array yields empty index arrays."""
    faces = np.array([], dtype=np.int64)
    i, j, k = _parse_triangle_faces(faces, 0)
    assert i.size == 0 and j.size == 0 and k.size == 0


# ---------------------------------------------------------------------------
# mesh_to_plotly_figure with a real PyVista mesh
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_mesh_to_plotly_figure_returns_figure(market_signature, config_landscape):
    """A real mesh converts to a Plotly Figure with a single Mesh3d trace."""
    mesh, _ = _build_mesh(config_landscape, market_signature)
    assert mesh is not None

    fig = mesh_to_plotly_figure(mesh)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert isinstance(fig.data[0], go.Mesh3d)


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_mesh_to_plotly_figure_has_per_vertex_colour(market_signature, config_landscape):
    """The Mesh3d trace carries per-vertex RGB vertexcolor from the artwork."""
    mesh, _ = _build_mesh(config_landscape, market_signature)
    assert mesh is not None
    assert "RGB" in mesh.point_data

    fig = mesh_to_plotly_figure(mesh)
    vc = fig.data[0].vertexcolor
    assert vc is not None
    vc_arr = np.asarray(vc)
    assert vc_arr.shape[0] == mesh.n_points
    assert vc_arr.min() >= 0 and vc_arr.max() <= 255


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_mesh_to_plotly_figure_face_indices_in_range(market_signature, config_landscape):
    """i, j, k face indices are all valid vertex indices."""
    mesh, _ = _build_mesh(config_landscape, market_signature)
    assert mesh is not None

    fig = mesh_to_plotly_figure(mesh)
    trace = fig.data[0]
    n = mesh.n_points
    assert int(np.asarray(trace.i).max()) < n
    assert int(np.asarray(trace.j).max()) < n
    assert int(np.asarray(trace.k).max()) < n


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_mesh_to_plotly_figure_hover_text(market_signature, config_landscape):
    """Every vertex gets a hover text entry (with segment id when present)."""
    mesh, _ = _build_mesh(config_landscape, market_signature)
    assert mesh is not None

    fig = mesh_to_plotly_figure(mesh)
    hover = fig.data[0].hovertext
    assert len(hover) == mesh.n_points
    assert all("X:" in h and "Y:" in h and "Z:" in h for h in hover)


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_figure_serializes_headless(market_signature, config_landscape):
    """The figure can be serialized to JSON without opening a rendering window."""
    mesh, _ = _build_mesh(config_landscape, market_signature)
    assert mesh is not None

    fig = mesh_to_plotly_figure(mesh)
    payload = fig.to_plotly_json()
    assert "data" in payload
    assert len(payload["data"]) == 1
    assert payload["data"][0]["type"] == "mesh3d"


# ---------------------------------------------------------------------------
# Point cap
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_point_cap_below_limit_renders(market_signature, config_landscape):
    """A mesh within the default cap renders a figure."""
    mesh, _ = _build_mesh(config_landscape, market_signature)
    assert mesh is not None
    assert mesh.n_points <= MAX_VIEWER_POINTS

    fig = mesh_to_plotly_figure(mesh, max_points=MAX_VIEWER_POINTS)
    assert fig is not None


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_point_cap_exceeded_returns_none(market_signature, config_landscape):
    """A mesh exceeding max_points returns None instead of a huge browser payload."""
    mesh, _ = _build_mesh(config_landscape, market_signature)
    assert mesh is not None

    # Cap at 1 point: any real mesh exceeds it.
    assert mesh_to_plotly_figure(mesh, max_points=1) is None


# ---------------------------------------------------------------------------
# render_3d_viewer (Streamlit component)
# ---------------------------------------------------------------------------

def _fake_streamlit():
    """Return a fake streamlit module capturing info/plotly_chart calls."""
    calls = {"info": [], "plotly_chart": [], "caption": []}

    class FakeSt:
        def info(self, *args, **kwargs):
            calls["info"].append((args, kwargs))

        def plotly_chart(self, *args, **kwargs):
            calls["plotly_chart"].append((args, kwargs))

        def caption(self, *args, **kwargs):
            calls["caption"].append((args, kwargs))

    return FakeSt(), calls


def test_render_3d_viewer_no_mesh_shows_message(market_signature, config_landscape):
    """With no mesh, render_3d_viewer shows an info message and returns None."""
    fake_st, calls = _fake_streamlit()
    with patch.dict("sys.modules", {"streamlit": fake_st}):
        result = render_3d_viewer(mesh=None)

    assert result is None
    assert len(calls["info"]) >= 1
    assert any("No 3D mesh" in str(a[0]) for a in calls["info"])


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_render_3d_viewer_with_mesh_plots(market_signature, config_landscape):
    """With a usable mesh, render_3d_viewer renders a Plotly chart."""
    mesh, _ = _build_mesh(config_landscape, market_signature)
    assert mesh is not None

    fake_st, calls = _fake_streamlit()
    with patch.dict("sys.modules", {"streamlit": fake_st}):
        result = render_3d_viewer(mesh=mesh)

    assert result is None  # no click in headless test
    assert len(calls["plotly_chart"]) == 1
    # st.plotly_chart(fig, ...) records args=(fig,), so args[0] is the Figure.
    fig_arg = calls["plotly_chart"][0][0][0]
    assert isinstance(fig_arg, go.Figure)


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_render_3d_viewer_scene_metadata_caption(market_signature, config_landscape):
    """A scene dict feeds generator/seed/points into the caption."""
    mesh, out = _build_mesh(config_landscape, market_signature)
    assert mesh is not None

    scene = {
        "mesh": mesh,
        "generator_type": "landscape",
        "seed": 42,
        "n_points": int(mesh.n_points),
        "recipe_id": None,
    }

    fake_st, calls = _fake_streamlit()
    with patch.dict("sys.modules", {"streamlit": fake_st}):
        render_3d_viewer(scene=scene)

    captions = " ".join(str(a[0]) for a in calls["caption"])
    assert "landscape" in captions
    assert "42" in captions


# ---------------------------------------------------------------------------
# Missing / invalid mesh handling
# ---------------------------------------------------------------------------

def test_render_3d_viewer_pyvista_missing_degrades(market_signature, config_landscape):
    """When PyVista is unavailable, render_3d_viewer degrades without crashing."""
    mesh, _ = _build_mesh(config_landscape, market_signature)

    fake_st, calls = _fake_streamlit()
    with patch.dict("sys.modules", {"streamlit": fake_st}):
        # Pretend PyVista is unavailable.
        with patch("ui.viewer_3d.pyvista_available", return_value=False):
            result = render_3d_viewer(mesh=mesh)

    assert result is None
    assert len(calls["info"]) >= 1
