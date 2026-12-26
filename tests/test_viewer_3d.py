"""
Unit tests for Phase 7 Milestone 1 (Interactive 3D Viewer) and Milestone 2
(Region Inspection: SegmentID + Source References).

Tests run headless — no browser, no Plotly rendering window, no Streamlit
server. Plotly figures are inspected via JSON serialization; Streamlit's
``plotly_chart`` and optional ``streamlit-plotly-events`` are faked via
``unittest.mock`` so selection paths are exercised without a running app.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import plotly.graph_objects as go
import pytest

from core.data_loader import DataLoader
from core.data_signature import DataSignature
from core.feature_extractor import FeatureExtractor
from core.generator_config import GeneratorConfig
from generators.landscape_generator import LandscapeGenerator
from rendering.mesh_generator import MeshConfig, build_mesh_from_height_map, pyvista_available
from ui.viewer_3d import (
    MAX_VIEWER_POINTS,
    REF_REGION,
    REF_ROW,
    REF_UNAVAILABLE,
    _parse_triangle_faces,
    map_source_references,
    mesh_to_plotly_figure,
    parse_selection_point_index,
    render_3d_viewer,
    resolve_segment_ids,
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


def _build_mesh(config, signature, transfer_segment_ids=True, segment_id_map=None):
    """Build a mesh from a Landscape output; returns (mesh, output).

    ``segment_id_map`` can be supplied directly (e.g. synthetic) to test
    meshes that carry SegmentID data even when the generator doesn't produce
    one (Landscape has no segment map).
    """
    out = LandscapeGenerator().generate_with_config(config, signature)
    mesh = build_mesh_from_height_map(
        out.height_map,
        out.colour_image,
        segment_id_map,
        config=MeshConfig(
            resolution=256,
            transfer_colour=True,
            transfer_segment_ids=transfer_segment_ids and segment_id_map is not None,
        ),
    )
    return mesh, out


# ===========================================================================
# Milestone 1: Viewer tests
# ===========================================================================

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


def test_parse_triangle_faces_two_triangles():
    """A flat PyVista faces array of two triangles parses to i, j, k."""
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

    assert mesh_to_plotly_figure(mesh, max_points=1) is None


# ---------------------------------------------------------------------------
# render_3d_viewer (Streamlit component) - Milestone 1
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


def test_render_3d_viewer_pyvista_missing_degrades(market_signature, config_landscape):
    """When PyVista is unavailable, render_3d_viewer degrades without crashing."""
    mesh, _ = _build_mesh(config_landscape, market_signature)

    fake_st, calls = _fake_streamlit()
    with patch.dict("sys.modules", {"streamlit": fake_st}):
        with patch("ui.viewer_3d.pyvista_available", return_value=False):
            result = render_3d_viewer(mesh=mesh)

    assert result is None
    assert len(calls["info"]) >= 1


# ===========================================================================
# Milestone 2: Region Inspection tests
# ===========================================================================

# --- Selection parsing ---

def test_parse_selection_none():
    """None / empty selection returns None."""
    assert parse_selection_point_index(None) is None
    assert parse_selection_point_index({}) is None


def test_parse_selection_streamlit_plotly_events_style():
    """Flat dict with point_index / pointIndex parses correctly."""
    assert parse_selection_point_index({"point_index": 7}) == 7
    assert parse_selection_point_index({"pointIndex": 3}) == 3
    assert parse_selection_point_index({"index": 5}) == 5
    assert parse_selection_point_index({"point_index": "abc"}) is None


def test_parse_selection_native_on_select_style():
    """Streamlit native on_select payload parses the first point index."""
    payload = {"selection": {"points": [{"index": 12}]}}
    assert parse_selection_point_index(payload) == 12

    payload2 = {"selection": {"points": [{"point_index": 9}]}}
    assert parse_selection_point_index(payload2) == 9

    assert parse_selection_point_index({"selection": {"points": []}}) is None


# --- Segment ID resolution ---

@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_resolve_segment_ids_present(market_signature, config_landscape):
    """A mesh with SegmentID array resolves selected vertex ids."""
    segment_id_map = np.zeros((300, 300), dtype=np.int32)
    segment_id_map[150:, :] = 1  # bottom half is segment 1
    mesh, _ = _build_mesh(
        config_landscape, market_signature, segment_id_map=segment_id_map
    )
    assert mesh is not None

    result = resolve_segment_ids(mesh, (0, 1, 2))
    assert result["present"] is True
    assert result["count"] == 3
    assert "0" in result["resolved"]
    assert all(isinstance(v, int) for v in result["resolved"].values())
    assert isinstance(result["unique"], list)


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_resolve_segment_ids_missing_array(market_signature, config_landscape):
    """A mesh without SegmentID array returns present=False (no crash)."""
    mesh, _ = _build_mesh(config_landscape, market_signature, transfer_segment_ids=False)
    assert mesh is not None

    result = resolve_segment_ids(mesh, (0, 1))
    assert result["present"] is False
    assert result["count"] == 0
    assert result["error"] is not None


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_resolve_segment_ids_none_mesh():
    """None mesh returns present=False."""
    result = resolve_segment_ids(None, (0,))
    assert result["present"] is False


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_resolve_segment_ids_out_of_range_skipped(market_signature, config_landscape):
    """Out-of-range indices are skipped without crashing."""
    segment_id_map = np.zeros((300, 300), dtype=np.int32)
    mesh, _ = _build_mesh(
        config_landscape, market_signature, segment_id_map=segment_id_map
    )
    assert mesh is not None
    n = mesh.n_points

    result = resolve_segment_ids(mesh, (0, n, n + 5, -1))
    assert result["count"] == 1  # only index 0 is valid


# --- Source reference mapping ---

def _make_scene(recipe_id="recipe-123", generator_type="landscape", seed=42,
                segment_refs=None, source_positions=None):
    """Build a scene dict with traceability summary."""
    sig_summary = {}
    if segment_refs is not None:
        sig_summary["segment_refs"] = segment_refs
    if source_positions is not None:
        sig_summary["source_positions"] = source_positions
    return {
        "mesh": None,
        "recipe_id": recipe_id,
        "generator_type": generator_type,
        "seed": seed,
        "signature_summary": sig_summary,
    }


def test_map_source_references_region_level():
    """Region-level references only -> level 'region'."""
    scene = _make_scene(
        segment_refs={"primary_series": "column 'Close' of 'market_volatility.csv'"},
        source_positions={},
    )
    result = map_source_references(scene, segment_id=3)

    assert result["unavailable"] is False
    assert result["level"] == REF_REGION
    assert result["segment_id"] == 3
    assert len(result["references"]) == 1
    assert result["references"][0]["type"] == REF_REGION
    assert result["references"][0]["series"] == "primary_series"
    assert result["recipe_id"] == "recipe-123"


def test_map_source_references_row_level_preferred():
    """Row-level references take precedence over region-level."""
    scene = _make_scene(
        segment_refs={"primary_series": "column 'Close' of 'market_volatility.csv'"},
        source_positions={"primary_series": [0, 5, 10]},
    )
    result = map_source_references(scene, segment_id=7)

    assert result["level"] == REF_ROW
    row_entries = [r for r in result["references"] if r["type"] == REF_ROW]
    assert len(row_entries) == 1
    assert row_entries[0]["positions"] == [0, 5, 10]
    assert row_entries[0]["count"] == 3


def test_map_source_references_none_scene():
    """None scene returns unavailable."""
    result = map_source_references(None, segment_id=3)
    assert result["unavailable"] is True
    assert result["level"] == REF_UNAVAILABLE
    assert result["references"] == []


def test_map_source_references_no_traceability():
    """Scene with mesh but no signature_summary -> unavailable."""
    scene = {"mesh": None, "recipe_id": None}
    result = map_source_references(scene, segment_id=3)
    assert result["unavailable"] is True


def test_map_source_references_none_segment_id():
    """None segment_id still maps references, just with segment_id=None."""
    scene = _make_scene(
        segment_refs={"primary_series": "column 'Close' of 'file.csv'"},
        source_positions={},
    )
    result = map_source_references(scene, segment_id=None)
    assert result["unavailable"] is False
    assert result["segment_id"] is None
    assert result["level"] == REF_REGION


# --- render_3d_viewer selection integration ---

def _fake_streamlit_with_on_select(selection_payload=None):
    """Fake streamlit module whose plotly_chart supports on_select."""
    calls = {"plotly_chart": [], "caption": [], "info": []}

    class FakePlotlyState:
        def __init__(self, sel):
            self.selection = sel

    class FakeSt:
        def info(self, *a, **k):
            calls["info"].append((a, k))

        def caption(self, *a, **k):
            calls["caption"].append((a, k))

        def plotly_chart(self, figure, use_container_width=True, key=None,
                         on_select="ignore", selection_mode="points"):
            calls["plotly_chart"].append((figure, dict(
                use_container_width=use_container_width, key=key,
                on_select=on_select, selection_mode=selection_mode)))
            if selection_payload is not None:
                return FakePlotlyState(selection_payload)
            return None

    return FakeSt(), calls


def _fake_streamlit_no_on_select():
    """Fake streamlit module whose plotly_chart lacks on_select."""
    calls = {"plotly_chart": [], "caption": [], "info": []}

    class FakeSt:
        def info(self, *a, **k):
            calls["info"].append((a, k))

        def caption(self, *a, **k):
            calls["caption"].append((a, k))

        def plotly_chart(self, *a, **k):
            calls["plotly_chart"].append((a, k))
            return None

    return FakeSt(), calls


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_render_3d_viewer_selection_with_segment(market_signature, config_landscape):
    """A selection resolves to segment IDs and source references."""
    segment_id_map = np.zeros((300, 300), dtype=np.int32)
    segment_id_map[150:, :] = 1
    mesh, _ = _build_mesh(
        config_landscape, market_signature, segment_id_map=segment_id_map
    )
    assert mesh is not None

    scene = {
        "mesh": mesh,
        "generator_type": "landscape",
        "seed": 42,
        "n_points": int(mesh.n_points),
        "recipe_id": "recipe-abc",
        "signature_summary": {
            "segment_refs": {"primary_series": "column 'Close' of 'market_volatility.csv'"},
            "source_positions": {"primary_series": [0, 5, 10]},
        },
    }

    fake_st, calls = _fake_streamlit_with_on_select(
        selection_payload={"selection": {"points": [{"index": 0}]}}
    )
    with patch.dict("sys.modules", {"streamlit": fake_st}):
        result = render_3d_viewer(scene=scene)

    assert result is not None
    assert result["selection"] == {"selection": {"points": [{"index": 0}]}}
    assert result["point_index"] == 0
    assert result["segment_ids"]["present"] is True
    assert result["source_references"]["unavailable"] is False
    assert result["source_references"]["level"] == REF_ROW


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_render_3d_viewer_selection_no_segment_array(market_signature, config_landscape):
    """Selection on a mesh without SegmentIDs degrades gracefully."""
    mesh, _ = _build_mesh(config_landscape, market_signature, segment_id_map=None)
    assert mesh is not None

    scene = {"mesh": mesh, "generator_type": "landscape", "seed": 42}

    fake_st, calls = _fake_streamlit_with_on_select(
        selection_payload={"selection": {"points": [{"index": 0}]}}
    )
    with patch.dict("sys.modules", {"streamlit": fake_st}):
        result = render_3d_viewer(scene=scene)

    assert result is not None
    assert result["point_index"] == 0
    assert result["segment_ids"]["present"] is False
    assert result["source_references"]["unavailable"] is True


@pytest.mark.skipif(not pyvista_available(), reason="PyVista not installed")
def test_render_3d_viewer_no_selection(market_signature, config_landscape):
    """Without selection, viewer renders chart and returns None (back-compat)."""
    mesh, _ = _build_mesh(config_landscape, market_signature, segment_id_map=None)
    assert mesh is not None

    fake_st, calls = _fake_streamlit_with_on_select(selection_payload=None)
    with patch.dict("sys.modules", {"streamlit": fake_st}):
        result = render_3d_viewer(
            scene={"mesh": mesh, "generator_type": "landscape", "seed": 42}
        )

    assert result is None
    assert len(calls["plotly_chart"]) == 1


def test_render_3d_viewer_no_mesh_shows_message_m2():
    """No mesh -> info message, None result (back-compat)."""
    fake_st, calls = _fake_streamlit_no_on_select()
    with patch.dict("sys.modules", {"streamlit": fake_st}):
        result = render_3d_viewer(mesh=None)

    assert result is None
    assert len(calls["info"]) >= 1
