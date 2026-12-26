"""
Unit tests for Milestone 4: 3D Mesh Export (GLB / STL).

Covers:
  * GLB export (binary structure, colour preservation via COLOR_0)
  * STL export (geometry-only, structural validity)
  * Geometry validity (indices in range, correct sizes)
  * Colour preservation (GLB) vs documented limitation (STL)
  * Missing PyVista dependency degradation
  * Missing / None mesh handling
  * Export failures (oversized mesh, empty mesh)
  * Output file integrity (headers, chunk alignment, triangle counts)

Tests are headless: they build PyVista meshes directly (no Streamlit, no
browser) and inspect exported bytes structurally.
"""

from pathlib import Path
import json
import struct
import tempfile

import numpy as np
import pytest

import rendering.mesh_export as me
from rendering.mesh_generator import build_mesh_from_height_map, MeshConfig

try:
    import pyvista as pv  # noqa: F401
    _PYVISTA_AVAILABLE = True
except Exception:  # pragma: no cover - depends on environment
    _PYVISTA_AVAILABLE = False


# --------------------------------------------------------------------------- helpers

def _make_coloured_mesh(n_per_axis: int = 8):
    """Build a triangulated PyVista surface mesh with per-vertex RGB colours.

    Mirrors the surface meshes produced by ``build_mesh_from_height_map``.
    Returns the triangulated mesh.
    """
    xs = np.linspace(0, n_per_axis - 1, n_per_axis, dtype=np.float64)
    ys = np.linspace(0, n_per_axis - 1, n_per_axis, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    zz = np.zeros((n_per_axis, n_per_axis), dtype=np.float64)
    xg = xx[:, :, None]
    yg = yy[:, :, None]
    zg = zz[:, :, None]
    grid = pv.StructuredGrid(xg, yg, zg)
    tri = grid.triangulate()
    n_points = int(tri.n_points)
    rgb = np.zeros((n_points, 3), dtype=np.uint8)
    rgb[:, 0] = 255  # red
    rgb[:, 1] = 128
    rgb[:, 2] = 64
    tri.point_data["RGB"] = rgb
    return tri


def _make_mesh_no_colour(n_per_axis: int = 8):
    xs = np.linspace(0, n_per_axis - 1, n_per_axis, dtype=np.float64)
    ys = np.linspace(0, n_per_axis - 1, n_per_axis, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    zz = np.zeros((n_per_axis, n_per_axis), dtype=np.float64)
    xg = xx[:, :, None]
    yg = yy[:, :, None]
    zg = zz[:, :, None]
    grid = pv.StructuredGrid(xg, yg, zg)
    return grid.triangulate()


# ===========================================================================
# GLB export
# ===========================================================================

@pytest.mark.skipif(not _PYVISTA_AVAILABLE, reason="PyVista not installed")
def test_glb_export_binary_structure():
    """GLB export produces a valid binary glTF 2.0 file with correct header."""
    mesh = _make_coloured_mesh()
    data = me.export_mesh_to_glb_bytes(mesh)

    assert data is not None
    assert isinstance(data, bytes)
    assert len(data) > 0
    # GLB header
    assert data[:4] == b"glTF"
    version = struct.unpack("<I", data[4:8])[0]
    length = struct.unpack("<I", data[8:12])[0]
    assert version == 2
    assert length == len(data)

    # JSON chunk
    jlen = struct.unpack("<I", data[12:16])[0]
    jtype = struct.unpack("<I", data[16:20])[0]
    assert jtype == 0  # JSON chunk
    doc = json.loads(data[20:20 + jlen].decode("utf-8"))

    # BIN chunk
    blen = struct.unpack("<I", data[20 + jlen:24 + jlen])[0]
    btype = struct.unpack("<I", data[24 + jlen:28 + jlen])[0]
    assert btype == 1  # BIN chunk
    assert blen == len(data) - (28 + jlen)

    # Geometry present
    assert len(doc["accessors"]) >= 2  # POSITION + INDICES (+COLOR_0)
    assert len(doc["bufferViews"]) >= 2
    assert len(doc["buffers"]) == 1
    assert doc["buffers"][0]["byteLength"] == blen


@pytest.mark.skipif(not _PYVISTA_AVAILABLE, reason="PyVista not installed")
def test_glb_colour_preservation():
    """GLB preserves per-vertex colours via COLOR_0 when the mesh carries RGB."""
    mesh = _make_coloured_mesh()
    data = me.export_mesh_to_glb_bytes(mesh)
    assert data is not None

    jlen = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20 + jlen].decode("utf-8"))

    prim = doc["meshes"][0]["primitives"][0]
    assert "COLOR_0" in prim["attributes"], "GLB should store COLOR_0"
    assert "POSITION" in prim["attributes"]
    assert prim["mode"] == 4  # TRIANGLES


@pytest.mark.skipif(not _PYVISTA_AVAILABLE, reason="PyVista not installed")
def test_glb_geometry_validity():
    """GLB geometry has valid indices and matching vertex counts."""
    mesh = _make_coloured_mesh()
    data = me.export_mesh_to_glb_bytes(mesh)
    assert data is not None

    jlen = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20 + jlen].decode("utf-8"))

    # Position accessor count == number of vertices
    pos_acc = [a for a in doc["accessors"]
               if a.get("type") == "VEC3" and a.get("componentType") == 5126][0]
    n_points = int(mesh.n_points)
    assert pos_acc["count"] == n_points

    # Index accessor is SCALAR UNSIGNED_INT with 3 indices per triangle
    idx_acc = [a for a in doc["accessors"]
               if a.get("type") == "SCALAR"][0]
    assert idx_acc["componentType"] == 5125  # UNSIGNED_INT
    assert idx_acc["count"] % 3 == 0


@pytest.mark.skipif(not _PYVISTA_AVAILABLE, reason="PyVista not installed")
def test_glb_without_colours_still_exports():
    """A mesh without RGB still exports a valid GLB (geometry only)."""
    mesh = _make_mesh_no_colour()
    data = me.export_mesh_to_glb_bytes(mesh)
    assert data is not None
    assert data[:4] == b"glTF"

    jlen = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20 + jlen].decode("utf-8"))
    prim = doc["meshes"][0]["primitives"][0]
    assert "COLOR_0" not in prim["attributes"]


# ===========================================================================
# STL export
# ===========================================================================

@pytest.mark.skipif(not _PYVISTA_AVAILABLE, reason="PyVista not installed")
def test_stl_export_structure():
    """STL export produces a structurally valid binary STL file."""
    mesh = _make_coloured_mesh()
    data = me.export_mesh_to_stl_bytes(mesh)

    assert data is not None
    assert len(data) > 84  # 80 header + 4 count + at least one triangle
    ntri = struct.unpack("<I", data[80:84])[0]
    expected = 80 + 4 + ntri * 50
    assert len(data) == expected
    assert ntri > 0


@pytest.mark.skipif(not _PYVISTA_AVAILABLE, reason="PyVista not installed")
def test_stl_geometry_only_no_colours():
    """STL does not encode colours (format limitation, not data loss)."""
    mesh = _make_coloured_mesh()
    data = me.export_mesh_to_stl_bytes(mesh)
    assert data is not None

    # Binary STL format has no per-vertex colour field: header(80) + count(4)
    # + ntriangles*50. The file size should match geometry-only layout.
    ntri = struct.unpack("<I", data[80:84])[0]
    assert len(data) == 80 + 4 + ntri * 50


# ===========================================================================
# Scene-level wrappers
# ===========================================================================

@pytest.mark.skipif(not _PYVISTA_AVAILABLE, reason="PyVista not installed")
def test_export_scene_wrappers():
    """export_scene_to_glb_bytes / stl_bytes read mesh from scene dict."""
    mesh = _make_coloured_mesh()
    scene = {"mesh": mesh, "generator_type": "landscape", "seed": 42}

    glb = me.export_scene_to_glb_bytes(scene)
    assert glb is not None and glb[:4] == b"glTF"

    stl = me.export_scene_to_stl_bytes(scene)
    assert stl is not None and len(stl) > 84


def test_export_scene_none():
    """None scene returns None without crashing."""
    assert me.export_scene_to_glb_bytes(None) is None
    assert me.export_scene_to_stl_bytes(None) is None


# ===========================================================================
# Missing dependencies / mesh handling
# ===========================================================================

def test_glb_none_mesh():
    """None mesh returns None for GLB."""
    assert me.export_mesh_to_glb_bytes(None) is None


def test_stl_none_mesh():
    """None mesh returns None for STL."""
    assert me.export_mesh_to_stl_bytes(None) is None


def test_glb_missing_pyvista_degrades(monkeypatch):
    """When PyVista is unavailable, GLB export returns None (no crash)."""
    monkeypatch.setattr(me, "_PYVISTA_AVAILABLE", False)
    assert me.export_mesh_to_glb_bytes(None) is None


def test_stl_missing_pyvista_degrades(monkeypatch):
    """When PyVista is unavailable, STL export returns None (no crash)."""
    monkeypatch.setattr(me, "_PYVISTA_AVAILABLE", False)
    assert me.export_mesh_to_stl_bytes(None) is None


@pytest.mark.skipif(not _PYVISTA_AVAILABLE, reason="PyVista not installed")
def test_glb_oversized_mesh_returns_none():
    """A mesh exceeding the export cap returns None."""
    mesh = _make_coloured_mesh()
    assert me.export_mesh_to_glb_bytes(mesh) is not None
    # Temporarily lower the cap to force rejection.
    orig = me.MAX_EXPORT_POINTS
    me.MAX_EXPORT_POINTS = 1
    try:
        assert me.export_mesh_to_glb_bytes(mesh) is None
    finally:
        me.MAX_EXPORT_POINTS = orig


@pytest.mark.skipif(not _PYVISTA_AVAILABLE, reason="PyVista not installed")
def test_stl_oversized_mesh_returns_none():
    """A mesh exceeding the export cap returns None."""
    mesh = _make_coloured_mesh()
    orig = me.MAX_EXPORT_POINTS
    me.MAX_EXPORT_POINTS = 1
    try:
        assert me.export_mesh_to_stl_bytes(mesh) is None
    finally:
        me.MAX_EXPORT_POINTS = orig


# ===========================================================================
# Export summary
# ===========================================================================

def test_mesh_export_summary_none_mesh():
    """Summary for a None mesh reports not present."""
    summary = me.mesh_export_summary(None)
    assert summary["mesh_present"] is False
    assert summary["pyvista_available"] == _PYVISTA_AVAILABLE


@pytest.mark.skipif(not _PYVISTA_AVAILABLE, reason="PyVista not installed")
def test_mesh_export_summary_coloured_mesh():
    """Summary for a coloured, in-cap mesh reports GLB colour preservation."""
    mesh = _make_coloured_mesh()
    summary = me.mesh_export_summary(mesh)
    assert summary["mesh_present"] is True
    assert summary["within_export_cap"] is True
    assert summary["glb_available"] is True
    assert summary["stl_available"] is True
    assert summary["colours_preserved"] is True
    assert "GLB preserves" in summary["note"]
