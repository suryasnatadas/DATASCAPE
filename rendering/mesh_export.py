"""
DATASCAPE - 3D Mesh Export (GLB / STL)
======================================

Exports generated 3D artwork meshes as downloadable GLB and STL files.

Design goals
------------
* **No new dependencies.** GLB is written with a small self-contained binary
  writer (geometry + per-vertex colours via ``COLOR_0``). STL uses PyVista's
  built-in binary STL writer.
* **Graceful degradation.** Missing PyVista/VTK, missing meshes, invalid
  geometry, and export failures are handled without crashing the app.
* **Colour preservation.** GLB stores per-vertex RGB colours (when the mesh
  carries them). STL is geometry-only and does **not** preserve artwork
  colours; this limitation is stated clearly.
* **Resolution cap.** Exports use the mesh's available resolution and respect
  the existing 512 x 512 maximum.
* **Safe temp files.** Outputs are written to temporary files and returned as
  bytes, ready for :func:`streamlit.download_button`. No stray files are left
  in the project directory.

Exporters
---------
* ``export_mesh_to_glb_bytes`` — binary GLB (``.glb``) with geometry + colours
* ``export_mesh_to_stl_bytes`` — binary STL (``.stl``), geometry only
* ``export_scene_to_bytes`` — convenience wrapping a 3D scene dict
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
from typing import Any, Dict, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Optional PyVista import (guarded so 2D DATASCAPE works without it)
# ---------------------------------------------------------------------------

try:
    import pyvista as pv  # type: ignore

    _PYVISTA_AVAILABLE = True
except Exception:  # ImportError, VTK runtime errors, missing DLLs, etc.
    pv = None  # type: ignore
    _PYVISTA_AVAILABLE = False

# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------

MAX_EXPORT_POINTS = 512 * 512  # 262,144 points — matches the 512x512 export cap

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
GLB_CHUNK_JSON = 0
GLB_CHUNK_BIN = 1


# ---------------------------------------------------------------------------
# Mesh -> geometry helpers
# ---------------------------------------------------------------------------

def _mesh_to_triangulated(mesh: Any) -> Any:
    """Triangulate a PyVista mesh so every cell is a triangle.

    Returns the triangulated mesh, or ``None`` if PyVista is unavailable or
    triangulation fails.
    """
    if not _PYVISTA_AVAILABLE or mesh is None:
        return None
    try:
        return mesh.triangulate()
    except Exception:
        return None


def _extract_arrays(tri: Any) -> Optional[Dict[str, np.ndarray]]:
    """Extract vertex positions, triangle indices, and optional RGB colours.

    Returns ``None`` if the mesh has no usable geometry.
    """
    if tri is None:
        return None
    try:
        points = np.asarray(tri.points, dtype=np.float64)
    except Exception:
        return None
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        return None
    n_points = int(points.shape[0])

    # Triangle connectivity. After triangulate() the connectivity lives in
    # ``cells`` (flat array of [npts, p0, p1, p2, ...]).
    faces_flat = None
    for attr in ("cells", "faces"):
        try:
            candidate = np.asarray(getattr(tri, attr))
            if candidate.size:
                faces_flat = candidate
                break
        except Exception:
            continue
    if faces_flat is None:
        return None

    indices: list = []
    offset = 0
    while offset < faces_flat.size:
        try:
            npts = int(faces_flat[offset])
        except (IndexError, ValueError, TypeError):
            break
        if npts == 3 and offset + 3 < faces_flat.size:
            indices.extend(
                [int(faces_flat[offset + 1]),
                 int(faces_flat[offset + 2]),
                 int(faces_flat[offset + 3])]
            )
            offset += 4
        else:
            # Skip non-triangular cells (should not occur after triangulate).
            offset += 1 + max(0, npts)

    if len(indices) == 0:
        return None

    # Validate all indices are in range.
    idx_arr = np.asarray(indices, dtype=np.uint32)
    if idx_arr.size == 0 or int(idx_arr.max()) >= n_points:
        return None

    result: Dict[str, np.ndarray] = {
        "positions": points.astype(np.float32),
        "indices": idx_arr,
    }

    # Per-vertex colours (original artwork RGB transferred onto vertices).
    try:
        if "RGB" in tri.point_data:
            rgb = np.asarray(tri.point_data["RGB"], dtype=np.uint8)
            if rgb.ndim == 2 and rgb.shape[1] >= 3 and rgb.shape[0] == n_points:
                result["colors"] = rgb[:, :3]
    except Exception:
        result.pop("colors", None)

    return result


# ---------------------------------------------------------------------------
# Minimal binary GLB writer (no external dependencies)
# ---------------------------------------------------------------------------

def _glb_header(json_bytes: bytes, bin_bytes: bytes) -> bytes:
    """Assemble a binary GLB (glTF 2.0) file from JSON and binary chunks."""
    def chunk(data: bytes, chunk_type: int) -> bytes:
        return struct.pack("<II", len(data), chunk_type) + data

    header = struct.pack("<4sII", GLB_MAGIC, GLB_VERSION,
                         12 + len(chunk(json_bytes, GLB_CHUNK_JSON))
                         + len(chunk(bin_bytes, GLB_CHUNK_BIN)))
    return header + chunk(json_bytes, GLB_CHUNK_JSON) + chunk(bin_bytes, GLB_CHUNK_BIN)


def _build_glb_json(
    positions: np.ndarray,
    indices: np.ndarray,
    colors: Optional[np.ndarray],
    has_colors: bool,
) -> Tuple[bytes, bytes]:
    """Build the JSON and BIN chunks for a GLB file.

    Returns ``(json_bytes, bin_bytes)``.
    """
    n_points = int(positions.shape[0])
    n_indices = int(indices.shape[0])

    # Lay out binary buffers.
    pos_bytes = positions.tobytes()
    idx_bytes = indices.tobytes()
    col_bytes = colors.tobytes() if has_colors else b""

    buffer_views = []
    accessors = []
    byte_offset = 0

    def add_view(data: bytes, target: Optional[int], component_type: int,
                 count: int, type_str: str) -> int:
        nonlocal byte_offset
        view_idx = len(buffer_views)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(data),
            **({"target": target} if target is not None else {}),
        })
        accessors.append({
            "bufferView": view_idx,
            "byteOffset": 0,
            "componentType": component_type,
            "count": count,
            "type": type_str,
        })
        byte_offset += len(data)
        return view_idx

    # POSITION accessor (target 34962 = ARRAY_BUFFER)
    pos_view = add_view(pos_bytes, 34962, 5126, n_points, "VEC3")  # FLOAT
    # INDICES accessor (target 34963 = ELEMENT_ARRAY_BUFFER)
    idx_view = add_view(idx_bytes, 34963, 5125, n_indices, "SCALAR")  # UNSIGNED_INT

    mesh_attrs = {"POSITION": pos_view}
    if has_colors:
        col_view = add_view(col_bytes, 34962, 5121, n_points, "VEC3")  # UNSIGNED_BYTE
        mesh_attrs["COLOR_0"] = col_view

    gltf = {
        "asset": {"version": "2.0", "generator": "DATASCAPE 3D Export"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{
            "primitives": [{
                "attributes": mesh_attrs,
                "indices": idx_view,
                "mode": 4,  # TRIANGLES
            }]
        }],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": byte_offset}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    # Pad JSON to 4-byte alignment.
    pad = (-len(json_bytes)) % 4
    json_bytes += b" " * pad

    bin_bytes = pos_bytes + idx_bytes + col_bytes
    # Pad BIN to 4-byte alignment.
    pad = (-len(bin_bytes)) % 4
    bin_bytes += b"\x00" * pad

    return json_bytes, bin_bytes


def export_mesh_to_glb_bytes(mesh: Any) -> Optional[bytes]:
    """Export a PyVista mesh to binary GLB bytes.

    Parameters
    ----------
    mesh:
        A PyVista mesh (PolyData / StructuredGrid / UnstructuredGrid) with
        per-vertex RGB colours in ``point_data["RGB"]`` (optional).

    Returns
    -------
    bytes or None
        Binary GLB data, or ``None`` if PyVista is unavailable, the mesh is
        missing/invalid, or export fails.
    """
    if not _PYVISTA_AVAILABLE or mesh is None:
        return None

    try:
        n_points = int(mesh.n_points)
    except Exception:
        return None
    if n_points == 0 or n_points > MAX_EXPORT_POINTS:
        return None

    tri = _mesh_to_triangulated(mesh)
    if tri is None:
        return None

    arrays = _extract_arrays(tri)
    if arrays is None:
        return None

    positions = arrays["positions"]
    indices = arrays["indices"]
    colors = arrays.get("colors")
    has_colors = colors is not None

    try:
        json_bytes, bin_bytes = _build_glb_json(
            positions, indices, colors, has_colors
        )
        return _glb_header(json_bytes, bin_bytes)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# STL export (PyVista / VTK built-in binary STL)
# ---------------------------------------------------------------------------

def export_mesh_to_stl_bytes(mesh: Any) -> Optional[bytes]:
    """Export a PyVista mesh to binary STL bytes.

    STL is geometry-only: artwork colours are **not** preserved. Callers
    should present this limitation to the user.

    Parameters
    ----------
    mesh:
        A PyVista mesh to export.

    Returns
    -------
    bytes or None
        Binary STL data, or ``None`` if PyVista is unavailable, the mesh is
        missing/invalid, or export fails.
    """
    if not _PYVISTA_AVAILABLE or mesh is None:
        return None

    try:
        n_points = int(mesh.n_points)
    except Exception:
        return None
    if n_points == 0 or n_points > MAX_EXPORT_POINTS:
        return None

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as f:
            tmp_path = f.name
        # PyVista's STL writer only accepts PolyData. A triangulated mesh may
        # be an UnstructuredGrid, so extract its surface to a PolyData first.
        export_mesh = mesh
        try:
            if type(mesh).__name__ != "PolyData":
                export_mesh = mesh.extract_surface(algorithm="dataset_surface")
        except Exception:
            export_mesh = mesh
        export_mesh.save(tmp_path)  # PyVista binary STL writer
        with open(tmp_path, "rb") as f:
            data = f.read()
        return data
    except Exception:
        return None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Scene-level convenience wrappers
# ---------------------------------------------------------------------------

def export_scene_to_glb_bytes(scene: Optional[Dict[str, Any]]) -> Optional[bytes]:
    """Export a 3D scene dict (from :func:`rendering.mesh_generator.build_3d_scene`)
    to GLB bytes. Reads ``scene["mesh"]``."""
    if scene is None:
        return None
    return export_mesh_to_glb_bytes(scene.get("mesh"))


def export_scene_to_stl_bytes(scene: Optional[Dict[str, Any]]) -> Optional[bytes]:
    """Export a 3D scene dict to STL bytes. Reads ``scene["mesh"]``."""
    if scene is None:
        return None
    return export_mesh_to_stl_bytes(scene.get("mesh"))


def mesh_export_summary(mesh: Any) -> Dict[str, Any]:
    """Return a plain summary of a mesh's export suitability (for UI display).

    Never raises. Reports whether GLB and/or STL export are available and
    whether colours can be preserved.
    """
    summary: Dict[str, Any] = {
        "pyvista_available": _PYVISTA_AVAILABLE,
        "mesh_present": mesh is not None,
        "n_points": None,
        "within_export_cap": False,
        "glb_available": False,
        "stl_available": False,
        "colours_preserved": False,
        "note": None,
    }

    if not _PYVISTA_AVAILABLE:
        summary["note"] = (
            "PyVista/VTK not installed. Install with "
            "`pip install -r requirements-3d.txt` to enable 3D export."
        )
        return summary

    if mesh is None:
        summary["note"] = "No mesh available for export."
        return summary

    try:
        n_points = int(mesh.n_points)
    except Exception:
        summary["note"] = "The mesh could not be inspected."
        return summary

    summary["n_points"] = n_points
    summary["within_export_cap"] = 0 < n_points <= MAX_EXPORT_POINTS
    summary["glb_available"] = summary["within_export_cap"]
    summary["stl_available"] = summary["within_export_cap"]

    # Colours preserved in GLB only if the mesh carries an RGB array.
    try:
        has_rgb = "RGB" in mesh.point_data
    except Exception:
        has_rgb = False
    summary["colours_preserved"] = bool(has_rgb and summary["within_export_cap"])

    if not summary["within_export_cap"]:
        if n_points == 0:
            summary["note"] = "The mesh is empty and cannot be exported."
        else:
            summary["note"] = (
                f"The mesh exceeds the {MAX_EXPORT_POINTS:,} point export cap "
                f"({n_points:,} points)."
            )
    elif not has_rgb:
        summary["note"] = (
            "Export available. STL is geometry-only (no colours). GLB will "
            "include geometry only because the mesh carries no per-vertex colours."
        )
    else:
        summary["note"] = (
            "Export available. GLB preserves per-vertex artwork colours. "
            "STL is geometry-only (no colours)."
        )

    return summary
