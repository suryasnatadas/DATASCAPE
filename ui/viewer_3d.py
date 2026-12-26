"""
DATASCAPE - Interactive 3D Viewer
================================

Browser-based 3D viewing of DATASCAPE meshes using Plotly.

Plotly is used (rather than a live PyVista/VTK window) because it renders
interactively inside Streamlit with no frontend tooling, no external viewer,
and no requirement that users install Blender or another application. Users
can rotate, zoom, pan, and reset the camera using Plotly's built-in toolbar.

The viewer is entirely optional: it imports Plotly lazily and degrades
gracefully when Plotly is not installed, so all existing 2D DATASCAPE
operation is unaffected.

Design goals
------------
* Accurate per-vertex colour: original artwork RGB is transferred onto mesh
  vertices and rendered with Plotly Mesh3d vertex colours (not reduced to a
  single colourscale).
* Browser performance capped: viewer meshes are limited to 256 x 256 points
  (65,536) so the browser stays responsive.
* Graceful degradation: missing or invalid meshes show a clear message
  instead of crashing.
* Headless-safe: no Plotly rendering window is opened; figures are inspected
  as JSON in tests.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import plotly.graph_objects as go

from rendering.mesh_generator import pyvista_available, mesh_info

# ---------------------------------------------------------------------------
# Viewer limits
# ---------------------------------------------------------------------------

MAX_VIEWER_POINTS = 256 * 256  # 65,536 points — browser responsiveness cap

# Keys Plotly / streamlit-plotly-events may use for a selected point index.
_SELECTION_INDEX_KEYS = ("point_index", "pointIndex", "index")

# Reference level labels for source-reference mapping.
REF_REGION = "region"
REF_ROW = "row"
REF_UNAVAILABLE = "unavailable"


# ---------------------------------------------------------------------------
# Mesh -> Plotly conversion
# ---------------------------------------------------------------------------

def _parse_triangle_faces(
    faces_flat: np.ndarray, n_cells: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse a PyVista flat faces array into triangle ``i, j, k`` index arrays.

    PyVista stores cell connectivity as a flat array:
    ``[npts, p0, p1, ..., npts, q0, q1, ...]``. After triangulation every cell
    is a triangle (``npts == 3``), so each cell occupies four entries.
    """
    i_arr = np.empty(n_cells, dtype=np.int32)
    j_arr = np.empty(n_cells, dtype=np.int32)
    k_arr = np.empty(n_cells, dtype=np.int32)

    offset = 0
    for cell in range(n_cells):
        if offset >= faces_flat.size:
            break
        npts = int(faces_flat[offset])
        if npts == 3 and offset + 3 < faces_flat.size:
            i_arr[cell] = int(faces_flat[offset + 1])
            j_arr[cell] = int(faces_flat[offset + 2])
            k_arr[cell] = int(faces_flat[offset + 3])
            offset += 4
        else:
            # Non-triangular cell (should not occur after triangulate); skip.
            offset += 1 + max(0, npts)

    return i_arr, j_arr, k_arr


# ---------------------------------------------------------------------------
# Selection parsing (Milestone 2)
# ---------------------------------------------------------------------------

def parse_selection_point_index(selection: Optional[Dict[str, Any]]) -> Optional[int]:
    """Extract a single selected point index from a selection / click payload.

    Plotly selection payloads vary by capture path:
    * ``streamlit-plotly-events`` returns a dict with ``point_index`` / ``pointIndex``.
    * Streamlit's native ``on_select`` returns ``{"selection": {"points": [...]}}``
      where each point entry may carry an ``index`` or ``point_index``.

    Returns ``None`` for empty or unparseable selections. Only the first selected
    point is used; multi-point selection is not supported by Mesh3d.
    """
    if not selection:
        return None

    # streamlit-plotly-events style: flat dict with an index key.
    for key in _SELECTION_INDEX_KEYS:
        if key in selection and selection[key] is not None:
            try:
                return int(selection[key])
            except (TypeError, ValueError):
                return None

    # Streamlit native on_select style: {"selection": {"points": [{"index": N}, ...]}}
    try:
        points = selection.get("selection", {}).get("points", [])
    except AttributeError:
        points = []
    if isinstance(points, list) and points:
        first = points[0]
        if isinstance(first, dict):
            for key in _SELECTION_INDEX_KEYS:
                if key in first and first[key] is not None:
                    try:
                        return int(first[key])
                    except (TypeError, ValueError):
                        return None

    return None


def resolve_segment_ids(
    mesh: Any, point_indices: Optional[Tuple[int, ...]] = None
) -> Dict[str, Any]:
    """Resolve SegmentID values for selected mesh vertices.

    Parameters
    ----------
    mesh:
        PyVista mesh, optionally carrying ``point_data["SegmentID"]``.
    point_indices:
        Vertex indices to look up. If omitted, all indices are resolved.

    Returns
    -------
    dict
        ``{"present": bool, "count": int, "resolved": {index: segment_id},
        "unique": [sorted unique ids], "error": str or None}``.
        ``present`` is False when the mesh has no SegmentID array.
    """
    result: Dict[str, Any] = {
        "present": False,
        "count": 0,
        "resolved": {},
        "unique": [],
        "error": None,
    }

    if mesh is None:
        result["error"] = "mesh is None"
        return result

    try:
        segment_array = mesh.point_data["SegmentID"]
    except (KeyError, TypeError, AttributeError):
        result["error"] = "no SegmentID array on mesh"
        return result

    if segment_array is None:
        result["error"] = "SegmentID array is None"
        return result

    try:
        ids = np.asarray(segment_array).reshape(-1)
    except Exception as exc:  # pragma: no cover - defensive
        result["error"] = f"could not read SegmentID array: {exc}"
        return result

    n_points = int(mesh.n_points)

    if point_indices is None:
        indices = range(n_points)
    else:
        indices = [i for i in point_indices if 0 <= i < n_points]

    resolved: Dict[str, int] = {}
    unique: set = set()
    for idx in indices:
        try:
            sid = int(ids[idx])
        except (IndexError, ValueError, TypeError):
            continue
        resolved[str(idx)] = sid
        unique.add(sid)

    result["present"] = True
    result["count"] = len(resolved)
    result["resolved"] = resolved
    result["unique"] = sorted(unique)
    return result


def map_source_references(
    scene: Optional[Dict[str, Any]],
    segment_id: Optional[int],
) -> Dict[str, Any]:
    """Map a segment ID to source-reference information from the scene.

    Uses only existing traceability data — never invents row-level references.
    Distinguishes region-level references (always present when available) from
    row-level references (only present when the signature actually carries them).

    Parameters
    ----------
    scene:
        Scene dict from :func:`rendering.mesh_generator.build_3d_scene`. May
        contain ``recipe_id``, ``generator_type``, ``seed`` and a
        ``signature_summary`` carrying ``segment_refs`` / ``source_positions``.
    segment_id:
        The resolved segment ID, or ``None`` when unavailable.

    Returns
    -------
    dict
        ``{"segment_id": int|None, "level": str, "references": [...],
        "unavailable": bool, "note": str}`` where ``level`` is one of
        ``"region"``, ``"row"``, or ``"unavailable"``.
    """
    unavailable: Dict[str, Any] = {
        "segment_id": segment_id,
        "level": REF_UNAVAILABLE,
        "references": [],
        "unavailable": True,
        "note": "no source-reference information available",
    }

    if scene is None:
        return unavailable

    recipe_id = scene.get("recipe_id")
    signature_summary = scene.get("signature_summary") or {}
    segment_refs = signature_summary.get("segment_refs") or {}
    source_positions = signature_summary.get("source_positions") or {}

    # Gather region-level references from the recipe / signature.
    region_refs: list = []
    for series_name, ref in segment_refs.items():
        region_refs.append(
            {
                "series": series_name,
                "reference": ref,
                "type": REF_REGION,
            }
        )

    # Gather row-level references only where positions actually exist.
    row_refs: list = []
    for series_name, positions in source_positions.items():
        if not positions:
            continue
        row_refs.append(
            {
                "series": series_name,
                "positions": list(positions),
                "count": len(positions),
                "type": REF_ROW,
            }
        )

    references = region_refs + row_refs

    if not references:
        return {
            **unavailable,
            "note": "mesh has SegmentIDs but the scene carries no source references",
        }

    level = REF_ROW if row_refs else REF_REGION
    note = (
        f"segment {segment_id} maps to {len(region_refs)} region-level "
        f"reference(s)" if not row_refs else
        f"segment {segment_id} maps to {len(row_refs)} row-level reference(s)"
    )

    return {
        "segment_id": segment_id,
        "level": level,
        "references": references,
        "unavailable": False,
        "note": note,
        "recipe_id": recipe_id,
    }


# ---------------------------------------------------------------------------
# Mesh -> Plotly conversion
# ---------------------------------------------------------------------------

def mesh_to_plotly_figure(
    mesh: Any,
    max_points: int = MAX_VIEWER_POINTS,
) -> Optional[go.Figure]:
    """Convert a PyVista mesh into an interactive Plotly 3D figure.

    Parameters
    ----------
    mesh:
        A :class:`pyvista.PolyData` (or :class:`pyvista.StructuredGrid`) with
        per-vertex RGB colours in ``point_data["RGB"]`` and optional segment
        ids in ``point_data["SegmentID"]``.
    max_points:
        Browser performance cap. Meshes with more points are not rendered;
        returns ``None`` so the caller can show a "mesh too large" message.

    Returns
    -------
    plotly.graph_objects.Figure or None
        An interactive ``Mesh3d`` figure with per-vertex colours, or ``None``
        if the mesh is unusable, PyVista is unavailable, or it exceeds the
        point cap.
    """
    if not pyvista_available() or mesh is None:
        return None

    try:
        n_points = int(mesh.n_points)
    except Exception:
        return None

    if n_points == 0 or n_points > max_points:
        return None

    # Triangulate so every cell is a triangle (Plotly Mesh3d needs i, j, k).
    try:
        tri = mesh.triangulate()
    except Exception:
        return None

    try:
        points = np.asarray(tri.points, dtype=np.float64)  # (n, 3)
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
    except Exception:
        return None

    # Face connectivity. After triangulate() a StructuredGrid becomes an
    # UnstructuredGrid whose connectivity lives in ``cells`` (flat array of
    # [npts, p0, p1, p2, ...]); older PolyData meshes expose ``faces`` instead.
    faces_flat = None
    for attr in ("faces", "cells"):
        try:
            candidate = np.asarray(getattr(tri, attr))
            if candidate.size:
                faces_flat = candidate
                break
        except Exception:
            continue
    if faces_flat is None:
        return None
    try:
        i_arr, j_arr, k_arr = _parse_triangle_faces(faces_flat, int(tri.n_cells))
    except Exception:
        return None

    if i_arr.size == 0:
        return None

    # Per-vertex colours (original artwork RGB transferred onto vertices).
    vertexcolor = None
    try:
        if "RGB" in tri.point_data:
            rgb = np.asarray(tri.point_data["RGB"], dtype=np.uint8)
            if rgb.ndim == 2 and rgb.shape[1] >= 3 and rgb.shape[0] == n_points:
                vertexcolor = rgb[:, :3]
    except Exception:
        vertexcolor = None

    # Segment ids for hover inspection (Milestone 2).
    segment_ids = None
    try:
        if "SegmentID" in tri.point_data:
            segment_ids = np.asarray(tri.point_data["SegmentID"]).reshape(-1)
    except Exception:
        segment_ids = None

    # Build hover text.
    hover_text = []
    for idx in range(n_points):
        sx, sy, sz = x[idx], y[idx], z[idx]
        if segment_ids is not None and idx < len(segment_ids):
            hover_text.append(
                f"Segment: {int(segment_ids[idx])}<br>"
                f"X: {sx:.1f}<br>Y: {sy:.1f}<br>Z: {sz:.1f}"
            )
        else:
            hover_text.append(f"X: {sx:.1f}<br>Y: {sy:.1f}<br>Z: {sz:.1f}")

    mesh_trace = go.Mesh3d(
        x=x,
        y=y,
        z=z,
        i=i_arr,
        j=j_arr,
        k=k_arr,
        vertexcolor=vertexcolor,
        opacity=1.0,
        flatshading=False,
        hovertext=hover_text,
        hoverinfo="text",
        name="Artwork",
    )

    fig = go.Figure(data=[mesh_trace])

    # Default camera: angled above the surface so depth is visible.
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            camera=dict(eye=dict(x=1.4, y=1.4, z=1.2)),
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
        template="plotly_dark",
    )

    return fig


# ---------------------------------------------------------------------------
# Streamlit viewer component
# ---------------------------------------------------------------------------

def render_3d_viewer(
    scene: Optional[Dict[str, Any]] = None,
    mesh: Any = None,
    key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Render the interactive 3D viewer inside a Streamlit page.

    Parameters
    ----------
    scene:
        A scene dictionary from :func:`rendering.mesh_generator.build_3d_scene`.
        If supplied, ``mesh`` is read from ``scene["mesh"]``.
    mesh:
        A PyVista mesh to render directly (used if ``scene`` is not supplied).
    key:
        Optional Streamlit component key.

    Returns
    -------
    dict or None
        Click data from :mod:`streamlit_plotly_events` if that optional
        dependency is installed and the user clicked the mesh; otherwise
        ``None``. Hover tooltips work regardless of this dependency.

    Notes
    -----
    If no usable mesh is available, a helpful message is shown instead of a
    blank space. No Plotly rendering window is opened.
    """
    import streamlit as st

    target_mesh = mesh
    scene_info = {}
    if scene is not None:
        target_mesh = scene.get("mesh", target_mesh)
        scene_info = {
            "generator_type": scene.get("generator_type"),
            "seed": scene.get("seed"),
            "recipe_id": scene.get("recipe_id"),
            "n_points": scene.get("n_points"),
            "bounds": scene.get("bounds"),
        }

    if not pyvista_available():
        st.info(
            "3D viewing requires PyVista and VTK. Install with "
            "`pip install -r requirements-3d.txt`."
        )
        return None

    if target_mesh is None:
        st.info(
            "No 3D mesh available for this artwork. "
            "3D viewing is available for Landscape and Portrait artwork, "
            "which produce genuine height maps."
        )
        return None

    info = mesh_info(target_mesh)
    if not info.get("present"):
        st.info("The 3D mesh could not be built.")
        return None

    if info["n_points"] > MAX_VIEWER_POINTS:
        st.info(
            f"The 3D mesh is too large for the browser viewer "
            f"({info['n_points']:,} points). "
            f"Export a GLB/STL file instead for full-resolution inspection."
        )
        return None

    fig = mesh_to_plotly_figure(target_mesh, max_points=MAX_VIEWER_POINTS)
    if fig is None:
        st.info("The 3D mesh could not be rendered in the browser.")
        return None

    # Show a compact caption with scene metadata.
    cap_parts = []
    if scene_info.get("generator_type"):
        cap_parts.append(f"Generator: {scene_info['generator_type']}")
    if scene_info.get("seed") is not None:
        cap_parts.append(f"Seed: {scene_info['seed']}")
    if scene_info.get("n_points") is not None:
        cap_parts.append(f"Points: {scene_info['n_points']:,}")
    if cap_parts:
        st.caption(" · ".join(cap_parts))

    # Build the inspection result, populated when a selection is made.
    inspection: Dict[str, Any] = {
        "selection": None,
        "point_index": None,
        "segment_ids": None,
        "source_references": None,
    }

    # Prefer Streamlit's native Plotly selection (st.plotly_chart on_select).
    # Fall back to the optional streamlit-plotly-events package, then to a
    # plain chart with hover-only interaction.
    selection = _render_with_selection(st, fig, key)
    if selection is not None:
        inspection["selection"] = selection
        point_index = parse_selection_point_index(selection)
        inspection["point_index"] = point_index

        if point_index is not None:
            seg = resolve_segment_ids(target_mesh, (point_index,))
            inspection["segment_ids"] = seg
            if seg.get("present") and seg.get("resolved"):
                first_sid = next(iter(seg["resolved"].values()))
                inspection["source_references"] = map_source_references(
                    scene, first_sid
                )
            else:
                inspection["source_references"] = map_source_references(
                    scene, None
                )
        return inspection

    return None


def _render_with_selection(
    st: Any, fig: go.Figure, key: Optional[str]
) -> Optional[Dict[str, Any]]:
    """Render the figure and capture selection if supported.

    Exactly one rendering path is taken per call to avoid double-rendering:

    1. Streamlit native ``st.plotly_chart(on_select=...)`` (Streamlit 1.36+).
    2. Optional ``streamlit-plotly-events`` package.
    3. Plain ``st.plotly_chart`` (hover only, no selection).

    Returns the raw selection payload when a selection occurred, otherwise
    ``None``.
    """
    # --- Path 1: Streamlit native on_select --------------------------------
    try:
        import inspect as _inspect

        sig = _inspect.signature(st.plotly_chart)
        if "on_select" in sig.parameters:
            event = st.plotly_chart(
                fig,
                use_container_width=True,
                key=key,
                on_select="rerun",
                selection_mode="points",
            )
            # Streamlit 1.36+ returns a PlotlyState with .selection
            selection = getattr(event, "selection", None)
            if selection is None and isinstance(event, dict):
                selection = event.get("selection")
            if selection:
                return selection
            # Path 1 was used but nothing selected yet: render done, no
            # selection payload to report. Do not fall through to Path 2/3.
            return None
    except Exception:
        # on_select not supported or failed; fall through to Path 2.
        pass

    # --- Path 2: streamlit-plotly-events (optional) ------------------------
    try:
        from streamlit_plotly_events import plotly_events  # type: ignore

        clicked = plotly_events(fig, key=key, click_event=True, hover_event=False)
        if clicked:
            return clicked[0]
        # Path 2 was used but nothing clicked: render done, no selection.
        return None
    except Exception:
        # Optional dependency not installed — fall through to Path 3.
        pass

    # --- Path 3: plain chart, hover only -----------------------------------
    st.plotly_chart(fig, use_container_width=True, key=key)
    return None
