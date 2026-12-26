"""
DATASCAPE - PyVista 3D Scenes and Mesh Generation
=================================================

Converts existing 2D height maps into real 3D meshes using PyVista, producing a
deterministic, headless-safe 3D scene representation of generated artwork.

This module is entirely optional: it imports PyVista lazily and degrades
gracefully when PyVista / VTK are not installed, so all existing 2D
DATASCAPE functionality keeps working without them.

Design goals
------------
* Real 3D geometry: a height map becomes a structured surface mesh (x, y from
  pixel position, z from elevation).
* Colour transfer: artwork RGB colours are copied onto mesh vertices so the
  surface carries the original artwork.
* Segment ID preservation: per-vertex segment ids survive mesh conversion,
  linking mesh regions back to Voronoi cells / Network nodes.
* Deterministic: same inputs and config always produce identical mesh points.
* Safe: missing, invalid, flat or oversized height maps are handled without
  crashing; resolution is capped to bound memory usage.
* Headless: no interactive viewer, no Plotter, no rendering window — suitable
  for CI and for future browser-based components.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MeshConfig:
    """Configuration for 3D mesh generation from a height map.

    Parameters
    ----------
    resolution:
        Target mesh resolution per axis. The height map is downsampled (if
        needed) so neither axis exceeds this value. Default 256.
    max_resolution:
        Hard cap on resolution per axis. ``resolution`` is clamped to this
        value. Default 512.
    z_scale:
        Vertical scale relative to the shorter canvas dimension. The height
        range (z-axis) equals ``z_scale * min(width, height)``, so depth is
        proportional to the canvas size. Default 0.25.
    transfer_colour:
        Whether to copy artwork RGB colours onto mesh vertices. Default True.
    transfer_segment_ids:
        Whether to copy segment IDs onto mesh vertices. Default True.
    """

    resolution: int = 256
    max_resolution: int = 512
    z_scale: float = 0.25
    transfer_colour: bool = True
    transfer_segment_ids: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.max_resolution, int) or isinstance(self.max_resolution, bool) or self.max_resolution < 1:
            raise ValueError(f"max_resolution must be a positive integer, got {self.max_resolution!r}")
        if not isinstance(self.resolution, int) or isinstance(self.resolution, bool) or self.resolution < 1:
            raise ValueError(f"resolution must be a positive integer, got {self.resolution!r}")
        if self.resolution > self.max_resolution:
            raise ValueError(
                f"resolution ({self.resolution}) must not exceed max_resolution ({self.max_resolution})"
            )
        if not isinstance(self.z_scale, (int, float)) or isinstance(self.z_scale, bool) or self.z_scale <= 0.0:
            raise ValueError(f"z_scale must be a positive number, got {self.z_scale!r}")


# ---------------------------------------------------------------------------
# Height-map preparation
# ---------------------------------------------------------------------------

def _sanitize_height_map(height_map: np.ndarray) -> Optional[np.ndarray]:
    """Return a clean 2D float64 height map, or None if unusable."""
    if height_map is None:
        return None
    hmap = np.asarray(height_map, dtype=np.float64)
    if hmap.ndim != 2 or hmap.size == 0:
        return None
    hmap = np.nan_to_num(hmap, nan=0.0, posinf=1.0, neginf=0.0)
    return hmap


def _downsample(hmap: np.ndarray, resolution: int) -> np.ndarray:
    """Downsample a height map so neither axis exceeds ``resolution``.

    Uses deterministic index selection (linspace) so spatial structure is
    preserved and the result is reproducible.
    """
    h, w = hmap.shape
    if h <= resolution and w <= resolution:
        return hmap

    new_h = min(h, resolution)
    new_w = min(w, resolution)

    row_idx = np.linspace(0, h - 1, new_h).round().astype(int)
    col_idx = np.linspace(0, w - 1, new_w).round().astype(int)

    # np.ix_ builds an open-mesh index so we keep exact rows/columns.
    return hmap[np.ix_(row_idx, col_idx)]


def _downsample_index(h: int, w: int, resolution: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return deterministic row/column index arrays to downsample ``(h, w)``.

    The same indices are used for height maps, colour images and segment maps
    so all arrays stay perfectly aligned after downsampling.
    """
    new_h = min(h, resolution)
    new_w = min(w, resolution)
    row_idx = np.linspace(0, h - 1, new_h).round().astype(int)
    col_idx = np.linspace(0, w - 1, new_w).round().astype(int)
    return row_idx, col_idx


# ---------------------------------------------------------------------------
# Mesh building
# ---------------------------------------------------------------------------

def build_mesh_from_height_map(
    height_map: Optional[np.ndarray],
    colour_image: Any = None,
    segment_id_map: Optional[np.ndarray] = None,
    config: Optional[MeshConfig] = None,
) -> Optional["pv.PolyData"]:
    """Build a PyVista mesh from a height map.

    Parameters
    ----------
    height_map:
        2D float array of shape ``(height, width)`` with values in
        ``[0.0, 1.0]``. If ``None`` or invalid, returns ``None``.
    colour_image:
        Optional PIL RGB image. If provided and colour transfer is enabled,
        per-vertex RGB colours are copied from the matching pixels.
    segment_id_map:
        Optional 2D int array of shape ``(height, width)``. If provided and
        segment transfer is enabled, per-vertex segment ids are stored.
    config:
        Optional :class:`MeshConfig`. Defaults are used if omitted.

    Returns
    -------
    pyvista.PolyData or None
        A structured surface mesh, or ``None`` if PyVista is unavailable or
        the height map is unusable.

    Coordinate system
    -----------------
    * x, y span the canvas in pixel units (columns and rows).
    * z spans ``[0, z_scale * min(width, height)]`` proportional to elevation,
      so depth is noticeable but never excessive relative to the canvas.
    """
    if not _PYVISTA_AVAILABLE:
        return None

    config = config or MeshConfig()
    hmap_orig = _sanitize_height_map(height_map)
    if hmap_orig is None:
        return None

    # Clamp resolution to the configured cap and downsample if needed.
    resolution = min(config.resolution, config.max_resolution)
    orig_h, orig_w = hmap_orig.shape
    hmap = _downsample(hmap_orig, resolution)

    h, w = hmap.shape

    # Deterministic row/column indices used to align colour and segment data
    # with the downsampled height map so every vertex keeps its matching value.
    row_idx, col_idx = _downsample_index(orig_h, orig_w, resolution)
    idx_grid = np.ix_(row_idx, col_idx)

    # --- coordinate system: x/y in pixels, z proportional to shorter side --
    shorter = float(min(w, h))
    z_range = float(config.z_scale) * shorter

    xs = np.linspace(0, w - 1, w, dtype=np.float64)  # columns
    ys = np.linspace(0, h - 1, h, dtype=np.float64)  # rows
    xx, yy = np.meshgrid(xs, ys, indexing="xy")  # shape (h, w); x varies fastest
    zz = hmap * z_range  # elevation in the same units as x/y

    # StructuredGrid expects x, y, z arrays of shape (nx, ny, nz). For a
    # single surface layer we use nz = 1, i.e. shape (h, w, 1).
    x_grid = xx[:, :, None]
    y_grid = yy[:, :, None]
    z_grid = zz[:, :, None]

    mesh = pv.StructuredGrid(x_grid, y_grid, z_grid)

    # --- transfer artwork colours onto vertices ---------------------------
    if config.transfer_colour and colour_image is not None:
        try:
            img = np.asarray(colour_image.convert("RGB"), dtype=np.uint8)  # (orig_h, orig_w, 3)
            if img.shape[:2] == (orig_h, orig_w):
                img = img[idx_grid]  # downsample to match mesh resolution
                # Flatten row-major: matches StructuredGrid point ordering.
                mesh.point_data["RGB"] = img.reshape(-1, 3)
        except Exception:
            # Colour transfer is best-effort; a mesh without colour is still valid.
            pass

    # --- transfer segment IDs onto vertices -------------------------------
    if config.transfer_segment_ids and segment_id_map is not None:
        try:
            smap = np.asarray(segment_id_map)
            if smap.shape == (orig_h, orig_w):
                smap = smap[idx_grid]  # downsample to match mesh resolution
                mesh.point_data["SegmentID"] = smap.reshape(-1).astype(np.int64)
        except Exception:
            pass

    return mesh


# ---------------------------------------------------------------------------
# Scene assembly
# ---------------------------------------------------------------------------

def build_3d_scene(
    generator_output: Any,
    config: Optional[MeshConfig] = None,
) -> Dict[str, Any]:
    """Assemble a 3D scene representation from a :class:`GeneratorOutput`.

    Returns a dictionary containing the PyVista mesh (if buildable) plus
    traceability metadata linking the mesh back to its generator, seed, and
    Art DNA recipe. The original ``generator_output`` is never modified.

    The returned dict always includes:
    * ``mesh`` — :class:`pyvista.PolyData` or ``None``
    * ``mesh_present`` — bool, whether a mesh was built
    * ``config`` — the :class:`MeshConfig` used
    * ``generator_type``, ``seed``, ``width``, ``height`` — from metadata
    * ``recipe_id`` — from the Art DNA recipe, if present
    * ``error`` — present only when PyVista is unavailable
    """
    config = config or MeshConfig()

    scene: Dict[str, Any] = {
        "mesh": None,
        "mesh_present": False,
        "config": config,
        "error": None,
    }

    if not _PYVISTA_AVAILABLE:
        scene["error"] = (
            "PyVista/VTK not installed. Install with `pip install -r requirements-3d.txt` "
            "to enable 3D mesh generation."
        )
        return scene

    metadata = getattr(generator_output, "metadata", None)

    scene.update(
        {
            "generator_type": getattr(metadata, "generator_type", None) if metadata else None,
            "generator_name": getattr(metadata, "generator_name", None) if metadata else None,
            "seed": getattr(metadata, "seed", None) if metadata else None,
            "width": getattr(metadata, "width", None) if metadata else None,
            "height": getattr(metadata, "height", None) if metadata else None,
            "recipe_id": None,
        }
    )

    # Link to the Art DNA recipe (traceability).
    recipe = getattr(metadata, "recipe", None) if metadata else None
    if recipe is not None and getattr(recipe, "recipe_id", None):
        scene["recipe_id"] = recipe.recipe_id

    mesh = build_mesh_from_height_map(
        getattr(generator_output, "height_map", None),
        colour_image=getattr(generator_output, "colour_image", None),
        segment_id_map=getattr(generator_output, "segment_id_map", None),
        config=config,
    )

    scene["mesh"] = mesh
    scene["mesh_present"] = mesh is not None

    if mesh is not None:
        scene["n_points"] = int(mesh.n_points)
        scene["bounds"] = tuple(float(v) for v in mesh.bounds)
        scene["z_range"] = float(config.z_scale) * float(
            min(getattr(metadata, "width", 1) or 1, getattr(metadata, "height", 1) or 1)
        )

    return scene


# ---------------------------------------------------------------------------
# Mesh inspection (works without rendering)
# ---------------------------------------------------------------------------

def mesh_info(mesh: Optional["pv.PolyData"]) -> Dict[str, Any]:
    """Return a plain dictionary of mesh statistics for inspection/testing.

    Safe to call with ``None``. Does not require a rendering window.
    """
    if mesh is None or not _PYVISTA_AVAILABLE:
        return {"present": False}
    return {
        "present": True,
        "n_points": int(mesh.n_points),
        "n_cells": int(mesh.n_cells),
        "bounds": tuple(float(v) for v in mesh.bounds),
        "point_data_arrays": list(mesh.point_data.keys()),
        "has_rgb": "RGB" in mesh.point_data,
        "has_segment_id": "SegmentID" in mesh.point_data,
    }


def pyvista_available() -> bool:
    """Return True if PyVista (and VTK) are importable in this environment."""
    return _PYVISTA_AVAILABLE
