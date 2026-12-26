"""
DATASCAPE - NumPy Relief Shading
================================

Applies 3D relief shading to rendered artwork using existing height maps,
producing a depth-appearance image without modifying the original artwork.

The shading engine works entirely with NumPy. For each pixel it:

1. Computes the surface slope (gradient) from the height map.
2. Derives a unit surface normal (the direction the surface faces).
3. Compares each normal to a configurable light direction to get diffuse
   lighting (Lambertian) and an optional specular highlight (Blinn-Phong).
4. Adds a constant ambient light so shadows are never pure black.
5. Multiplies the original artwork's colours by the per-pixel shading factor.

Design goals
------------
* Pure NumPy — no extra dependencies beyond what DATASCAPE already uses.
* Deterministic — same inputs always produce identical output (no RNG).
* Safe — missing, invalid, flat or mismatched height maps are handled without
  raising; the original colour image is never modified.
* Modular — the shading engine is a standalone function so it can be reused
  and later extended to support real PyVista 3D meshes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image


@dataclass
class ReliefShadingConfig:
    """Configuration for relief shading.

    Parameters
    ----------
    light_direction:
        Direction the light comes *from*, as a 3-vector ``(x, y, z)``. ``z``
        should be positive so light comes from above the surface. Normalized
        internally. Default ``(1.0, -1.0, 1.0)`` (light from upper-left).
    intensity:
        Overall light strength in ``[0, 1]``. ``0`` = no light, ``1`` = full.
    ambient:
        Base ambient light in ``[0, 1]``. Lifts shadows so they are not pure
        black. Default ``0.3``.
    shading_strength:
        How strongly diffuse shading affects the image in ``[0, 1]``. ``0`` =
        flat uniform light, ``1`` = full relief contrast. Default ``1.0``.
    specular_strength:
        Strength of the shiny highlight in ``[0, 1]``. Default ``0.2``.
    specular_exponent:
        Shininess of the specular highlight. Higher = smaller, sharper spot.
        Default ``32.0``.
    """

    light_direction: Tuple[float, float, float] = (1.0, -1.0, 1.0)
    intensity: float = 1.0
    ambient: float = 0.3
    shading_strength: float = 1.0
    specular_strength: float = 0.2
    specular_exponent: float = 32.0

    def __post_init__(self) -> None:
        """Validate ranges and pre-compute the normalized light vector."""
        if not 0.0 <= self.intensity <= 1.0:
            raise ValueError(f"intensity must be in [0, 1], got {self.intensity!r}")
        if not 0.0 <= self.ambient <= 1.0:
            raise ValueError(f"ambient must be in [0, 1], got {self.ambient!r}")
        if not 0.0 <= self.shading_strength <= 1.0:
            raise ValueError(
                f"shading_strength must be in [0, 1], got {self.shading_strength!r}"
            )
        if not 0.0 <= self.specular_strength <= 1.0:
            raise ValueError(
                f"specular_strength must be in [0, 1], got {self.specular_strength!r}"
            )
        if self.specular_exponent < 0:
            raise ValueError(
                f"specular_exponent must be >= 0, got {self.specular_exponent!r}"
            )

        lx, ly, lz = self.light_direction
        length = float(np.sqrt(lx * lx + ly * ly + lz * lz))
        if length == 0.0:
            raise ValueError("light_direction must not be the zero vector")
        self._normalized_light: Tuple[float, float, float] = (
            lx / length,
            ly / length,
            lz / length,
        )


# ---------------------------------------------------------------------------
# Height-map sanitization
# ---------------------------------------------------------------------------

def _as_float_height_map(
    height_map: Optional[np.ndarray], target_shape: Tuple[int, int]
) -> Optional[np.ndarray]:
    """Sanitize a height map into a clean ``(height, width)`` float64 array.

    Returns ``None`` if the input is ``None`` or not 2-D, signalling that no
    usable height map is available. NaN/inf values are replaced with safe
    defaults. If the shape does not match ``target_shape`` the map is resized
    with nearest-neighbor sampling so downstream code always gets a usable
    grid without raising.
    """
    if height_map is None:
        return None

    hmap = np.asarray(height_map, dtype=np.float64)
    if hmap.ndim != 2:
        return None

    # Replace non-finite values so they cannot produce NaN shading.
    hmap = np.nan_to_num(hmap, nan=0.0, posinf=1.0, neginf=0.0)

    if hmap.shape != target_shape:
        h_src, w_src = hmap.shape
        h_dst, w_dst = target_shape
        ys = np.linspace(0, h_src - 1, h_dst)
        xs = np.linspace(0, w_src - 1, w_dst)
        ys_i = np.clip(np.floor(ys).astype(int), 0, h_src - 1)
        xs_i = np.clip(np.floor(xs).astype(int), 0, w_src - 1)
        hmap = hmap[np.ix_(ys_i, xs_i)]

    return hmap


# ---------------------------------------------------------------------------
# Normal computation
# ---------------------------------------------------------------------------

def _compute_normals(height_map: np.ndarray) -> np.ndarray:
    """Compute unit surface normals from a height map.

    Returns an array of shape ``(height, width, 3)``. For flat areas the
    gradient is zero so every normal points straight up ``(0, 0, 1)``.
    Division by zero is guarded during normalization.
    """
    dz_dx, dz_dy = np.gradient(height_map)

    # The surface normal points "out of" the height field: (-dz/dx, -dz/dy, 1).
    normals = np.stack(
        [-dz_dx, -dz_dy, np.ones_like(height_map)], axis=-1
    )

    # Normalize each vector, guarding against zero-length vectors (flat areas
    # still have a z-component of 1, so this is mostly a safety net).
    norm = np.linalg.norm(normals, axis=2, keepdims=True)
    norm = np.where(norm == 0.0, 1.0, norm)
    normals = normals / norm

    return normals


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def apply_relief_shading(
    colour_image: Image.Image,
    height_map: Optional[np.ndarray] = None,
    config: Optional[ReliefShadingConfig] = None,
) -> Image.Image:
    """Apply NumPy relief shading to a colour image using a height map.

    Returns a *new* PIL RGB image. The input ``colour_image`` and
    ``height_map`` are never modified.

    Parameters
    ----------
    colour_image:
        The original RGB PIL image to shade. Not modified.
    height_map:
        Optional 2D float array of shape ``(height, width)`` with values in
        ``[0.0, 1.0]`` representing per-pixel elevation. If ``None``, invalid,
        non-2-D, or flat, the result is a uniformly lit copy of the original.
    config:
        Optional :class:`ReliefShadingConfig`. Defaults are used if omitted.

    Returns
    -------
    Image.Image
        A new PIL RGB image of the same size as ``colour_image``, with uint8
        pixels in ``[0, 255]``.
    """
    if config is None:
        config = ReliefShadingConfig()

    # Work on a copy so the original is never touched.
    base = colour_image.convert("RGB")
    width, height = base.size
    target_shape = (height, width)

    arr = np.asarray(base, dtype=np.float64)  # (height, width, 3)

    # Sanitize the height map. If unusable, fall back to uniform lighting.
    hmap = _as_float_height_map(height_map, target_shape)

    if hmap is None:
        # No usable height map: uniformly lit copy of the original.
        factor = config.ambient + (1.0 - config.ambient) * config.intensity
        shaded = np.clip(arr * factor, 0.0, 255.0)
        return Image.fromarray(shaded.astype(np.uint8), "RGB")

    # --- Height field -> surface normals -> lighting ----------------------

    normals = _compute_normals(hmap)  # (height, width, 3)

    lx, ly, lz = config._normalized_light

    # Diffuse (Lambertian): surfaces facing the light catch more light.
    diffuse = (
        normals[:, :, 0] * lx
        + normals[:, :, 1] * ly
        + normals[:, :, 2] * lz
    )
    diffuse = np.clip(diffuse, 0.0, 1.0)

    # Specular (Blinn-Phong): shiny highlight where reflection points at the
    # viewer. Viewer looks straight down (+z), so half-vector = normalize(L + V).
    view_z = np.ones_like(diffuse)
    hx, hy = lx, ly
    hz = lz + 1.0
    h_len = np.sqrt(hx * hx + hy * hy + hz * hz)
    h_len = np.where(h_len == 0.0, 1.0, h_len)
    hx, hy, hz = hx / h_len, hy / h_len, hz / h_len

    specular = (
        normals[:, :, 0] * hx
        + normals[:, :, 1] * hy
        + normals[:, :, 2] * hz
    )
    specular = np.clip(specular, 0.0, 1.0) ** config.specular_exponent

    # Combine lighting terms into a per-pixel shading factor.
    shading = (
        config.ambient
        + diffuse * config.intensity * config.shading_strength
        + specular * config.specular_strength
    )

    # Apply shading to each RGB channel independently.
    shaded = arr * shading[:, :, np.newaxis]
    shaded = np.clip(shaded, 0.0, 255.0)

    return Image.fromarray(shaded.astype(np.uint8), "RGB")
