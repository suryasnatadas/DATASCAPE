"""
DATASCAPE - Procedural Texture Engine
Generates Perlin-style noise and marble textures using pure numpy math.
These textures can be layered over rendered artwork to add organic depth,
grain, and surface detail. No AI image models are involved.
"""

from typing import Tuple
import numpy as np


def _fade(t: np.ndarray) -> np.ndarray:
    """Smoothstep easing (6t^5 - 15t^4 + 10t^3) for gradient noise interpolation."""
    return 6.0 * t ** 5 - 15.0 * t ** 4 + 10.0 * t ** 3


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Linear interpolation between a and b by factor t."""
    return a + t * (b - a)


def perlin_noise(
    width: int,
    height: int,
    scale: float = 50.0,
    octaves: int = 4,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate fractal Brownian motion (fBm) Perlin-style noise in [0.0, 1.0].

    Parameters
    ----------
    width, height : int
        Output texture dimensions in pixels.
    scale : float
        Larger values = coarser, more zoomed-out noise features.
    octaves : int
        Number of noise layers summed together. More octaves = finer detail.
    persistence : float
        How much each successive octave contributes (0..1). Lower = smoother.
    lacunarity : float
        Frequency multiplier between successive octaves (>1).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        (height, width) float array with values in [0.0, 1.0].
    """
    rng = np.random.default_rng(seed)
    noise = np.zeros((height, width), dtype=np.float64)

    frequency = 1.0 / scale
    amplitude = 1.0
    max_value = 0.0

    for _ in range(octaves):
        # Grid cell coordinates for this octave
        cell_x = np.floor(np.linspace(0, width * frequency, width)).astype(int)
        cell_y = np.floor(np.linspace(0, height * frequency, height)).astype(int)

        # Random gradient vectors at each grid node (angle -> unit vector)
        grid_w = cell_x[-1] + 1
        grid_h = cell_y[-1] + 1
        angles = rng.uniform(0, 2 * np.pi, size=(grid_h, grid_w))
        gradients = np.stack([np.cos(angles), np.sin(angles)], axis=-1)

        # Sample point coordinates in grid space
        xs = np.linspace(0, width * frequency, width)
        ys = np.linspace(0, height * frequency, height)
        sx, sy = np.meshgrid(xs, ys)

        # Cell coordinates and fractional offsets
        x0 = np.floor(sx).astype(int)
        y0 = np.floor(sy).astype(int)
        x1 = x0 + 1
        y1 = y0 + 1
        dx = sx - x0
        dy = sy - y0

        # Clamp to grid bounds
        x0c = np.clip(x0, 0, grid_w - 1)
        y0c = np.clip(y0, 0, grid_h - 1)
        x1c = np.clip(x1, 0, grid_w - 1)
        y1c = np.clip(y1, 0, grid_h - 1)

        # Dot products of gradient with distance vectors
        def dot(gx, gy, px, py):
            return gradients[gy, gx, 0] * px + gradients[gy, gx, 1] * py

        n00 = dot(x0c, y0c, dx, dy)
        n10 = dot(x1c, y0c, dx - 1, dy)
        n01 = dot(x0c, y1c, dx, dy - 1)
        n11 = dot(x1c, y1c, dx - 1, dy - 1)

        # Smooth interpolate
        u = _fade(dx)
        v = _fade(dy)
        ix0 = _lerp(n00, n10, u)
        ix1 = _lerp(n01, n11, u)
        value = _lerp(ix0, ix1, v)

        noise += amplitude * value
        max_value += amplitude
        amplitude *= persistence
        frequency *= lacunarity

    # Normalize to [0, 1]
    if max_value > 0:
        noise = noise / max_value
    noise = np.clip(noise, 0.0, 1.0)
    return noise


def marble_texture(
    width: int,
    height: int,
    frequency: float = 4.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate a marble-like texture using sine waves perturbed by noise.

    The result has flowing, organic bands reminiscent of polished stone.

    Returns
    -------
    np.ndarray
        (height, width) float array with values in [0.0, 1.0].
    """
    rng = np.random.default_rng(seed)
    noise = perlin_noise(width, height, scale=60.0, octaves=3, seed=seed)

    ys, xs = np.meshgrid(
        np.linspace(0, 1, height),
        np.linspace(0, 1, width),
        indexing="ij",
    )

    # Distort the sine wave with noise to create irregular marble veins
    distortion = noise * 0.8
    phase = frequency * xs + distortion
    marble = np.sin(phase * 2 * np.pi) * 0.5 + 0.5
    # Add a second layer for richer banding
    phase2 = frequency * ys + np.roll(distortion, shift=width // 4, axis=1)
    marble = (marble + np.sin(phase2 * 2 * np.pi) * 0.5 + 0.5) * 0.5

    return np.clip(marble, 0.0, 1.0)


def apply_texture(
    texture: np.ndarray,
    width: int,
    height: int,
    intensity: float = 0.1,
) -> np.ndarray:
    """
    Resize a texture array to (height, width) and scale intensity.

    Parameters
    ----------
    texture : np.ndarray
        Source texture array in [0, 1].
    width, height : int
        Target dimensions.
    intensity : float
        Overall strength of the texture effect (0..1).

    Returns
    -------
    np.ndarray
        (height, width) array in [0, 1] scaled by intensity.
    """
    texture = np.asarray(texture, dtype=np.float64)
    if texture.shape != (height, width):
        # Simple nearest-neighbor resize via np.interp along each axis
        h_src, w_src = texture.shape
        ys = np.linspace(0, h_src - 1, height)
        xs = np.linspace(0, w_src - 1, width)
        ys_i = np.clip(np.floor(ys).astype(int), 0, h_src - 1)
        xs_i = np.clip(np.floor(xs).astype(int), 0, w_src - 1)
        texture = texture[ys_i][:, xs_i]

    return np.clip(texture * intensity, 0.0, 1.0)
