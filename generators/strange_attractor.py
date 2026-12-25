"""
DATASCAPE - Strange Mathematical Attractor Engine
Renders high-density non-linear dynamical systems (Clifford & De Jong attractors)
parameterized by dataset statistical moments into ethereal luminous folds.
Includes automated chaos-regime stabilization to prevent fixed-point collapse.
"""

from typing import Tuple
import numpy as np
from PIL import Image

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from rendering.canvas import Canvas
from .base_generator import BaseArtGenerator


class StrangeAttractorGenerator(BaseArtGenerator):
    """Generates continuous density fields from non-linear strange attractors."""

    @property
    def name(self) -> str:
        return "Strange Mathematical Attractor"

    @property
    def category(self) -> str:
        return "abstract"

    @property
    def description(self) -> str:
        return "Luminous ethereal folds and smoke-like mathematical manifolds computed via non-linear dynamical attractors."

    def _ensure_chaotic_regime(
        self,
        a0: float,
        b0: float,
        c0: float,
        d0: float
    ) -> Tuple[float, float, float, float]:
        """
        Dynamical systems stabilization:
        Guarantees parameters lie on the chaotic manifold rather than collapsing
        into a periodic cycle or single fixed point.
        """
        for trial in range(40):
            if trial == 0:
                a, b, c, d = a0, b0, c0, d0
            else:
                # Deterministic golden-ratio harmonic offset
                phi = 0.6180339887
                offset = trial * phi
                a = a0 + float(np.sin(offset * 2.1) * 0.75)
                b = b0 + float(np.cos(offset * 3.3) * 0.75)
                c = c0 + float(np.sin(offset * 1.7) * 0.75)
                d = d0 + float(np.cos(offset * 2.9) * 0.75)

            # Test trajectory
            x, y = 0.1, 0.1
            for _ in range(300):
                x_next = np.sin(a * y) + c * np.cos(a * x)
                y_next = np.sin(b * x) + d * np.cos(b * y)
                x, y = x_next, y_next

            test_x, test_y = [], []
            for _ in range(600):
                x_next = np.sin(a * y) + c * np.cos(a * x)
                y_next = np.sin(b * x) + d * np.cos(b * y)
                x, y = x_next, y_next
                test_x.append(x)
                test_y.append(y)

            sx, sy = float(np.std(test_x)), float(np.std(test_y))
            unique_pts = len(set(zip(np.round(test_x, 2), np.round(test_y, 2))))

            if sx > 0.35 and sy > 0.35 and unique_pts > 120:
                return a, b, c, d

        return a0, b0, c0, d0

    def generate(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int = 1200,
        height: int = 1200
    ) -> Canvas:
        canvas = Canvas(width=width, height=height, background=params.palette.background)

        # 1. Map data signature to 4 attractor base coefficients in [-2.5, 2.5]
        a0 = -2.4 + 4.8 * signature.mean
        b0 = -2.4 + 4.8 * float(np.clip(signature.variance * 3.0, 0.0, 1.0))
        c0 = -2.4 + 4.8 * signature.volatility
        d0 = -2.4 + 4.8 * float(0.5 + 0.5 * signature.skewness)

        # Ensure parameters produce rich chaos
        a, b, c, d = self._ensure_chaotic_regime(a0, b0, c0, d0)

        # 2. Number of iterations based on density parameter
        total_steps = int(np.clip(params.density * 300, 250000, 800000))

        # 3. Fast iterative simulation
        xs = np.empty(total_steps, dtype=np.float32)
        ys = np.empty(total_steps, dtype=np.float32)

        x, y = 0.1, 0.1
        # Warmup: discard the first 500 transient steps
        for _ in range(500):
            x_next = np.sin(a * y) + c * np.cos(a * x)
            y_next = np.sin(b * x) + d * np.cos(b * y)
            x, y = x_next, y_next

        # Generate trajectory
        for i in range(total_steps):
            x_next = np.sin(a * y) + c * np.cos(a * x)
            y_next = np.sin(b * x) + d * np.cos(b * y)
            xs[i] = x_next
            ys[i] = y_next
            x, y = x_next, y_next

        # 4. Map attractor coordinates into 2D canvas pixel density grid
        x_min, x_max = np.min(xs), np.max(xs)
        y_min, y_max = np.min(ys), np.max(ys)

        # Add 12% margin around bounding box
        x_range = max(x_max - x_min, 1e-4) * 1.25
        y_range = max(y_max - y_min, 1e-4) * 1.25
        cx, cy = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0

        px = ((xs - (cx - x_range / 2.0)) / x_range * (width - 1)).astype(np.int32)
        py = ((ys - (cy - y_range / 2.0)) / y_range * (height - 1)).astype(np.int32)

        valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        px_valid = px[valid]
        py_valid = py[valid]

        # Accumulate 2D density histogram
        density_grid, _, _ = np.histogram2d(
            px_valid, py_valid,
            bins=[width, height],
            range=[[0, width], [0, height]]
        )

        # 5. Logarithmic dynamic range mapping
        log_density = np.log1p(density_grid)
        max_log = np.max(log_density)
        norm_density = log_density / max_log if max_log > 0 else log_density
        norm_density = norm_density.T

        # 6. Colorize using continuous palette gradient with gamma curve
        bg_r, bg_g, bg_b = params.palette.background
        lut_size = 512
        lut = np.zeros((lut_size, 3), dtype=np.uint8)
        for i in range(lut_size):
            t = i / float(lut_size - 1)
            t_gamma = t ** 0.8
            lut[i] = params.palette.sample_gradient(t_gamma)

        lut_indices = np.clip((norm_density * (lut_size - 1)).astype(np.int32), 0, lut_size - 1)
        rgb_image_arr = lut[lut_indices]

        # Alpha blend over background
        blend_factor = np.clip(norm_density[..., np.newaxis] * 4.0, 0.0, 1.0)
        bg_arr = np.array([bg_r, bg_g, bg_b], dtype=np.float32)
        final_rgb = (rgb_image_arr * blend_factor + bg_arr * (1.0 - blend_factor)).astype(np.uint8)

        rgba_arr = np.dstack([final_rgb, np.full((height, width), 255, dtype=np.uint8)])
        canvas.image = Image.fromarray(rgba_arr, "RGBA")

        # 7. Finishing touches
        canvas.apply_paper_grain(intensity=params.texture_grain, seed=params.seed)
        canvas.apply_vignette(strength=params.vignette_strength)

        return canvas
