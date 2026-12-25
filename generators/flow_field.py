"""
DATASCAPE - Procedural Vector Flow Field Engine
Transforms dataset signals and autocorrelation harmonics into organic,
curling vector streamlines with multi-layer luminosity.
"""

from typing import List, Tuple
import numpy as np

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from rendering.canvas import Canvas
from .base_generator import BaseArtGenerator


class FlowFieldGenerator(BaseArtGenerator):
    """Generates fluid, organic streamlines guided by data-warped vector fields."""

    @property
    def name(self) -> str:
        return "Vector Flow Field"

    @property
    def category(self) -> str:
        return "abstract"

    @property
    def description(self) -> str:
        return "Organic, curving fluid streamlines tracing mathematical vectors modulated by dataset signals."

    def generate(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int = 1200,
        height: int = 1200
    ) -> Canvas:
        rng = np.random.default_rng(params.seed)
        canvas = Canvas(width=width, height=height, background=params.palette.background)

        # 1. Parameter setup derived from data
        num_particles = params.density
        step_len = params.step_size
        max_steps = int(40 + signature.entropy * 60)
        turbulence = params.turbulence

        # Build continuous data lookup from primary series
        series = signature.primary_series
        series_len = len(series)

        # Harmonic field frequencies parameterized by periodicity and skewness
        freq_x = 2.0 + signature.periodicity * 6.0
        freq_y = 2.0 + signature.variance * 8.0
        phase = signature.mean * 2.0 * np.pi

        def get_angle(x: float, y: float) -> float:
            # Map normalized (x, y) to primary_series index
            dist_center = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2) * 1.414
            s_idx = int(np.clip(dist_center * (series_len - 1), 0, series_len - 1))
            data_val = series[s_idx]

            # Mathematical multi-frequency harmonic field
            base_angle = np.sin(x * freq_x + phase) * np.cos(y * freq_y + phase) * np.pi * 2.0
            diagonal_warp = np.sin((x + y) * 4.0 + data_val * np.pi * 4.0) * np.pi

            # Combine smooth harmonic flow with data-driven turbulence
            angle = (1.0 - turbulence) * base_angle + turbulence * diagonal_warp
            # Add vortex spin around center modulated by skewness
            if abs(signature.skewness) > 0.1:
                vortex_angle = np.arctan2(y - 0.5, x - 0.5) + np.pi / 2.0
                angle += vortex_angle * signature.skewness * 0.8

            return angle

        # 2. Seed distribution: blend uniform spread with focal clustering near data mean
        seeds: List[Tuple[float, float]] = []
        for _ in range(num_particles):
            if rng.random() < 0.3:
                # Clustered focal points
                cx = float(np.clip(signature.mean + rng.normal(0, 0.15), 0.05, 0.95))
                cy = float(np.clip(0.5 + rng.normal(0, 0.2), 0.05, 0.95))
                seeds.append((cx, cy))
            else:
                # Uniform ambient seeding
                seeds.append((rng.uniform(0.02, 0.98), rng.uniform(0.02, 0.98)))

        # 3. Simulate and render streamlines
        for px, py in seeds:
            x, y = px, py
            path: List[Tuple[float, float]] = [(x, y)]

            for _ in range(max_steps):
                angle = get_angle(x, y)
                x += float(np.cos(angle) * step_len)
                y += float(np.sin(angle) * step_len)

                # Stop if stream exits bounds
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    break
                path.append((x, y))

            if len(path) < 3:
                continue

            # Calculate color along the streamline based on position & data series
            # Sample color gradient using streamline midpoint
            mid_pt = path[len(path) // 2]
            color_param = (mid_pt[0] * 0.5 + mid_pt[1] * 0.5 + signature.mean * 0.3) % 1.0
            stroke_color = params.palette.sample_rgba(color_param, alpha=params.alpha)

            # Apply rotational/reflectional symmetry if requested
            symmetric_paths = self.apply_symmetry(path, params.symmetry_folds)
            for s_path in symmetric_paths:
                canvas.draw_path(s_path, color=stroke_color, width=params.line_width)

        # 4. Subtle finishing post-processing
        canvas.apply_paper_grain(intensity=params.texture_grain, seed=params.seed)
        canvas.apply_vignette(strength=params.vignette_strength)

        return canvas
