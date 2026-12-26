"""
DATASCAPE - Procedural Landscape & Surreal Environmental Engine
Generates atmospheric fractal mountain ridges, celestial bodies, and aerial depth
where topographic elevations and atmospheric conditions are sculpted directly by data.
"""

from typing import List, Tuple, Optional
import numpy as np

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from core.generator_config import (
    GeneratorConfig,
    GeneratorOutput,
    canvas_to_output,
    config_to_visual_parameters,
)
from rendering.canvas import Canvas
from .base_generator import BaseArtGenerator


class LandscapeGenerator(BaseArtGenerator):
    """Generates procedural landscapes with layered fractal terrain and atmospheric depth."""

    @property
    def name(self) -> str:
        return "Atmospheric Procedural Landscape"

    @property
    def category(self) -> str:
        return "landscape"

    @property
    def description(self) -> str:
        return "Layered fractal mountain silhouettes, celestial orbs, and aerial perspective mist guided by data series."

    def generate(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int = 1200,
        height: int = 1200
    ) -> Canvas:
        rng = np.random.default_rng(params.seed)
        canvas = Canvas(width=width, height=height, background=params.palette.background)

        # 1. Sky & Celestial Atmospheric Layer
        horizon_y = 0.58 + (signature.mean - 0.5) * 0.12  # Horizon line in normalized space
        # Render continuous sky gradient covering down through the mountains
        sky_steps = 120
        for s in range(sky_steps):
            y_norm = (s / float(sky_steps)) * 1.05
            t_sky = 0.05 + 0.65 * (s / float(sky_steps))
            sky_col = params.palette.sample_rgba(t_sky, alpha=0.95)
            canvas.draw_line((0.0, y_norm), (1.0, y_norm), sky_col, width=(height / sky_steps) + 2.0)

        # Celestial Orb (Sun, Moon, or Pulsar)
        sun_x = float(np.clip(0.5 + signature.skewness * 0.35, 0.2, 0.8))
        sun_y = float(np.clip(horizon_y - 0.28 - signature.variance * 0.15, 0.12, horizon_y - 0.08))
        sun_radius = float(np.clip(0.06 + signature.entropy * 0.08, 0.05, 0.14))

        # Atmospheric halo rings
        num_rings = int(2 + signature.periodicity * 6)
        for r_idx in range(num_rings, 0, -1):
            ring_r = sun_radius * (1.0 + r_idx * 0.35)
            ring_alpha = 0.07 / (r_idx * 0.6)
            ring_col = params.palette.sample_rgba(0.9, alpha=ring_alpha)
            canvas.draw_circle((sun_x, sun_y), radius=ring_r, color=ring_col, fill=True)

        # Celestial Core Orb
        core_col = (*params.palette.accent, 255) if len(params.palette.accent) == 3 else params.palette.accent
        canvas.draw_circle((sun_x, sun_y), radius=sun_radius, color=core_col, fill=True)

        # Ambient celestial stars in upper atmosphere
        num_stars = int(100 + signature.sparsity * 300)
        for _ in range(num_stars):
            sx = rng.uniform(0.01, 0.99)
            sy = rng.uniform(0.01, horizon_y - 0.04)
            st_alpha = rng.uniform(0.2, 0.85)
            canvas.draw_circle((sx, sy), radius=rng.uniform(0.0008, 0.0025), color=(255, 255, 255, int(st_alpha * 255)), fill=True)

        # 2. Multi-Layer Mountain Ridges (Aerial Perspective)
        num_layers = int(np.clip(5 + params.complexity * 4, 5, 9))
        series = signature.primary_series
        series_len = len(series)

        ridge_resolution = 320

        for layer_idx in range(num_layers):
            depth = layer_idx / float(num_layers - 1)
            base_y = horizon_y + depth * (0.95 - horizon_y)
            amplitude = (0.04 + depth * 0.14) * (0.8 + params.turbulence * 0.6)

            ridge_pts: List[Tuple[float, float]] = []
            x_vals = np.linspace(-0.02, 1.02, ridge_resolution)

            harmonics = 3.0 + layer_idx * 2.5 + signature.periodicity * 5.0
            phase_shift = rng.uniform(0, 10)

            for x in x_vals:
                norm_x = np.clip(x, 0.0, 1.0)
                s_idx = int(norm_x * (series_len - 1))
                data_val = series[s_idx]

                noise1 = np.sin(x * harmonics * np.pi + phase_shift)
                noise2 = 0.5 * np.sin(x * harmonics * 2.2 * np.pi + phase_shift * 1.5)
                noise3 = 0.25 * np.sin(x * harmonics * 4.7 * np.pi)

                elevation = (noise1 + noise2 + noise3) / 1.75
                y = base_y - (elevation * 0.5 + 0.5) * amplitude - (data_val - 0.5) * 0.06
                ridge_pts.append((float(x), float(np.clip(y, 0.05, 1.05))))

            # Close polygon firmly below canvas bottom
            poly_verts = [(-0.05, 1.15)] + ridge_pts + [(1.05, 1.15)]

            # Aerial perspective color calculation
            color_t = 0.25 + (1.0 - depth) * 0.55
            alpha = 0.80 + depth * 0.20
            fill_col = params.palette.sample_rgba(color_t, alpha=alpha)
            edge_col = params.palette.sample_rgba(color_t * 0.8, alpha=1.0)

            canvas.draw_polygon(poly_verts, fill_color=fill_col, outline_color=edge_col, outline_width=params.line_width * (0.5 + depth * 0.8))

            # Foreground details (pines and mineral crags on closest layers)
            if depth > 0.65:
                num_details = int(25 + depth * 50)
                detail_x = rng.choice(x_vals[15:-15], size=num_details, replace=False)
                for dx in detail_x:
                    idx = int(((dx + 0.02) / 1.04) * (ridge_resolution - 1))
                    idx = np.clip(idx, 0, ridge_resolution - 1)
                    ry = ridge_pts[idx][1]
                    tree_h = rng.uniform(0.008, 0.025) * depth
                    canvas.draw_line((dx, ry), (dx, ry - tree_h), color=(0, 0, 0, int(220 * depth)), width=1.5)

        # 3. Micro-Texture & Vignette
        canvas.apply_paper_grain(intensity=params.texture_grain, seed=params.seed)
        canvas.apply_vignette(strength=params.vignette_strength)

        return canvas

    # ------------------------------------------------------------------ height map
    def compute_height_map(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int,
        height: int,
    ) -> np.ndarray:
        """
        Compute a genuine per-pixel elevation field from the generator's own
        ridge terrain math.

        The height map is built by evaluating the same layered ridge function
        that ``generate`` uses to draw the mountains, sampled over a regular
        pixel grid. It is NOT derived from image brightness: two pixels with
        identical colour but at different mountain positions can have different
        elevation values.

        Returns
        -------
        np.ndarray
            Float32 array of shape ``(height, width)`` with values in
            ``[0.0, 1.0]``. 0.0 = sky (no terrain) or base level; higher values
            = taller mountain terrain at that pixel column.
        """
        rng = np.random.default_rng(params.seed)
        series = signature.primary_series
        series_len = len(series)
        num_layers = int(np.clip(5 + params.complexity * 4, 5, 9))
        horizon_y = 0.58 + (signature.mean - 0.5) * 0.12

        # For each x column, track the topmost terrain surface (smallest y =
        # highest up in the image) and the elevation of that surface.
        surface_y = np.ones(width, dtype=np.float64)
        terrain_elev = np.zeros(width, dtype=np.float64)

        x_vals = np.linspace(0.0, 1.0, width)

        for layer_idx in range(num_layers):
            depth = layer_idx / float(num_layers - 1)
            base_y = horizon_y + depth * (0.95 - horizon_y)
            amplitude = (0.04 + depth * 0.14) * (0.8 + params.turbulence * 0.6)

            harmonics = 3.0 + layer_idx * 2.5 + signature.periodicity * 5.0
            phase_shift = rng.uniform(0, 10)

            for i, x in enumerate(x_vals):
                norm_x = np.clip(x, 0.0, 1.0)
                s_idx = int(norm_x * (series_len - 1))
                data_val = series[s_idx]

                noise1 = np.sin(x * harmonics * np.pi + phase_shift)
                noise2 = 0.5 * np.sin(x * harmonics * 2.2 * np.pi + phase_shift * 1.5)
                noise3 = 0.25 * np.sin(x * harmonics * 4.7 * np.pi)

                elev = (noise1 + noise2 + noise3) / 1.75
                elev_norm = float(elev * 0.5 + 0.5)  # normalise to [0, 1]

                y = base_y - elev_norm * amplitude - (data_val - 0.5) * 0.06

                # Visible surface = topmost ridge across all layers at this x.
                if y < surface_y[i]:
                    surface_y[i] = y
                    terrain_elev[i] = elev_norm

        # Rasterise: pixels at or below the terrain surface are ground;
        # pixels above the surface (sky) are 0.0.
        height_map = np.zeros((height, width), dtype=np.float32)
        for px in range(width):
            surface_px = int(np.clip(surface_y[px] * height, 0, height - 1))
            if surface_px < height:
                height_map[surface_px:height, px] = terrain_elev[px]

        return height_map

    def generate_with_config(
        self,
        config: GeneratorConfig,
        signature: DataSignature,
        height_map: Optional[np.ndarray] = None,
        segment_id_map: Optional[np.ndarray] = None,
    ) -> GeneratorOutput:
        """
        Generate a landscape with a genuine, data-driven height map.

        The height map is computed from the ridge terrain field (see
        :meth:`compute_height_map`), not from image brightness.
        """
        if height_map is None:
            height_map = self.compute_height_map(
                signature,
                config_to_visual_parameters(config, signature),
                config.width,
                config.height,
            )

        params = config_to_visual_parameters(config, signature)
        canvas = self.generate(
            signature,
            params,
            width=config.width,
            height=config.height,
        )
        return canvas_to_output(
            canvas,
            config=config,
            signature=signature,
            height_map=height_map,
            segment_id_map=None,
        )
