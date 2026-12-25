"""
DATASCAPE - Procedural Voronoi & Delaunay Geometric Mosaic Engine
Creates architectural, crystalline, and stained-glass geometric artwork
derived from data-driven point lattices and spatial tessellations.
"""

from typing import List, Tuple
import numpy as np
from scipy.spatial import Voronoi, Delaunay

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from rendering.canvas import Canvas
from .base_generator import BaseArtGenerator


class VoronoiMosaicGenerator(BaseArtGenerator):
    """Generates geometric crystalline mosaics and Delaunay lattices."""

    @property
    def name(self) -> str:
        return "Voronoi Geometric Mosaic"

    @property
    def category(self) -> str:
        return "abstract"

    @property
    def description(self) -> str:
        return "Crystalline geometric tessellations and stained-glass facet compositions structured by dataset distributions."

    def generate(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int = 1200,
        height: int = 1200
    ) -> Canvas:
        rng = np.random.default_rng(params.seed)
        canvas = Canvas(width=width, height=height, background=params.palette.background)

        # 1. Generate full-canvas seed points governed by data signature
        total_seeds = int(np.clip(params.density // 6, 80, 450))
        series = signature.primary_series
        series_len = len(series)

        points: List[Tuple[float, float]] = []

        # A. Core focal spiral points (40% of seeds)
        focal_count = int(total_seeds * 0.45)
        spiral_turns = 2.5 + signature.periodicity * 4.0
        for i in range(focal_count):
            t = i / float(focal_count)
            s_idx = int(t * (series_len - 1))
            val = series[s_idx]
            r = 0.04 + 0.38 * np.sqrt(t) + (val - 0.5) * 0.12 * params.turbulence
            angle = t * spiral_turns * 2.0 * np.pi + signature.mean * np.pi
            x = 0.5 + r * np.cos(angle)
            y = 0.5 + r * np.sin(angle)
            points.append((float(np.clip(x, 0.05, 0.95)), float(np.clip(y, 0.05, 0.95))))

        # B. Full-canvas ambient lattice (55% of seeds)
        ambient_count = total_seeds - focal_count
        grid_dim = int(np.ceil(np.sqrt(ambient_count)))
        gx = np.linspace(0.06, 0.94, grid_dim)
        gy = np.linspace(0.06, 0.94, grid_dim)
        grid_pts = []
        for xi in gx:
            for yi in gy:
                # Modulate grid position using data series
                dist = np.sqrt((xi - 0.5) ** 2 + (yi - 0.5) ** 2)
                s_idx = int(np.clip(dist * 1.4 * (series_len - 1), 0, series_len - 1))
                shift = (series[s_idx] - 0.5) * 0.06 * params.turbulence
                jitter_x = rng.normal(0, 0.02)
                jitter_y = rng.normal(0, 0.02)
                grid_pts.append((float(np.clip(xi + shift + jitter_x, 0.02, 0.98)),
                                 float(np.clip(yi + shift + jitter_y, 0.02, 0.98))))

        # Randomly choose required count from grid points
        chosen_indices = rng.choice(len(grid_pts), size=min(ambient_count, len(grid_pts)), replace=False)
        for idx in chosen_indices:
            points.append(grid_pts[idx])

        # Bounding border points to ensure all interior Voronoi cells are closed
        border_pts = [
            (-0.3, -0.3), (-0.3, 0.5), (-0.3, 1.3),
            (1.3, -0.3), (1.3, 0.5), (1.3, 1.3),
            (0.5, -0.3), (0.5, 1.3)
        ]
        all_points = np.array(points + border_pts)

        # 2. Compute Delaunay Triangulation for geometric underlay
        tri = Delaunay(all_points)
        for simplex in tri.simplices:
            pts = all_points[simplex]
            if np.all(pts >= -0.05) and np.all(pts <= 1.05):
                triangle_center = np.mean(pts, axis=0)
                dist_c = float(np.sqrt((triangle_center[0] - 0.5) ** 2 + (triangle_center[1] - 0.5) ** 2))
                color = params.palette.sample_rgba(dist_c * 1.4 % 1.0, alpha=params.alpha * 0.4)
                canvas.draw_line(tuple(pts[0]), tuple(pts[1]), color, width=0.8)
                canvas.draw_line(tuple(pts[1]), tuple(pts[2]), color, width=0.8)
                canvas.draw_line(tuple(pts[2]), tuple(pts[0]), color, width=0.8)

        # 3. Compute Voronoi Tessellation
        vor = Voronoi(all_points)

        for region_idx in vor.point_region[:len(points)]:
            region = vor.regions[region_idx]
            if not region or -1 in region:
                continue

            polygon = [vor.vertices[i] for i in region]
            poly_arr = np.array(polygon)
            if np.any(poly_arr < -0.15) or np.any(poly_arr > 1.15):
                continue

            centroid = np.mean(poly_arr, axis=0)
            dist_to_center = float(np.sqrt((centroid[0] - 0.5) ** 2 + (centroid[1] - 0.5) ** 2))
            cell_param = (dist_to_center * 1.5 + signature.mean * 0.3) % 1.0

            # Draw concentric inset rings for stained-glass depth
            num_insets = int(2 + params.complexity * 4)
            for inset_step in range(num_insets, 0, -1):
                scale = inset_step / float(num_insets)
                inset_verts = centroid + (poly_arr - centroid) * scale
                inset_pts = [tuple(v) for v in inset_verts]

                color_t = (cell_param + (1.0 - scale) * 0.25) % 1.0
                fill_color = params.palette.sample_rgba(color_t, alpha=0.25 + scale * 0.4)
                outline_color = params.palette.sample_rgba(color_t, alpha=0.75)

                canvas.draw_polygon(
                    inset_pts,
                    fill_color=fill_color,
                    outline_color=outline_color,
                    outline_width=params.line_width * 0.8
                )

        # 4. Canvas post-processing
        canvas.apply_paper_grain(intensity=params.texture_grain, seed=params.seed)
        canvas.apply_vignette(strength=params.vignette_strength)

        return canvas
