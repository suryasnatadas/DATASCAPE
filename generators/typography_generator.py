"""
DATASCAPE - Expressive Typography Generator

Transforms text and conversation data into typographic artwork: expressive letterforms,
word-frequency landscapes, and interconnected text patterns. Pure mathematical
typesetting and layout — no AI image models, no external image-generation services.

Data signature mapping:
  - primary_series (word lengths) -> glyph spacing, line rhythm, vertical displacement
  - secondary_series (sentence lengths) -> paragraph blocks, line density
  - category_weights (top words) -> word-sized glyph clusters, visual hierarchy
  - entropy -> typographic complexity and variation
  - volatility -> irregularity of line breaks and glyph distortion
"""

from __future__ import annotations

from typing import List, Tuple
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from rendering.canvas import Canvas
from .base_generator import BaseArtGenerator


class TypographyGenerator(BaseArtGenerator):
    """
    Generates expressive typographic artwork from text data.

    The text is decomposed into word-length rhythms, sentence structures, and
    word-frequency weights, then laid out as overlapping typographic layers:
    glyph-sized marks, word clusters, and connecting lines that preserve the
    underlying linguistic structure.
    """

    @property
    def name(self) -> str:
        return "Expressive Typography"

    @property
    def category(self) -> str:
        return "typography"

    @property
    def description(self) -> str:
        return "Typographic landscapes and word-frequency structures from text data."

    def generate(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int = 1200,
        height: int = 1200,
    ) -> Canvas:
        rng = np.random.default_rng(params.seed)
        canvas = Canvas(width=width, height=height, background=params.palette.background)

        series = signature.primary_series
        series_len = len(series)
        secondary = signature.secondary_series

        # ------------------------------------------------------------------ 1. Layout parameters
        entropy = float(np.clip(signature.entropy, 0.0, 1.0))
        volatility = float(np.clip(signature.volatility, 0.0, 1.0))
        mean = float(np.clip(signature.mean, 0.0, 1.0))

        n_lines = int(np.clip(params.density // 100, 12, 60))
        line_height = height / n_lines

        # Top words as weighted glyph clusters
        top_words = list(signature.category_weights.items())[:12]

        # ------------------------------------------------------------------ 2. Typographic layers
        for line_idx in range(n_lines):
            y_norm = (line_idx + 0.5) / n_lines

            # Word-length rhythm drives horizontal spacing along this line
            s_idx = int(np.clip(line_idx / max(n_lines - 1, 1) * (series_len - 1), 0, series_len - 1))
            rhythm = float(series[s_idx])

            # Sentence-length secondary signal drives line density / breaks
            density_mod = 1.0
            if secondary is not None:
                s2_idx = int(np.clip(line_idx / max(n_lines - 1, 1) * (len(secondary) - 1), 0, len(secondary) - 1))
                density_mod = 0.5 + float(secondary[s2_idx])

            # Build a line of glyph-marks
            n_marks = int(np.clip(8 + rhythm * 20 + entropy * 15, 4, 40))
            x_start = 0.06 + volatility * 0.1
            x_pos = x_start

            for m in range(n_marks):
                # Glyph width driven by rhythm + volatility (irregularity)
                glyph_w = 0.008 + rhythm * 0.02 + rng.uniform(0, volatility * 0.03)
                glyph_h = glyph_w * (0.7 + rng.uniform(0, 0.6))

                # Skip occasional gaps (line-break rhythm)
                if rng.random() < volatility * 0.2:
                    x_pos += glyph_w * 2.0
                    continue

                cx = float(np.clip(x_pos + glyph_w / 2, 0.02, 0.98))
                cy = float(np.clip(y_norm + rng.uniform(-0.01, 0.01), 0.02, 0.98))

                # Glyph mark: small rotated rectangle (abstract letterform)
                angle = rng.uniform(-0.15, 0.15) * (1.0 + volatility)
                cos_a, sin_a = math.cos(angle), math.sin(angle)
                half_w, half_h = glyph_w / 2, glyph_h / 2
                corners = [(-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)]
                rotated = []
                for dx, dy in corners:
                    rx = cx + (dx * cos_a - dy * sin_a) / width
                    ry = cy + (dx * sin_a + dy * cos_a) / height
                    rotated.append((float(np.clip(rx, 0.0, 1.0)), float(np.clip(ry, 0.0, 1.0))))

                t_col = (line_idx / float(n_lines) * 0.6 + mean * 0.3 + m * 0.02) % 1.0
                glyph_col = params.palette.sample_rgba(t_col, alpha=params.alpha * 1.2)
                canvas.draw_polygon(rotated, fill_color=glyph_col, outline_color=None)

                x_pos += glyph_w + rng.uniform(0.005, 0.025) * density_mod

                if x_pos > 0.96:
                    break

        # ------------------------------------------------------------------ 3. Word-frequency clusters
        if top_words:
            total_weight = sum(w for _, w in top_words) or 1.0
            for word, weight in top_words:
                # Cluster size driven by word frequency weight
                cluster_n = int(np.clip(weight * 60, 3, 30))
                cx = rng.uniform(0.1, 0.9)
                cy = rng.uniform(0.1, 0.9)

                cluster_pts: List[Tuple[float, float]] = []
                for _ in range(cluster_n):
                    px = float(np.clip(cx + rng.normal(0, 0.08), 0.02, 0.98))
                    py = float(np.clip(cy + rng.normal(0, 0.08), 0.02, 0.98))
                    cluster_pts.append((px, py))

                # Connect cluster points with fine lines (interconnected text structure)
                for i in range(len(cluster_pts)):
                    for j in range(i + 1, len(cluster_pts)):
                        if rng.random() < weight * 0.5:
                            col_t = (weight * 0.7 + rng.uniform(0, 0.3)) % 1.0
                            conn_col = params.palette.sample_rgba(col_t, alpha=params.alpha * 0.5)
                            canvas.draw_line(cluster_pts[i], cluster_pts[j], color=conn_col, width=0.5)

                # Draw the cluster dots as typographic nodes
                t_col = (weight * 0.6 + mean * 0.3) % 1.0
                dot_col = params.palette.sample_rgba(t_col, alpha=params.alpha * 1.4)
                for px, py in cluster_pts:
                    canvas.draw_circle((px, py), radius=0.003 + weight * 0.005, color=dot_col, fill=True)

        # ------------------------------------------------------------------ 4. Horizontal structural bands (sentence rhythm)
        if secondary is not None:
            n_bands = int(np.clip(len(secondary) / 8, 3, 15))
            for b in range(n_bands):
                s_idx = int(np.clip(b / max(n_bands - 1, 1) * (len(secondary) - 1), 0, len(secondary) - 1))
                band_y = 0.08 + (b / max(n_bands - 1, 1)) * 0.84
                band_strength = float(secondary[s_idx])

                band_len = 0.1 + band_strength * 0.5
                band_x = rng.uniform(0.02, 0.98 - band_len)
                band_col = params.palette.sample_rgba(0.5 + band_strength * 0.5, alpha=params.alpha * 0.8)
                canvas.draw_line(
                    (band_x, band_y),
                    (band_x + band_len, band_y),
                    color=band_col,
                    width=params.line_width * 0.6,
                )

        # ------------------------------------------------------------------ 5. Finishing
        canvas.apply_paper_grain(intensity=params.texture_grain, seed=params.seed)
        canvas.apply_vignette(strength=params.vignette_strength)

        return canvas
