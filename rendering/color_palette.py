"""
DATASCAPE - Color Harmony & Procedural Palette Engine
Provides curated aesthetic color spaces, smooth continuous gradient interpolation,
and data-driven harmonic color generation.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import colorsys
import numpy as np


RGB = Tuple[int, int, int]
RGBA = Tuple[int, int, int, int]


@dataclass
class ColorPalette:
    """Represents a coherent color palette for generative artwork."""
    name: str
    background: RGB
    colors: List[RGB]
    accent: RGB = (255, 255, 255)
    description: str = ""

    def sample_gradient(self, t: float) -> RGB:
        """
        Continuously sample the palette across normalized parameter t in [0.0, 1.0].
        Uses smooth cosine interpolation between adjacent color stops.
        """
        t = float(np.clip(t, 0.0, 1.0))
        n = len(self.colors)
        if n == 0:
            return (255, 255, 255)
        if n == 1:
            return self.colors[0]

        # Calculate position in segmented gradient
        segment_float = t * (n - 1)
        idx = int(segment_float)
        frac = segment_float - idx

        if idx >= n - 1:
            return self.colors[-1]

        c1 = self.colors[idx]
        c2 = self.colors[idx + 1]

        # Cosine easing for organic, non-linear color transitions
        smooth_frac = 0.5 * (1.0 - np.cos(frac * np.pi))

        r = int(round(c1[0] + smooth_frac * (c2[0] - c1[0])))
        g = int(round(c1[1] + smooth_frac * (c2[1] - c1[1])))
        b = int(round(c1[2] + smooth_frac * (c2[2] - c1[2])))

        return (r, g, b)

    def sample_rgba(self, t: float, alpha: float = 1.0) -> RGBA:
        """Sample gradient with alpha in [0.0, 1.0]."""
        r, g, b = self.sample_gradient(t)
        a = int(round(np.clip(alpha, 0.0, 1.0) * 255))
        return (r, g, b, a)


class PaletteManager:
    """Registry of curated palettes and factory for algorithmic palette generation."""

    _CURATED: Dict[str, ColorPalette] = {
        "obsidian_gold": ColorPalette(
            name="obsidian_gold",
            background=(14, 15, 18),
            colors=[
                (35, 30, 25),
                (110, 75, 30),
                (185, 130, 45),
                (230, 180, 80),
                (255, 225, 150)
            ],
            accent=(255, 235, 180),
            description="Deep black charcoal, aged bronze, glowing imperial gold and starlight amber."
        ),
        "bioluminescence": ColorPalette(
            name="bioluminescence",
            background=(6, 12, 22),
            colors=[
                (10, 35, 55),
                (15, 80, 110),
                (20, 140, 160),
                (45, 210, 190),
                (160, 255, 230)
            ],
            accent=(190, 255, 245),
            description="Abyssal ocean depths illuminated by glowing cyan, teal, and electric seafoam."
        ),
        "solar_flare": ColorPalette(
            name="solar_flare",
            background=(16, 10, 14),
            colors=[
                (60, 15, 30),
                (140, 30, 45),
                (220, 70, 35),
                (250, 150, 40),
                (255, 230, 120)
            ],
            accent=(255, 245, 200),
            description="High-energy cosmic emissions: volcanic crimson, burning cadmium, and radiant plasma."
        ),
        "cyberpunk_neon": ColorPalette(
            name="cyberpunk_neon",
            background=(10, 10, 16),
            colors=[
                (40, 15, 60),
                (130, 20, 120),
                (240, 40, 160),
                (0, 220, 240),
                (80, 255, 190)
            ],
            accent=(0, 245, 255),
            description="Synthetic nocturnal future: dark carbon, ultra-violet, electric magenta, and laser cyan."
        ),
        "sumi_ink": ColorPalette(
            name="sumi_ink",
            background=(242, 238, 230),  # Textured warm parchment
            colors=[
                (25, 25, 28),
                (65, 65, 72),
                (120, 120, 128),
                (180, 178, 175),
                (210, 205, 198)
            ],
            accent=(195, 45, 35),  # Cinnabar seal vermilion
            description="Traditional East Asian sumi-e ink wash on aged rice parchment with cinnabar red seal."
        ),
        "nordic_aurora": ColorPalette(
            name="nordic_aurora",
            background=(10, 18, 20),
            colors=[
                (18, 42, 45),
                (35, 95, 80),
                (70, 170, 120),
                (140, 220, 180),
                (210, 235, 245)
            ],
            accent=(240, 255, 250),
            description="Polar night, deep boreal pines, emerald aurora borealis, and crystalline glacier ice."
        ),
        "mineral_clay": ColorPalette(
            name="mineral_clay",
            background=(24, 22, 21),
            colors=[
                (60, 45, 40),
                (120, 80, 65),
                (175, 115, 90),
                (215, 165, 135),
                (238, 215, 195)
            ],
            accent=(220, 120, 75),
            description="Earthy geological strata: raw umber, terracotta, sandstone, and weathered bone."
        ),
        "celestial_nebula": ColorPalette(
            name="celestial_nebula",
            background=(8, 8, 15),
            colors=[
                (25, 15, 45),
                (70, 30, 95),
                (145, 45, 140),
                (75, 120, 210),
                (180, 220, 255)
            ],
            accent=(255, 255, 255),
            description="Interstellar stellar nursery: void black, deep violet, magenta cosmic dust, and starlight."
        )
    }

    @classmethod
    def get(cls, name: str) -> ColorPalette:
        """Retrieve a curated palette by key, falling back to obsidian_gold."""
        return cls._CURATED.get(name, cls._CURATED["obsidian_gold"])

    @classmethod
    def list_names(cls) -> List[str]:
        """List all available curated palette keys."""
        return list(cls._CURATED.keys())

    @classmethod
    def create_data_driven_palette(
        cls,
        mean: float,
        variance: float,
        volatility: float,
        correlation: float,
        name: str = "data_harmonic"
    ) -> ColorPalette:
        """
        Algorithmic palette synthesis directly derived from dataset metrics.

        - Base Hue = mean * 360 degrees
        - Saturation range = driven by variance and volatility
        - Lightness spread = guaranteed dark background with high-contrast radiant foreground
        """
        base_hue = float(mean % 1.0)
        # Choose harmony scheme based on correlation strength
        # High correlation -> Analogous (harmonious, unified)
        # Moderate correlation -> Triadic (balanced diversity)
        # Low correlation -> Complementary or Split-Complementary (high contrast drama)
        if correlation > 0.6:
            # Analogous: hues clustered within +/- 30 degrees
            hue_offsets = [-0.08, -0.04, 0.0, 0.04, 0.08]
        elif correlation > 0.3:
            # Triadic
            hue_offsets = [0.0, 0.05, 0.33, 0.38, 0.67]
        else:
            # Split-Complementary / High contrast
            hue_offsets = [0.0, 0.08, 0.5, 0.55, 0.6]

        colors: List[RGB] = []
        # Ensure progressive luminance from deep midtone to radiant highlight
        lightness_stops = [0.15, 0.30, 0.50, 0.70, 0.88]
        sat_base = float(np.clip(0.5 + volatility * 0.4, 0.4, 0.95))

        for h_off, l_val in zip(hue_offsets, lightness_stops):
            h = (base_hue + h_off) % 1.0
            s = sat_base
            r_f, g_f, b_f = colorsys.hls_to_rgb(h, l_val, s)
            colors.append((
                int(round(r_f * 255)),
                int(round(g_f * 255)),
                int(round(b_f * 255))
            ))

        # Background is a very deep, tinted version of the complementary hue
        bg_h = (base_hue + 0.5) % 1.0
        bg_r, bg_g, bg_b = colorsys.hls_to_rgb(bg_h, 0.05, 0.3)
        bg = (int(round(bg_r * 255)), int(round(bg_g * 255)), int(round(bg_b * 255)))

        # Radiant accent
        acc_h = (base_hue + 0.1) % 1.0
        acc_r, acc_g, acc_b = colorsys.hls_to_rgb(acc_h, 0.92, 0.9)
        accent = (int(round(acc_r * 255)), int(round(acc_g * 255)), int(round(acc_b * 255)))

        return ColorPalette(
            name=name,
            background=bg,
            colors=colors,
            accent=accent,
            description=f"Algorithmic harmonic palette derived from data (Hue {int(base_hue * 360)}°)"
        )
