"""
DATASCAPE - Artistic Parameter Mapping Engine
Translates abstract mathematical DataSignatures into concrete visual rendering parameters.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple
import numpy as np

from .data_signature import DataSignature
from rendering.color_palette import ColorPalette, PaletteManager


@dataclass
class VisualParameters:
    """Concrete rendering directives consumed by procedural art generators."""
    palette: ColorPalette
    density: int                    # Number of particles, seeds, or streamlines (e.g. 500 - 8000)
    turbulence: float               # Flow distortion / vector field curl [0.0, 1.0]
    line_width: float               # Stroke width in pixels at base resolution [0.5, 8.0]
    alpha: float                    # Base opacity per stroke/element [0.02, 1.0]
    symmetry_folds: int             # Rotational symmetry (1 = none, 2, 4, 6, 8)
    complexity: float               # Fractal octaves, recursion depth, or sub-divisions [0.0, 1.0]
    step_size: float                # Simulation integration step size [0.001, 0.05]
    seed: int                       # Deterministic random seed
    aspect_ratio: Tuple[int, int] = (1000, 1000)  # Width, Height
    texture_grain: float = 0.04     # Micro-texture paper grain intensity [0.0, 0.2]
    vignette_strength: float = 0.35 # Edge darkening [0.0, 1.0]
    custom_settings: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        """User-friendly summary of visual parameters."""
        return {
            "palette": self.palette.name,
            "density": self.density,
            "turbulence": round(self.turbulence, 3),
            "line_width": round(self.line_width, 2),
            "alpha": round(self.alpha, 3),
            "symmetry_folds": self.symmetry_folds,
            "complexity": round(self.complexity, 3),
            "seed": self.seed
        }


class ArtisticMapper:
    """
    Intelligent rule-based mathematical mapping engine.
    Supports both automatic heuristic synthesis and explicit user customization.
    """

    @classmethod
    def map_to_visuals(
        cls,
        signature: DataSignature,
        palette_choice: str = "auto",
        seed: Optional[int] = None,
        overrides: Optional[Dict[str, Any]] = None
    ) -> VisualParameters:
        """
        Derive full VisualParameters from a DataSignature with optional overrides.

        Category-aware: when signature.category is set, the mapper selects
        category-appropriate palettes and parameter ranges so different input
        categories produce visually distinct artwork.
        """
        overrides = overrides or {}
        rng_seed = seed if seed is not None else 42
        category = signature.category

        # 1. Palette Selection (category-aware auto)
        if palette_choice == "auto":
            palette = cls._select_automatic_palette(signature, category=category)
        elif palette_choice == "data_procedural":
            palette = PaletteManager.create_data_driven_palette(
                mean=signature.mean,
                variance=signature.variance,
                volatility=signature.volatility,
                correlation=signature.correlation_strength
            )
        else:
            palette = PaletteManager.get(palette_choice)

        # 2. Density mapping: driven by entropy (information richness) and row volume
        base_density = int(800 + signature.entropy * 3200)

        # Category-appropriate density ranges
        if category == "text_conversations":
            base_density = int(np.clip(400 + signature.entropy * 2400, 300, 2000))
        elif category == "networks_relationships":
            base_density = int(np.clip(600 + signature.correlation_strength * 2000, 400, 3000))
        elif category == "financial_market":
            base_density = int(np.clip(700 + signature.volatility * 2600, 500, 4000))

        # 3. Turbulence: driven by volatility and variance
        turbulence = float(np.clip(signature.volatility * 0.75 + signature.variance * 0.5, 0.05, 0.95))

        # Category-specific turbulence tweaks
        if category == "weather_environmental":
            turbulence = float(np.clip(turbulence * 0.85 + signature.entropy * 0.15, 0.05, 0.95))
        elif category == "text_conversations":
            turbulence = float(np.clip(turbulence * 0.6, 0.05, 0.7))  # text stays more ordered

        # 4. Stroke width: inversely related to density
        line_width = float(np.clip(3.5 / (1.0 + base_density / 1200.0) + signature.sparsity * 1.5, 0.5, 6.0))

        # 5. Alpha (opacity)
        alpha = float(np.clip(25.0 / np.sqrt(max(base_density, 100)), 0.03, 0.45))

        # 6. Symmetry: mapped directly to periodicity
        p = signature.periodicity
        if p > 0.75:
            symmetry_folds = 8
        elif p > 0.55:
            symmetry_folds = 6
        elif p > 0.35:
            symmetry_folds = 4
        elif p > 0.20:
            symmetry_folds = 2
        else:
            symmetry_folds = 1

        # 7. Complexity: driven by skewness and kurtosis
        complexity = float(np.clip(0.3 + signature.kurtosis * 0.4 + abs(signature.skewness) * 0.3, 0.1, 0.95))

        # 8. Step size for numerical integration
        step_size = float(np.clip(0.003 + (1.0 - turbulence) * 0.015, 0.002, 0.03))

        # Build default parameters
        params = VisualParameters(
            palette=palette,
            density=base_density,
            turbulence=turbulence,
            line_width=line_width,
            alpha=alpha,
            symmetry_folds=symmetry_folds,
            complexity=complexity,
            step_size=step_size,
            seed=rng_seed,
            aspect_ratio=(1200, 1200),
            texture_grain=0.04,
            vignette_strength=0.35,
            custom_settings={}
        )

        # Apply any explicit user overrides
        for k, v in overrides.items():
            if hasattr(params, k):
                if k == "palette" and isinstance(v, str):
                    setattr(params, k, PaletteManager.get(v))
                else:
                    setattr(params, k, v)
            else:
                params.custom_settings[k] = v

        return params

    @classmethod
    def _select_automatic_palette(cls, signature: DataSignature, category: Optional[str] = None) -> ColorPalette:
        """Heuristically match the emotional/aesthetic mood of the dataset to a palette.

        Category-aware: different categories get different default palette
        families so a financial dataset never looks like a weather dataset.
        """
        # Text -> sumi ink (expressive typography)
        if category == "text_conversations" or signature.data_type == "text":
            return PaletteManager.get("sumi_ink")

        # Financial -> solar flare or obsidian gold (market energy)
        if category == "financial_market":
            return PaletteManager.get("solar_flare") if signature.volatility > 0.5 else PaletteManager.get("obsidian_gold")

        # Weather -> nordic aurora or bioluminescence (atmospheric)
        if category == "weather_environmental":
            return PaletteManager.get("nordic_aurora") if signature.mean > 0.5 else PaletteManager.get("bioluminescence")

        # Networks -> celestial nebula (interconnected nodes in void)
        if category == "networks_relationships":
            return PaletteManager.get("celestial_nebula")

        # Images/documents -> mineral clay (earthy, grounded)
        if category == "images_documents":
            return PaletteManager.get("mineral_clay")

        # Graphs/numerical -> obsidian gold (classic, structured)
        if category == "graphs_numerical":
            return PaletteManager.get("obsidian_gold")

        # --- Legacy data_type-based fallbacks (unchanged behavior) ---
        if signature.data_type == "text":
            return PaletteManager.get("sumi_ink")

        # High volatility / chaotic -> Solar flare or Cyberpunk
        if signature.volatility > 0.6:
            return PaletteManager.get("solar_flare") if signature.skewness > 0 else PaletteManager.get("cyberpunk_neon")

        # High periodicity / structured rhythm -> Obsidian Gold or Nordic Aurora
        if signature.periodicity > 0.4:
            return PaletteManager.get("obsidian_gold")

        # High entropy / rich organic distribution -> Bioluminescence
        if signature.entropy > 0.6:
            return PaletteManager.get("bioluminescence")

        # Earthy / steady / low variance -> Mineral Clay
        if signature.variance < 0.15:
            return PaletteManager.get("mineral_clay")

        # Default sophisticated deep cosmic palette
        return PaletteManager.get("celestial_nebula")
