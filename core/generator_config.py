"""
DATASCAPE - Unified Generator Configuration and Output Contract
================================================================

Shared configuration and output structures used by every procedural art
generator in DATASCAPE.

This module establishes a consistent interface between DATASCAPE's data
processing, artistic mapping and generators (Phase 2 of the 3D Art DNA
feature):

* :class:`GeneratorConfig` — a single configuration object that can be handed
  to any generator. It holds the generator type/name, canvas size, seed,
  palette & rendering settings, generator-specific parameters, data and
  feature-mapping settings, and segment processing settings.
* :class:`GeneratorOutput` — the standard result every generator produces:
  a colour image plus optional height map, segment ID map and generation
  metadata.
* :class:`GeneratorMetadata` — provenance + reproducibility information
  embedded in every output.

Design goals
------------
* Sensible defaults for every field.
* Validation of configuration values (raises :class:`ValueError` on invalid
  input) so bad configs fail fast and loudly.
* Deterministic output: the same ``seed`` + configuration + data signature
  always reproduces the same artwork, because every generator drives its RNG
  from ``config.seed``.
* No duplicated configuration logic across generators — :func:`config_to_visual_parameters`
  and :func:`canvas_to_output` are shared helpers.
* Full backward compatibility: existing ``generate(signature, params, width, height)``
  signatures return a :class:`~rendering.canvas.Canvas` exactly as before and are
  left untouched. :meth:`BaseArtGenerator.generate_with_config` is the new
  single-config entry point and wraps the existing ``generate``.

Output contract (Phase 2)
-------------------------
Only the parts that existing generators can support correctly are populated:

1. **colour image** — always present (every generator renders a Canvas).
2. **height map** — ``None`` for now. No existing generator produces a full
   (height, width) elevation grid, so we deliberately do *not* fabricate one.
   Landscape and portrait generators are natural future candidates.
3. **segment ID map** — ``None`` for now. No existing generator assigns every
   pixel to a segment/owner id. Voronoi and network generators are natural
   future candidates.
4. **generation metadata** — always present (generator name/type, seed,
   dimensions, palette, data source, config hash, timestamp, outputs present).

See ``GeneratorOutput.validate()`` for the dimension & shape rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import hashlib
import json
import re

import numpy as np
from PIL import Image

from core.artistic_mapper import ArtisticMapper, VisualParameters
from core.data_signature import DataSignature
from rendering.color_palette import ColorPalette, PaletteManager
from core.art_dna_recipe import ArtDNARecipe, RecipeCollector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MAX_CANVAS_DIM = 8192


def _snake_case(name: str) -> str:
    """Convert a CamelCase class name to a stable snake_case key."""
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return s2.lower()


def _json_safe(value: Any) -> Any:
    """Make an arbitrary value JSON-serialisable, falling back to its repr."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class GeneratorConfig:
    """Single configuration object consumed by every DATASCAPE generator.

    Parameters
    ----------
    generator_type:
        Stable snake_case algorithm key (e.g. ``"flow_field"``,
        ``"voronoi"``, ``"strange_attractor"``). Used to identify the
        algorithm independently of its human-readable name.
    generator_name:
        Human-readable name of the artistic algorithm.
    width, height:
        Canvas dimensions in pixels. Must be in ``[1, 8192]``.
    seed:
        Deterministic random seed. Must be a non-negative integer. The same
        seed + configuration + data signature always reproduces the same
        artwork.
    palette:
        Named colour palette fallback (e.g. ``"obsidian_gold"``). Used when
        ``palette_choice`` is a fixed palette name, and as the default for
        automatic palette selection.
    palette_choice:
        How the palette is chosen: ``"auto"`` (category-aware heuristic),
        ``"data_procedural"`` (synthesised from data metrics), or any curated
        palette name.
    texture_grain:
        Paper grain intensity in ``[0.0, 0.2]``.
    vignette_strength:
        Edge darkening in ``[0.0, 1.0]``.
    custom_settings:
        Generator-specific parameters (free-form dict). These are passed
        straight through to ``VisualParameters.custom_settings`` so
        individual generators can read whatever they need without the shared
        config knowing about them.
    data_category:
        Input category key (e.g. ``"financial_market"``) driving
        category-aware mapping.
    feature_mapping:
        Data / feature-mapping settings (free-form dict) describing how
        signature series are bound to visual parameters.
    segment_processing:
        Segment processing settings (free-form dict) for future 3D /
        segment-aware generators. Not used by current generators.
    """

    generator_type: str = "abstract"
    generator_name: str = "Generator"
    width: int = 1200
    height: int = 1200
    seed: int = 42
    palette: str = "obsidian_gold"
    palette_choice: str = "auto"
    texture_grain: float = 0.04
    vignette_strength: float = 0.35
    custom_settings: Dict[str, Any] = field(default_factory=dict)
    data_category: Optional[str] = None
    feature_mapping: Dict[str, Any] = field(default_factory=dict)
    segment_processing: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ validation
    def __post_init__(self) -> None:
        """Validate configuration values; raise ValueError on invalid input."""
        self._validate_dimension("width", self.width)
        self._validate_dimension("height", self.height)

        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError(
                f"seed must be a non-negative integer, got {self.seed!r}"
            )

        if not isinstance(self.texture_grain, (int, float)) or isinstance(self.texture_grain, bool):
            raise ValueError(f"texture_grain must be a number, got {self.texture_grain!r}")
        if not 0.0 <= float(self.texture_grain) <= 0.2:
            raise ValueError(
                f"texture_grain must be in [0.0, 0.2], got {self.texture_grain!r}"
            )

        if not isinstance(self.vignette_strength, (int, float)) or isinstance(self.vignette_strength, bool):
            raise ValueError(f"vignette_strength must be a number, got {self.vignette_strength!r}")
        if not 0.0 <= float(self.vignette_strength) <= 1.0:
            raise ValueError(
                f"vignette_strength must be in [0.0, 1.0], got {self.vignette_strength!r}"
            )

        if not isinstance(self.palette, str) or not self.palette.strip():
            raise ValueError(f"palette must be a non-empty string, got {self.palette!r}")

        valid_choices = {"auto", "data_procedural"} | set(PaletteManager.list_names())
        if self.palette_choice not in valid_choices:
            raise ValueError(
                f"palette_choice must be one of {sorted(valid_choices)}, "
                f"got {self.palette_choice!r}"
            )

        for attr in ("custom_settings", "feature_mapping", "segment_processing"):
            value = getattr(self, attr)
            if not isinstance(value, dict):
                raise ValueError(f"{attr} must be a dict, got {value!r}")

    @staticmethod
    def _validate_dimension(name: str, value: Any) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer, got {value!r}")
        if not 1 <= value <= _MAX_CANVAS_DIM:
            raise ValueError(
                f"{name} must be in [1, {_MAX_CANVAS_DIM}], got {value!r}"
            )

    # ------------------------------------------------------------------ serialization
    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable dictionary representation."""
        return {
            f.name: _json_safe(getattr(self, f.name))
            for f in fields(self)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GeneratorConfig":
        """Rebuild a :class:`GeneratorConfig` from a dictionary (e.g. from JSON)."""
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        return cls(**kwargs)

    def config_hash(self) -> str:
        """Deterministic short hash of the configuration.

        Useful for reproducibility checks: two configs with the same hash
        should produce identical artwork given the same data and seed.
        """
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def resolve_palette(self) -> ColorPalette:
        """Resolve the colour palette to use for rendering.

        For ``palette_choice == "auto"`` or ``"data_procedural"`` the actual
        palette is selected by :class:`core.artistic_mapper.ArtisticMapper`
        based on the data signature; this returns the configured fallback
        palette. For any other ``palette_choice`` the named palette is
        returned directly (falling back to ``obsidian_gold`` if unknown).
        """
        if self.palette_choice in ("auto", "data_procedural"):
            return PaletteManager.get(self.palette)
        return PaletteManager.get(self.palette_choice)


# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------

@dataclass
class GeneratorMetadata:
    """Provenance and reproducibility information for a generated artwork."""

    generator_name: str
    generator_type: str
    seed: int
    width: int
    height: int
    palette: str
    palette_choice: str
    data_source: str
    data_category: Optional[str]
    signature_summary: Dict[str, Any]
    config_hash: str
    generated_at: str
    outputs: Dict[str, bool]
    recipe: Optional["ArtDNARecipe"] = None


@dataclass
class GeneratorOutput:
    """Standard result produced by every DATASCAPE generator.

    Attributes
    ----------
    colour_image:
        The rendered RGB :class:`~PIL.Image.Image`. Always present.
    height_map:
        Optional 2D float array of shape ``(height, width)`` with values in
        ``[0.0, 1.0]`` representing per-pixel elevation. ``None`` unless the
        generator can produce a meaningful height map (no current generator
        does, so this is ``None`` in Phase 2).
    segment_id_map:
        Optional 2D integer array of shape ``(height, width)`` assigning each
        pixel to a segment/owner id. ``None`` unless the generator can
        produce meaningful segment ownership (no current generator does, so
        this is ``None`` in Phase 2).
    metadata:
        Generation metadata (provenance, reproducibility, outputs present).
    """

    colour_image: Image.Image
    height_map: Optional[np.ndarray] = None
    segment_id_map: Optional[np.ndarray] = None
    metadata: Optional[GeneratorMetadata] = None

    # ------------------------------------------------------------------ validation
    def validate(self) -> "GeneratorOutput":
        """Validate the output structure and dimension consistency.

        Raises
        ------
        ValueError
            If ``colour_image`` is missing, or if an optional map is present
            but has the wrong shape or dimensionality.
        """
        if self.colour_image is None:
            raise ValueError("GeneratorOutput.colour_image is required")

        img_w, img_h = self.colour_image.size  # PIL: (width, height)

        if self.height_map is not None:
            hmap = np.asarray(self.height_map)
            if hmap.ndim != 2:
                raise ValueError(
                    f"height_map must be a 2D array, got {hmap.ndim} dimensions"
                )
            if hmap.shape != (img_h, img_w):
                raise ValueError(
                    f"height_map shape {hmap.shape} must match colour_image "
                    f"dimensions (height={img_h}, width={img_w})"
                )

        if self.segment_id_map is not None:
            smap = np.asarray(self.segment_id_map)
            if smap.ndim != 2:
                raise ValueError(
                    f"segment_id_map must be a 2D array, got {smap.ndim} dimensions"
                )
            if smap.shape != (img_h, img_w):
                raise ValueError(
                    f"segment_id_map shape {smap.shape} must match colour_image "
                    f"dimensions (height={img_h}, width={img_w})"
                )

        return self

    @property
    def size(self) -> tuple:
        """``(width, height)`` of the colour image."""
        return self.colour_image.size

    @property
    def outputs_present(self) -> Dict[str, bool]:
        """Which of the four contract outputs are populated."""
        return {
            "colour_image": self.colour_image is not None,
            "height_map": self.height_map is not None,
            "segment_id_map": self.segment_id_map is not None,
            "metadata": self.metadata is not None,
        }


# ---------------------------------------------------------------------------
# Shared helpers (avoid duplicating logic across generators)
# ---------------------------------------------------------------------------

def config_to_visual_parameters(
    config: GeneratorConfig,
    signature: DataSignature,
    recipe_collector: Optional["RecipeCollector"] = None,
) -> VisualParameters:
    """Build :class:`core.artistic_mapper.VisualParameters` from a config.

    This is the single place where configuration is translated into the
    rendering parameters consumed by generators, so configuration logic is
    not duplicated across generators.

    Parameters
    ----------
    recipe_collector:
        Optional :class:`core.art_dna_recipe.RecipeCollector`. When provided,
        every data-to-visual mapping decision made by ArtisticMapper is
        recorded as it is computed (never reconstructed after generation).
    """
    overrides: Dict[str, Any] = {
        "texture_grain": float(config.texture_grain),
        "vignette_strength": float(config.vignette_strength),
    }
    overrides.update(config.custom_settings)

    return ArtisticMapper.map_to_visuals(
        signature,
        palette_choice=config.palette_choice,
        seed=config.seed,
        overrides=overrides,
        recipe_collector=recipe_collector,
    )


def canvas_to_output(
    canvas,
    config: GeneratorConfig,
    signature: DataSignature,
    height_map: Optional[np.ndarray] = None,
    segment_id_map: Optional[np.ndarray] = None,
    recipe: Optional[ArtDNARecipe] = None,
) -> GeneratorOutput:
    """Wrap a rendered :class:`~rendering.canvas.Canvas` in a :class:`GeneratorOutput`.

    Builds generation metadata and validates dimension consistency.
    """
    colour_image = canvas.get_rgb_image()

    metadata = GeneratorMetadata(
        generator_name=config.generator_name,
        generator_type=config.generator_type,
        seed=config.seed,
        width=config.width,
        height=config.height,
        palette=config.resolve_palette().name,
        palette_choice=config.palette_choice,
        data_source=getattr(signature, "source_name", ""),
        data_category=config.data_category or getattr(signature, "category", None),
        signature_summary=signature.summary() if hasattr(signature, "summary") else {},
        config_hash=config.config_hash(),
        generated_at=datetime.now(timezone.utc).isoformat(),
        outputs={
            "colour_image": True,
            "height_map": height_map is not None,
            "segment_id_map": segment_id_map is not None,
            "metadata": True,
        },
        recipe=recipe,
    )

    output = GeneratorOutput(
        colour_image=colour_image,
        height_map=height_map,
        segment_id_map=segment_id_map,
        metadata=metadata,
    )
    output.validate()
    return output


# ---------------------------------------------------------------------------
# Default output spec documentation (for tooling / docs)
# ---------------------------------------------------------------------------

OUTPUT_CONTRACT_SPEC: Dict[str, Dict[str, Any]] = {
    "colour_image": {
        "type": "PIL.Image.Image (RGB)",
        "shape": "(height, width, 3) uint8",
        "always_present": True,
        "description": "The rendered colour artwork.",
    },
    "height_map": {
        "type": "numpy.ndarray (float32)",
        "shape": "(height, width), values in [0.0, 1.0]",
        "always_present": False,
        "description": "Per-pixel elevation. Populated by Landscape and Portrait "
        "generators (data-driven terrain / sculpture depth fields). None for "
        "generators that cannot produce a meaningful full-canvas height map "
        "(never fabricated).",
    },
    "segment_id_map": {
        "type": "numpy.ndarray (int)",
        "shape": "(height, width)",
        "always_present": False,
        "description": "Per-pixel segment / owner id. Populated by Voronoi "
        "(cell ownership) and Network (node territory ownership) generators. "
        "None for generators that cannot assign meaningful segment ownership "
        "(never fabricated).",
    },
    "metadata": {
        "type": "GeneratorMetadata",
        "always_present": True,
        "description": "Provenance, reproducibility and output-presence info.",
    },
}
