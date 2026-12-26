"""
DATASCAPE - Abstract Base Generator Interface
Standard interface that all procedural art generators implement.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from rendering.canvas import Canvas

from core.generator_config import (
    GeneratorConfig,
    GeneratorOutput,
    canvas_to_output,
    config_to_visual_parameters,
)
from core.art_dna_recipe import ArtDNARecipe, RecipeCollector


class BaseArtGenerator(ABC):
    """
    Abstract Base Class for all procedural artwork generators.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of the artistic algorithm."""
        pass

    @property
    @abstractmethod
    def category(self) -> str:
        """Category: 'abstract', 'portrait', 'landscape'."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Short artistic description of the visual style."""
        pass

    @abstractmethod
    def generate(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int = 1200,
        height: int = 1200
    ) -> Canvas:
        """
        Generate artwork deterministically from a DataSignature and VisualParameters.
        Returns a Canvas instance ready for display, layering, or export.
        """
        pass

    # ------------------------------------------------------------------ new single-config entry point
    def generate_with_config(
        self,
        config: GeneratorConfig,
        signature: DataSignature,
        height_map: Optional[np.ndarray] = None,
        segment_id_map: Optional[np.ndarray] = None,
        recipe: Optional[ArtDNARecipe] = None,
    ) -> GeneratorOutput:
        """
        Generate artwork from a single unified :class:`GeneratorConfig`.

        This is the Phase 2 entry point every generator should eventually use.
        It translates the config into :class:`core.artistic_mapper.VisualParameters`
        via :func:`core.generator_config.config_to_visual_parameters`, delegates
        to the existing :meth:`generate`, and wraps the resulting
        :class:`~rendering.canvas.Canvas` in a :class:`GeneratorOutput`.

        Default implementation: preserves existing visual behaviour exactly,
        producing only the colour image + metadata parts of the output contract
        (height map and segment id map are ``None`` because no current
        generator can provide them meaningfully).

        Subclasses that can produce meaningful height maps or segment ID maps
        override this method and pass real arrays via ``height_map`` and
        ``segment_id_map``.

        Parameters
        ----------
        config:
            Unified generator configuration (dimensions, seed, palette, ...).
        signature:
            Normalised data signature driving the artwork.
        height_map:
            Optional 2D float array of shape ``(height, width)`` with values in
            ``[0.0, 1.0]`` representing per-pixel elevation. ``None`` by default.
        segment_id_map:
            Optional 2D integer array of shape ``(height, width)`` assigning each
            pixel to a segment/owner id. ``None`` by default.
        recipe:
            Optional :class:`core.art_dna_recipe.ArtDNARecipe` describing the
            data-to-visual mapping decisions behind this artwork. If not
            supplied, one is built automatically from the mapping decisions
            made during parameter translation.

        Returns
        -------
        GeneratorOutput
            Colour image (always), generation metadata (always), plus any
            height map / segment id map supplied by the subclass, and the
            attached Art DNA recipe (if any).
        """
        collector = RecipeCollector()
        params = config_to_visual_parameters(
            config, signature, recipe_collector=collector
        )
        canvas = self.generate(
            signature,
            params,
            width=config.width,
            height=config.height,
        )
        if recipe is None:
            recipe = collector.build_recipe(
                config,
                signature,
                outputs_present={
                    "colour_image": True,
                    "height_map": height_map is not None,
                    "segment_id_map": segment_id_map is not None,
                    "metadata": True,
                },
            )
        return canvas_to_output(
            canvas,
            config=config,
            signature=signature,
            height_map=height_map,
            segment_id_map=segment_id_map,
            recipe=recipe,
        )

    @staticmethod
    def apply_symmetry(
        points: List[Tuple[float, float]],
        folds: int
    ) -> List[List[Tuple[float, float]]]:
        """
        Replicates a normalized point path around the canvas center (0.5, 0.5)
        across specified symmetry folds (e.g. 2 for bilateral, 4, 6, 8 for radial).
        """
        if folds <= 1 or not points:
            return [points]

        replicated_paths: List[List[Tuple[float, float]]] = [points]
        cx, cy = 0.5, 0.5

        for f in range(1, folds):
            angle = (2.0 * np.pi / folds) * f
            cos_a = np.cos(angle)
            sin_a = np.sin(angle)

            rotated_path = []
            for x, y in points:
                # Center-relative
                dx = x - cx
                dy = y - cy
                # 2D rotation matrix
                rx = cx + (dx * cos_a - dy * sin_a)
                ry = cy + (dx * sin_a + dy * cos_a)
                rotated_path.append((float(rx), float(ry)))

            replicated_paths.append(rotated_path)

        return replicated_paths
