"""
DATASCAPE - Abstract Base Generator Interface
Standard interface that all procedural art generators implement.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple
import numpy as np

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from rendering.canvas import Canvas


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
