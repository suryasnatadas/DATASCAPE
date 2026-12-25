"""
DATASCAPE - Mathematical Normalization Engine
Safely transforms raw, unbounded, or skewed data into controlled [0.0, 1.0] intervals.
"""

from typing import Dict, Tuple, Union
import numpy as np


class DataNormalizer:
    """Provides robust, outlier-resistant mathematical scaling for artistic parameters."""

    @staticmethod
    def min_max_scale(arr: np.ndarray, target_range: Tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
        """
        Scale array to target range [low, high].
        If array is constant, returns array filled with the midpoint.
        """
        arr = np.asarray(arr, dtype=np.float64)
        if arr.size == 0:
            return arr

        min_val = np.nanmin(arr)
        max_val = np.nanmax(arr)

        if np.isclose(max_val, min_val) or np.isnan(min_val) or np.isnan(max_val):
            mid = (target_range[0] + target_range[1]) / 2.0
            return np.full_like(arr, mid)

        normalized = (arr - min_val) / (max_val - min_val)
        low, high = target_range
        return low + normalized * (high - low)

    @staticmethod
    def robust_scale(
        arr: np.ndarray,
        p_low: float = 2.0,
        p_high: float = 98.0,
        target_range: Tuple[float, float] = (0.0, 1.0)
    ) -> np.ndarray:
        """
        Winsorized percentile scaling to prevent solitary extreme outliers
        from compressing 99% of the dataset into an imperceptible sliver.
        """
        arr = np.asarray(arr, dtype=np.float64)
        if arr.size == 0:
            return arr

        # Filter NaNs for percentile calculation
        valid_mask = ~np.isnan(arr)
        if not np.any(valid_mask):
            return np.full_like(arr, 0.5)

        low_val = np.percentile(arr[valid_mask], p_low)
        high_val = np.percentile(arr[valid_mask], p_high)

        if np.isclose(high_val, low_val):
            return DataNormalizer.min_max_scale(arr, target_range)

        clipped = np.clip(arr, low_val, high_val)
        return DataNormalizer.min_max_scale(clipped, target_range)

    @staticmethod
    def sigmoid_scale(arr: np.ndarray, center: float = 0.0, temperature: float = 1.0) -> np.ndarray:
        """
        S-curve transformation that smoothly confines infinite or unbounded
        data to (0.0, 1.0) with organic non-linear compression at edges.
        """
        arr = np.asarray(arr, dtype=np.float64)
        z = (arr - center) / max(temperature, 1e-6)
        # Avoid overflow
        z_safe = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z_safe))

    @staticmethod
    def resample_series(
        arr: np.ndarray,
        target_length: int = 256,
        return_positions: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Dict[int, int]]]:
        """
        Linearly resamples a 1D sequence to exactly target_length.
        Guarantees generators receive a consistent trajectory length regardless of
        whether the source dataset had 12 rows or 100,000 rows.

        When ``return_positions`` is True, also returns a ``position_map`` that maps
        each resampled (target) index back to the index it was drawn from in the
        input ``arr``. This lets callers trace generated values back to their
        original source positions instead of silently losing them during
        resampling.
        """
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim > 1:
            arr = arr.flatten()

        # Handle edge cases
        valid_mask = ~np.isnan(arr)
        valid = arr[valid_mask]
        valid_positions = np.flatnonzero(valid_mask)  # indices in `arr` of valid values

        if len(valid) == 0:
            out = np.linspace(0.0, 1.0, target_length)
            if return_positions:
                return out, {}
            return out
        if len(valid) == 1:
            out = np.full(target_length, valid[0])
            if return_positions:
                position_map = {ti: int(valid_positions[0]) for ti in range(target_length)}
                return out, position_map
            return out

        current_indices = np.linspace(0, 1, len(valid))
        target_indices = np.linspace(0, 1, target_length)
        resampled = np.interp(target_indices, current_indices, valid)

        if not return_positions:
            return resampled

        # Map each target index back to the index it was drawn from in `arr`.
        # np.interp(target_t) picks the valid source point nearest to target_t.
        position_map: Dict[int, int] = {}
        last_valid = int(valid_positions[-1])
        for ti in range(target_length):
            t = float(target_indices[ti])
            src_idx_in_valid = int(round(t * (len(valid) - 1)))
            src_idx_in_valid = min(max(src_idx_in_valid, 0), len(valid) - 1)
            position_map[ti] = int(valid_positions[src_idx_in_valid])

        return resampled, position_map
