"""
DATASCAPE - Standardized Data Signature
Universal contract between data extraction and procedural art generation.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
import numpy as np


@dataclass
class DataSignature:
    """
    Standardized, normalized representation of any input dataset.

    All numeric scalar metrics are strictly normalized into [0.0, 1.0]
    (with skewness in [-1.0, 1.0]), making them directly bindable
    to artistic parameters like turbulence, density, palette shift,
    and symmetry without fear of scale breakage.
    """
    # Provenance
    source_name: str
    data_type: str  # 'tabular', 'time_series', 'text', 'hierarchical_json', 'image_visual', 'image_structured', 'pdf_*'
    category: Optional[str] = None  # input category key, e.g. 'financial_market', 'weather_environmental'
    row_count: int = 0
    col_count: int = 0

    # ------------------------------------------------------------------ traceability
    # Maps a derived series name (e.g. "primary_series") to a list of original
    # row positions that each output element was traced back to. Length matches
    # the series length so every generated value can be traced to a source row.
    source_positions: Dict[str, List[int]] = field(default_factory=dict)

    # Human-readable source-segment references for each derived series
    # (e.g. column name, page number, word index range).
    segment_refs: Dict[str, str] = field(default_factory=dict)

    # Original row positions that were missing/invalid and dropped from the
    # derived series. Preserved so downstream code never silently loses them.
    missing_positions: List[int] = field(default_factory=list)

    # Human-readable log of transformations/filters applied during extraction
    # (e.g. "filled 3 NaN values in column 'Close' by forward-fill").
    filter_log: List[str] = field(default_factory=list)
    feature_names: List[str] = field(default_factory=list)

    # Core normalized statistical metrics [0.0, 1.0]
    mean: float = 0.5            # Central tendency
    std: float = 0.25            # Dispersion / Spread
    variance: float = 0.1        # Dispersion squared
    volatility: float = 0.2      # Point-to-point fluctuation rate (first difference)
    skewness: float = 0.0        # Distribution asymmetry [-1.0 (left), 0.0 (symmetric), 1.0 (right)]
    kurtosis: float = 0.2        # Peakedness & heavy tails [0.0 = flat, 1.0 = sharp spikes]
    entropy: float = 0.5         # Shannon entropy / informational unpredictability
    periodicity: float = 0.0     # Cyclic autocorrelation strength (rhythm / repetition)
    correlation_strength: float = 0.0  # Mean inter-feature correlation magnitude
    sparsity: float = 0.0        # Fraction of near-zero values (negative space driver)

    # Multi-dimensional signals for generative geometry
    # Primary continuous series sampled/resampled to a standard length (e.g. 512 points in [0, 1])
    primary_series: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 1.0, 256))
    secondary_series: Optional[np.ndarray] = None

    # 2D correlation matrix for relational structures (e.g. Voronoi nodes, network lattices)
    correlation_matrix: Optional[np.ndarray] = None

    # Quantiles for spatial depth or stratified layers: [10%, 25%, 50%, 75%, 90%]
    distribution_quantiles: List[float] = field(default_factory=lambda: [0.1, 0.25, 0.5, 0.75, 0.9])

    # Categorical or vocabulary distribution for multi-color groupings
    category_weights: Dict[str, float] = field(default_factory=dict)

    # Raw unnormalized metadata for studio inspection
    raw_summary: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        """Return a clean dictionary representation of key characteristics for UI display."""
        return {
            "source": self.source_name,
            "type": self.data_type,
            "dimensions": f"{self.row_count} rows × {self.col_count} columns",
            "mean": round(self.mean, 4),
            "std": round(self.std, 4),
            "volatility": round(self.volatility, 4),
            "entropy": round(self.entropy, 4),
            "periodicity": round(self.periodicity, 4),
            "kurtosis": round(self.kurtosis, 4),
            "skewness": round(self.skewness, 4),
            "sparsity": round(self.sparsity, 4),
            "correlation_strength": round(self.correlation_strength, 4),
            "traceable_series": list(self.source_positions.keys()),
            "missing_count": len(self.missing_positions),
        }

    def traceability_report(self) -> Dict[str, Any]:
        """Return a detailed traceability report for debugging and UI inspection."""
        return {
            "source_name": self.source_name,
            "data_type": self.data_type,
            "category": self.category,
            "row_count": self.row_count,
            "col_count": self.col_count,
            "series_positions": {
                series: {"positions": positions, "length": len(positions)}
                for series, positions in self.source_positions.items()
            },
            "segment_refs": dict(self.segment_refs),
            "missing_positions": list(self.missing_positions),
            "missing_count": len(self.missing_positions),
            "filter_log": list(self.filter_log),
        }
