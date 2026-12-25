"""
DATASCAPE - Input Category Registry

Defines the six input categories that structure the DATASCAPE upload experience.
Each category declares:

  * A human-readable label and description for the UI.
  * The file formats it accepts (only those are offered in that category's uploader).
  * Which generator families are artistically appropriate.

Categories are the highest-level organizing principle of DATASCAPE: they determine
how a file is ingested, which features are extracted, which generators can render
it, and how its visual identity is preserved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class InputCategory:
    """A single input category with its supported formats and generator families."""

    key: str                      # stable machine key, e.g. 'financial_market'
    label: str                    # human-readable UI label
    description: str              # short description shown in the uploader
    supported_formats: List[str]  # file extensions, e.g. ['csv', 'xlsx', 'json']
    generator_categories: List[str] = field(default_factory=list)  # e.g. ['abstract', 'financial']

    def accepts(self, extension: str) -> bool:
        """Return True if this category accepts a file with the given extension."""
        return extension.lower().lstrip(".") in [f.lower().lstrip(".") for f in self.supported_formats]


# ---------------------------------------------------------------------------
# Category definitions
# ---------------------------------------------------------------------------

CATEGORIES: Dict[str, InputCategory] = {
    "graphs_numerical": InputCategory(
        key="graphs_numerical",
        label="Graphs & Numerical Data",
        description=(
            "Tabular and time-series data: curves, trends, and numerical "
            "relationships transformed into layered flowing paths."
        ),
        supported_formats=["csv", "xlsx", "xls", "json", "png", "jpg", "jpeg", "pdf"],
        generator_categories=["abstract", "flow_field", "voronoi", "landscape"],
    ),
    "financial_market": InputCategory(
        key="financial_market",
        label="Financial & Market Data",
        description=(
            "OHLC / candlestick and market data: candle bodies, wicks, "
            "bullish/bearish direction, price movement and volatility preserved."
        ),
        supported_formats=["csv", "xlsx", "xls", "json", "png", "jpg", "jpeg", "pdf"],
        generator_categories=["abstract", "financial", "flow_field", "voronoi"],
    ),
    "weather_environmental": InputCategory(
        key="weather_environmental",
        label="Weather & Environmental Data",
        description=(
            "Temperature, pressure, humidity, wind and other environmental "
            "measurements rendered as atmospheric forms and fluid fields."
        ),
        supported_formats=["csv", "xlsx", "xls", "json", "png", "jpg", "jpeg", "pdf"],
        generator_categories=["abstract", "landscape", "flow_field", "reaction_diffusion"],
    ),
    "text_conversations": InputCategory(
        key="text_conversations",
        label="Text & Conversations",
        description=(
            "Written language and dialogue: expressive typography, word-frequency "
            "structures, and interconnected text patterns."
        ),
        supported_formats=["txt", "csv", "json", "png", "jpg", "jpeg", "pdf"],
        generator_categories=["abstract", "typography", "particle"],
    ),
    "images_documents": InputCategory(
        key="images_documents",
        label="Images & Documents",
        description=(
            "Pictures and documents: colour, contrast, edges, texture and spatial "
            "distribution extracted as visual features; chart/table data best-effort."
        ),
        supported_formats=["png", "jpg", "jpeg", "pdf"],
        generator_categories=["abstract", "voronoi", "reaction_diffusion"],
    ),
    "networks_relationships": InputCategory(
        key="networks_relationships",
        label="Networks & Relationships",
        description=(
            "Nodes, edges, clusters and connectivity: intricate network landscapes "
            "and interconnected organic structures."
        ),
        supported_formats=["csv", "json", "xlsx", "png", "jpg", "jpeg", "pdf"],
        generator_categories=["abstract", "network", "voronoi", "geometric"],
    ),
}

# Ordered list of categories for stable UI presentation.
CATEGORY_ORDER: List[str] = [
    "graphs_numerical",
    "financial_market",
    "weather_environmental",
    "text_conversations",
    "images_documents",
    "networks_relationships",
]


def get_category(key: str) -> InputCategory:
    """Retrieve a category by key, raising KeyError if unknown."""
    if key not in CATEGORIES:
        raise KeyError(f"Unknown DATASCAPE category: {key}")
    return CATEGORIES[key]


def list_categories() -> List[InputCategory]:
    """Return all categories in stable UI order."""
    return [CATEGORIES[k] for k in CATEGORY_ORDER]


def category_for_extension(extension: str) -> List[str]:
    """
    Return category keys that accept a file with the given extension.

    Some formats (PNG, JPG, PDF) are accepted by multiple categories; the UI
    lets the user pick the most semantically appropriate one.
    """
    ext = extension.lower().lstrip(".")
    return [key for key, cat in CATEGORIES.items() if cat.accepts(ext)]
