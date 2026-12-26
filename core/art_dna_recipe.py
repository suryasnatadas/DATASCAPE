"""
DATASCAPE - Art DNA Recipe Engine
=================================

Captures every data-to-visual mapping decision made by ArtisticMapper during
artwork generation, producing a deterministic, JSON-serialisable "recipe" that
explains why an artwork looks the way it does.

A recipe records, for each mapping decision:

* source feature        - e.g. "volatility", "entropy", "category"
* actual source value   - the real value read from the DataSignature
* mapping rule          - human-readable formula / heuristic applied
* target parameter      - e.g. "turbulence", "density", "palette"
* resulting value       - the value actually used for rendering
* source segment        - human-readable segment reference (column, word range, ...)
* source positions      - original row/token positions traced to source data

Design goals
------------
* Capture decisions *as they are made* inside ArtisticMapper, never
  reconstructed or approximated after generation.
* Deterministic: same GeneratorConfig + seed + DataSignature => same recipe_id
  and identical entries.
* Backward compatible: the recipe collector is optional; existing callers of
  map_to_visuals and canvas_to_output are unaffected.
* Extensible: generator_specific dict supports future per-generator decisions
  (e.g. Voronoi seed placement) without redesign.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import hashlib
import json

import numpy as np


@dataclass
class RecipeEntry:
    """A single data-to-visual mapping decision made during generation."""

    source_feature: str
    actual_value: Any
    mapping_rule: str
    target_parameter: str
    resulting_value: Any
    source_segment: Optional[str] = None
    source_positions: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_feature": self.source_feature,
            "actual_value": _json_safe(self.actual_value),
            "mapping_rule": self.mapping_rule,
            "target_parameter": self.target_parameter,
            "resulting_value": _json_safe(self.resulting_value),
            "source_segment": self.source_segment,
            "source_positions": list(self.source_positions),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RecipeEntry":
        return cls(
            source_feature=data["source_feature"],
            actual_value=data["actual_value"],
            mapping_rule=data["mapping_rule"],
            target_parameter=data["target_parameter"],
            resulting_value=data["resulting_value"],
            source_segment=data.get("source_segment"),
            source_positions=list(data.get("source_positions", [])),
        )


@dataclass
class ArtDNARecipe:
    """Complete recipe of all mapping decisions for one artwork."""

    recipe_id: str
    generator_type: str
    generator_name: str
    seed: int
    canvas_width: int
    canvas_height: int
    entries: List[RecipeEntry] = field(default_factory=list)
    signature_summary: Dict[str, Any] = field(default_factory=dict)
    config_hash: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    outputs_present: Dict[str, bool] = field(default_factory=dict)
    generator_specific: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "generator_type": self.generator_type,
            "generator_name": self.generator_name,
            "seed": self.seed,
            "canvas_width": self.canvas_width,
            "canvas_height": self.canvas_height,
            "entries": [e.to_dict() for e in self.entries],
            "signature_summary": self.signature_summary,
            "config_hash": self.config_hash,
            "created_at": self.created_at,
            "outputs_present": self.outputs_present,
            "generator_specific": self.generator_specific,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArtDNARecipe":
        return cls(
            recipe_id=data["recipe_id"],
            generator_type=data["generator_type"],
            generator_name=data["generator_name"],
            seed=data["seed"],
            canvas_width=data["canvas_width"],
            canvas_height=data["canvas_height"],
            entries=[RecipeEntry.from_dict(e) for e in data.get("entries", [])],
            signature_summary=data.get("signature_summary", {}),
            config_hash=data.get("config_hash", ""),
            created_at=data.get("created_at", ""),
            outputs_present=data.get("outputs_present", {}),
            generator_specific=data.get("generator_specific", {}),
        )


class RecipeCollector:
    """Accumulates RecipeEntry decisions as ArtisticMapper makes them.

    Pass an instance to ``ArtisticMapper.map_to_visuals(recipe_collector=...)``
    to capture actual mapping decisions as they are computed.
    """

    def __init__(self) -> None:
        self.entries: List[RecipeEntry] = []

    def add_entry(
        self,
        source_feature: str,
        actual_value: Any,
        mapping_rule: str,
        target_parameter: str,
        resulting_value: Any,
        source_segment: Optional[str] = None,
        source_positions: Optional[List[int]] = None,
    ) -> None:
        self.entries.append(
            RecipeEntry(
                source_feature=source_feature,
                actual_value=_json_safe(actual_value),
                mapping_rule=mapping_rule,
                target_parameter=target_parameter,
                resulting_value=_json_safe(resulting_value),
                source_segment=source_segment,
                source_positions=list(source_positions or []),
            )
        )

    def build_recipe(
        self,
        config: Any,
        signature: Any,
        outputs_present: Optional[Dict[str, bool]] = None,
        generator_specific: Optional[Dict[str, Any]] = None,
    ) -> ArtDNARecipe:
        """Assemble an ArtDNARecipe from the collected entries."""
        recipe_id = _compute_recipe_id(config, self.entries)
        return ArtDNARecipe(
            recipe_id=recipe_id,
            generator_type=config.generator_type,
            generator_name=config.generator_name,
            seed=config.seed,
            canvas_width=config.width,
            canvas_height=config.height,
            entries=list(self.entries),
            signature_summary=signature.summary()
            if hasattr(signature, "summary")
            else {},
            config_hash=config.config_hash(),
            outputs_present=outputs_present or {},
            generator_specific=generator_specific or {},
        )


def _json_safe(value: Any) -> Any:
    """Make a value JSON-serialisable, rounding floats for stable round-trip."""
    if isinstance(value, (np.floating,)):
        return round(float(value), 6)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float):
        return round(value, 6)
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


def _compute_recipe_id(config: Any, entries: List[RecipeEntry]) -> str:
    """Deterministic short hash binding config, seed, and mapping decisions."""
    payload = {
        "config_hash": config.config_hash(),
        "seed": config.seed,
        "entries": [e.to_dict() for e in entries],
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def save_recipe(recipe: ArtDNARecipe, path: str) -> str:
    """Serialise a recipe to JSON and write it to disk. Returns the path."""
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(recipe.to_dict(), indent=2, default=str), encoding="utf-8")
    return str(p)


def load_recipe(path: str) -> ArtDNARecipe:
    """Load a recipe from a JSON file written by save_recipe."""
    from pathlib import Path

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ArtDNARecipe.from_dict(data)


def build_recipe(
    config: Any,
    signature: Any,
    entries: List[RecipeEntry],
    outputs_present: Optional[Dict[str, bool]] = None,
    generator_specific: Optional[Dict[str, Any]] = None,
) -> ArtDNARecipe:
    """Convenience: build an ArtDNARecipe from a list of pre-collected entries."""
    collector = RecipeCollector()
    collector.entries = list(entries)
    return collector.build_recipe(config, signature, outputs_present, generator_specific)
