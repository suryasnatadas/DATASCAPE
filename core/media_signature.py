"""
DATASCAPE - Media → DataSignature Bridge

Converts ImageExtractionResult / PdfExtractionResult into a standardized
DataSignature consumable by the existing ArtisticMapper and procedural
generators.

The mapping is purely mathematical (no AI):

  * Visual features (brightness, contrast, edge density, texture, colour
    entropy, spatial distribution) drive the statistical metrics
    (mean/std/volatility/etc.) and the primary_series.
  * Structured data (OCR text, tables, numbers) drives its own set of metrics
    and is kept distinct from visual features (requirement 7).

Both extraction kinds contribute to the signature, but their contributions are
recorded separately in ``raw_summary`` so the UI can show a structured-vs-visual
breakdown (requirement 6 / 7).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import logging

import numpy as np

from .data_signature import DataSignature
from .image_extractor import ImageExtractionResult
from .pdf_extractor import PdfExtractionResult
from .normalizer import DataNormalizer

logger = logging.getLogger("datascape.media_signature")


def image_to_signature(
    result: ImageExtractionResult,
    target_sample_size: int = 512,
) -> DataSignature:
    """
    Build a DataSignature from an ImageExtractionResult.

    Visual features map to statistical metrics; structured (OCR) data maps to
    category_weights / raw_summary. Contributions are tracked separately.
    """
    vf = result.visual_features or {}
    sd = result.structured_data or {}

    # ---- Primary series from a spatial brightness scanline ------------------
    # Build a 1D signal by sampling brightness down the image centre column(s),
    # giving generators a trajectory that reflects the image's tonal structure.
    primary_series = _build_primary_series(result, target_sample_size)

    # ---- Statistical metrics from visual features ---------------------------
    brightness = float(vf.get("brightness", 0.5))
    contrast = float(vf.get("contrast_std", 0.25))
    edge_density = float(vf.get("edge_density", 0.0))
    texture = float(vf.get("texture_roughness", 0.0))
    colour_entropy = float(vf.get("colour_entropy", 0.5))
    info_fraction = float(vf.get("information_fraction", 0.0))
    radial = float(vf.get("radial_contrast", 0.5))

    mean_val = float(np.clip(brightness, 0.0, 1.0))
    std_val = float(np.clip(contrast, 0.0, 1.0))
    variance_val = float(np.clip(std_val ** 2, 0.0, 1.0))
    # Volatility from edge density (more edges = more point-to-point change)
    volatility_val = float(np.clip(edge_density * 4.0 + texture * 0.5, 0.0, 1.0))
    # Skewness from radial contrast (center vs outer weighting)
    skewness_val = float(np.clip((radial - 0.5) * 2.0, -1.0, 1.0))
    # Kurtosis from information richness (sharp content = spiky distribution)
    kurtosis_val = float(np.clip(info_fraction * 1.5 + colour_entropy * 0.5, 0.0, 1.0))
    entropy_val = float(np.clip(colour_entropy, 0.0, 1.0))
    # Periodicity from dominant orientation strength + texture regularity
    orient_hist = vf.get("orientation_histogram", [])
    if orient_hist:
        orient_hist = np.array(orient_hist, dtype=np.float64)
        peak = float(np.max(orient_hist)) if orient_hist.size else 0.0
    else:
        peak = 0.0
    periodicity_val = float(np.clip(peak * 1.5 + texture * 0.5, 0.0, 1.0))
    correlation_strength = float(np.clip(texture * 0.6 + peak * 0.4, 0.0, 1.0))
    sparsity_val = float(np.clip(1.0 - info_fraction, 0.0, 1.0))

    # ---- Secondary series from a perpendicular scanline ---------------------
    secondary_series = _build_secondary_series(result, target_sample_size)

    # ---- Category weights from dominant colours -----------------------------
    category_weights: Dict[str, float] = {}
    dominant_colours = vf.get("dominant_colours", []) or []
    if dominant_colours:
        total = sum(c.get("fraction", 0.0) for c in dominant_colours) or 1.0
        for c in dominant_colours[:8]:
            rgb = c.get("rgb", [0, 0, 0])
            label = f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"
            category_weights[label] = float(c.get("fraction", 0.0) / total)

    # ---- Structured-data contribution (kept separate) -----------------------
    structured_metrics: Dict[str, Any] = {}
    ocr_text = sd.get("ocr_text", "") or ""
    ocr_numbers = sd.get("ocr_numbers", []) or []
    ocr_confidence = float(sd.get("ocr_confidence", 0.0) or 0.0)

    if ocr_numbers:
        nums_arr = np.array(ocr_numbers, dtype=np.float64)
        nums_norm = DataNormalizer.robust_scale(nums_arr)
        structured_metrics["ocr_number_mean"] = float(np.mean(nums_norm))
        structured_metrics["ocr_number_std"] = float(np.std(nums_norm))
        structured_metrics["ocr_number_count"] = int(len(ocr_numbers))
        # A secondary signal purely from OCR numbers
        if secondary_series is None:
            secondary_series = DataNormalizer.resample_series(nums_norm, target_sample_size)

    structured_metrics["ocr_available"] = bool(sd.get("ocr_available", False))
    structured_metrics["ocr_character_count"] = int(len(ocr_text))
    structured_metrics["ocr_confidence"] = ocr_confidence
    structured_metrics["tables_detected"] = int(len(sd.get("tables", []) or []))
    structured_metrics["charts_detected"] = int(len(sd.get("charts", []) or []))

    # ---- Data type classification ------------------------------------------
    if ocr_text.strip() or sd.get("tables") or sd.get("charts"):
        data_type = "image_structured"   # image with machine-readable content
    else:
        data_type = "image_visual"       # image driving purely via visuals

    # ---- Raw summary (structured vs visual breakdown) -----------------------
    raw_summary = {
        "source": result.source_name,
        "format": result.format,
        "dimensions": {"width": result.width, "height": result.height},
        "sufficiency": result.sufficiency,
        "warnings": result.warnings,
        "errors": result.errors,
        # Visual-feature bucket
        "visual": {
            "brightness": mean_val,
            "contrast": std_val,
            "edge_density": edge_density,
            "texture_roughness": texture,
            "colour_entropy": colour_entropy,
            "information_fraction": info_fraction,
            "dominant_colours": dominant_colours[:5],
            "quadrant_brightness": vf.get("quadrant_brightness", {}),
            "channel_means": vf.get("channel_means", [0.0, 0.0, 0.0]),
        },
        # Structured-data bucket (requirement 7: keep separate)
        "structured": {
            "ocr_text_preview": ocr_text[:200],
            "ocr_number_count": len(ocr_numbers),
            "ocr_numbers_sample": [round(n, 4) for n in ocr_numbers[:10]],
            "ocr_confidence": ocr_confidence,
            "tables": sd.get("tables", []),
            "charts": sd.get("charts", []),
        },
    }

    return DataSignature(
        source_name=result.source_name,
        data_type=data_type,
        row_count=1,
        col_count=2,
        feature_names=["visual_signal", "structured_signal"],
        mean=mean_val,
        std=std_val,
        variance=variance_val,
        volatility=volatility_val,
        skewness=skewness_val,
        kurtosis=kurtosis_val,
        entropy=entropy_val,
        periodicity=periodicity_val,
        correlation_strength=correlation_strength,
        sparsity=sparsity_val,
        primary_series=primary_series,
        secondary_series=secondary_series,
        correlation_matrix=None,
        distribution_quantiles=[
            float(q) for q in np.quantile(primary_series, [0.10, 0.25, 0.50, 0.75, 0.90])
        ],
        category_weights=category_weights,
        raw_summary=raw_summary,
    )


def pdf_to_signature(
    result: PdfExtractionResult,
    target_sample_size: int = 512,
) -> DataSignature:
    """
    Build a DataSignature from a PdfExtractionResult.

    Aggregated text/tables/numbers drive structured metrics; aggregated visual
    features (page renders + embedded images) drive the statistical metrics.
    Contributions are tracked separately in raw_summary.
    """
    sd = result.structured_data or {}
    vf = result.visual_features or {}

    # ---- Primary series from extracted numbers (structured) ----------------
    numbers = sd.get("numbers", []) or []
    if numbers:
        nums_arr = np.array(numbers[:2000], dtype=np.float64)
        nums_norm = DataNormalizer.robust_scale(nums_arr)
        primary_series = DataNormalizer.resample_series(nums_norm, target_sample_size)
    else:
        # Fall back to visual brightness signal across pages
        primary_series = _build_primary_series_from_visuals(vf, target_sample_size)

    # ---- Statistical metrics ----------------------------------------------
    brightness = float(vf.get("brightness", 0.5))
    contrast = float(vf.get("contrast_std", 0.25))
    edge_density = float(vf.get("edge_density", 0.0))
    texture = float(vf.get("texture_roughness", 0.0))
    colour_entropy = float(vf.get("colour_entropy", 0.5))
    info_fraction = float(vf.get("information_fraction", 0.0))
    radial = float(vf.get("radial_contrast", 0.5))

    mean_val = float(np.clip(brightness, 0.0, 1.0))
    std_val = float(np.clip(contrast, 0.0, 1.0))
    variance_val = float(np.clip(std_val ** 2, 0.0, 1.0))
    volatility_val = float(np.clip(edge_density * 4.0 + texture * 0.5, 0.0, 1.0))
    skewness_val = float(np.clip((radial - 0.5) * 2.0, -1.0, 1.0))
    kurtosis_val = float(np.clip(info_fraction * 1.5 + colour_entropy * 0.5, 0.0, 1.0))
    entropy_val = float(np.clip(colour_entropy, 0.0, 1.0))
    orient_hist = vf.get("orientation_histogram", [])
    if orient_hist:
        orient_hist = np.array(orient_hist, dtype=np.float64)
        peak = float(np.max(orient_hist)) if orient_hist.size else 0.0
    else:
        peak = 0.0
    periodicity_val = float(np.clip(peak * 1.5 + texture * 0.5, 0.0, 1.0))
    correlation_strength = float(np.clip(texture * 0.6 + peak * 0.4, 0.0, 1.0))
    sparsity_val = float(np.clip(1.0 - info_fraction, 0.0, 1.0))

    # ---- Secondary series from page-by-page brightness ----------------------
    page_count = int(vf.get("page_count", 0) or 0)
    if page_count > 1:
        per_page = []
        for pv in []:  # placeholder; per-page detail lives in result.pages
            pass
    # Build a per-page signal from available text length / info fraction
    page_signals: List[float] = []
    for page in result.pages:
        page_signals.append(float(len((page.text or "").strip()) > 0))
    if not page_signals:
        page_signals = [info_fraction]
    secondary_series = DataNormalizer.resample_series(
        np.array(page_signals, dtype=np.float64), target_sample_size
    )

    # ---- Category weights from dominant colours -----------------------------
    category_weights: Dict[str, float] = {}
    dominant_colours = vf.get("dominant_colours", []) or []
    if dominant_colours:
        total = sum(c.get("fraction", 0.0) for c in dominant_colours) or 1.0
        for c in dominant_colours[:8]:
            rgb = c.get("rgb", [0, 0, 0])
            label = f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"
            category_weights[label] = float(c.get("fraction", 0.0) / total)

    # ---- Structured-data contribution --------------------------------------
    full_text = sd.get("full_text", "") or ""
    structured_metrics: Dict[str, Any] = {
        "ocr_available": bool(sd.get("ocr_available", False)),
        "character_count": int(sd.get("character_count", 0)),
        "number_count": int(sd.get("number_count", 0)),
        "tables_count": int(sd.get("table_count", 0)),
        "pages_with_text": int(sd.get("pages_with_text", 0)),
        "pages_with_tables": int(sd.get("pages_with_tables", 0)),
        "ocr_used_on_pages": list(sd.get("ocr_used_on_pages", []) or []),
        "text_preview": full_text[:300],
        "numbers_sample": [round(n, 4) for n in numbers[:10]],
        "tables": sd.get("tables", []),
    }

    # ---- Data type classification ------------------------------------------
    if sd.get("tables") or sd.get("full_text", "").strip():
        data_type = "pdf_structured"
    elif numbers:
        data_type = "pdf_numeric"
    else:
        data_type = "pdf_visual"

    # ---- Raw summary (structured vs visual breakdown) -----------------------
    raw_summary = {
        "source": result.source_name,
        "format": result.format,
        "total_pages": result.total_pages,
        "pages_processed": result.pages_processed,
        "sufficiency": result.sufficiency,
        "warnings": result.warnings,
        "errors": result.errors,
        # Visual-feature bucket
        "visual": {
            "brightness": mean_val,
            "contrast": std_val,
            "edge_density": edge_density,
            "texture_roughness": texture,
            "colour_entropy": colour_entropy,
            "information_fraction": info_fraction,
            "dominant_colours": dominant_colours[:5],
            "channel_means": vf.get("channel_means", [0.0, 0.0, 0.0]),
            "page_count": page_count,
            "pages_with_content": int(vf.get("pages_with_content", 0) or 0),
        },
        # Structured-data bucket (requirement 7: keep separate)
        "structured": {
            "full_text_preview": full_text[:300],
            "character_count": int(sd.get("character_count", 0)),
            "number_count": int(sd.get("number_count", 0)),
            "numbers_sample": [round(n, 4) for n in numbers[:10]],
            "tables": sd.get("tables", []),
            "ocr_used_on_pages": list(sd.get("ocr_used_on_pages", []) or []),
        },
    }

    return DataSignature(
        source_name=result.source_name,
        data_type=data_type,
        row_count=result.pages_processed,
        col_count=max(
            [t.get("col_count", 0) for t in sd.get("tables", [])] + [1]
        ),
        feature_names=["text_signal", "visual_signal"],
        mean=mean_val,
        std=std_val,
        variance=variance_val,
        volatility=volatility_val,
        skewness=skewness_val,
        kurtosis=kurtosis_val,
        entropy=entropy_val,
        periodicity=periodicity_val,
        correlation_strength=correlation_strength,
        sparsity=sparsity_val,
        primary_series=primary_series,
        secondary_series=secondary_series,
        correlation_matrix=None,
        distribution_quantiles=[
            float(q) for q in np.quantile(primary_series, [0.10, 0.25, 0.50, 0.75, 0.90])
        ],
        category_weights=category_weights,
        raw_summary=raw_summary,
    )


# ------------------------------------------------------------------ helpers
def _build_primary_series(
    result: ImageExtractionResult, target_size: int
) -> np.ndarray:
    """1D tonal signal from a vertical brightness scanline down the image."""
    image = result.image
    if image is None:
        return np.linspace(0.0, 1.0, target_size)
    try:
        gray = np.array(image.convert("L"), dtype=np.float64) / 255.0
        h, w = gray.shape
        # Sample the centre column strip (average a few columns for stability)
        cx = w // 2
        strip = gray[:, max(0, cx - 1):cx + 2]
        signal = np.mean(strip, axis=1) if strip.size else np.full(h, 0.5)
        norm = DataNormalizer.robust_scale(signal)
        return DataNormalizer.resample_series(norm, target_size)
    except Exception:
        return np.linspace(0.0, 1.0, target_size)


def _build_secondary_series(
    result: ImageExtractionResult, target_size: int
) -> Optional[np.ndarray]:
    """1D tonal signal from a horizontal brightness scanline across the image."""
    image = result.image
    if image is None:
        return None
    try:
        gray = np.array(image.convert("L"), dtype=np.float64) / 255.0
        h, w = gray.shape
        cy = h // 2
        strip = gray[max(0, cy - 1):cy + 2, :]
        signal = np.mean(strip, axis=0) if strip.size else np.full(w, 0.5)
        norm = DataNormalizer.robust_scale(signal)
        return DataNormalizer.resample_series(norm, target_size)
    except Exception:
        return None


def _build_primary_series_from_visuals(vf: Dict[str, Any], target_size: int) -> np.ndarray:
    """Synthesize a primary series from aggregated visual metrics."""
    base = float(vf.get("brightness", 0.5))
    # Gentle wave modulated by contrast and texture
    t = np.linspace(0, 4 * np.pi, target_size)
    contrast = float(vf.get("contrast_std", 0.25))
    texture = float(vf.get("texture_roughness", 0.1))
    wave = 0.5 + 0.5 * np.sin(t) * contrast + 0.1 * np.sin(t * 3) * texture
    wave = np.clip(wave, 0.0, 1.0)
    # Nudge mean toward measured brightness
    wave = wave + (base - float(np.mean(wave))) * 0.5
    return np.clip(wave, 0.0, 1.0)
