"""
DATASCAPE - Upload Configuration & Safeguards

Central, configurable limits for file uploads. The 200 MB per-file cap from the
existing system is kept here and exposed through a single settings object so it
can be tuned (via environment variable or code) without touching the UI or core
pipeline.

Additional safeguards are specific to the new image and PDF formats:
- MAX_IMAGE_PIXELS: prevents decompression bombs / memory exhaustion on huge
  images. Images above this are downscaled before feature extraction.
- MAX_PDF_PAGES: bounds multi-page PDF processing so a 1,000-page document does
  not freeze the studio.
- MAX_PDF_TOTAL_PIXELS: total pixel budget across all rendered PDF pages.

All limits are expressed in human-friendly units and read from environment
variables where present, so operators can adjust them for their deployment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


def _env_int(name: str, default: int) -> int:
    """Read an integer env var, falling back to default on invalid/missing."""
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return float(str(raw).strip())
    except ValueError:
        return default


@dataclass
class UploadConfig:
    """Configurable upload limits and processing safeguards."""

    # --- Per-file size limit (kept at the existing 200 MB default) ---
    max_file_size_mb: int = 200

    # --- Image safeguards ---
    # Pillow decompression bomb threshold (total pixels). Images larger than
    # this are downscaled to MAX_IMAGE_DIMENSION before feature extraction so
    # memory use stays bounded.
    max_image_pixels: int = 50_000_000          # ~50 MP
    max_image_dimension: int = 4096             # max width or height after downscale

    # --- PDF safeguards ---
    max_pdf_pages: int = 100                    # hard cap on pages processed
    max_pdf_total_pixels: int = 150_000_000     # total pixel budget across pages
    pdf_render_dpi: int = 110                   # render resolution for scanned pages

    # --- OCR ---
    ocr_enabled: bool = True                    # set False to skip OCR entirely

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @classmethod
    def from_env(cls) -> "UploadConfig":
        """Build config from environment variables (with sensible defaults)."""
        return cls(
            max_file_size_mb=_env_int("DATASCAPE_MAX_FILE_SIZE_MB", 200),
            max_image_pixels=_env_int("DATASCAPE_MAX_IMAGE_PIXELS", 50_000_000),
            max_image_dimension=_env_int("DATASCAPE_MAX_IMAGE_DIMENSION", 4096),
            max_pdf_pages=_env_int("DATASCAPE_MAX_PDF_PAGES", 100),
            max_pdf_total_pixels=_env_int("DATASCAPE_MAX_PDF_TOTAL_PIXELS", 150_000_000),
            pdf_render_dpi=_env_int("DATASCAPE_PDF_RENDER_DPI", 110),
            ocr_enabled=_env_int("DATASCAPE_OCR_ENABLED", 1) == 1,
        )


# Module-level default config. Import and mutate this, or replace with
# UploadConfig.from_env() in deployment startup code.
DEFAULT_CONFIG = UploadConfig.from_env()
