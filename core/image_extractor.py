"""
DATASCAPE - Image Extraction & Visual Feature Pipeline

Extracts a standardized, math-driven representation from PNG / JPG / JPEG
images so they can flow through the existing feature-extraction → artistic
mapping → procedural-generation pipeline.

Two distinct extraction kinds are produced and kept separate (requirement 7):

  * Visual-feature extraction  — colour distributions, brightness, contrast,
    edges, textures and spatial patterns computed purely with Pillow + OpenCV.
  * Structured-data extraction — OCR text / numbers plus best-effort chart or
    table detection. Reported separately; never confused with visual features.

If extraction fails or yields insufficient information, the result carries a
clear ``sufficiency`` assessment and ``warnings`` instead of fabricating data
(requirement 8). All computation is procedural / deterministic — no AI image
generation is involved (requirement 9).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import io
import logging
import math

import numpy as np
from PIL import Image, ImageOps
import cv2

# Optional OCR — degraded gracefully when the tesseract binary is unavailable.
try:
    import pytesseract  # type: ignore
    _PYTESSERACT_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    pytesseract = None  # type: ignore
    _PYTESSERACT_AVAILABLE = False

logger = logging.getLogger("datascape.image_extractor")

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


@dataclass
class ImageExtractionResult:
    """Outcome of extracting information from a single image file."""

    source_name: str
    format: str                    # 'png', 'jpg', 'jpeg'
    width: int
    height: int
    mode: str                      # e.g. 'RGB', 'RGBA', 'L'

    # --- Visual features (requirement 3) -----------------------------------
    visual_features: Dict[str, Any] = field(default_factory=dict)

    # --- Structured data (OCR / charts / tables) ---------------------------
    structured_data: Dict[str, Any] = field(default_factory=dict)

    # --- Sufficiency & diagnostics (requirement 8) -------------------------
    sufficiency: str = "insufficient"   # 'sufficient' | 'partial' | 'insufficient'
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    # Raw PIL image kept for downstream preview / re-extraction.
    image: Optional[Image.Image] = None


class ImageExtractor:
    """
    Loads, validates and extracts visual + structured features from images.

    Heavy lifting uses OpenCV (already a project dependency) and Pillow.
    OCR via pytesseract is optional and degrades with a clear warning when the
    tesseract binary is not installed.
    """

    # Minimum fraction of non-background pixels required to consider an image
    # "information rich" rather than blank/solid.
    MIN_INFORMATION_FRACTION = 0.02

    def __init__(self, config=None):
        from .upload_config import DEFAULT_CONFIG
        self.config = config or DEFAULT_CONFIG

    # ------------------------------------------------------------------ load
    def load(self, file_source, filename: Optional[str] = None) -> ImageExtractionResult:
        """
        Load an image from a path or file-like buffer and run the full
        extraction pipeline, returning an ImageExtractionResult.
        """
        if isinstance(file_source, (str, __import__("pathlib").Path)):
            from pathlib import Path
            path = Path(file_source)
            if not path.exists():
                raise FileNotFoundError(f"Image path does not exist: {path}")
            name = path.name
            with open(path, "rb") as f:
                content_bytes = f.read()
        elif hasattr(file_source, "read"):
            name = filename or getattr(file_source, "name", "uploaded_image")
            content_bytes = file_source.read()
            if hasattr(file_source, "seek"):
                file_source.seek(0)
        else:
            raise ValueError(f"Unsupported file_source type: {type(file_source)}")

        return self._load_from_bytes(content_bytes, name, __import__("pathlib").Path(name).suffix.lstrip(".").upper())

    def _load_from_bytes(
        self,
        content_bytes: bytes,
        name: str,
        fmt: str = "PNG",
    ) -> ImageExtractionResult:
        """Run the full pipeline from raw image bytes (used by DataLoader)."""
        fmt = fmt.upper()
        if fmt == "JPG":
            fmt = "JPEG"
        suffix = f".{fmt.lower()}"
        if suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {suffix}")

        # Size safeguard
        if len(content_bytes) > self.config.max_file_size_bytes:
            raise ValueError(
                f"Image '{name}' exceeds the {self.config.max_file_size_mb} MB "
                f"upload limit ({len(content_bytes) / 1024 / 1024:.1f} MB)."
            )

        # Decode with Pillow
        import io as _io
        try:
            pil_image = Image.open(_io.BytesIO(content_bytes))
            pil_image.load()  # force decode to catch corrupt files early
        except Exception as exc:
            raise ValueError(f"Failed to decode image '{name}': {exc}")

        # Guard against decompression bombs
        pil_image = self._safeguard_image(pil_image, name)

        return self.extract(pil_image, name, fmt)

    def extract(
        self,
        pil_image: Image.Image,
        source_name: str = "image",
        fmt: str = "PNG",
    ) -> ImageExtractionResult:
        """Run the full extraction pipeline on an already-loaded PIL image."""
        pil_image = pil_image.convert("RGB")
        width, height = pil_image.size
        arr = np.array(pil_image, dtype=np.uint8)  # (H, W, 3) RGB

        result = ImageExtractionResult(
            source_name=source_name,
            format=fmt.lower(),
            width=width,
            height=height,
            mode="RGB",
            image=pil_image,
        )

        # 1. Visual features (procedural, no AI)
        try:
            result.visual_features = self._extract_visual_features(arr)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Visual feature extraction failed")
            result.errors.append(f"Visual features: {exc}")

        # 2. Structured data via OCR + chart/table best-effort
        try:
            result.structured_data = self._extract_structured_data(pil_image, arr)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Structured data extraction failed")
            result.errors.append(f"Structured data: {exc}")

        # 3. Sufficiency assessment
        self._assess_sufficiency(result)

        return result

    # ------------------------------------------------------------- safeguards
    def _safeguard_image(self, pil_image: Image.Image, name: str) -> Image.Image:
        """Downscale images that would blow memory (decompression-bomb guard)."""
        width, height = pil_image.size
        total_pixels = width * height
        if total_pixels <= self.config.max_image_pixels:
            return pil_image

        scale = math.sqrt(self.config.max_image_pixels / total_pixels)
        new_w = max(1, int(width * scale))
        new_h = max(1, int(height * scale))
        # Cap the longest side too
        max_dim = self.config.max_image_dimension
        if max(new_w, new_h) > max_dim:
            scale2 = max_dim / max(new_w, new_h)
            new_w = max(1, int(new_w * scale2))
            new_h = max(1, int(new_h * scale2))

        logger.warning(
            "Image '%s' is %d×%d (%d MP) — downscaling to %d×%d for extraction",
            name, width, height, total_pixels / 1e6, new_w, new_h,
        )
        return pil_image.resize((new_w, new_h), Image.LANCZOS)

    # -------------------------------------------------------- visual features
    def _extract_visual_features(self, arr: np.ndarray) -> Dict[str, Any]:
        """
        Purely procedural visual descriptors:

        * colour distributions — per-channel histograms + dominant colours
        * brightness — mean luminance
        * contrast — luminance std + Michelson contrast
        * edges — Canny edge density + orientation histogram
        * textures — gradient magnitude + local uniformity
        * spatial patterns — quadrant / radial brightness distribution
        """
        h, w = arr.shape[:2]
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

        # ---- Brightness
        brightness = float(np.mean(gray))

        # ---- Contrast
        lum_std = float(np.std(gray))
        lo, hi = np.percentile(gray, 5), np.percentile(gray, 95)
        michelson = float((hi - lo) / (hi + lo + 1e-6))

        # ---- Colour distributions (per channel)
        channel_means = [float(np.mean(arr[..., c])) for c in range(3)]
        channel_stds = [float(np.std(arr[..., c])) for c in range(3)]
        # Dominant colours via k-means on a downsampled pixel set
        dominant_colours = self._dominant_colours(arr, k=5)

        # Colour entropy (joint RGB histogram coarse)
        colour_entropy = self._colour_entropy(arr)

        # ---- Edges (Canny)
        edges = cv2.Canny((gray * 255).astype(np.uint8), 50, 150)
        edge_density = float(np.mean(edges > 0))
        # Orientation histogram of edges via Sobel gradients
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        orientations = np.arctan2(sobel_y, sobel_x)  # [-pi, pi]
        # Bin into 8 orientation buckets
        orient_bins = np.floor((orientations + np.pi) / (2 * np.pi) * 8) % 8
        orient_hist, _ = np.histogram(orient_bins.ravel(), bins=8, range=(0, 8))
        orient_hist = orient_hist.astype(np.float64)
        orient_hist = orient_hist / (orient_hist.sum() + 1e-9)
        dominant_orientation = int(np.argmax(orient_hist))

        # ---- Textures (gradient magnitude + local uniformity)
        grad_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
        texture_strength = float(np.mean(grad_mag))
        # Local standard deviation in a 5x5 window as a texture proxy
        local_std = cv2.boxFilter(gray, -1, (5, 5))
        local_sq = cv2.boxFilter(gray ** 2, -1, (5, 5))
        local_var = np.clip(local_sq - local_std ** 2, 0, None)
        texture_roughness = float(np.sqrt(np.mean(local_var)))

        # ---- Spatial patterns
        # Quadrant brightness (TL, TR, BL, BR)
        mid_h, mid_w = h // 2, w // 2
        quadrants = {
            "top_left": float(np.mean(gray[:mid_h, :mid_w])) if mid_h and mid_w else 0.0,
            "top_right": float(np.mean(gray[:mid_h, mid_w:])) if mid_h and (w - mid_w) else 0.0,
            "bottom_left": float(np.mean(gray[mid_h:, :mid_w])) if (h - mid_h) and mid_w else 0.0,
            "bottom_right": float(np.mean(gray[mid_h:, mid_w:])) if (h - mid_h) and (w - mid_w) else 0.0,
        }
        # Radial brightness profile (center vs corners)
        cy, cx = h / 2.0, w / 2.0
        yy, xx = np.mgrid[0:h, 0:w]
        radius = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        max_r = radius.max() + 1e-6
        norm_r = radius / max_r
        center_band = gray[norm_r < 0.25]
        outer_band = gray[norm_r > 0.75]
        radial_contrast = float(np.mean(center_band) - np.mean(outer_band)) if center_band.size and outer_band.size else 0.0

        # Information richness (fraction of pixels differing from background)
        bg = np.median(gray.reshape(-1, 1), axis=0)[0]
        info_fraction = float(np.mean(np.abs(gray - bg) > 0.05))

        return {
            "brightness": float(np.clip(brightness, 0.0, 1.0)),
            "contrast_std": float(np.clip(lum_std, 0.0, 1.0)),
            "contrast_michelson": float(np.clip(michelson, 0.0, 1.0)),
            "channel_means": [float(np.clip(m / 255.0, 0.0, 1.0)) for m in channel_means],
            "channel_stds": [float(np.clip(s / 255.0, 0.0, 1.0)) for s in channel_stds],
            "dominant_colours": dominant_colours,
            "colour_entropy": float(np.clip(colour_entropy, 0.0, 1.0)),
            "edge_density": float(np.clip(edge_density, 0.0, 1.0)),
            "dominant_orientation": dominant_orientation,
            "orientation_histogram": [float(v) for v in orient_hist],
            "texture_strength": float(np.clip(texture_strength, 0.0, 1.0)),
            "texture_roughness": float(np.clip(texture_roughness, 0.0, 1.0)),
            "quadrant_brightness": quadrants,
            "radial_contrast": float(np.clip((radial_contrast + 1.0) / 2.0, 0.0, 1.0)),
            "information_fraction": float(np.clip(info_fraction, 0.0, 1.0)),
            "dimensions": {"width": w, "height": h, "aspect_ratio": w / max(h, 1)},
        }

    @staticmethod
    def _dominant_colours(arr: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """K-means dominant colours; returns list of {rgb, fraction}."""
        try:
            pixels = arr.reshape(-1, 3).astype(np.float32)
            # Subsample for speed on large images
            if pixels.shape[0] > 20_000:
                idx = np.random.default_rng(0).choice(pixels.shape[0], 20_000, replace=False)
                pixels = pixels[idx]
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
            _, labels, centres = cv2.kmeans(
                pixels, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS
            )
            counts = np.bincount(labels.flatten(), minlength=k)
            total = counts.sum() or 1
            order = np.argsort(counts)[::-1]
            colours = []
            for i in order:
                r, g, b = centres[i]
                colours.append({
                    "rgb": [int(r), int(g), int(b)],
                    "fraction": float(counts[i] / total),
                })
            return colours
        except Exception:
            return []

    @staticmethod
    def _colour_entropy(arr: np.ndarray, bins_per_channel: int = 4) -> float:
        """Coarse joint RGB histogram entropy, normalized to [0,1]."""
        try:
            hist, _ = np.histogramdd(
                arr.reshape(-1, 3),
                bins=bins_per_channel,
                range=[(0, 256), (0, 256), (0, 256)],
            )
            hist = hist.astype(np.float64)
            total = hist.sum()
            if total == 0:
                return 0.0
            probs = hist / total
            probs = probs[probs > 0]
            raw = -np.sum(probs * np.log2(probs))
            max_ent = np.log2(bins_per_channel ** 3)
            return float(raw / max_ent) if max_ent > 0 else 0.0
        except Exception:
            return 0.0

    # ------------------------------------------------------ structured data
    def _extract_structured_data(
        self,
        pil_image: Image.Image,
        arr: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Best-effort extraction of machine-readable information:

        * OCR text + detected numbers
        * Table detection (grid-line structure)
        * Chart detection (colour regions / bar-like structures)

        Results are intentionally conservative; absence of findings is reported
        as-is rather than fabricated.
        """
        data: Dict[str, Any] = {
            "ocr_text": "",
            "ocr_numbers": [],
            "ocr_confidence": 0.0,
            "tables": [],
            "charts": [],
            "ocr_available": _PYTESSERACT_AVAILABLE,
        }

        # OCR
        if _PYTESSERACT_AVAILABLE:
            try:
                ocr_text = pytesseract.image_to_string(pil_image)
                data["ocr_text"] = ocr_text.strip()
                # Extract numbers (integers / decimals, with optional sign)
                import re
                number_strings = re.findall(r"-?\d+(?:\.\d+)?", ocr_text)
                data["ocr_numbers"] = [float(n) for n in number_strings][:200]
                # Mean OCR confidence as a rough quality signal
                try:
                    ocr_df = pytesseract.image_to_data(pil_image, output_type=pytesseract.Output.DATAFRAME)
                    confs = ocr_df["conf"].dropna()
                    confs = confs[confs >= 0]
                    data["ocr_confidence"] = float(confs.mean()) if len(confs) else 0.0
                except Exception:
                    data["ocr_confidence"] = 0.0
            except Exception as exc:  # pragma: no cover - environment dependent
                logger.warning("OCR failed: %s", exc)
                data["ocr_error"] = str(exc)
        else:
            data["ocr_note"] = (
                "OCR unavailable: the tesseract binary is not installed. "
                "Install tesseract-ocr to enable text/number extraction from images."
            )

        # Table detection (best-effort): strong horizontal + vertical line structure
        data["tables"] = self._detect_tables(arr)

        # Chart detection (best-effort): look for bar-like / plot-like structure
        data["charts"] = self._detect_charts(arr, data.get("tables", []))

        return data

    @staticmethod
    def _detect_tables(arr: np.ndarray) -> List[Dict[str, Any]]:
        """Detect grid-like table structure via Hough line analysis."""
        try:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60, minLineLength=60, maxLineGap=5)
            if lines is None:
                return []
            horizontal = 0
            vertical = 0
            for line in lines[:, 0, :]:
                x1, y1, x2, y2 = line
                dx = abs(x2 - x1)
                dy = abs(y2 - y1)
                if dx > 3 * dy:
                    horizontal += 1
                elif dy > 3 * dx:
                    vertical += 1
            if horizontal >= 2 and vertical >= 2:
                return [{
                    "detected": True,
                    "horizontal_lines": int(horizontal),
                    "vertical_lines": int(vertical),
                    "note": "Grid-like structure detected — may be a table.",
                }]
            return []
        except Exception:
            return []

    @staticmethod
    def _detect_charts(arr: np.ndarray, tables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Best-effort chart detection via dominant saturated colour regions."""
        findings: List[Dict[str, Any]] = []
        try:
            hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
            # Saturated, non-grey pixels (charts usually use strong hues)
            sat = hsv[..., 1]
            val = hsv[..., 2]
            mask = (sat > 60) & (val > 60)
            if not np.any(mask):
                return findings
            colored_fraction = float(np.mean(mask))
            # Large saturated regions often indicate bar/pie/heatmap charts
            if colored_fraction > 0.10:
                findings.append({
                    "detected": True,
                    "colored_fraction": round(colored_fraction, 3),
                    "type_hint": "bar_or_area_chart",
                    "note": "Large saturated colour regions detected — possible chart. "
                            "Underlying numeric data could not be reliably recovered without OCR labels.",
                })
            return findings
        except Exception:
            return findings

    # ------------------------------------------------------------- sufficiency
    def _assess_sufficiency(self, result: ImageExtractionResult) -> None:
        """Decide whether extraction yielded enough to drive art generation."""
        vf = result.visual_features
        sd = result.structured_data

        info_fraction = vf.get("information_fraction", 0.0)
        edge_density = vf.get("edge_density", 0.0)
        has_ocr_text = bool(sd.get("ocr_text", "").strip())
        has_structure = bool(sd.get("tables")) or bool(sd.get("charts"))

        warnings: List[str] = []

        if info_fraction < self.MIN_INFORMATION_FRACTION:
            warnings.append(
                "Image appears largely blank or uniform — very little visual "
                "information to drive artwork. Results will be mild/default."
            )

        if not _PYTESSERACT_AVAILABLE:
            warnings.append(
                "OCR is unavailable (tesseract binary not installed). Text and "
                "number extraction from images is disabled."
            )

        if has_ocr_text or has_structure:
            result.sufficiency = "sufficient"
        elif info_fraction >= 0.05 and edge_density > 0.01:
            result.sufficiency = "sufficient"
        elif info_fraction >= 0.02:
            result.sufficiency = "partial"
            warnings.append(
                "Limited visual structure detected — artwork will be driven by "
                "broad colour/brightness metrics rather than fine detail."
            )
        else:
            result.sufficiency = "insufficient"
            warnings.append(
                "Insufficient information extracted from this image to meaningfully "
                "drive artwork generation. Consider a higher-contrast image or one "
                "containing legible text / charts."
            )

        result.warnings = warnings
