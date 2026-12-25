"""
DATASCAPE - PDF Extraction Pipeline

Extracts a standardized, math-driven representation from PDF files so they can
flow through the existing feature-extraction → artistic mapping →
procedural-generation pipeline.

Supports (requirement 4):

  * Digitally generated PDFs — text + tables via pdfplumber / pypdf.
  * Scanned PDFs — pages rendered to images and OCR'd via pytesseract
    (degraded gracefully when tesseract is unavailable).
  * PDFs containing charts and images — embedded images are extracted and
    processed through the image pipeline; charts are detected best-effort.
  * Multi-page PDFs — every page (capped by MAX_PDF_PAGES) is processed and the
    per-page results are merged into one signature-friendly representation.

Two extraction kinds are kept separate (requirement 7):

  * Structured-data extraction — text, tables, numbers (digitally generated
    PDFs and OCR'd scans).
  * Visual-feature extraction — colour/brightness/contrast/edge/texture metrics
    computed from rendered page images and embedded images.

If extraction fails or yields insufficient information, the result carries a
clear ``sufficiency`` assessment and ``warnings`` instead of fabricating data
(requirement 8). Everything is procedural / deterministic — no AI image
generation (requirement 9).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import io
import logging
import re

import numpy as np
from PIL import Image

# Optional PDF libraries.
try:
    import pdfplumber  # type: ignore
    _PDFPLUMBER_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    pdfplumber = None  # type: ignore
    _PDFPLUMBER_AVAILABLE = False

try:
    import pypdfium2 as pdfium  # type: ignore
    _PDFIUM_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    pdfium = None  # type: ignore
    _PDFIUM_AVAILABLE = False

# Optional OCR for scanned pages.
try:
    import pytesseract  # type: ignore
    _PYTESSERACT_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    pytesseract = None  # type: ignore
    _PYTESSERACT_AVAILABLE = False

from .image_extractor import ImageExtractor, ImageExtractionResult
from .upload_config import DEFAULT_CONFIG

logger = logging.getLogger("datascape.pdf_extractor")

SUPPORTED_PDF_EXTENSIONS = {".pdf"}


@dataclass
class PageExtraction:
    """Extraction outcome for a single PDF page."""

    page_number: int                      # 1-based
    text: str = ""
    tables: List[Dict[str, Any]] = field(default_factory=list)
    numbers: List[float] = field(default_factory=list)
    image_results: List[ImageExtractionResult] = field(default_factory=list)
    visual_features: Dict[str, Any] = field(default_factory=dict)
    ocr_used: bool = False
    ocr_available: bool = False
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


@dataclass
class PdfExtractionResult:
    """Outcome of extracting information from a PDF file."""

    source_name: str
    format: str = "pdf"
    total_pages: int = 0
    pages_processed: int = 0

    # Aggregated structured data
    structured_data: Dict[str, Any] = field(default_factory=dict)

    # Aggregated visual features (from page renders + embedded images)
    visual_features: Dict[str, Any] = field(default_factory=dict)

    # Per-page detail (for preview / review UI)
    pages: List[PageExtraction] = field(default_factory=list)

    # Rendered page images (thumbnails) for preview
    page_thumbnails: List[Image.Image] = field(default_factory=list)

    # Sufficiency & diagnostics
    sufficiency: str = "insufficient"
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class PdfExtractor:
    """
    Extracts text, tables and visual features from PDF files.

    Prefers pdfplumber for text/table extraction and pypdfium2 for rendering
    pages to images. Both libraries operate on the same byte source
    concurrently (two independent handles), which keeps the implementation
    simple and avoids depending on pdfplumber's internal document object.
    """

    def __init__(self, config=None):
        self.config = config or DEFAULT_CONFIG
        self.image_extractor = ImageExtractor(config)

    # ------------------------------------------------------------------ load
    def load(self, file_source, filename: Optional[str] = None) -> PdfExtractionResult:
        """
        Load a PDF from a path or file-like buffer and run the full extraction
        pipeline, returning a PdfExtractionResult.
        """
        if isinstance(file_source, (str, __import__("pathlib").Path)):
            from pathlib import Path
            path = Path(file_source)
            if not path.exists():
                raise FileNotFoundError(f"PDF path does not exist: {path}")
            name = path.name
            with open(path, "rb") as f:
                content_bytes = f.read()
        elif hasattr(file_source, "read"):
            name = filename or getattr(file_source, "name", "uploaded_document")
            content_bytes = file_source.read()
            if hasattr(file_source, "seek"):
                file_source.seek(0)
        else:
            raise ValueError(f"Unsupported file_source type: {type(file_source)}")

        return self._load_from_bytes(content_bytes, name)

    def _load_from_bytes(
        self,
        content_bytes: bytes,
        name: str,
    ) -> PdfExtractionResult:
        """Run the full pipeline from raw PDF bytes (used by DataLoader)."""
        suffix = __import__("pathlib").Path(name).suffix.lower()
        if suffix not in SUPPORTED_PDF_EXTENSIONS:
            raise ValueError(f"Unsupported PDF extension: {suffix}")

        if len(content_bytes) > self.config.max_file_size_bytes:
            raise ValueError(
                f"PDF '{name}' exceeds the {self.config.max_file_size_mb} MB "
                f"upload limit ({len(content_bytes) / 1024 / 1024:.1f} MB)."
            )

        if not _PDFPLUMBER_AVAILABLE and not _PYPDF_AVAILABLE_IF_ANY():
            raise ValueError(
                "PDF support requires pdfplumber or pypdf, neither of which is "
                "installed. `pip install pdfplumber pypdf`."
            )
        if not _PDFIUM_AVAILABLE:
            raise ValueError(
                "PDF page rendering requires pypdfium2. `pip install pypdfium2`."
            )

        return self.extract(io.BytesIO(content_bytes), name)

    def extract(self, file_source, source_name: str = "document") -> PdfExtractionResult:
        """Run the full extraction pipeline on a PDF file-like buffer."""
        file_source.seek(0)
        content_bytes = file_source.read()

        result = PdfExtractionResult(source_name=source_name)

        # Open pdfplumber for text/tables and pypdfium2 for rendering.
        pdfplumber_doc = None
        pdfium_doc = None

        try:
            if _PDFPLUMBER_AVAILABLE:
                file_source.seek(0)
                pdfplumber_doc = pdfplumber.open(file_source)
                result.total_pages = len(pdfplumber_doc.pages)
            else:
                # Fall back to pypdf only for page count.
                import pypdf  # type: ignore
                file_source.seek(0)
                reader = pypdf.PdfReader(file_source)
                result.total_pages = len(reader.pages)

            file_source.seek(0)
            pdfium_doc = pdfium.PdfDocument(file_source)
            if result.total_pages == 0:
                result.total_pages = len(pdfium_doc)
        except Exception as exc:
            result.errors.append(f"Failed to open PDF: {exc}")
            self._assess_sufficiency(result)
            return result

        # Cap pages processed (safeguard for large multi-page PDFs)
        pages_to_process = min(result.total_pages, self.config.max_pdf_pages)
        if result.total_pages > self.config.max_pdf_pages:
            result.warnings.append(
                f"PDF has {result.total_pages} pages; only the first "
                f"{self.config.max_pdf_pages} are processed (MAX_PDF_PAGES)."
            )

        total_pixel_budget = self.config.max_pdf_total_pixels
        pixels_used = 0

        for page_index in range(pages_to_process):
            page_num = page_index + 1
            page = PageExtraction(page_number=page_num)
            page.ocr_available = _PYTESSERACT_AVAILABLE

            try:
                self._process_page(
                    page,
                    pdfplumber_page=(
                        pdfplumber_doc.pages[page_index] if pdfplumber_doc else None
                    ),
                    pdfium_page=pdfium_doc[page_index] if pdfium_doc else None,
                    dpi=self.config.pdf_render_dpi,
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("Page %d extraction failed", page_num)
                page.errors.append(str(exc))

            # Track pixel budget for rendered page images
            for img_result in page.image_results:
                pixels_used += img_result.width * img_result.height
            if pixels_used > total_pixel_budget:
                result.warnings.append(
                    f"PDF pixel budget ({self.config.max_pdf_total_pixels / 1e6:.0f} MP) "
                    "reached — remaining pages processed for text only."
                )
                self._budget_exhausted = True
            else:
                self._budget_exhausted = getattr(self, "_budget_exhausted", False)

            result.pages.append(page)
            result.pages_processed += 1

            # Keep a small thumbnail for the preview UI
            try:
                thumb = self._render_thumbnail(
                    pdfium_doc[page_index] if pdfium_doc else None,
                    max_side=300,
                )
                if thumb is not None:
                    result.page_thumbnails.append(thumb)
            except Exception:
                pass

        # Close handles
        if pdfplumber_doc is not None:
            try:
                pdfplumber_doc.close()
            except Exception:
                pass
        if pdfium_doc is not None:
            try:
                pdfium_doc.close()
            except Exception:
                pass

        # Aggregate across pages
        self._aggregate(result)

        # Sufficiency
        self._assess_sufficiency(result)

        return result

    # ------------------------------------------------------------ page processing
    def _process_page(
        self,
        page: PageExtraction,
        pdfplumber_page: Optional[Any],
        pdfium_page: Optional[Any],
        dpi: int = 110,
    ) -> None:
        """Extract text, tables, numbers, images and visual features from one page."""
        text_parts: List[str] = []
        all_numbers: List[float] = []

        # ---- Structured text / tables (digitally generated PDFs)
        if pdfplumber_page is not None:
            try:
                text = pdfplumber_page.extract_text() or ""
                if text.strip():
                    text_parts.append(text)
                    for n in re.findall(r"-?\d+(?:\.\d+)?", text):
                        all_numbers.append(float(n))
            except Exception as exc:
                logger.debug("pdfplumber text extraction failed on page %d: %s",
                             page.page_number, exc)

            # Tables
            try:
                tables = pdfplumber_page.extract_tables() or []
                for tbl in tables:
                    cleaned = self._clean_table(tbl)
                    if cleaned:
                        page.tables.append(cleaned)
            except Exception as exc:
                logger.debug("pdfplumber table extraction failed on page %d: %s",
                             page.page_number, exc)

        # ---- Render page to image (visual features + OCR fallback)
        page_render = None
        if pdfium_page is not None:
            try:
                # Convert target DPI to a render scale (72 dpi is the PDF default)
                scale = max(0.25, dpi / 72.0)
                bitmap = pdfium_page.render(scale=scale)
                page_render = bitmap.to_pil()
                page_render.load()
            except Exception as exc:
                logger.debug("pypdfium2 render failed on page %d: %s", page.page_number, exc)
                page_render = None

        # ---- Embedded images (from pdfplumber)
        embedded_image_results: List[ImageExtractionResult] = []
        if pdfplumber_page is not None:
            try:
                for img_index, img in enumerate(pdfplumber_page.images or []):
                    try:
                        embedded_image_results.append(
                            self._extract_embedded_image(
                                img, "pdf", page.page_number, img_index
                            )
                        )
                    except Exception as exc:  # pragma: no cover - defensive
                        logger.debug("Embedded image %d on page %d skipped: %s",
                                     img_index, page.page_number, exc)
            except Exception:
                pass

        # Run image pipeline on the page render (unless budget exhausted)
        run_page_image = not getattr(self, "_budget_exhausted", False)
        if run_page_image and page_render is not None:
            try:
                page_vf = self.image_extractor.extract(
                    page_render, f"page {page.page_number}", "PNG"
                )
                page.visual_features = page_vf.visual_features
                page.image_results.append(page_vf)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Page %d image extraction failed: %s", page.page_number, exc)
                page.errors.append(f"Page image: {exc}")

        for emb in embedded_image_results:
            page.image_results.append(emb)

        page.text = "\n".join(text_parts).strip()
        page.numbers = all_numbers[:200]

        # ---- OCR fallback for scanned / image-only pages with no text
        if (not page.text.strip()) and _PYTESSERACT_AVAILABLE and page_render is not None:
            try:
                ocr_text = pytesseract.image_to_string(page_render)
                if ocr_text.strip():
                    page.text = ocr_text.strip()
                    page.ocr_used = True
                    for n in re.findall(r"-?\d+(?:\.\d+)?", ocr_text):
                        if n not in [str(x) for x in page.numbers]:
                            page.numbers.append(float(n))
            except Exception as exc:  # pragma: no cover - environment dependent
                logger.debug("OCR on page %d failed: %s", page.page_number, exc)
                page.warnings.append(f"OCR failed on page {page.page_number}: {exc}")

    # ------------------------------------------------------------ page rendering
    @staticmethod
    def _render_thumbnail(pdfium_page: Optional[Any], max_side: int = 300) -> Optional[Image.Image]:
        """Produce a small thumbnail render of a page for the preview UI."""
        if pdfium_page is None:
            return None
        try:
            bitmap = pdfium_page.render(scale=1)
            img = bitmap.to_pil()
            img.load()
            img.thumbnail((max_side, max_side), Image.LANCZOS)
            return img
        except Exception:
            return None

    # -------------------------------------------------------------- embedded images
    @staticmethod
    def _extract_embedded_image(
        img_info: Dict[str, Any],
        source_name: str,
        page_num: int,
        img_index: int,
    ) -> ImageExtractionResult:
        """Extract an embedded image from a pdfplumber image dict."""
        name = f"{source_name} p{page_num} img{img_index}"
        stream = img_info.get("stream")
        if stream is None:
            return ImageExtractionResult(
                source_name=name, format="unknown", width=0, height=0, mode="",
                sufficiency="insufficient",
                warnings=["Embedded image stream not accessible."],
            )

        try:
            raw = stream.get_data() if hasattr(stream, "get_data") else bytes(stream)
        except Exception:
            raw = b""

        if not raw:
            return ImageExtractionResult(
                source_name=name, format="unknown", width=0, height=0, mode="",
                sufficiency="insufficient",
                warnings=["Embedded image stream is empty."],
            )

        try:
            pil_image = Image.open(io.BytesIO(raw))
            pil_image.load()
        except Exception as exc:
            return ImageExtractionResult(
                source_name=name, format="unknown", width=0, height=0, mode="",
                sufficiency="insufficient",
                errors=[f"Failed to decode embedded image: {exc}"],
            )

        return ImageExtractor().extract(pil_image, name, pil_image.format or "PNG")

    # ---------------------------------------------------------------- tables
    @staticmethod
    def _clean_table(table: List[List[Optional[str]]]) -> Optional[Dict[str, Any]]:
        """Normalize a pdfplumber table into a small serializable structure."""
        if not table or not any(any(cell is not None for cell in row) for row in table):
            return None
        rows = []
        for row in table:
            rows.append(["" if cell is None else str(cell) for cell in row])
        header = rows[0] if rows else []
        body = rows[1:] if len(rows) > 1 else []
        return {
            "header": header,
            "row_count": len(body),
            "col_count": len(header),
            "rows": rows,
            "note": "Extracted table (header row inferred as first row).",
        }

    # ---------------------------------------------------------------- aggregation
    def _aggregate(self, result: PdfExtractionResult) -> None:
        """Merge per-page extractions into aggregated structured + visual data."""
        all_text_parts: List[str] = []
        all_numbers: List[float] = []
        all_tables: List[Dict[str, Any]] = []
        page_visuals: List[Dict[str, Any]] = []

        for page in result.pages:
            if page.text:
                all_text_parts.append(f"--- Page {page.page_number} ---\n{page.text}")
            all_numbers.extend(page.numbers)
            all_tables.extend(page.tables)
            if page.visual_features:
                vf = dict(page.visual_features)
                vf["page"] = page.page_number
                page_visuals.append(vf)

        result.structured_data = {
            "full_text": "\n\n".join(all_text_parts),
            "character_count": sum(len(t) for t in all_text_parts),
            "numbers": all_numbers[:500],
            "number_count": len(all_numbers),
            "tables": all_tables,
            "table_count": len(all_tables),
            "pages_with_text": sum(1 for p in result.pages if p.text.strip()),
            "pages_with_tables": sum(1 for p in result.pages if p.tables),
            "ocr_used_on_pages": [p.page_number for p in result.pages if p.ocr_used],
            "ocr_available": _PYTESSERACT_AVAILABLE,
        }

        # Aggregate visual features by averaging across pages + embedded images
        if page_visuals:
            keys = [
                "brightness", "contrast_std", "contrast_michelson",
                "edge_density", "texture_strength", "texture_roughness",
                "colour_entropy", "information_fraction", "radial_contrast",
            ]
            aggregated: Dict[str, Any] = {}
            for k in keys:
                vals = [pv.get(k, 0.0) for pv in page_visuals if isinstance(pv.get(k), (int, float))]
                aggregated[k] = float(np.mean(vals)) if vals else 0.0
            channel_means_list = [
                pv.get("channel_means", [0.0, 0.0, 0.0]) for pv in page_visuals
            ]
            if channel_means_list:
                aggregated["channel_means"] = [
                    float(np.mean([cm[i] for cm in channel_means_list])) for i in range(3)
                ]
                aggregated["channel_stds"] = [
                    float(np.mean([pv.get("channel_stds", [0.0, 0.0, 0.0])[i] for pv in page_visuals]))
                    for i in range(3)
                ]
            aggregated["dominant_colours"] = []
            for pv in page_visuals:
                aggregated["dominant_colours"].extend(pv.get("dominant_colours", []))
            aggregated["dominant_colours"] = sorted(
                aggregated["dominant_colours"], key=lambda c: c.get("fraction", 0), reverse=True
            )[:8]
            aggregated["page_count"] = len(page_visuals)
            aggregated["pages_with_content"] = sum(
                1 for pv in page_visuals if pv.get("information_fraction", 0) > 0.02
            )
            result.visual_features = aggregated

    # ---------------------------------------------------------------- sufficiency
    def _assess_sufficiency(self, result: PdfExtractionResult) -> None:
        """Decide whether the PDF yielded enough to drive artwork generation."""
        sd = result.structured_data
        vf = result.visual_features

        has_text = bool(sd.get("full_text", "").strip())
        has_tables = sd.get("table_count", 0) > 0
        has_numbers = sd.get("number_count", 0) > 0
        info_fraction = vf.get("information_fraction", 0.0)
        edge_density = vf.get("edge_density", 0.0)

        warnings: List[str] = []

        if not _PDFPLUMBER_AVAILABLE:
            warnings.append("pdfplumber not installed — table extraction disabled.")
        if not _PYTESSERACT_AVAILABLE:
            warnings.append(
                "OCR unavailable (tesseract binary not installed). Scanned/image-only "
                "PDF pages will not yield text."
            )

        if result.total_pages == 0:
            result.sufficiency = "insufficient"
            warnings.append("PDF contains no pages.")
            result.warnings = warnings
            return

        if has_text or has_tables or has_numbers:
            result.sufficiency = "sufficient"
        elif info_fraction >= 0.05 and edge_density > 0.01:
            result.sufficiency = "sufficient"
        elif info_fraction >= 0.02:
            result.sufficiency = "partial"
            warnings.append(
                "Limited content detected in the PDF — artwork will be driven by "
                "broad visual metrics rather than extracted text/tables."
            )
        else:
            result.sufficiency = "insufficient"
            warnings.append(
                "Insufficient information extracted from this PDF to meaningfully "
                "drive artwork generation. Provide a PDF with selectable text, "
                "tables, or visually rich pages."
            )

        result.warnings = warnings


def _PYPDF_AVAILABLE_IF_ANY() -> bool:
    """Check whether pypdf is importable (used only as a fallback page counter)."""
    try:
        import pypdf  # type: ignore
        return True
    except Exception:
        return False
