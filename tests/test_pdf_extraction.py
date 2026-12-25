"""
Unit tests for DATASCAPE PDF extraction.
"""
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.data_signature import DataSignature

SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


def test_loader_supports_pdf():
    assert ".pdf" in DataLoader.SUPPORTED_EXTENSIONS


def test_load_scanned_pdf():
    p = SAMPLE_DIR / "scanned_document.pdf"
    assert p.exists(), f"sample missing: {p}"
    loaded = DataLoader.load(p)
    assert loaded.format == "pdf"
    assert loaded.extraction_result is not None
    assert loaded.extraction_result.total_pages == 2
    assert loaded.extraction_result.pages_processed == 2


def test_extract_pdf_signature():
    p = SAMPLE_DIR / "scanned_document.pdf"
    loaded = DataLoader.load(p)
    sig = FeatureExtractor.extract(loaded)
    assert isinstance(sig, DataSignature)
    assert sig.data_type.startswith("pdf_")
    assert len(sig.primary_series) == 512
    assert 0.0 <= sig.mean <= 1.0


def test_text_pdf_extracts_numbers():
    p = SAMPLE_DIR / "text_page.pdf"
    assert p.exists(), f"sample missing: {p}"
    loaded = DataLoader.load(p)
    sig = FeatureExtractor.extract(loaded)
    assert sig.data_type == "pdf_structured"
    rs = sig.raw_summary
    assert rs["structured"]["number_count"] > 0
    assert loaded.metadata.get("sufficiency") == "sufficient"


def test_table_pdf_extracts_table():
    p = SAMPLE_DIR / "table_page.pdf"
    assert p.exists(), f"sample missing: {p}"
    loaded = DataLoader.load(p)
    sig = FeatureExtractor.extract(loaded)
    rs = sig.raw_summary
    assert len(rs["structured"]["tables"]) >= 1, rs["structured"]


def test_pdf_structured_and_visual_separate():
    p = SAMPLE_DIR / "table_page.pdf"
    loaded = DataLoader.load(p)
    sig = FeatureExtractor.extract(loaded)
    rs = sig.raw_summary
    assert "visual" in rs
    assert "structured" in rs
