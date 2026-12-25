"""
Unit tests for DATASCAPE image extraction (PNG / JPG / JPEG).
"""
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.data_signature import DataSignature
from core.image_extractor import ImageExtractor, ImageExtractionResult

SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


def _make_image(path: Path, kind: str) -> None:
    """Write a small sample image of the given kind."""
    if kind == "chart":
        img = Image.new("RGB", (400, 300), color=(20, 25, 35))
        from PIL import ImageDraw
        d = ImageDraw.Draw(img)
        for i, h in enumerate([60, 140, 100, 180, 70, 150, 90]):
            x0 = 40 + i * 45
            d.rectangle([x0, 300 - h, x0 + 30, 300], fill=(60 + i * 20, 120, 200))
        img.save(path)
    elif kind == "blank":
        Image.new("RGB", (200, 200), color=(240, 240, 240)).save(path)
    elif kind == "photo":
        arr = np.zeros((300, 400, 3), dtype=np.uint8)
        for y in range(300):
            for x in range(400):
                arr[y, x] = [
                    min(255, int(100 + x * 0.3)),
                    min(255, int(80 + y * 0.4)),
                    min(255, int(150 + (x + y) * 0.2)),
                ]
        Image.fromarray(arr).save(path, quality=85)


def test_loader_supports_image_extensions():
    assert ".png" in DataLoader.SUPPORTED_EXTENSIONS
    assert ".jpg" in DataLoader.SUPPORTED_EXTENSIONS
    assert ".jpeg" in DataLoader.SUPPORTED_EXTENSIONS


def test_load_png(tmp_path):
    p = tmp_path / "chart.png"
    _make_image(p, "chart")
    loaded = DataLoader.load(p)
    assert loaded.format == "png"
    assert loaded.extraction_result is not None
    assert loaded.extraction_result.width == 400
    assert loaded.extraction_result.height == 300


def test_load_jpg(tmp_path):
    p = tmp_path / "photo.jpg"
    _make_image(p, "photo")
    loaded = DataLoader.load(p)
    assert loaded.format == "jpg"
    assert loaded.extraction_result is not None


def test_extract_image_signature(tmp_path):
    p = tmp_path / "chart.png"
    _make_image(p, "chart")
    loaded = DataLoader.load(p)
    sig = FeatureExtractor.extract(loaded)
    assert isinstance(sig, DataSignature)
    assert sig.data_type in ("image_visual", "image_structured")
    assert len(sig.primary_series) == 512
    assert 0.0 <= sig.mean <= 1.0
    assert 0.0 <= sig.std <= 1.0
    assert 0.0 <= sig.entropy <= 1.0


def test_blank_image_insufficient(tmp_path):
    """A mostly-blank image should be flagged insufficient with a clear warning."""
    p = tmp_path / "blank.png"
    _make_image(p, "blank")
    loaded = DataLoader.load(p)
    sig = FeatureExtractor.extract(loaded)
    # Should not crash and should produce a usable (default-ish) signature
    assert sig.primary_series is not None
    assert len(sig.primary_series) == 512
    warnings = loaded.metadata.get("warnings", []) or []
    assert any("blank" in w.lower() or "insufficient" in w.lower() for w in warnings), warnings


def test_visual_and_structured_are_separate(tmp_path):
    """Requirement 7: structured-data and visual-feature buckets must be separate."""
    p = tmp_path / "chart.png"
    _make_image(p, "chart")
    loaded = DataLoader.load(p)
    sig = FeatureExtractor.extract(loaded)
    rs = sig.raw_summary
    assert "visual" in rs
    assert "structured" in rs
    assert rs["visual"] != rs["structured"]


def test_image_extractor_returns_result_object():
    extractor = ImageExtractor()
    result = extractor._load_from_bytes(
        Path(SAMPLE_DIR / "sample_chart.png").read_bytes(),
        "sample_chart.png",
        "PNG",
    )
    assert isinstance(result, ImageExtractionResult)
    assert result.format == "png"
    assert result.width > 0
    assert result.height > 0
    assert isinstance(result.visual_features, dict)
    assert isinstance(result.structured_data, dict)
