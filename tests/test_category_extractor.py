"""
Unit tests for DATASCAPE Category-Aware Feature Extraction.
"""

from pathlib import Path
import numpy as np

from core.data_loader import DataLoader
from core.category_extractor import extract_with_category
from core.category_registry import get_category

SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


def _signature(path, category_key):
    loaded = DataLoader.load(path)
    return extract_with_category(loaded, category_key=category_key, target_sample_size=512)


def test_financial_category_tagged():
    sig = _signature(SAMPLE_DIR / "market_volatility.csv", "financial_market")
    assert sig.category == "financial_market"
    assert sig.data_type == "financial_ohlc"
    assert len(sig.primary_series) == 512
    assert 0.0 <= sig.volatility <= 1.0


def test_financial_category_weights():
    sig = _signature(SAMPLE_DIR / "market_volatility.csv", "financial_market")
    assert "bullish" in sig.category_weights
    assert "bearish" in sig.category_weights
    assert abs(sig.category_weights["bullish"] + sig.category_weights["bearish"] - 1.0) < 1e-6


def test_weather_category_tagged():
    sig = _signature(SAMPLE_DIR / "climate_temperatures.xlsx", "weather_environmental")
    assert sig.category == "weather_environmental"
    assert sig.data_type == "weather_environmental"
    assert len(sig.primary_series) == 512


def test_text_category_tagged():
    sig = _signature(SAMPLE_DIR / "literature_excerpt.txt", "text_conversations")
    assert sig.category == "text_conversations"
    assert sig.data_type == "text_typography"
    assert len(sig.primary_series) == 512


def test_graphs_numerical_category_tagged():
    sig = _signature(SAMPLE_DIR / "market_volatility.csv", "graphs_numerical")
    assert sig.category == "graphs_numerical"
    assert len(sig.primary_series) == 512


def test_no_category_falls_back_to_base():
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    sig = extract_with_category(loaded, category_key=None)
    assert sig.category is None
    assert sig.data_type == "tabular"


def test_network_synthetic_from_series():
    # Build a small CSV with source/target columns to exercise network extraction
    import tempfile, os
    csv_content = "source,target,weight\nA,B,1.0\nB,C,2.0\nC,A,1.5\nD,B,0.5\n"
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        tmp = f.name
    try:
        loaded = DataLoader.load(tmp)
        sig = extract_with_category(loaded, category_key="networks_relationships")
        assert sig.category == "networks_relationships"
        assert sig.data_type == "network_relationships"
        assert sig.correlation_matrix is not None
        assert sig.row_count > 0  # node count
        assert sig.col_count > 0  # edge count
    finally:
        os.unlink(tmp)


def test_network_no_columns_falls_back_gracefully():
    loaded = DataLoader.load(SAMPLE_DIR / "market_volatility.csv")
    sig = extract_with_category(loaded, category_key="networks_relationships")
    assert sig.category == "networks_relationships"
    assert len(sig.primary_series) == 512


def test_image_category_extracts():
    from PIL import Image
    import tempfile, os
    img = Image.new("RGB", (200, 150), color=(40, 60, 90))
    tmp = tempfile.mktemp(suffix=".png")
    img.save(tmp)
    try:
        loaded = DataLoader.load(tmp)
        sig = extract_with_category(loaded, category_key="images_documents")
        assert sig.category == "images_documents"
        assert len(sig.primary_series) == 512
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
