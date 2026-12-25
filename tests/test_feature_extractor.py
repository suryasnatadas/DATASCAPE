"""
Unit tests for DATASCAPE FeatureExtractor and Normalization
"""

from pathlib import Path
import numpy as np
import pytest

from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.data_signature import DataSignature
from core.normalizer import DataNormalizer


SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


def test_normalizer_bounds():
    # Test random array with extreme outlier
    raw = np.array([1.0, 2.0, 1.5, 2.5, 100000.0, 1.8, 2.2])
    scaled = DataNormalizer.robust_scale(raw)
    assert np.all(scaled >= 0.0)
    assert np.all(scaled <= 1.0)
    # The normal points shouldn't all collapse to 0.0
    assert scaled[1] > 0.0

    # Test constant array
    constant = np.array([42.0, 42.0, 42.0])
    scaled_const = DataNormalizer.min_max_scale(constant)
    assert np.all(scaled_const == 0.5)

    # Test resample
    series = np.array([0.0, 10.0])
    resampled = DataNormalizer.resample_series(series, target_length=256)
    assert len(resampled) == 256
    assert np.isclose(resampled[0], 0.0)
    assert np.isclose(resampled[-1], 10.0)


def test_extract_tabular_csv():
    csv_path = SAMPLE_DIR / "market_volatility.csv"
    loaded = DataLoader.load(csv_path)
    sig = FeatureExtractor.extract(loaded, target_sample_size=512)

    assert isinstance(sig, DataSignature)
    assert sig.data_type == "tabular"
    assert sig.row_count == 20
    assert len(sig.primary_series) == 512

    # Check that all normalized metrics strictly obey their mathematical bounds
    assert 0.0 <= sig.mean <= 1.0, f"Mean out of bounds: {sig.mean}"
    assert 0.0 <= sig.std <= 1.0, f"Std out of bounds: {sig.std}"
    assert 0.0 <= sig.variance <= 1.0, f"Variance out of bounds: {sig.variance}"
    assert 0.0 <= sig.volatility <= 1.0, f"Volatility out of bounds: {sig.volatility}"
    assert -1.0 <= sig.skewness <= 1.0, f"Skewness out of bounds: {sig.skewness}"
    assert 0.0 <= sig.kurtosis <= 1.0, f"Kurtosis out of bounds: {sig.kurtosis}"
    assert 0.0 <= sig.entropy <= 1.0, f"Entropy out of bounds: {sig.entropy}"
    assert 0.0 <= sig.periodicity <= 1.0, f"Periodicity out of bounds: {sig.periodicity}"
    assert 0.0 <= sig.correlation_strength <= 1.0

    # Primary series must be bounded
    assert np.all(sig.primary_series >= 0.0)
    assert np.all(sig.primary_series <= 1.0)

    # Correlation matrix should be computed for multi-column tabular data
    assert sig.correlation_matrix is not None


def test_extract_text():
    txt_path = SAMPLE_DIR / "literature_excerpt.txt"
    loaded = DataLoader.load(txt_path)
    sig = FeatureExtractor.extract(loaded, target_sample_size=512)

    assert isinstance(sig, DataSignature)
    assert sig.data_type == "text"
    assert sig.entropy > 0.0
    assert len(sig.primary_series) == 512
    assert len(sig.category_weights) > 0  # top words extracted


def test_extract_json():
    json_path = SAMPLE_DIR / "sensor_weather.json"
    loaded = DataLoader.load(json_path)
    sig = FeatureExtractor.extract(loaded, target_sample_size=512)

    assert isinstance(sig, DataSignature)
    assert len(sig.primary_series) == 512
    assert 0.0 <= sig.volatility <= 1.0
