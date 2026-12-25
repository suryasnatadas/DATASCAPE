"""
Unit tests for DATASCAPE Phase 1: Traceable Data Foundation.

These tests verify that source row positions, word/token positions, and source
segment references are preserved throughout data loading, normalization, and
feature extraction — including through missing/invalid/filtered data.
"""

from pathlib import Path
import tempfile
import os

import numpy as np
import pytest

from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.data_signature import DataSignature
from core.normalizer import DataNormalizer
from core.category_extractor import extract_with_category

SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


# --------------------------------------------------------------------------- normalizer

def test_resample_series_returns_same_length():
    series = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    resampled = DataNormalizer.resample_series(series, target_length=512)
    assert len(resampled) == 512


def test_resample_series_preserves_positions():
    series = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    resampled, position_map = DataNormalizer.resample_series(
        series, target_length=512, return_positions=True
    )
    assert len(resampled) == 512
    assert len(position_map) == 512
    # Every target index maps to a valid source index
    assert all(0 <= src < len(series) for src in position_map.values())
    # First element maps to source index 0, last maps to last index
    assert position_map[0] == 0
    assert position_map[511] == len(series) - 1


def test_resample_series_positions_are_int():
    series = np.array([1.0, 2.0, 3.0])
    _, position_map = DataNormalizer.resample_series(
        series, target_length=8, return_positions=True
    )
    assert all(isinstance(v, int) for v in position_map.values())


def test_resample_series_with_nan_still_maps_positions():
    series = np.array([1.0, np.nan, 3.0, 4.0])
    resampled, position_map = DataNormalizer.resample_series(
        series, target_length=16, return_positions=True
    )
    assert len(resampled) == 16
    assert len(position_map) == 16
    # NaN positions are excluded from the valid source set
    assert 1 not in set(position_map.values())


# --------------------------------------------------------------------------- tabular traceability

def test_tabular_preserves_source_positions():
    csv_path = SAMPLE_DIR / "market_volatility.csv"
    loaded = DataLoader.load(csv_path)
    assert loaded.dataframe is not None
    n_rows = len(loaded.dataframe)

    sig = FeatureExtractor.extract(loaded, target_sample_size=512)

    assert isinstance(sig, DataSignature)
    assert "primary_series" in sig.source_positions
    assert len(sig.source_positions["primary_series"]) == 512
    # Every traced position points at a real source row
    assert all(0 <= p < n_rows for p in sig.source_positions["primary_series"])
    assert sig.segment_refs["primary_series"].startswith("column '")
    # filter_log is empty when the source has no missing/invalid values;
    # non-empty when transformations occur (see missing-values test below).
    assert isinstance(sig.filter_log, list)


def test_tabular_source_positions_align_with_dataframe_index():
    csv_path = SAMPLE_DIR / "market_volatility.csv"
    loaded = DataLoader.load(csv_path)
    assert loaded.dataframe is not None
    expected_positions = list(loaded.dataframe.index)

    sig = FeatureExtractor.extract(loaded, target_sample_size=20)

    # With target == number of rows, positions should be exactly the source rows
    positions = sig.source_positions["primary_series"]
    assert sorted(positions) == expected_positions


def test_tabular_missing_values_preserve_traceability():
    # Build a CSV with missing values in the primary column
    csv_content = "Date,Close,Volume\n2026-01-01,,1542000\n2026-01-02,105.1,1894000\n2026-01-03,,2105000\n2026-01-04,99.0,\n"
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        tmp = f.name
    try:
        loaded = DataLoader.load(tmp)
        assert loaded.dataframe is not None
        n_rows = len(loaded.dataframe)

        sig = FeatureExtractor.extract(loaded, target_sample_size=512)

        # Missing positions are recorded, not silently dropped
        assert len(sig.missing_positions) > 0
        assert all(0 <= p < n_rows for p in sig.missing_positions)
        assert any("missing" in entry.lower() for entry in sig.filter_log)

        # Traceability still holds: every derived element maps to a source row
        assert len(sig.source_positions["primary_series"]) == 512
        assert all(0 <= p < n_rows for p in sig.source_positions["primary_series"])
    finally:
        os.unlink(tmp)


def test_tabular_filter_log_records_transformations():
    # A clean dataset produces no transformations; a dataset with missing
    # values produces a non-empty filter_log.
    csv_path = SAMPLE_DIR / "market_volatility.csv"
    loaded = DataLoader.load(csv_path)
    sig = FeatureExtractor.extract(loaded, target_sample_size=512)
    assert isinstance(sig.filter_log, list)

    csv_content = "Date,Close,Volume\n2026-01-01,,1542000\n2026-01-02,105.1,1894000\n2026-01-03,,2105000\n2026-01-04,99.0,\n"
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        tmp = f.name
    try:
        loaded_missing = DataLoader.load(tmp)
        sig_missing = FeatureExtractor.extract(loaded_missing, target_sample_size=512)
        assert len(sig_missing.filter_log) > 0
        assert any("missing" in entry.lower() for entry in sig_missing.filter_log)
    finally:
        os.unlink(tmp)


def test_traceability_report_structure():
    csv_path = SAMPLE_DIR / "market_volatility.csv"
    loaded = DataLoader.load(csv_path)
    sig = FeatureExtractor.extract(loaded, target_sample_size=512)

    report = sig.traceability_report()
    assert "source_name" in report
    assert "series_positions" in report
    assert "segment_refs" in report
    assert "missing_positions" in report
    assert "filter_log" in report
    assert "missing_count" in report


# --------------------------------------------------------------------------- text token traceability

def test_text_preserves_word_positions():
    txt_path = SAMPLE_DIR / "literature_excerpt.txt"
    loaded = DataLoader.load(txt_path)
    sig = FeatureExtractor.extract(loaded, target_sample_size=512)

    assert sig.data_type == "text"
    assert "primary_series" in sig.source_positions
    assert len(sig.source_positions["primary_series"]) == 512
    # Word positions are character offsets into the original text
    assert all(isinstance(p, int) for p in sig.source_positions["primary_series"])
    assert sig.segment_refs["primary_series"].startswith("words of")


# --------------------------------------------------------------------------- missing / invalid / filtered handling

def test_default_signature_has_empty_traceability():
    sig = FeatureExtractor._create_default_signature("synthetic")
    assert sig.source_positions == {}
    assert sig.segment_refs == {}
    assert sig.missing_positions == []
    assert sig.filter_log == []


# --------------------------------------------------------------------------- category-aware traceability compatibility

def test_category_extractor_preserves_traceability():
    csv_path = SAMPLE_DIR / "market_volatility.csv"
    loaded = DataLoader.load(csv_path)
    sig = extract_with_category(loaded, category_key="financial_market")

    assert sig.category == "financial_market"
    # Traceability fields survive category-aware extraction
    assert "primary_series" in sig.source_positions
    assert len(sig.source_positions["primary_series"]) == 512
    assert all(0 <= p < len(loaded.dataframe) for p in sig.source_positions["primary_series"])
