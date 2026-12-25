"""
Unit tests for DATASCAPE DataLoader
"""

from pathlib import Path
import pytest
from core.data_loader import DataLoader, LoadedData


SAMPLE_DIR = Path(__file__).parent.parent / "assets" / "samples"


def test_load_csv():
    csv_path = SAMPLE_DIR / "market_volatility.csv"
    assert csv_path.exists(), f"Sample file missing: {csv_path}"

    loaded = DataLoader.load(csv_path)
    assert isinstance(loaded, LoadedData)
    assert loaded.format == "csv"
    assert loaded.dataframe is not None
    assert len(loaded.dataframe) == 20
    assert "Close" in loaded.dataframe.columns
    assert "VolatilityIndex" in loaded.metadata["numeric_columns"]


def test_load_excel():
    xlsx_path = SAMPLE_DIR / "climate_temperatures.xlsx"
    assert xlsx_path.exists(), f"Sample file missing: {xlsx_path}"

    loaded = DataLoader.load(xlsx_path)
    assert isinstance(loaded, LoadedData)
    assert loaded.format == "excel"
    assert loaded.dataframe is not None
    assert len(loaded.dataframe) == 12
    assert "AvgTemp" in loaded.dataframe.columns


def test_load_json():
    json_path = SAMPLE_DIR / "sensor_weather.json"
    assert json_path.exists(), f"Sample file missing: {json_path}"

    loaded = DataLoader.load(json_path)
    assert isinstance(loaded, LoadedData)
    assert loaded.format == "json"
    assert loaded.raw_json is not None
    assert "station_id" in loaded.raw_json


def test_load_text():
    txt_path = SAMPLE_DIR / "literature_excerpt.txt"
    assert txt_path.exists(), f"Sample file missing: {txt_path}"

    loaded = DataLoader.load(txt_path)
    assert isinstance(loaded, LoadedData)
    assert loaded.format == "txt"
    assert loaded.raw_text is not None
    assert len(loaded.raw_text) > 50
    assert loaded.metadata["line_count"] > 0


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        DataLoader.load("non_existent_dataset.csv")
