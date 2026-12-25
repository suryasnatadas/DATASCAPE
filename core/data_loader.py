"""
DATASCAPE - Universal Multi-Format Data Loader
Ingests CSV, Excel, JSON, and TXT files from filesystem paths or in-memory file buffers.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union
import json
import io
import pandas as pd


@dataclass
class LoadedData:
    """Standard container for ingested raw dataset."""
    source_name: str
    format: str                         # 'csv', 'excel', 'json', 'txt', 'png', 'jpg', 'jpeg', 'pdf'
    dataframe: Optional[pd.DataFrame]   # Non-None for tabular/relational data
    raw_text: Optional[str]             # Non-None for text or unparsed JSON
    raw_json: Optional[Union[Dict, list]] # Non-None for structured JSON
    metadata: Dict[str, Any]
    extraction_result: Optional[Any] = None   # ImageExtractionResult / PdfExtractionResult for media


class DataLoader:
    """Robust data loader capable of parsing diverse structured and unstructured sources."""

    SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".txt", ".png", ".jpg", ".jpeg", ".pdf"}

    @classmethod
    def load(cls, file_source: Union[str, Path, io.BytesIO], filename: Optional[str] = None) -> LoadedData:
        """
        Universal entry point to load data from a file path or file-like buffer.
        """
        if isinstance(file_source, (str, Path)):
            path = Path(file_source)
            if not path.exists():
                raise FileNotFoundError(f"Dataset path does not exist: {path}")
            name = path.name
            suffix = path.suffix.lower()
            with open(path, "rb") as f:
                content_bytes = f.read()
        elif hasattr(file_source, "read"):
            # Streamlit UploadedFile or BytesIO
            name = filename or getattr(file_source, "name", "uploaded_dataset")
            suffix = Path(name).suffix.lower()
            content_bytes = file_source.read()
            if hasattr(file_source, "seek"):
                file_source.seek(0)
        else:
            raise ValueError(f"Unsupported file_source type: {type(file_source)}")

        if suffix == ".csv":
            return cls._load_csv(content_bytes, name)
        elif suffix in (".xlsx", ".xls"):
            return cls._load_excel(content_bytes, name)
        elif suffix == ".json":
            return cls._load_json(content_bytes, name)
        elif suffix == ".txt":
            return cls._load_text(content_bytes, name)
        elif suffix in (".png", ".jpg", ".jpeg"):
            return cls._load_image(content_bytes, name, suffix)
        elif suffix == ".pdf":
            return cls._load_pdf(content_bytes, name)
        else:
            # Fallback: attempt text or csv sniffing
            return cls._fallback_load(content_bytes, name)

    @classmethod
    def _decode_text(cls, content_bytes: bytes) -> str:
        """Attempt multi-encoding decode for maximum resilience."""
        for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252", "iso-8859-1"):
            try:
                return content_bytes.decode(enc)
            except UnicodeDecodeError:
                continue
        return content_bytes.decode("utf-8", errors="replace")

    @classmethod
    def _load_csv(cls, content_bytes: bytes, name: str) -> LoadedData:
        text = cls._decode_text(content_bytes)
        try:
            # Try comma separator first, then let pandas sniff separator if failed
            try:
                df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
            except Exception:
                df = pd.read_csv(io.StringIO(text))
        except Exception as e:
            raise ValueError(f"Failed to parse CSV file '{name}': {e}")

        return LoadedData(
            source_name=name,
            format="csv",
            dataframe=df,
            raw_text=text,
            raw_json=None,
            metadata={
                "rows": len(df),
                "columns": list(df.columns),
                "numeric_columns": list(df.select_dtypes(include=["number"]).columns)
            }
        )

    @classmethod
    def _load_excel(cls, content_bytes: bytes, name: str) -> LoadedData:
        try:
            df = pd.read_excel(io.BytesIO(content_bytes))
        except Exception as e:
            raise ValueError(f"Failed to parse Excel file '{name}': {e}")

        return LoadedData(
            source_name=name,
            format="excel",
            dataframe=df,
            raw_text=None,
            raw_json=None,
            metadata={
                "rows": len(df),
                "columns": list(df.columns),
                "numeric_columns": list(df.select_dtypes(include=["number"]).columns)
            }
        )

    @classmethod
    def _load_json(cls, content_bytes: bytes, name: str) -> LoadedData:
        text = cls._decode_text(content_bytes)
        try:
            parsed = json.loads(text)
        except Exception as e:
            raise ValueError(f"Failed to parse JSON file '{name}': {e}")

        df: Optional[pd.DataFrame] = None
        # Convert list of objects or dict to DataFrame if tabular in structure
        try:
            if isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed):
                df = pd.json_normalize(parsed)
            elif isinstance(parsed, dict):
                # Try flattening
                df = pd.json_normalize(parsed)
        except Exception:
            df = None

        numeric_cols = list(df.select_dtypes(include=["number"]).columns) if df is not None else []

        return LoadedData(
            source_name=name,
            format="json",
            dataframe=df,
            raw_text=text,
            raw_json=parsed,
            metadata={
                "is_tabular": df is not None,
                "top_level_keys": list(parsed.keys()) if isinstance(parsed, dict) else len(parsed),
                "numeric_columns": numeric_cols
            }
        )

    @classmethod
    def _load_text(cls, content_bytes: bytes, name: str) -> LoadedData:
        text = cls._decode_text(content_bytes)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return LoadedData(
            source_name=name,
            format="txt",
            dataframe=None,
            raw_text=text,
            raw_json=None,
            metadata={
                "character_count": len(text),
                "line_count": len(lines),
                "word_count": len(text.split())
            }
        )

    @classmethod
    def _fallback_load(cls, content_bytes: bytes, name: str) -> LoadedData:
        # Try loading as text
        text = cls._decode_text(content_bytes)
        return LoadedData(
            source_name=name,
            format="unknown",
            dataframe=None,
            raw_text=text,
            raw_json=None,
            metadata={"character_count": len(text)}
        )

    # ------------------------------------------------------------------ images
    @classmethod
    def _load_image(cls, content_bytes: bytes, name: str, suffix: str) -> LoadedData:
        """Load and extract features from a PNG / JPG / JPEG image."""
        from .image_extractor import ImageExtractor

        fmt = suffix.lstrip(".").upper()
        if fmt == "JPG":
            fmt = "JPEG"
        result = ImageExtractor()._load_from_bytes(content_bytes, name, fmt)
        return LoadedData(
            source_name=name,
            format=suffix.lstrip("."),
            dataframe=None,
            raw_text=None,
            raw_json=None,
            metadata={
                "width": result.width,
                "height": result.height,
                "mode": result.mode,
                "sufficiency": result.sufficiency,
                "warnings": result.warnings,
                "visual_features": result.visual_features,
                "structured_data": result.structured_data,
            },
            extraction_result=result,
        )

    # ------------------------------------------------------------------ pdf
    @classmethod
    def _load_pdf(cls, content_bytes: bytes, name: str) -> LoadedData:
        """Load and extract features from a PDF file."""
        from .pdf_extractor import PdfExtractor

        result = PdfExtractor()._load_from_bytes(content_bytes, name)
        return LoadedData(
            source_name=name,
            format="pdf",
            dataframe=None,
            raw_text=None,
            raw_json=None,
            metadata={
                "total_pages": result.total_pages,
                "pages_processed": result.pages_processed,
                "sufficiency": result.sufficiency,
                "warnings": result.warnings,
                "structured_data": result.structured_data,
                "visual_features": result.visual_features,
            },
            extraction_result=result,
        )
