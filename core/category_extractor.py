"""
DATASCAPE - Category-Aware Feature Extraction

Extends the base FeatureExtractor with category-aware extraction logic. Each input
category (graphs, financial, weather, text, images, networks) extracts domain-specific
features so that different datasets produce meaningfully different artwork.

The category is attached to the DataSignature so downstream generators and the
ArtisticMapper can select category-appropriate algorithms and palettes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import re

import numpy as np
import pandas as pd

from core.data_loader import LoadedData
from core.data_signature import DataSignature
from core.feature_extractor import FeatureExtractor
from core.normalizer import DataNormalizer
from core.category_registry import get_category, list_categories


class CategoryExtractor:
    """
    Category-aware feature extraction built on top of FeatureExtractor.

    After the base signature is computed, this layer adds category-specific
    features:

      * Graphs / numerical — preserves trend shape, range, and primary series.
      * Financial — preserves OHLC candle bodies, wicks, direction, volatility.
      * Weather — preserves temperature/humidity/wind/pressure as separate signals.
      * Text — preserves word-frequency and typographic structure.
      * Images / documents — preserves visual features + structured data (kept separate).
      * Networks — preserves node/edge structure and connectivity.
    """

    @classmethod
    def extract_with_category(
        cls,
        loaded_data: LoadedData,
        category_key: Optional[str],
        target_sample_size: int = 512,
    ) -> DataSignature:
        """
        Extract a DataSignature with category-aware features.

        Parameters
        ----------
        loaded_data : LoadedData
            The ingested dataset.
        category_key : Optional[str]
            Input category key. If None, falls back to base extraction.
        target_sample_size : int
            Length of the resampled primary series.
        """
        # Base extraction
        signature = FeatureExtractor.extract(loaded_data, target_sample_size=target_sample_size)
        signature.category = category_key

        if category_key is None:
            return signature

        category = get_category(category_key)

        # Route to category-specific enhancement
        if category_key == "financial_market":
            return cls._enhance_financial(signature, loaded_data)
        if category_key == "weather_environmental":
            return cls._enhance_weather(signature, loaded_data)
        if category_key == "text_conversations":
            return cls._enhance_text(signature, loaded_data)
        if category_key == "networks_relationships":
            return cls._enhance_network(signature, loaded_data)
        if category_key in ("graphs_numerical", "images_documents"):
            # Base extraction already captures what we need; just tag the category.
            return signature

        return signature

    # ------------------------------------------------------------------ financial
    @classmethod
    def _enhance_financial(
        cls, signature: DataSignature, loaded_data: LoadedData
    ) -> DataSignature:
        """Preserve OHLC candle structure and market metrics for financial data."""
        df = loaded_data.dataframe
        if df is None or df.empty:
            return signature

        cols_lower = {c.lower(): c for c in df.columns}

        def _find_col(candidates):
            for cand in candidates:
                if cand in cols_lower:
                    return cols_lower[cand]
            for cand in candidates:
                for lc, orig in cols_lower.items():
                    if cand in lc:
                        return orig
            return None

        open_col = _find_col(("open", "o"))
        high_col = _find_col(("high", "h"))
        low_col = _find_col(("low", "l"))
        close_col = _find_col(("close", "c"))
        volume_col = _find_col(("volume", "vol"))

        numeric = df.select_dtypes(include=["number"])

        # Build candle body / wick signals if OHLC present
        if all(c is not None for c in (open_col, high_col, low_col, close_col)):
            work = df[[open_col, high_col, low_col, close_col]].copy()
            work = work.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)

            open_s = work[open_col].to_numpy(dtype=np.float64)
            high_s = work[high_col].to_numpy(dtype=np.float64)
            low_s = work[low_col].to_numpy(dtype=np.float64)
            close_s = work[close_col].to_numpy(dtype=np.float64)

            # Candle body = close - open (signed: bullish positive, bearish negative)
            body = close_s - open_s
            # Wick = high - low (total range)
            wick = high_s - low_s
            # Upper/lower shadows
            upper_shadow = high_s - np.maximum(open_s, close_s)
            lower_shadow = np.minimum(open_s, close_s) - low_s

            # Normalize each to [0, 1] robustly
            body_n = DataNormalizer.robust_scale(body)
            wick_n = DataNormalizer.robust_scale(wick)
            upper_n = DataNormalizer.robust_scale(upper_shadow)
            lower_n = DataNormalizer.robust_scale(lower_shadow)

            # Primary series = body (signed bullish/bearish trajectory)
            primary = DataNormalizer.resample_series(body_n, target_length=512)
            secondary = DataNormalizer.resample_series(wick_n, target_length=512)

            # Market metrics
            bullish_fraction = float(np.mean(body > 0)) if len(body) else 0.5
            avg_body = float(np.mean(np.abs(body))) if len(body) else 0.0
            avg_wick = float(np.mean(wick)) if len(wick) else 0.0
            volatility_index = float(np.clip(avg_wick / (avg_body + avg_wick + 1e-9), 0.0, 1.0))

            signature.data_type = "financial_ohlc"
            signature.primary_series = primary
            signature.secondary_series = secondary
            signature.mean = float(np.clip((body_n.mean() + 1.0) / 2.0, 0.0, 1.0))
            signature.volatility = volatility_index
            signature.sparsity = float(np.mean(np.abs(body) < 0.05))
            signature.kurtosis = float(np.clip(avg_wick / (avg_body + 1e-9), 0.0, 1.0))

            signature.raw_summary.update({
                "candle_columns": {"open": open_col, "high": high_col, "low": low_col, "close": close_col},
                "volume_column": volume_col,
                "bullish_fraction": bullish_fraction,
                "bearish_fraction": 1.0 - bullish_fraction,
                "avg_body": avg_body,
                "avg_wick": avg_wick,
                "volatility_index": volatility_index,
            })

            # Category weights: up/down distribution
            signature.category_weights = {
                "bullish": bullish_fraction,
                "bearish": 1.0 - bullish_fraction,
            }

        elif volume_col is not None and len(numeric.columns) > 0:
            # Volume-driven financial data without full OHLC
            vol = df[volume_col].to_numpy(dtype=np.float64)
            vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
            vol_n = DataNormalizer.robust_scale(vol)
            signature.primary_series = DataNormalizer.resample_series(vol_n, target_length=512)
            signature.data_type = "financial_volume"
            signature.volatility = float(np.clip(np.std(vol_n), 0.0, 1.0))

        return signature

    # ------------------------------------------------------------------ weather
    @classmethod
    def _enhance_weather(
        cls, signature: DataSignature, loaded_data: LoadedData
    ) -> DataSignature:
        """Preserve temperature, humidity, wind, pressure as separate atmospheric signals."""
        df = loaded_data.dataframe
        if df is None or df.empty:
            return signature

        cols_lower = {c.lower(): c for c in df.columns}

        def _find_col(candidates):
            # Exact match first, then substring match
            for cand in candidates:
                if cand in cols_lower:
                    return cols_lower[cand]
            for cand in candidates:
                for lc, orig in cols_lower.items():
                    if cand in lc:
                        return orig
            return None

        temp_col = _find_col(("temperature", "temp", "avg_temp", "avgtemp"))
        humidity_col = _find_col(("humidity", "hum", "relative_humidity"))
        wind_col = _find_col(("wind", "wind_speed", "windspeed"))
        pressure_col = _find_col(("pressure", "press", "barometric"))

        signals: Dict[str, np.ndarray] = {}

        for name, col in (
            ("temperature", temp_col),
            ("humidity", humidity_col),
            ("wind_speed", wind_col),
            ("pressure", pressure_col),
        ):
            if col is not None and col in df.columns:
                raw = df[col].to_numpy(dtype=np.float64)
                raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
                norm = DataNormalizer.robust_scale(raw)
                signals[name] = DataNormalizer.resample_series(norm, target_length=512)

        if signals:
            # Primary series = temperature if available, else first signal
            primary = signals.get("temperature", next(iter(signals.values())))
            secondary = signals.get("humidity", signals.get("wind_speed"))

            signature.data_type = "weather_environmental"
            signature.primary_series = primary
            signature.secondary_series = secondary

            # Atmospheric metrics
            sig_mean = float(np.mean(primary))
            sig_std = float(np.std(primary))
            signature.mean = sig_mean
            signature.std = sig_std
            signature.variance = float(sig_std ** 2)
            signature.volatility = float(np.clip(np.mean(np.abs(np.diff(primary))) * 5.0, 0.0, 1.0))

            # Weather regime classification
            if sig_mean > 0.6:
                regime = "warm"
            elif sig_mean < 0.4:
                regime = "cool"
            else:
                regime = "temperate"
            signature.raw_summary.update({
                "weather_regime": regime,
                "available_signals": list(signals.keys()),
                "temperature_mean": sig_mean,
            })
            signature.category_weights = {name: float(np.mean(sig)) for name, sig in signals.items()}

        return signature

    # ------------------------------------------------------------------ text
    @classmethod
    def _enhance_text(
        cls, signature: DataSignature, loaded_data: LoadedData
    ) -> DataSignature:
        """Enhance text with typographic and word-frequency structures."""
        # Base text extraction already produces word-length series and top-word weights.
        # Strengthen typographic signals: sentence rhythm, vocabulary richness.
        text = loaded_data.raw_text or ""
        if not text.strip():
            return signature

        words = re.findall(r"\b[A-Za-z]+\b", text.lower())
        sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]

        if words:
            word_lengths = np.array([len(w) for w in words], dtype=np.float64)
            word_lengths_n = DataNormalizer.robust_scale(word_lengths)
            signature.primary_series = DataNormalizer.resample_series(word_lengths_n, target_length=512)

        if len(sentences) > 1:
            sentence_lengths = np.array([len(s.split()) for s in sentences], dtype=np.float64)
            sent_n = DataNormalizer.robust_scale(sentence_lengths)
            signature.secondary_series = DataNormalizer.resample_series(sent_n, target_length=512)

        signature.data_type = "text_typography"
        signature.raw_summary.update({
            "word_count": len(words),
            "sentence_count": len(sentences),
            "vocabulary_size": len(set(words)),
        })
        return signature

    # ------------------------------------------------------------------ network
    @classmethod
    def _enhance_network(
        cls, signature: DataSignature, loaded_data: LoadedData
    ) -> DataSignature:
        """Preserve node/edge structure and connectivity for relationship data."""
        df = loaded_data.dataframe
        if df is None or df.empty:
            return signature

        # Look for source/target / node/edge column patterns
        cols_lower = {c.lower(): c for c in df.columns}
        source_col = next((cols_lower[k] for k in ("source", "from", "node_a", "node1") if k in cols_lower), None)
        target_col = next((cols_lower[k] for k in ("target", "to", "node_b", "node2") if k in cols_lower), None)
        weight_col = next((cols_lower[k] for k in ("weight", "value", "strength") if k in cols_lower), None)

        if source_col is not None and target_col is not None:
            sources = df[source_col].astype(str).tolist()
            targets = df[target_col].astype(str).tolist()
            edges = list(zip(sources, targets))

            # Build node set
            nodes: List[str] = []
            for s, t in edges:
                if s not in nodes:
                    nodes.append(s)
                if t not in nodes:
                    nodes.append(t)

            n_nodes = len(nodes)
            n_edges = len(edges)

            # Node index map
            node_index = {n: i for i, n in enumerate(nodes)}

            # Adjacency / correlation matrix for generators
            matrix = np.zeros((n_nodes, n_nodes), dtype=np.float64)
            for s, t in edges:
                i, j = node_index[s], node_index[t]
                matrix[i, j] = 1.0
                matrix[j, i] = 1.0  # undirected for visualization

            # Edge weights if available
            if weight_col is not None and weight_col in df.columns:
                weights = df[weight_col].to_numpy(dtype=np.float64)
                weights = np.nan_to_num(weights, nan=0.0, posinf=1.0, neginf=0.0)
                for (s, t), w in zip(edges, weights):
                    i, j = node_index[s], node_index[t]
                    matrix[i, j] = float(w)
                    matrix[j, i] = float(w)

            # Node degree sequence as primary series
            degrees = matrix.sum(axis=1)
            if n_nodes > 0:
                deg_n = DataNormalizer.robust_scale(degrees)
                primary = DataNormalizer.resample_series(deg_n, target_length=512)
            else:
                primary = np.linspace(0.0, 1.0, 512)

            signature.data_type = "network_relationships"
            signature.primary_series = primary
            signature.correlation_matrix = matrix
            signature.row_count = n_nodes
            signature.col_count = n_edges

            signature.mean = float(np.mean(deg_n)) if n_nodes else 0.5
            signature.std = float(np.std(deg_n)) if n_nodes else 0.0
            signature.volatility = float(np.clip(np.std(deg_n), 0.0, 1.0))
            signature.correlation_strength = float(n_edges / max(n_nodes * (n_nodes - 1) / 2, 1)) if n_nodes > 1 else 0.0

            signature.raw_summary.update({
                "node_count": n_nodes,
                "edge_count": n_edges,
                "source_column": source_col,
                "target_column": target_col,
                "weight_column": weight_col,
                "avg_degree": float(np.mean(degrees)) if n_nodes else 0.0,
                "density": float(n_edges / max(n_nodes * (n_nodes - 1) / 2, 1)) if n_nodes > 1 else 0.0,
            })
            signature.category_weights = {nodes[i]: float(degrees[i]) for i in range(min(len(nodes), 16))}

        return signature


def extract_with_category(
    loaded_data: LoadedData,
    category_key: Optional[str] = None,
    target_sample_size: int = 512,
) -> DataSignature:
    """
    Convenience function: category-aware extraction.

    See CategoryExtractor.extract_with_category for details.
    """
    return CategoryExtractor.extract_with_category(
        loaded_data, category_key=category_key, target_sample_size=target_sample_size
    )
