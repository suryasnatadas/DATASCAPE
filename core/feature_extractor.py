"""
DATASCAPE - Mathematical Feature Extraction Engine
Extracts statistical, distributional, structural, and temporal characteristics
from any ingested dataset and transforms them into a standardized DataSignature.
"""

from typing import Dict, List, Optional, Tuple
import math
import re
import numpy as np
import pandas as pd

from .data_loader import LoadedData
from .data_signature import DataSignature
from .normalizer import DataNormalizer


class FeatureExtractor:
    """
    Transforms arbitrary data structures into a rich, normalized mathematical signature.
    """

    @classmethod
    def extract(cls, loaded_data: LoadedData, target_sample_size: int = 512) -> DataSignature:
        """
        Main extraction router based on data format.
        """
        # --- New media formats: images and PDFs --------------------------------
        if loaded_data.format in ("png", "jpg", "jpeg"):
            return cls._extract_image(loaded_data, target_sample_size)
        if loaded_data.format == "pdf":
            return cls._extract_pdf(loaded_data, target_sample_size)

        # --- Existing formats ---------------------------------------------------
        if loaded_data.dataframe is not None and not loaded_data.dataframe.empty:
            return cls._extract_tabular(loaded_data, target_sample_size)
        elif loaded_data.raw_text:
            return cls._extract_text(loaded_data, target_sample_size)
        elif loaded_data.raw_json is not None:
            return cls._extract_json_hierarchy(loaded_data, target_sample_size)
        else:
            return cls._create_default_signature(loaded_data.source_name)

    # ------------------------------------------------------------------ images
    @classmethod
    def _extract_image(cls, data: LoadedData, target_size: int) -> DataSignature:
        """Build a signature from an extracted image (visual + OCR features)."""
        from .media_signature import image_to_signature

        result = data.extraction_result
        if result is None:
            return cls._create_default_signature(data.source_name)
        return image_to_signature(result, target_sample_size=target_size)

    # ------------------------------------------------------------------ pdf
    @classmethod
    def _extract_pdf(cls, data: LoadedData, target_size: int) -> DataSignature:
        """Build a signature from an extracted PDF (text/tables + visuals)."""
        from .media_signature import pdf_to_signature

        result = data.extraction_result
        if result is None:
            return cls._create_default_signature(data.source_name)
        return pdf_to_signature(result, target_sample_size=target_size)

    @classmethod
    def _extract_tabular(cls, data: LoadedData, target_size: int) -> DataSignature:
        """Extract statistical and structural features from tabular DataFrame."""
        df = data.dataframe
        assert df is not None

        row_count, col_count = df.shape
        numeric_cols = list(df.select_dtypes(include=["number"]).columns)
        categorical_cols = [c for c in df.columns if c not in numeric_cols]

        # Preserve original row positions from the DataFrame index (source traceability)
        original_row_positions = [int(i) for i in df.index]

        # If no numeric columns exist, synthesize them from categorical frequencies / string lengths
        filter_log: List[str] = []
        if not numeric_cols:
            df_work = pd.DataFrame()
            for c in categorical_cols:
                series = df[c].astype(str)
                df_work[f"{c}_len"] = series.str.len()
                df_work[f"{c}_freq"] = series.map(series.value_counts(normalize=True))
            numeric_cols = list(df_work.columns)
        else:
            df_work = df[numeric_cols].copy()

        # Track missing/invalid positions before cleaning so traceability is never
        # silently lost. Rows that are missing are filled (not dropped) so that the
        # derived series keeps its alignment with the source rows.
        nan_mask = df_work.isna().any(axis=1)
        inf_mask = df_work.replace([np.inf, -np.inf], np.nan).isna().any(axis=1)
        missing_mask = nan_mask | inf_mask
        missing_positions = [int(i) for i in df_work.index[missing_mask]]
        if missing_positions:
            filter_log.append(
                f"Filled {len(missing_positions)} missing/invalid row(s) (source positions "
                f"{missing_positions}) by forward/backward fill."
            )

        # Clean NaNs and Infinities
        df_work = df_work.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)

        # Select primary series (column with highest variance) and secondary series
        variances = df_work.var()
        sorted_cols = variances.sort_values(ascending=False).index.tolist()
        primary_col = sorted_cols[0]
        secondary_col = sorted_cols[1] if len(sorted_cols) > 1 else None

        # primary_raw / secondary_raw stay aligned with df_work.index (original source rows)
        primary_raw = df_work[primary_col].to_numpy(dtype=np.float64)
        secondary_raw = df_work[secondary_col].to_numpy(dtype=np.float64) if secondary_col else None

        # Normalized primary series [0.0, 1.0] resampled to target size
        primary_norm = DataNormalizer.robust_scale(primary_raw)
        primary_resampled, primary_pos_map = DataNormalizer.resample_series(
            primary_norm, target_size, return_positions=True
        )
        # Map resampled positions back to original source row positions.
        primary_source_positions = [
            int(original_row_positions[p]) for p in primary_pos_map.values()
        ]

        secondary_resampled = None
        secondary_source_positions: List[int] = []
        if secondary_raw is not None:
            sec_norm = DataNormalizer.robust_scale(secondary_raw)
            secondary_resampled, sec_pos_map = DataNormalizer.resample_series(
                sec_norm, target_size, return_positions=True
            )
            secondary_source_positions = [
                int(original_row_positions[p]) for p in sec_pos_map.values()
            ]

        # Compute core statistical metrics on primary series
        mean_val = float(np.mean(primary_norm))
        std_val = float(np.std(primary_norm))
        var_val = float(np.var(primary_norm))

        # Volatility: average absolute step-difference
        diffs = np.abs(np.diff(primary_norm))
        volatility = float(np.mean(diffs)) if len(diffs) > 0 else 0.0
        # Scale volatility to sensible [0, 1] range (high volatility ~ 0.2 step size)
        volatility_norm = float(np.clip(volatility * 5.0, 0.0, 1.0))

        # Skewness: sample asymmetry
        skewness_val = cls._compute_skewness(primary_norm)

        # Kurtosis: heavy tails / peakedness
        kurtosis_val = cls._compute_kurtosis(primary_norm)

        # Shannon Entropy on histogram probabilities
        entropy_val = cls._compute_entropy(primary_norm)

        # Periodicity / rhythm via autocorrelation peak
        periodicity_val = cls._compute_periodicity(primary_norm)

        # Sparsity: fraction of near-zero values
        sparsity_val = float(np.mean(primary_norm < 0.05))

        # Correlation strength & matrix
        corr_matrix = None
        corr_strength = 0.0
        if len(numeric_cols) > 1:
            corr_df = df_work.corr().fillna(0.0)
            corr_matrix = corr_df.to_numpy()
            # Mean of off-diagonal absolute correlations
            n = corr_matrix.shape[0]
            off_diag = np.abs(corr_matrix[~np.eye(n, dtype=bool)])
            corr_strength = float(np.mean(off_diag)) if len(off_diag) > 0 else 0.0

        # Distribution quantiles [10%, 25%, 50%, 75%, 90%]
        quantiles = [float(q) for q in np.quantile(primary_norm, [0.10, 0.25, 0.50, 0.75, 0.90])]

        # Categorical distribution weights (up to top 8)
        category_weights = {}
        if categorical_cols:
            cat_series = df[categorical_cols[0]].astype(str).value_counts(normalize=True).head(8)
            category_weights = {str(k): float(v) for k, v in cat_series.items()}

        return DataSignature(
            source_name=data.source_name,
            data_type="tabular",
            row_count=row_count,
            col_count=col_count,
            feature_names=list(df.columns),
            mean=mean_val,
            std=std_val,
            variance=var_val,
            volatility=volatility_norm,
            skewness=skewness_val,
            kurtosis=kurtosis_val,
            entropy=entropy_val,
            periodicity=periodicity_val,
            correlation_strength=corr_strength,
            sparsity=sparsity_val,
            primary_series=primary_resampled,
            secondary_series=secondary_resampled,
            correlation_matrix=corr_matrix,
            distribution_quantiles=quantiles,
            category_weights=category_weights,
            raw_summary={
                "primary_column": primary_col,
                "secondary_column": secondary_col,
                "numeric_columns_count": len(numeric_cols),
                "categorical_columns_count": len(categorical_cols),
            },
            # Traceability: map derived series back to original source rows
            source_positions={
                "primary_series": primary_source_positions,
                **(
                    {"secondary_series": secondary_source_positions}
                    if secondary_source_positions
                    else {}
                ),
            },
            segment_refs={
                "primary_series": f"column '{primary_col}' of '{data.source_name}'",
                **(
                    {"secondary_series": f"column '{secondary_col}' of '{data.source_name}'"}
                    if secondary_col
                    else {}
                ),
            },
            missing_positions=missing_positions,
            filter_log=filter_log,
        )

    @classmethod
    def _extract_text(cls, data: LoadedData, target_size: int) -> DataSignature:
        """Extract statistical rhythms, character frequencies, and word entropy from text.

        Word/token positions are preserved so each derived feature can be traced back
        to its source token in the original text.
        """
        text = data.raw_text or ""
        words = re.findall(r"\b[A-Za-z]+\b", text.lower())
        # Record the character start position of each word in the original text
        word_positions = [m.start() for m in re.finditer(r"\b[A-Za-z]+\b", text.lower())]
        chars = [c.lower() for c in text if c.isalpha()]

        char_count = len(text)
        word_count = len(words)

        if word_count == 0 or len(chars) == 0:
            return cls._create_default_signature(data.source_name)

        # Word lengths trajectory as primary series
        word_lengths = np.array([len(w) for w in words], dtype=np.float64)
        word_lengths_norm = DataNormalizer.robust_scale(word_lengths)
        primary_resampled, primary_pos_map = DataNormalizer.resample_series(
            word_lengths_norm, target_size, return_positions=True
        )
        primary_source_positions = [int(word_positions[p]) for p in primary_pos_map.values()]

        # Sentence lengths as secondary series
        sentences = re.split(r"[.!?]+", text)
        sentence_lengths = np.array([len(s.split()) for s in sentences if s.strip()], dtype=np.float64)
        if len(sentence_lengths) > 1:
            sent_norm = DataNormalizer.robust_scale(sentence_lengths)
            secondary_resampled, sec_pos_map = DataNormalizer.resample_series(
                sent_norm, target_size, return_positions=True
            )
            secondary_source_positions = [int(p) for p in sec_pos_map.values()]
        else:
            secondary_resampled = None
            secondary_source_positions: List[int] = []

        # Character frequency distribution
        char_freq: Dict[str, int] = {}
        for c in chars:
            char_freq[c] = char_freq.get(c, 0) + 1

        total_chars = len(chars)
        char_probs = np.array([count / total_chars for count in char_freq.values()])
        char_entropy = -np.sum(char_probs * np.log2(char_probs + 1e-12))
        max_entropy = math.log2(26)  # 26 English alphabet letters
        norm_entropy = float(np.clip(char_entropy / max_entropy, 0.0, 1.0))

        # Top words as categorical weights
        word_freq: Dict[str, int] = {}
        for w in words:
            if len(w) > 3:  # Skip common articles
                word_freq[w] = word_freq.get(w, 0) + 1
        sorted_words = sorted(word_freq.items(), key=lambda item: item[1], reverse=True)[:8]
        total_top = sum(v for _, v in sorted_words) or 1
        cat_weights = {k: v / total_top for k, v in sorted_words}

        mean_val = float(np.mean(primary_resampled))
        std_val = float(np.std(primary_resampled))
        volatility = float(np.clip(np.mean(np.abs(np.diff(primary_resampled))) * 5.0, 0.0, 1.0))
        periodicity = cls._compute_periodicity(primary_resampled)
        skewness = cls._compute_skewness(primary_resampled)
        kurtosis = cls._compute_kurtosis(primary_resampled)

        return DataSignature(
            source_name=data.source_name,
            data_type="text",
            row_count=word_count,
            col_count=1,
            feature_names=["word_length", "sentence_length"],
            mean=mean_val,
            std=std_val,
            variance=std_val ** 2,
            volatility=volatility,
            skewness=skewness,
            kurtosis=kurtosis,
            entropy=norm_entropy,
            periodicity=periodicity,
            correlation_strength=0.15,
            sparsity=0.0,
            primary_series=primary_resampled,
            secondary_series=secondary_resampled,
            correlation_matrix=None,
            distribution_quantiles=[float(q) for q in np.quantile(primary_resampled, [0.1, 0.25, 0.5, 0.75, 0.9])],
            category_weights=cat_weights,
            raw_summary={
                "word_count": word_count,
                "character_count": char_count,
                "sentence_count": len(sentences),
                "vocabulary_size": len(word_freq)
            },
            # Traceability: map derived series back to source token positions
            source_positions={
                "primary_series": primary_source_positions,
                **(
                    {"secondary_series": secondary_source_positions}
                    if secondary_source_positions
                    else {}
                ),
            },
            segment_refs={
                "primary_series": f"words of '{data.source_name}' (character positions)",
                **(
                    {"secondary_series": f"sentences of '{data.source_name}' (token positions)"}
                    if secondary_source_positions
                    else {}
                ),
            },
            missing_positions=[],
            filter_log=["Text extraction preserved all source token positions."],
        )

    @classmethod
    def _extract_json_hierarchy(cls, data: LoadedData, target_size: int) -> DataSignature:
        """Extract structural metrics from arbitrary nested JSON trees.

        Numeric leaf positions are recorded during the tree walk so traceability
        references the original JSON leaf each value came from.
        """
        obj = data.raw_json
        numeric_values: List[float] = []
        numeric_positions: List[int] = []  # encounter order index per numeric leaf
        leaf_counter = [0]

        def _walk(curr: Any, depth: int) -> int:
            max_depth = depth
            if isinstance(curr, dict):
                for v in curr.values():
                    max_depth = max(max_depth, _walk(v, depth + 1))
            elif isinstance(curr, list):
                for item in curr:
                    max_depth = max(max_depth, _walk(item, depth + 1))
            elif isinstance(curr, (int, float)) and not isinstance(curr, bool):
                numeric_values.append(float(curr))
                numeric_positions.append(leaf_counter[0])
                leaf_counter[0] += 1
            return max_depth

        tree_depth = _walk(obj, 1)

        if not numeric_values:
            numeric_values = [float(i) for i in range(100)]
            numeric_positions = list(range(100))

        arr = np.array(numeric_values, dtype=np.float64)
        norm_arr = DataNormalizer.robust_scale(arr)
        primary_resampled, primary_pos_map = DataNormalizer.resample_series(
            norm_arr, target_size, return_positions=True
        )
        primary_source_positions = [int(numeric_positions[p]) for p in primary_pos_map.values()]

        norm_entropy = cls._compute_entropy(primary_resampled)
        periodicity = cls._compute_periodicity(primary_resampled)
        volatility = float(np.clip(np.mean(np.abs(np.diff(primary_resampled))) * 5.0, 0.0, 1.0))

        return DataSignature(
            source_name=data.source_name,
            data_type="hierarchical_json",
            row_count=len(numeric_values),
            col_count=tree_depth,
            feature_names=[f"depth_level_{i}" for i in range(tree_depth)],
            mean=float(np.mean(primary_resampled)),
            std=float(np.std(primary_resampled)),
            variance=float(np.var(primary_resampled)),
            volatility=volatility,
            skewness=cls._compute_skewness(primary_resampled),
            kurtosis=cls._compute_kurtosis(primary_resampled),
            entropy=norm_entropy,
            periodicity=periodicity,
            correlation_strength=0.2,
            sparsity=float(np.mean(primary_resampled < 0.05)),
            primary_series=primary_resampled,
            secondary_series=None,
            distribution_quantiles=[float(q) for q in np.quantile(primary_resampled, [0.1, 0.25, 0.5, 0.75, 0.9])],
            category_weights={},
            raw_summary={"tree_depth": tree_depth, "extracted_numeric_count": len(numeric_values)},
            source_positions={
                "primary_series": primary_source_positions,
            },
            segment_refs={
                "primary_series": f"numeric leaves of '{data.source_name}' (encounter order)",
            },
            missing_positions=[],
            filter_log=["JSON hierarchy walk preserved numeric leaf encounter order."],
        )

    @classmethod
    def _create_default_signature(cls, source_name: str) -> DataSignature:
        """Fallback default harmonic wave signature."""
        t = np.linspace(0, 4 * np.pi, 512)
        wave = 0.5 + 0.5 * np.sin(t)
        return DataSignature(
            source_name=source_name,
            data_type="synthetic_fallback",
            row_count=512,
            col_count=1,
            mean=0.5,
            std=0.35,
            variance=0.12,
            volatility=0.15,
            entropy=0.5,
            periodicity=0.8,
            primary_series=wave
        )

    @staticmethod
    def _compute_skewness(arr: np.ndarray) -> float:
        """Sample skewness mapped smoothly to [-1.0, 1.0]."""
        n = len(arr)
        if n < 3:
            return 0.0
        mean = np.mean(arr)
        std = np.std(arr)
        if std < 1e-8:
            return 0.0
        m3 = np.mean((arr - mean) ** 3)
        raw_skew = m3 / (std ** 3)
        # Squash into [-1.0, 1.0] using hyperbolic tangent
        return float(np.tanh(raw_skew / 2.0))

    @staticmethod
    def _compute_kurtosis(arr: np.ndarray) -> float:
        """Excess kurtosis mapped smoothly to [0.0, 1.0]."""
        n = len(arr)
        if n < 4:
            return 0.2
        mean = np.mean(arr)
        std = np.std(arr)
        if std < 1e-8:
            return 0.0
        m4 = np.mean((arr - mean) ** 4)
        raw_kurt = (m4 / (std ** 4)) - 3.0  # Excess kurtosis (Gaussian = 0)
        # Squash into [0.0, 1.0]
        return float(1.0 / (1.0 + np.exp(-raw_kurt / 3.0)))

    @staticmethod
    def _compute_entropy(arr: np.ndarray, num_bins: int = 32) -> float:
        """Shannon entropy computed from histogram probabilities [0.0, 1.0]."""
        counts, _ = np.histogram(arr, bins=num_bins, range=(0.0, 1.0))
        total = np.sum(counts)
        if total == 0:
            return 0.0
        probs = counts / total
        probs = probs[probs > 0]
        raw_entropy = -np.sum(probs * np.log2(probs))
        max_entropy = np.log2(num_bins)
        return float(np.clip(raw_entropy / max_entropy, 0.0, 1.0))

    @staticmethod
    def _compute_periodicity(arr: np.ndarray, max_lag: int = 64) -> float:
        """
        Calculates cyclic periodicity by finding the highest non-zero autocorrelation peak.
        Returns [0.0, 1.0] where 1.0 indicates a repeating rhythmic waveform.
        """
        n = len(arr)
        if n < 16:
            return 0.0
        arr_centered = arr - np.mean(arr)
        variance = np.sum(arr_centered ** 2)
        if variance < 1e-8:
            return 0.0

        max_k = min(max_lag, n // 2)
        lags = range(2, max_k)
        autocorrs = []
        for k in lags:
            c = np.sum(arr_centered[:-k] * arr_centered[k:]) / variance
            autocorrs.append(c)

        if not autocorrs:
            return 0.0

        # Maximum positive autocorrelation peak after lag 1
        peak = max(0.0, max(autocorrs))
        return float(np.clip(peak, 0.0, 1.0))
