from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ftm_spatial_overfitting.config import PreprocessingConfig, SchemaConfig
from ftm_spatial_overfitting.data_loading import _classify_feature_columns, _maybe_headerless_csv
from ftm_spatial_overfitting.preprocessing import preprocess_raw_dataframe
from ftm_spatial_overfitting.spatial_blocking import generate_random_splits


def _schema() -> SchemaConfig:
    return SchemaConfig(
        id_col="sample_id",
        timestamp_col="relative_time_s",
        floor_col="floor",
        x_col="x",
        y_col="y",
        explicit_rssi_cols=[],
        explicit_ftm_cols=[],
        rssi_prefixes=["rssi_ap_"],
        ftm_prefixes=["ftm_ap_"],
        rtt_unit="ps",
    )


def _pp_cfg() -> PreprocessingConfig:
    return PreprocessingConfig(
        rssi_noise_floor_dbm=-105.0,
        coordinate_scale_m_per_unit=1.0,
        min_valid_ftm_distance_m=0.1,
        max_valid_ftm_distance_m=200.0,
        enable_spatial_ftm_imputation=False,
        ftm_spatial_radius_m=1.0,
    )


def test_preprocess_preserves_modality_flags() -> None:
    df = pd.DataFrame(
        {
            "sample_id": [1, 2],
            "relative_time_s": [0.1, 0.2],
            "floor": ["A", "A"],
            "x": [0.0, 1.0],
            "y": [0.0, 1.0],
            "rssi_ap_1": [-50.0, None],
            "ftm_ap_1": [150000.0, 150000.0],
        }
    )

    out = preprocess_raw_dataframe(
        df=df,
        schema=_schema(),
        cfg=_pp_cfg(),
        rssi_cols=["rssi_ap_1"],
        ftm_cols=["ftm_ap_1"],
    ).dataframe

    assert out["has_rssi_raw"].tolist() == [True, False]
    assert out["has_ftm_clean"].tolist() == [True, True]
    assert float(out.loc[1, "rssi_ap_1"]) == -105.0


def test_random_split_single_floor_fallback() -> None:
    df = pd.DataFrame(
        {
            "sample_id": list(range(12)),
            "relative_time_s": [i / 10.0 for i in range(12)],
            "floor": ["A"] * 12,
            "x": [float(i) for i in range(12)],
            "y": [0.0] * 12,
        }
    )

    splits = generate_random_splits(
        df=df,
        floor_col="floor",
        n_splits=3,
        n_repeats=1,
        random_state=42,
    )

    assert len(splits) == 3
    assert all(len(s.train_idx) > 0 and len(s.test_idx) > 0 for s in splits)


# --- New tests for data loading robustness ---


def test_classify_feature_columns_mixed() -> None:
    """Test classification with mixed RSSI and FTM columns."""
    df = pd.DataFrame({
        0: [-50.0, -45.0, -55.0],  # RSSI (negative)
        1: [-48.0, -52.0, -47.0],  # RSSI (negative)
        2: [150000.0, 160000.0, 155000.0],  # FTM (positive)
        3: [140000.0, 145000.0, 142000.0],  # FTM (positive)
    })
    rssi_idx, ftm_idx = _classify_feature_columns(df)
    assert rssi_idx == [0, 1]
    assert ftm_idx == [2, 3]


def test_classify_feature_columns_rssi_only_warns() -> None:
    """Test that RSSI-only files produce a warning."""
    df = pd.DataFrame({
        0: [-50.0, -45.0, -55.0],
        1: [-48.0, -52.0, -47.0],
    })
    with pytest.warns(UserWarning, match="No FTM features detected"):
        rssi_idx, ftm_idx = _classify_feature_columns(df, file_path=Path("test.csv"))
    assert rssi_idx == [0, 1]
    assert ftm_idx == []


def test_classify_feature_columns_ftm_only_warns() -> None:
    """Test that FTM-only files produce a warning."""
    df = pd.DataFrame({
        0: [150000.0, 160000.0, 155000.0],
        1: [140000.0, 145000.0, 142000.0],
    })
    with pytest.warns(UserWarning, match="No RSSI features detected"):
        rssi_idx, ftm_idx = _classify_feature_columns(df, file_path=Path("test.csv"))
    assert rssi_idx == []
    assert ftm_idx == [0, 1]


def test_classify_feature_columns_all_nan_raises() -> None:
    """Test that all-NaN columns raise an error."""
    df = pd.DataFrame({
        0: [np.nan, np.nan, np.nan],
        1: [np.nan, np.nan, np.nan],
    })
    with pytest.raises(ValueError, match="All feature columns have NaN medians"):
        _classify_feature_columns(df, file_path=Path("test.csv"))


def test_maybe_headerless_csv_empty_file_raises() -> None:
    """Test that empty files raise an error."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("")  # Empty file
        f.flush()
        with pytest.raises(ValueError, match="Empty file"):
            _maybe_headerless_csv(Path(f.name))


def test_maybe_headerless_csv_too_few_columns_raises() -> None:
    """Test that files with too few columns raise an error."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("1,2,3\n4,5,6\n")  # Only 3 columns
        f.flush()
        with pytest.raises(ValueError, match="expected >= 4 columns"):
            _maybe_headerless_csv(Path(f.name))
