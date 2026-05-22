from __future__ import annotations

import numpy as np
import pandas as pd

from ftm_spatial_overfitting.metrics import (
    euclidean_errors,
    mean_absolute_position_error,
    median_absolute_position_error,
    p90_position_error,
)
from ftm_spatial_overfitting.statistics import (
    build_degradation_table,
    compare_degradation_rssi_vs_ftm,
    compare_random_vs_spatial,
    summarize_fold_metrics,
)


def test_metric_values_are_consistent() -> None:
    y_true = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=float)
    y_pred = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 4.0]], dtype=float)

    errs = euclidean_errors(y_true, y_pred)
    assert np.allclose(errs, np.array([1.0, 1.0, 2.0]))
    assert np.isclose(mean_absolute_position_error(y_true, y_pred), 4.0 / 3.0)
    assert np.isclose(median_absolute_position_error(y_true, y_pred), 1.0)
    assert np.isclose(p90_position_error(y_true, y_pred), np.percentile(errs, 90))


def test_statistics_tables_roundtrip() -> None:
    fold_df = pd.DataFrame(
        {
            "grid_size_m": [2.0, 2.0, 2.0, 2.0],
            "split_scheme": ["random", "random", "spatial", "spatial"],
            "model_name": ["knn", "knn", "knn", "knn"],
            "modality": ["rssi", "rssi", "rssi", "rssi"],
            "mae_m": [1.0, 1.2, 1.8, 2.0],
            "median_ae_m": [0.9, 1.0, 1.6, 1.7],
            "p90_ae_m": [1.4, 1.5, 2.4, 2.5],
        }
    )

    summary = summarize_fold_metrics(fold_df, bootstrap_iterations=200, random_state=42)
    assert not summary.empty

    degradation = build_degradation_table(summary)
    assert not degradation.empty
    assert degradation["relative_degradation_pct"].iloc[0] > 0

    stats_df = compare_random_vs_spatial(fold_df)
    assert not stats_df.empty


def test_bootstrap_pvalue_is_valid() -> None:
    """Test that p-value calculation produces valid results in [0, 1]."""
    # Create fold data with clear difference between RSSI and FTM degradation
    fold_df = pd.DataFrame(
        {
            "grid_size_m": [2.0] * 8,
            "split_scheme": ["random", "random", "spatial", "spatial"] * 2,
            "model_name": ["knn"] * 8,
            "modality": ["rssi", "rssi", "rssi", "rssi", "ftm", "ftm", "ftm", "ftm"],
            "mae_m": [1.0, 1.1, 2.0, 2.2, 1.0, 1.1, 1.2, 1.3],  # RSSI degrades more
        }
    )

    result = compare_degradation_rssi_vs_ftm(
        fold_df, bootstrap_iterations=500, random_state=42
    )

    assert not result.empty
    assert "p_bootstrap_two_sided" in result.columns

    p_value = result["p_bootstrap_two_sided"].iloc[0]
    # P-value must be in valid range [0, 1]
    assert 0.0 <= p_value <= 1.0, f"Invalid p-value: {p_value}"

    # With clear RSSI > FTM degradation, expect low p-value (significant)
    assert p_value < 0.5, f"Expected significant p-value, got {p_value}"


def test_bootstrap_pvalue_no_difference() -> None:
    """Test that p-value is high when there's no real difference."""
    # Create fold data with identical degradation patterns
    fold_df = pd.DataFrame(
        {
            "grid_size_m": [2.0] * 8,
            "split_scheme": ["random", "random", "spatial", "spatial"] * 2,
            "model_name": ["knn"] * 8,
            "modality": ["rssi", "rssi", "rssi", "rssi", "ftm", "ftm", "ftm", "ftm"],
            "mae_m": [1.0, 1.1, 1.5, 1.6, 1.0, 1.1, 1.5, 1.6],  # Same pattern
        }
    )

    result = compare_degradation_rssi_vs_ftm(
        fold_df, bootstrap_iterations=500, random_state=42
    )

    p_value = result["p_bootstrap_two_sided"].iloc[0]
    # P-value must be in valid range
    assert 0.0 <= p_value <= 1.0
    # With no difference, expect high p-value (not significant)
    assert p_value > 0.3, f"Expected non-significant p-value, got {p_value}"
