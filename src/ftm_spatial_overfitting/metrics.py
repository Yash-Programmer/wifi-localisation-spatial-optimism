from __future__ import annotations

import numpy as np


def euclidean_errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape}, y_pred {y_pred.shape}")
    if y_true.ndim != 2 or y_true.shape[1] != 2:
        raise ValueError("Targets must be 2D coordinates with shape (n_samples, 2).")
    return np.linalg.norm(y_true - y_pred, axis=1)


def mean_absolute_position_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(euclidean_errors(y_true, y_pred)))


def median_absolute_position_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.median(euclidean_errors(y_true, y_pred)))


def p90_position_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.percentile(euclidean_errors(y_true, y_pred), 90))
