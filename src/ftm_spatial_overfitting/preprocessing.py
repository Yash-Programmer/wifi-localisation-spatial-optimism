from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .config import PreprocessingConfig, SchemaConfig

SPEED_OF_LIGHT_M_PER_NS = 0.299792458


def _rtt_to_distance_factor(rtt_unit: str) -> float:
    unit = rtt_unit.lower()
    if unit == "ns":
        return SPEED_OF_LIGHT_M_PER_NS / 2.0
    if unit == "ps":
        return (SPEED_OF_LIGHT_M_PER_NS / 1000.0) / 2.0
    if unit == "us":
        return (SPEED_OF_LIGHT_M_PER_NS * 1000.0) / 2.0
    if unit == "mm":
        return 0.001
    raise ValueError(f"Unsupported RTT unit: {rtt_unit}. Use one of ns, ps, us, mm.")


@dataclass
class PreprocessArtifacts:
    dataframe: pd.DataFrame
    anomaly_report: pd.DataFrame


def preprocess_raw_dataframe(
    df: pd.DataFrame,
    schema: SchemaConfig,
    cfg: PreprocessingConfig,
    rssi_cols: list[str],
    ftm_cols: list[str],
) -> PreprocessArtifacts:
    out = df.copy()

    out[schema.x_col] = out[schema.x_col].astype(float) * cfg.coordinate_scale_m_per_unit
    out[schema.y_col] = out[schema.y_col].astype(float) * cfg.coordinate_scale_m_per_unit

    out[rssi_cols] = out[rssi_cols].astype(float)
    # Preserve raw modality presence before filling RSSI noise floor.
    if rssi_cols:
        out["has_rssi_raw"] = out[rssi_cols].notna().any(axis=1)
    else:
        out["has_rssi_raw"] = False

    factor = _rtt_to_distance_factor(schema.rtt_unit)
    out[ftm_cols] = out[ftm_cols].astype(float) * factor

    anomaly_records: list[dict[str, str | float]] = []
    for col in ftm_cols:
        values = out[col].to_numpy(dtype=float)
        invalid_mask = (
            np.isnan(values)
            | (values < cfg.min_valid_ftm_distance_m)
            | (values > cfg.max_valid_ftm_distance_m)
        )

        anomaly_rate = float(np.mean(invalid_mask))
        anomaly_records.append(
            {
                "feature": col,
                "anomaly_rate": anomaly_rate,
                "anomaly_count": float(np.sum(invalid_mask)),
            }
        )
        out.loc[invalid_mask, col] = np.nan

    if ftm_cols:
        out["has_ftm_clean"] = out[ftm_cols].notna().any(axis=1)
    else:
        out["has_ftm_clean"] = False

    # Fill RSSI values only after modality-presence flags are derived.
    out[rssi_cols] = out[rssi_cols].fillna(cfg.rssi_noise_floor_dbm)

    return PreprocessArtifacts(
        dataframe=out,
        anomaly_report=pd.DataFrame.from_records(anomaly_records),
    )


class FoldFeatureProcessor:
    """Fold-local feature handler to prevent preprocessing leakage.

    This class only uses training data statistics to impute missing FTM values.
    """

    def __init__(
        self,
        schema: SchemaConfig,
        cfg: PreprocessingConfig,
        rssi_cols: list[str],
        ftm_cols: list[str],
    ) -> None:
        self.schema = schema
        self.cfg = cfg
        self.rssi_cols = rssi_cols
        self.ftm_cols = ftm_cols
        self.ftm_global_medians: dict[str, float] = {}
        self._train_xy: np.ndarray | None = None
        self._train_ftm: np.ndarray | None = None
        self._nn: NearestNeighbors | None = None

    def fit(self, train_df: pd.DataFrame) -> "FoldFeatureProcessor":
        self.ftm_global_medians = {}
        fallback = (self.cfg.min_valid_ftm_distance_m + self.cfg.max_valid_ftm_distance_m) / 2.0
        for col in self.ftm_cols:
            values = train_df[col].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                self.ftm_global_medians[col] = float(fallback)
            else:
                self.ftm_global_medians[col] = float(np.median(finite))

        if self.cfg.enable_spatial_ftm_imputation:
            xy = train_df[[self.schema.x_col, self.schema.y_col]].to_numpy(dtype=float)
            self._train_xy = xy
            self._train_ftm = train_df[self.ftm_cols].to_numpy(dtype=float)
            self._nn = NearestNeighbors(radius=self.cfg.ftm_spatial_radius_m, metric="euclidean")
            self._nn.fit(xy)

        return self

    def _impute_ftm_with_neighbors(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._nn is None or self._train_ftm is None:
            return self._impute_ftm_with_global_median(df)

        out = df.copy()
        query_xy = out[[self.schema.x_col, self.schema.y_col]].to_numpy(dtype=float)
        neighbor_indices = self._nn.radius_neighbors(query_xy, return_distance=False)

        for col_idx, col_name in enumerate(self.ftm_cols):
            col_values = out[col_name].to_numpy(dtype=float)
            missing_mask = np.isnan(col_values)
            if not np.any(missing_mask):
                continue

            global_median = self.ftm_global_medians[col_name]

            for i in np.where(missing_mask)[0]:
                idx = neighbor_indices[i]
                if len(idx) == 0:
                    col_values[i] = global_median
                    continue

                neighbor_vals = self._train_ftm[idx, col_idx]
                valid_neighbor_vals = neighbor_vals[~np.isnan(neighbor_vals)]
                if len(valid_neighbor_vals) == 0:
                    col_values[i] = global_median
                else:
                    col_values[i] = float(np.median(valid_neighbor_vals))

            out[col_name] = col_values

        return out

    def _impute_ftm_with_global_median(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col_name in self.ftm_cols:
            out[col_name] = out[col_name].fillna(self.ftm_global_medians[col_name])
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.rssi_cols] = out[self.rssi_cols].fillna(self.cfg.rssi_noise_floor_dbm)

        if self.cfg.enable_spatial_ftm_imputation:
            out = self._impute_ftm_with_neighbors(out)
        else:
            out = self._impute_ftm_with_global_median(out)

        return out


def build_modality_feature_sets(rssi_cols: list[str], ftm_cols: list[str]) -> dict[str, list[str]]:
    return {
        "rssi": list(rssi_cols),
        "ftm": list(ftm_cols),
        "hybrid": list(rssi_cols) + list(ftm_cols),
    }
