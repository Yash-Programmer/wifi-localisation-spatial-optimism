from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import SchemaConfig


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if path.is_dir():
        # Try XuFeng format first (has database_*_train.csv files)
        xufeng_files = list(path.glob("database_*_train.csv"))
        if xufeng_files:
            return _load_xufeng_folder(path)
        # Also check one level deeper for nested structure
        for subdir in path.iterdir():
            if subdir.is_dir():
                nested_xufeng = list(subdir.glob("database_*_train.csv"))
                if nested_xufeng:
                    return _load_xufeng_folder(subdir)
        return _load_esp32c3_folder(path)

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".feather":
        return pd.read_feather(path)
    raise ValueError(f"Unsupported dataset format: {suffix}")


def _floor_dirs(path: Path) -> list[Path]:
    dirs = [p for p in path.iterdir() if p.is_dir()]
    # Handle a single nested root folder as in ESP32C3_WiFi_FTM_RSSI/ESP32C3_WiFi_FTM_RSSI.
    if len(dirs) == 1:
        nested = [p for p in dirs[0].iterdir() if p.is_dir()]
        if nested:
            return sorted(nested)
    return sorted(dirs)


def _maybe_headerless_csv(path: Path) -> pd.DataFrame:
    """Load headerless CSV with validation for file integrity."""
    if path.stat().st_size == 0:
        raise ValueError(f"Empty file: {path}")

    df = pd.read_csv(path, header=None)

    if df.empty:
        raise ValueError(f"No data rows in file: {path}")
    if df.shape[1] < 4:
        raise ValueError(f"Unexpected file schema in {path}: expected >= 4 columns, got {df.shape[1]}.")

    # Check for ragged rows (pandas fills with NaN)
    expected_cols = df.shape[1]
    nan_counts_per_row = df.isna().sum(axis=1)
    # If last columns are consistently NaN across many rows, likely ragged CSV
    if nan_counts_per_row.max() > expected_cols // 2:
        import warnings
        warnings.warn(
            f"File {path} may have inconsistent column counts (ragged CSV). "
            f"Max NaN count per row: {nan_counts_per_row.max()}",
            stacklevel=2,
        )

    return df


def _classify_feature_columns(
    raw_feature_df: pd.DataFrame,
    file_path: Path | None = None,
) -> tuple[list[int], list[int]]:
    """Classify feature columns as RSSI (median <= 0) or FTM (median > 0).

    Raises ValueError if classification produces ambiguous or suspicious results.
    """
    if raw_feature_df.empty or raw_feature_df.shape[1] == 0:
        return [], []

    medians = raw_feature_df.median(axis=0, numeric_only=True).to_numpy(dtype=float)

    # Handle NaN medians (columns with all missing values)
    valid_mask = ~np.isnan(medians)
    if not np.any(valid_mask):
        raise ValueError(
            f"All feature columns have NaN medians (no valid data). "
            f"File: {file_path}"
        )

    rssi_idx = [i for i, m in enumerate(medians) if not np.isnan(m) and float(m) <= 0.0]
    ftm_idx = [i for i, m in enumerate(medians) if not np.isnan(m) and float(m) > 0.0]

    # Validate classification results - reject ambiguous cases
    if not ftm_idx and not rssi_idx:
        raise ValueError(
            f"Feature classification failed: no valid RSSI or FTM columns detected. "
            f"Check data format or use explicit column configuration. File: {file_path}"
        )

    if not ftm_idx and rssi_idx:
        # All features appear to be RSSI (negative medians) - this is valid for RSSI-only files
        import warnings
        warnings.warn(
            f"No FTM features detected (all medians <= 0). File appears RSSI-only: {file_path}",
            stacklevel=2,
        )

    if not rssi_idx and ftm_idx:
        # All features appear to be FTM (positive medians) - this is valid for FTM-only files
        import warnings
        warnings.warn(
            f"No RSSI features detected (all medians > 0). File appears FTM-only: {file_path}",
            stacklevel=2,
        )

    return rssi_idx, ftm_idx


def _rename_esp32c3_columns(df: pd.DataFrame, file_path: Path | None = None) -> pd.DataFrame:
    out = pd.DataFrame()
    out["relative_time_s"] = df.iloc[:, 0].astype(float)
    out["x"] = df.iloc[:, 1].astype(float)
    out["y"] = df.iloc[:, 2].astype(float)

    raw_features = df.iloc[:, 3:].copy()
    rssi_idx, ftm_idx = _classify_feature_columns(raw_features, file_path=file_path)

    for feature_i, raw_i in enumerate(ftm_idx, start=1):
        out[f"ftm_ap_{feature_i}"] = raw_features.iloc[:, raw_i].astype(float)

    for feature_i, raw_i in enumerate(rssi_idx, start=1):
        out[f"rssi_ap_{feature_i}"] = raw_features.iloc[:, raw_i].astype(float)

    # Guard against impossible positive RSSI values from malformed files.
    rssi_cols = [c for c in out.columns if c.startswith("rssi_ap_")]
    for col in rssi_cols:
        out.loc[out[col] > 0, col] = np.nan

    return out


def _validate_schema_consistency(frames: list[pd.DataFrame], floor_names: list[str]) -> None:
    """Validate that all floor DataFrames have consistent feature schemas."""
    if len(frames) < 2:
        return

    # Get feature columns (exclude metadata columns)
    metadata_cols = {"relative_time_s", "x", "y", "floor", "dataset_split", "sample_id"}

    def get_feature_cols(df: pd.DataFrame) -> set[str]:
        return set(c for c in df.columns if c not in metadata_cols)

    reference_features = get_feature_cols(frames[0])
    reference_floor = floor_names[0]

    schema_mismatches: list[str] = []
    for i, (frame, floor_name) in enumerate(zip(frames[1:], floor_names[1:], strict=True)):
        current_features = get_feature_cols(frame)

        # Check for missing or extra columns
        missing = reference_features - current_features
        extra = current_features - reference_features

        if missing or extra:
            msg_parts = [f"Floor '{floor_name}' schema differs from '{reference_floor}':"]
            if missing:
                msg_parts.append(f"  missing columns: {sorted(missing)}")
            if extra:
                msg_parts.append(f"  extra columns: {sorted(extra)}")
            schema_mismatches.append("\n".join(msg_parts))

    if schema_mismatches:
        import warnings
        warnings.warn(
            "Cross-floor schema inconsistency detected:\n" + "\n".join(schema_mismatches) +
            "\nThis may cause issues during feature extraction. "
            "Consider using explicit_rssi_cols and explicit_ftm_cols in config.",
            stacklevel=3,
        )


def _load_xufeng_environment(
    train_path: Path,
    test_path: Path,
    env_name: str,
) -> pd.DataFrame:
    """Load a single XuFeng environment (corridor/lecture_theatre/office).

    Reads train+test CSVs, replaces sentinel values with NaN, and renames
    columns to match the pipeline schema (ftm_ap_N, rssi_ap_N).
    """
    frames = []
    for csv_path, split in [(train_path, "train"), (test_path, "test")]:
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        df["dataset_split"] = split
        frames.append(df)

    if not frames:
        raise ValueError(f"No CSV files found for XuFeng environment: {env_name}")

    raw = pd.concat(frames, ignore_index=True)

    # Detect RTT and RSS columns from header
    rtt_cols = [c for c in raw.columns if "RTT" in c]
    rss_cols = [c for c in raw.columns if "RSS" in c]

    # Replace sentinel values with NaN
    for col in rtt_cols:
        raw.loc[raw[col] >= 99999, col] = np.nan
    for col in rss_cols:
        raw.loc[raw[col] <= -199, col] = np.nan

    # Rename to pipeline schema
    out = pd.DataFrame()
    out["x"] = raw["X"].astype(float)
    out["y"] = raw["Y"].astype(float)

    for i, col in enumerate(sorted(rtt_cols), start=1):
        out[f"ftm_ap_{i}"] = raw[col].astype(float)
    for i, col in enumerate(sorted(rss_cols), start=1):
        out[f"rssi_ap_{i}"] = raw[col].astype(float)

    out["floor"] = env_name
    out["dataset_split"] = raw["dataset_split"]
    out["sample_id"] = np.arange(len(out), dtype=int)
    out["relative_time_s"] = np.arange(len(out), dtype=float)

    return out


def _load_xufeng_folder(path: Path) -> pd.DataFrame:
    """Load all XuFeng environments found in a directory.

    Detects database_*_train.csv / database_*_test.csv pairs and loads each
    as a separate environment (floor).
    """
    train_files = sorted(path.glob("database_*_train.csv"))
    if not train_files:
        raise ValueError(f"No database_*_train.csv files found in: {path}")

    frames: list[pd.DataFrame] = []
    sample_offset = 0

    for train_path in train_files:
        # Extract environment name: database_corridor_train.csv -> corridor
        stem = train_path.stem  # database_corridor_train
        env_name = stem.replace("database_", "").replace("_train", "")
        test_path = train_path.parent / train_path.name.replace("_train", "_test")

        env_df = _load_xufeng_environment(train_path, test_path, env_name)
        env_df["sample_id"] = env_df["sample_id"] + sample_offset
        sample_offset += len(env_df)
        frames.append(env_df)

    df = pd.concat(frames, ignore_index=True, sort=False)
    return df


def _load_esp32c3_folder(path: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    floor_names: list[str] = []
    sample_counter = 0

    for floor_dir in _floor_dirs(path):
        for split_name in ("TRAIN_DATASET.csv", "TEST_DATASET.csv"):
            file_path = floor_dir / split_name
            if not file_path.exists():
                continue

            raw_df = _maybe_headerless_csv(file_path)
            parsed = _rename_esp32c3_columns(raw_df, file_path=file_path)
            parsed["floor"] = floor_dir.name
            parsed["dataset_split"] = split_name.replace("_DATASET.csv", "").lower()

            count = len(parsed)
            parsed["sample_id"] = np.arange(sample_counter, sample_counter + count, dtype=int)
            sample_counter += count
            frames.append(parsed)
            floor_names.append(f"{floor_dir.name}/{split_name}")

    if not frames:
        raise ValueError(
            f"No TRAIN_DATASET.csv or TEST_DATASET.csv files found under directory: {path}"
        )

    # Validate cross-floor schema consistency before concat
    _validate_schema_consistency(frames, floor_names)

    df = pd.concat(frames, axis=0, ignore_index=True, sort=False)
    return df


def _infer_by_prefix(columns: list[str], prefixes: list[str]) -> list[str]:
    prefixes_lower = [p.lower() for p in prefixes]
    out = [c for c in columns if any(c.lower().startswith(p) for p in prefixes_lower)]
    return sorted(out)


def infer_feature_columns(
    df: pd.DataFrame,
    schema: SchemaConfig,
    require_rssi: bool = True,
    require_ftm: bool = True,
) -> tuple[list[str], list[str]]:
    columns = [str(c) for c in df.columns]

    rssi_cols = schema.explicit_rssi_cols or _infer_by_prefix(columns, schema.rssi_prefixes)
    ftm_cols = schema.explicit_ftm_cols or _infer_by_prefix(columns, schema.ftm_prefixes)

    if require_rssi and not rssi_cols:
        raise ValueError(
            "No RSSI feature columns were found. "
            "Update schema.explicit_rssi_cols or schema.rssi_prefixes in config."
        )
    if require_ftm and not ftm_cols:
        raise ValueError(
            "No FTM feature columns were found. "
            "Update schema.explicit_ftm_cols or schema.ftm_prefixes in config."
        )

    return rssi_cols, ftm_cols


def validate_required_columns(df: pd.DataFrame, schema: SchemaConfig) -> None:
    required = [schema.id_col, schema.timestamp_col, schema.floor_col, schema.x_col, schema.y_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def profile_dataset(
    df: pd.DataFrame,
    schema: SchemaConfig,
    rssi_cols: list[str],
    ftm_cols: list[str],
) -> pd.DataFrame:
    floor_col = schema.floor_col
    x_col = schema.x_col
    y_col = schema.y_col

    records: list[dict[str, float | int | str]] = []
    for floor_value, floor_df in df.groupby(floor_col):
        x_range = float(floor_df[x_col].max() - floor_df[x_col].min())
        y_range = float(floor_df[y_col].max() - floor_df[y_col].min())
        area = max(x_range * y_range, 1e-9)
        density = float(len(floor_df) / area)

        rssi_present = int((floor_df[rssi_cols].notna().sum(axis=0) > 0).sum())
        ftm_present = int((floor_df[ftm_cols].notna().sum(axis=0) > 0).sum())

        records.append(
            {
                "floor": str(floor_value),
                "samples": int(len(floor_df)),
                "area_m2_approx": area,
                "density_pts_per_m2": density,
                "rssi_aps_detected": rssi_present,
                "ftm_aps_detected": ftm_present,
            }
        )

    return pd.DataFrame.from_records(records)


def verify_colocation(df: pd.DataFrame, schema: SchemaConfig, rssi_cols: list[str], ftm_cols: list[str]) -> pd.DataFrame:
    rssi_available = df[rssi_cols].notna().any(axis=1)
    ftm_available = df[ftm_cols].notna().any(axis=1)

    summary = pd.DataFrame(
        [
            {
                "samples_total": int(len(df)),
                "samples_with_rssi": int(rssi_available.sum()),
                "samples_with_ftm": int(ftm_available.sum()),
                "samples_with_both": int((rssi_available & ftm_available).sum()),
                "samples_rssi_only": int((rssi_available & ~ftm_available).sum()),
                "samples_ftm_only": int((ftm_available & ~rssi_available).sum()),
            }
        ]
    )
    return summary
