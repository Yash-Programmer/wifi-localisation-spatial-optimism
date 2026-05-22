from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ensure_output_dirs, load_config
from .data_loading import (
    infer_feature_columns,
    load_dataset,
    profile_dataset,
    validate_required_columns,
    verify_colocation,
)
from .evaluation import run_evaluation
from .figures import (
    plot_cdf_comparison,
    plot_degradation_bars,
    plot_distance_to_train_binned,
    plot_distance_to_train_curve,
    plot_error_distribution,
    plot_feature_importance_shift,
    plot_hybrid_feature_ablation,
    plot_spatial_blocks,
    plot_spatial_error_heatmap,
)
from .logging_utils import get_logger
from .models import build_model_specs
from .preprocessing import build_modality_feature_sets, preprocess_raw_dataframe
from .spatial_blocking import (
    assign_position_ids,
    assign_spatial_blocks,
    generate_random_splits,
    generate_spatial_splits,
    subsample_by_position,
)
from .statistics import (
    analyze_error_distance_slope,
    build_degradation_table,
    compare_degradation_rssi_vs_ftm,
    compare_random_vs_spatial,
    compute_cdf_thresholds,
    compute_importance_stability,
    compute_position_level_metrics,
    summarize_fold_metrics,
)


def _rtt_factor(rtt_unit: str) -> float:
    speed_of_light_m_per_ns = 0.299792458
    unit = rtt_unit.lower()
    if unit == "ns":
        return speed_of_light_m_per_ns / 2.0
    if unit == "ps":
        return (speed_of_light_m_per_ns / 1000.0) / 2.0
    if unit == "us":
        return (speed_of_light_m_per_ns * 1000.0) / 2.0
    if unit == "mm":
        return 0.001
    raise ValueError(f"Unsupported rtt_unit: {rtt_unit}")


def _save_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def _build_dataset_deep_analysis(
    raw_df: pd.DataFrame,
    rssi_cols: list[str],
    ftm_cols: list[str],
    floor_col: str,
    rtt_unit: str,
) -> pd.DataFrame:
    factor = _rtt_factor(rtt_unit)

    rows: list[dict[str, object]] = []
    for floor, floor_df in raw_df.groupby(floor_col, sort=False):
        rssi_values = floor_df[rssi_cols].to_numpy(dtype=float).ravel() if rssi_cols else np.array([])
        ftm_values_raw = floor_df[ftm_cols].to_numpy(dtype=float).ravel() if ftm_cols else np.array([])

        rssi_values = rssi_values[~np.isnan(rssi_values)] if rssi_values.size else np.array([])
        ftm_values_raw = ftm_values_raw[~np.isnan(ftm_values_raw)] if ftm_values_raw.size else np.array([])

        ftm_distance = ftm_values_raw * factor if ftm_values_raw.size else np.array([])

        rows.append(
            {
                "floor": str(floor),
                "samples": int(len(floor_df)),
                "rssi_features": int(len(rssi_cols)),
                "ftm_features": int(len(ftm_cols)),
                "rssi_min_dbm": float(np.min(rssi_values)) if rssi_values.size else np.nan,
                "rssi_max_dbm": float(np.max(rssi_values)) if rssi_values.size else np.nan,
                "ftm_raw_min": float(np.min(ftm_values_raw)) if ftm_values_raw.size else np.nan,
                "ftm_raw_max": float(np.max(ftm_values_raw)) if ftm_values_raw.size else np.nan,
                "ftm_dist_median_m": float(np.median(ftm_distance)) if ftm_distance.size else np.nan,
                "ftm_dist_p90_m": float(np.percentile(ftm_distance, 90)) if ftm_distance.size else np.nan,
            }
        )

    return pd.DataFrame.from_records(rows)


def run_pipeline(config_path: str | Path) -> dict[str, str]:
    cfg = load_config(config_path)
    ensure_output_dirs(cfg)
    logger = get_logger("ftm_spatial_overfitting.pipeline")

    logger.info("Loading dataset from %s", cfg.paths.raw_data_path)
    raw_df = load_dataset(cfg.paths.raw_data_path)

    if cfg.preprocessing.floor_exclusions:
        pre = len(raw_df)
        raw_df = raw_df[~raw_df[cfg.schema.floor_col].isin(cfg.preprocessing.floor_exclusions)].copy()
        logger.info(
            "Excluded floors %s: %d -> %d rows",
            cfg.preprocessing.floor_exclusions,
            pre,
            len(raw_df),
        )

    validate_required_columns(raw_df, cfg.schema)
    required_modalities = set(cfg.experiment.modalities)
    rssi_cols, ftm_cols = infer_feature_columns(
        raw_df,
        cfg.schema,
        require_rssi=("rssi" in required_modalities or "hybrid" in required_modalities),
        require_ftm=("ftm" in required_modalities or "hybrid" in required_modalities),
    )
    modality_features = build_modality_feature_sets(rssi_cols, ftm_cols)

    dataset_profile = profile_dataset(raw_df, cfg.schema, rssi_cols, ftm_cols)
    colocation = verify_colocation(raw_df, cfg.schema, rssi_cols, ftm_cols)
    deep_analysis = _build_dataset_deep_analysis(
        raw_df=raw_df,
        rssi_cols=rssi_cols,
        ftm_cols=ftm_cols,
        floor_col=cfg.schema.floor_col,
        rtt_unit=cfg.schema.rtt_unit,
    )

    _save_dataframe(dataset_profile, cfg.paths.tables_dir / "table1_dataset_summary.csv")
    _save_dataframe(colocation, cfg.paths.results_dir / "colocation_summary.csv")
    _save_dataframe(deep_analysis, cfg.paths.results_dir / "dataset_deep_analysis.csv")

    preprocess_artifacts = preprocess_raw_dataframe(
        df=raw_df,
        schema=cfg.schema,
        cfg=cfg.preprocessing,
        rssi_cols=rssi_cols,
        ftm_cols=ftm_cols,
    )
    processed_df = preprocess_artifacts.dataframe
    _save_dataframe(preprocess_artifacts.anomaly_report, cfg.paths.results_dir / "ftm_anomaly_report.csv")

    # Assign position IDs for group-aware random CV
    processed_df = assign_position_ids(processed_df, cfg.schema)
    n_positions = processed_df["position_id"].nunique()
    logger.info("Unique positions: %d", n_positions)

    # Subsample to control dataset size (0 = use all data)
    if cfg.preprocessing.subsample_per_position > 0:
        pre_count = len(processed_df)
        processed_df = subsample_by_position(
            processed_df,
            n_per_position=cfg.preprocessing.subsample_per_position,
            random_state=cfg.random_cv.random_state,
        )
        logger.info(
            "Subsampled from %d to %d rows (%d per position)",
            pre_count,
            len(processed_df),
            cfg.preprocessing.subsample_per_position,
        )

    _save_dataframe(processed_df, cfg.paths.processed_dir / "processed_dataset.parquet")

    model_specs = build_model_specs(cfg.models.include_models, cfg.models.random_state)

    all_fold_metrics: list[pd.DataFrame] = []
    all_predictions: list[pd.DataFrame] = []
    all_importances: list[pd.DataFrame] = []
    all_best_params: list[pd.DataFrame] = []

    first_grid_df: pd.DataFrame | None = None

    for grid_size_m in cfg.spatial_cv.grid_sizes_m:
        logger.info("Running grid size %.2fm", grid_size_m)
        grid_df = assign_spatial_blocks(
            processed_df,
            schema=cfg.schema,
            grid_size_m=grid_size_m,
            min_samples_per_block=cfg.spatial_cv.min_samples_per_block,
        )

        if first_grid_df is None:
            first_grid_df = grid_df

        spatial_splits = generate_spatial_splits(
            grid_df,
            schema=cfg.schema,
            use_buffer=cfg.spatial_cv.use_buffer,
            buffer_radius_m=cfg.spatial_cv.buffer_radius_m,
        )

        if cfg.random_cv.match_spatial_fold_count:
            random_n_splits = len(spatial_splits)
        else:
            random_n_splits = cfg.random_cv.fallback_n_splits

        random_splits = generate_random_splits(
            grid_df,
            floor_col=cfg.schema.floor_col,
            n_splits=random_n_splits,
            n_repeats=cfg.random_cv.n_repeats,
            random_state=cfg.random_cv.random_state,
            group_by_position=cfg.random_cv.group_by_position,
        )

        spatial_eval = run_evaluation(
            df_with_blocks=grid_df,
            splits=spatial_splits,
            split_scheme="spatial",
            grid_size_m=grid_size_m,
            model_specs=model_specs,
            modality_features=modality_features,
            cfg=cfg,
        )

        random_eval = run_evaluation(
            df_with_blocks=grid_df,
            splits=random_splits,
            split_scheme="random",
            grid_size_m=grid_size_m,
            model_specs=model_specs,
            modality_features=modality_features,
            cfg=cfg,
        )

        all_fold_metrics.extend([spatial_eval.fold_metrics, random_eval.fold_metrics])
        all_predictions.extend([spatial_eval.predictions, random_eval.predictions])
        all_importances.extend([spatial_eval.feature_importances, random_eval.feature_importances])
        all_best_params.extend([spatial_eval.best_params, random_eval.best_params])

    fold_metrics = pd.concat(all_fold_metrics, ignore_index=True) if all_fold_metrics else pd.DataFrame()
    predictions = pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()
    feature_importances = (
        pd.concat(all_importances, ignore_index=True) if all_importances else pd.DataFrame()
    )
    best_params = pd.concat(all_best_params, ignore_index=True) if all_best_params else pd.DataFrame()

    if fold_metrics.empty:
        raise RuntimeError(
            "No fold metrics were produced. Check grid size/min block settings, modality availability, "
            "and model fit failures in best_params.csv."
        )

    summary = summarize_fold_metrics(
        fold_df=fold_metrics,
        bootstrap_iterations=cfg.statistics.bootstrap_iterations,
        random_state=cfg.statistics.random_state,
    )
    degradation = build_degradation_table(summary)
    stats_random_spatial = compare_random_vs_spatial(fold_metrics)
    stats_delta = compare_degradation_rssi_vs_ftm(
        fold_df=fold_metrics,
        bootstrap_iterations=cfg.statistics.bootstrap_iterations,
        random_state=cfg.statistics.random_state,
    )

    _save_dataframe(fold_metrics, cfg.paths.results_dir / "fold_metrics.csv")
    _save_dataframe(predictions, cfg.paths.results_dir / "predictions.parquet")
    _save_dataframe(feature_importances, cfg.paths.results_dir / "feature_importances.csv")
    _save_dataframe(best_params, cfg.paths.results_dir / "best_params.csv")

    # New analyses
    cdf_thresholds = compute_cdf_thresholds(predictions)
    error_distance_slopes = analyze_error_distance_slope(predictions)
    importance_stability = compute_importance_stability(feature_importances)
    position_metrics = compute_position_level_metrics(predictions)

    _save_dataframe(summary, cfg.paths.tables_dir / "table2_main_results.csv")
    _save_dataframe(degradation, cfg.paths.tables_dir / "table3_grid_sensitivity.csv")
    _save_dataframe(stats_random_spatial, cfg.paths.results_dir / "stats_random_vs_spatial.csv")
    _save_dataframe(stats_delta, cfg.paths.results_dir / "stats_degradation_rssi_vs_ftm.csv")
    _save_dataframe(cdf_thresholds, cfg.paths.results_dir / "cdf_thresholds.csv")
    _save_dataframe(error_distance_slopes, cfg.paths.results_dir / "error_distance_slopes.csv")
    _save_dataframe(importance_stability, cfg.paths.results_dir / "importance_stability.csv")
    _save_dataframe(position_metrics, cfg.paths.results_dir / "position_level_metrics.csv")

    if first_grid_df is not None:
        plot_spatial_blocks(
            first_grid_df,
            x_col=cfg.schema.x_col,
            y_col=cfg.schema.y_col,
            out_path=cfg.paths.figures_dir / "figure1_spatial_blocks.png",
        )
    plot_error_distribution(predictions, cfg.paths.figures_dir / "figure2_error_distribution.png")
    plot_distance_to_train_curve(predictions, cfg.paths.figures_dir / "figure3_distance_vs_error.png")
    plot_distance_to_train_binned(predictions, cfg.paths.figures_dir / "figure3b_distance_vs_error_binned.png")
    plot_feature_importance_shift(
        feature_importances,
        cfg.paths.figures_dir / "figure4_feature_importance_shift.png",
    )
    plot_degradation_bars(degradation, cfg.paths.figures_dir / "figure5_degradation_bar.png")
    plot_cdf_comparison(predictions, cfg.paths.figures_dir / "figure6_cdf_comparison.png")
    plot_spatial_error_heatmap(
        predictions,
        x_col=cfg.schema.x_col,
        y_col=cfg.schema.y_col,
        out_path=cfg.paths.figures_dir / "figure7_spatial_error_heatmap.png",
    )
    if cfg.experiment.hybrid_feature_ablation:
        plot_hybrid_feature_ablation(
            fold_metrics,
            cfg.paths.figures_dir / "figure8_hybrid_feature_ablation.png",
        )

    metadata = {
        "config_path": str(Path(config_path).resolve()),
        "raw_data_path": str(cfg.paths.raw_data_path),
        "excluded_floors": cfg.preprocessing.floor_exclusions or [],
        "rows_loaded": int(len(raw_df)),
        "rows_after_block_filtering_note": "Filtering is grid-size dependent; see fold_metrics n_train/n_test",
        "rssi_feature_count": len(rssi_cols),
        "ftm_feature_count": len(ftm_cols),
        "modalities": cfg.experiment.modalities,
        "models": list(model_specs.keys()),
    }
    with (cfg.paths.results_dir / "run_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Pipeline complete. Results written to: %s", cfg.paths.results_dir)
    return {
        "results_dir": str(cfg.paths.results_dir),
        "figures_dir": str(cfg.paths.figures_dir),
        "tables_dir": str(cfg.paths.tables_dir),
    }
