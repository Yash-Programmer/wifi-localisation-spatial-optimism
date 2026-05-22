from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import NearestNeighbors

from .config import ModelsConfig, PipelineConfig, SchemaConfig
from .metrics import (
    euclidean_errors,
    mean_absolute_position_error,
    median_absolute_position_error,
    p90_position_error,
)
from .models import ModelSpec
from .preprocessing import FoldFeatureProcessor
from .spatial_blocking import SplitIndices


@dataclass
class EvaluationArtifacts:
    fold_metrics: pd.DataFrame
    predictions: pd.DataFrame
    feature_importances: pd.DataFrame
    best_params: pd.DataFrame


def _modality_row_mask(
    df: pd.DataFrame,
    modality: str,
    modality_features: dict[str, list[str]],
) -> pd.Series:
    has_rssi_col = "has_rssi_raw" in df.columns
    has_ftm_col = "has_ftm_clean" in df.columns

    if modality == "hybrid":
        if has_rssi_col and has_ftm_col:
            return df["has_rssi_raw"].astype(bool) & df["has_ftm_clean"].astype(bool)
        rssi_cols = modality_features.get("rssi", [])
        ftm_cols = modality_features.get("ftm", [])
        if not rssi_cols or not ftm_cols:
            return pd.Series(False, index=df.index)
        return df[rssi_cols].notna().any(axis=1) & df[ftm_cols].notna().any(axis=1)

    if modality == "rssi" and has_rssi_col:
        return df["has_rssi_raw"].astype(bool)
    if modality == "ftm" and has_ftm_col:
        return df["has_ftm_clean"].astype(bool)

    cols = modality_features.get(modality, [])
    if not cols:
        return pd.Series(False, index=df.index)
    return df[cols].notna().any(axis=1)


def _position_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(y_true - y_pred, axis=1)))


def _build_inner_cv(
    train_df: pd.DataFrame,
    split_scheme: str,
    schema: SchemaConfig,
    model_cfg: ModelsConfig,
) -> list[tuple[np.ndarray, np.ndarray]]:
    n_samples = len(train_df)
    if n_samples < 4:
        raise ValueError("Too few training samples for inner CV.")

    rel_idx = np.arange(n_samples)

    if split_scheme == "spatial" and "block_id" in train_df.columns:
        groups = train_df["block_id"].astype(str).to_numpy()
        n_groups = len(np.unique(groups))
        n_splits = min(model_cfg.inner_cv_splits, n_groups)
        if n_splits >= 2:
            splitter = GroupKFold(n_splits=n_splits)
            return list(splitter.split(rel_idx, groups=groups))

    labels = train_df[schema.floor_col].astype(str).to_numpy()
    _, counts = np.unique(labels, return_counts=True)
    min_count = int(np.min(counts)) if len(counts) else 0
    n_splits = min(model_cfg.inner_cv_splits, min_count)
    if n_splits >= 2:
        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=model_cfg.random_state,
        )
        return list(splitter.split(rel_idx, labels))

    fallback_splits = min(3, n_samples)
    if fallback_splits < 2:
        raise ValueError("Unable to create inner CV splits.")

    splitter = KFold(
        n_splits=fallback_splits,
        shuffle=True,
        random_state=model_cfg.random_state,
    )
    return list(splitter.split(rel_idx))


def _extract_feature_importances(estimator: object, feature_cols: list[str]) -> dict[str, float] | None:
    reg = estimator
    if hasattr(reg, "named_steps"):
        reg = reg.named_steps.get("regressor", reg)

    if hasattr(reg, "feature_importances_"):
        importances = np.asarray(reg.feature_importances_, dtype=float)
        return {feature_cols[i]: float(v) for i, v in enumerate(importances)}

    if hasattr(reg, "estimators_"):
        per_target = []
        for est in reg.estimators_:
            if hasattr(est, "feature_importances_"):
                per_target.append(np.asarray(est.feature_importances_, dtype=float))
        if per_target:
            avg = np.mean(np.vstack(per_target), axis=0)
            return {feature_cols[i]: float(v) for i, v in enumerate(avg)}

    return None


def _fit_and_predict(
    model_spec: ModelSpec,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    model_cfg: ModelsConfig,
    inner_cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
) -> tuple[object, np.ndarray, dict[str, object], float]:
    scorer = make_scorer(_position_mae, greater_is_better=False)
    search = RandomizedSearchCV(
        estimator=model_spec.estimator,
        param_distributions=model_spec.param_distributions,
        n_iter=model_cfg.n_iter_search,
        scoring=scorer,
        n_jobs=model_cfg.n_jobs,
        cv=list(inner_cv_splits),
        random_state=model_cfg.random_state,
        refit=True,
        error_score="raise",
        verbose=3,
    )

    start = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed_s = float(time.perf_counter() - start)
    y_pred = np.asarray(search.best_estimator_.predict(X_test), dtype=float)
    return search.best_estimator_, y_pred, dict(search.best_params_), elapsed_s


def run_evaluation(
    df_with_blocks: pd.DataFrame,
    splits: list[SplitIndices],
    split_scheme: str,
    grid_size_m: float,
    model_specs: dict[str, ModelSpec],
    modality_features: dict[str, list[str]],
    cfg: PipelineConfig,
) -> EvaluationArtifacts:
    fold_metric_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    importance_rows: list[dict[str, object]] = []
    best_param_rows: list[dict[str, object]] = []

    target_cols = cfg.experiment.target_cols
    if len(target_cols) != 2:
        raise ValueError("experiment.target_cols must contain exactly 2 target columns.")

    # Pre-filter: keep only splits where ALL requested modalities have enough data.
    # This ensures consistent fold counts across modalities for fair comparison.
    min_train, min_test = 10, 2
    viable_splits: list[SplitIndices] = []
    for split in splits:
        train_df_check = df_with_blocks.loc[split.train_idx]
        test_df_check = df_with_blocks.loc[split.test_idx]
        if len(train_df_check) == 0 or len(test_df_check) == 0:
            continue
        all_modalities_ok = True
        for modality in cfg.experiment.modalities:
            feature_cols = modality_features.get(modality, [])
            if not feature_cols:
                all_modalities_ok = False
                break
            train_mask = _modality_row_mask(train_df_check, modality, modality_features)
            test_mask = _modality_row_mask(test_df_check, modality, modality_features)
            if int(train_mask.sum()) < min_train or int(test_mask.sum()) < min_test:
                all_modalities_ok = False
                break
        if all_modalities_ok:
            viable_splits.append(split)

    _eval_logger = logging.getLogger("ftm_spatial_overfitting.evaluation")
    _eval_logger.info(
        "Fold pre-filter (%s, grid=%.1fm): %d/%d splits viable for all modalities %s",
        split_scheme, grid_size_m, len(viable_splits), len(splits), cfg.experiment.modalities,
    )

    for split in viable_splits:
        train_df = df_with_blocks.loc[split.train_idx].copy()
        test_df = df_with_blocks.loc[split.test_idx].copy()

        for modality in cfg.experiment.modalities:
            feature_cols = modality_features.get(modality, [])
            if not feature_cols:
                continue

            train_mask = _modality_row_mask(train_df, modality, modality_features)
            test_mask = _modality_row_mask(test_df, modality, modality_features)
            train_mod = train_df.loc[train_mask].copy()
            test_mod = test_df.loc[test_mask].copy()

            processor = FoldFeatureProcessor(
                schema=cfg.schema,
                cfg=cfg.preprocessing,
                rssi_cols=modality_features.get("rssi", []),
                ftm_cols=modality_features.get("ftm", []),
            ).fit(train_mod)

            train_proc = processor.transform(train_mod)
            test_proc = processor.transform(test_mod)

            inner_cv = _build_inner_cv(train_proc, split_scheme, cfg.schema, cfg.models)

            train_targets = train_proc[target_cols].to_numpy(dtype=float)
            test_targets = test_proc[target_cols].to_numpy(dtype=float)
            train_xy = train_proc[[cfg.schema.x_col, cfg.schema.y_col]].to_numpy(dtype=float)
            test_xy = test_proc[[cfg.schema.x_col, cfg.schema.y_col]].to_numpy(dtype=float)

            nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
            nn.fit(train_xy)
            nearest_dist_m = nn.kneighbors(test_xy, return_distance=True)[0][:, 0]

            missing_cols = [c for c in feature_cols if c not in train_proc.columns]
            if missing_cols:
                continue

            X_train = train_proc[feature_cols].to_numpy(dtype=float)
            X_test = test_proc[feature_cols].to_numpy(dtype=float)

            for model_name, model_spec in model_specs.items():
                try:
                    estimator, y_pred, best_params, fit_time_s = _fit_and_predict(
                        model_spec=model_spec,
                        X_train=X_train,
                        y_train=train_targets,
                        X_test=X_test,
                        model_cfg=cfg.models,
                        inner_cv_splits=inner_cv,
                    )
                except Exception as exc:
                    best_param_rows.append(
                        {
                            "grid_size_m": float(grid_size_m),
                            "split_scheme": split_scheme,
                            "split_id": split.split_id,
                            "model_name": model_name,
                            "modality": modality,
                            "fit_status": "failed",
                            "error": str(exc),
                        }
                    )
                    continue

                errors = euclidean_errors(test_targets, y_pred)
                fold_metric_rows.append(
                    {
                        "grid_size_m": float(grid_size_m),
                        "split_scheme": split_scheme,
                        "split_id": split.split_id,
                        "test_block": split.test_block,
                        "model_name": model_name,
                        "modality": modality,
                        "n_train": int(len(train_mod)),
                        "n_test": int(len(test_mod)),
                        "fit_time_s": fit_time_s,
                        "mae_m": mean_absolute_position_error(test_targets, y_pred),
                        "median_ae_m": median_absolute_position_error(test_targets, y_pred),
                        "p90_ae_m": p90_position_error(test_targets, y_pred),
                    }
                )

                best_param_rows.append(
                    {
                        "grid_size_m": float(grid_size_m),
                        "split_scheme": split_scheme,
                        "split_id": split.split_id,
                        "model_name": model_name,
                        "modality": modality,
                        "fit_status": "ok",
                        "best_params_json": json.dumps(best_params, sort_keys=True),
                    }
                )

                feature_importances = _extract_feature_importances(estimator, feature_cols)
                if feature_importances is not None:
                    for feature_name, importance in feature_importances.items():
                        importance_rows.append(
                            {
                                "grid_size_m": float(grid_size_m),
                                "split_scheme": split_scheme,
                                "split_id": split.split_id,
                                "model_name": model_name,
                                "modality": modality,
                                "feature": feature_name,
                                "importance": float(importance),
                            }
                        )

                for i, row_idx in enumerate(test_proc.index.to_list()):
                    prediction_rows.append(
                        {
                            "row_index": int(row_idx),
                            "grid_size_m": float(grid_size_m),
                            "split_scheme": split_scheme,
                            "split_id": split.split_id,
                            "test_block": split.test_block,
                            "model_name": model_name,
                            "modality": modality,
                            "floor": str(test_proc.loc[row_idx, cfg.schema.floor_col]),
                            "nearest_train_distance_m": float(nearest_dist_m[i]),
                            "error_m": float(errors[i]),
                            "x_true": float(test_targets[i, 0]),
                            "y_true": float(test_targets[i, 1]),
                            "x_pred": float(y_pred[i, 0]),
                            "y_pred": float(y_pred[i, 1]),
                        }
                    )

                # --- Hybrid feature ablation: drop top-N RSSI features by importance ---
                if (
                    modality == "hybrid"
                    and cfg.experiment.hybrid_feature_ablation
                    and feature_importances is not None
                ):
                    rssi_prefixes = tuple(p.lower() for p in cfg.schema.rssi_prefixes)
                    rssi_in_hybrid = [f for f in feature_cols if f.lower().startswith(rssi_prefixes)]
                    rssi_imp = {f: feature_importances.get(f, 0.0) for f in rssi_in_hybrid}
                    ranked_rssi = sorted(rssi_imp, key=rssi_imp.get, reverse=True)

                    for n_drop in cfg.experiment.hybrid_feature_ablation:
                        if n_drop <= 0 or n_drop >= len(ranked_rssi):
                            continue
                        drop_set = set(ranked_rssi[:n_drop])
                        reduced_cols = [f for f in feature_cols if f not in drop_set]
                        X_train_r = train_proc[reduced_cols].to_numpy(dtype=float)
                        X_test_r = test_proc[reduced_cols].to_numpy(dtype=float)

                        try:
                            est_r, pred_r, params_r, time_r = _fit_and_predict(
                                model_spec=model_spec,
                                X_train=X_train_r,
                                y_train=train_targets,
                                X_test=X_test_r,
                                model_cfg=cfg.models,
                                inner_cv_splits=inner_cv,
                            )
                        except Exception:
                            continue

                        abl_mod = f"hybrid_drop{n_drop}"
                        errors_r = euclidean_errors(test_targets, pred_r)
                        fold_metric_rows.append(
                            {
                                "grid_size_m": float(grid_size_m),
                                "split_scheme": split_scheme,
                                "split_id": split.split_id,
                                "test_block": split.test_block,
                                "model_name": model_name,
                                "modality": abl_mod,
                                "n_train": int(len(train_mod)),
                                "n_test": int(len(test_mod)),
                                "fit_time_s": time_r,
                                "mae_m": mean_absolute_position_error(test_targets, pred_r),
                                "median_ae_m": median_absolute_position_error(test_targets, pred_r),
                                "p90_ae_m": p90_position_error(test_targets, pred_r),
                            }
                        )

                        imp_r = _extract_feature_importances(est_r, reduced_cols)
                        if imp_r is not None:
                            for fname, fval in imp_r.items():
                                importance_rows.append(
                                    {
                                        "grid_size_m": float(grid_size_m),
                                        "split_scheme": split_scheme,
                                        "split_id": split.split_id,
                                        "model_name": model_name,
                                        "modality": abl_mod,
                                        "feature": fname,
                                        "importance": float(fval),
                                    }
                                )

                        for i, row_idx in enumerate(test_proc.index.to_list()):
                            prediction_rows.append(
                                {
                                    "row_index": int(row_idx),
                                    "grid_size_m": float(grid_size_m),
                                    "split_scheme": split_scheme,
                                    "split_id": split.split_id,
                                    "test_block": split.test_block,
                                    "model_name": model_name,
                                    "modality": abl_mod,
                                    "floor": str(test_proc.loc[row_idx, cfg.schema.floor_col]),
                                    "nearest_train_distance_m": float(nearest_dist_m[i]),
                                    "error_m": float(errors_r[i]),
                                    "x_true": float(test_targets[i, 0]),
                                    "y_true": float(test_targets[i, 1]),
                                    "x_pred": float(pred_r[i, 0]),
                                    "y_pred": float(pred_r[i, 1]),
                                }
                            )

    return EvaluationArtifacts(
        fold_metrics=pd.DataFrame.from_records(fold_metric_rows),
        predictions=pd.DataFrame.from_records(prediction_rows),
        feature_importances=pd.DataFrame.from_records(importance_rows),
        best_params=pd.DataFrame.from_records(best_param_rows),
    )
