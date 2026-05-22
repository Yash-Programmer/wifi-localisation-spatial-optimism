from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import linregress, mannwhitneyu, spearmanr, wilcoxon


def bootstrap_ci(values: np.ndarray, iterations: int, rng: np.random.Generator) -> tuple[float, float]:
    if len(values) == 0:
        return (math.nan, math.nan)

    if len(values) == 1:
        value = float(values[0])
        return (value, value)

    means = np.empty(iterations, dtype=float)
    n = len(values)
    for i in range(iterations):
        sample = rng.choice(values, size=n, replace=True)
        means[i] = float(np.mean(sample))

    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    return (lo, hi)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return math.nan

    greater = 0
    lower = 0
    for xv in x:
        greater += int(np.sum(xv > y))
        lower += int(np.sum(xv < y))
    total = len(x) * len(y)
    return float((greater - lower) / total)


def summarize_fold_metrics(
    fold_df: pd.DataFrame,
    bootstrap_iterations: int,
    random_state: int,
) -> pd.DataFrame:
    if fold_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, float | str | int]] = []
    rng = np.random.default_rng(random_state)

    group_cols = ["grid_size_m", "split_scheme", "model_name", "modality"]
    for key, group in fold_df.groupby(group_cols, sort=False):
        grid_size, split_scheme, model_name, modality = key
        mae = group["mae_m"].to_numpy(dtype=float)
        med = group["median_ae_m"].to_numpy(dtype=float)
        p90 = group["p90_ae_m"].to_numpy(dtype=float)

        mae_lo, mae_hi = bootstrap_ci(mae, bootstrap_iterations, rng)
        med_lo, med_hi = bootstrap_ci(med, bootstrap_iterations, rng)
        p90_lo, p90_hi = bootstrap_ci(p90, bootstrap_iterations, rng)

        rows.append(
            {
                "grid_size_m": float(grid_size),
                "split_scheme": str(split_scheme),
                "model_name": str(model_name),
                "modality": str(modality),
                "folds": int(len(group)),
                "mae_mean_m": float(np.mean(mae)),
                "mae_ci95_lo_m": mae_lo,
                "mae_ci95_hi_m": mae_hi,
                "median_mean_m": float(np.mean(med)),
                "median_ci95_lo_m": med_lo,
                "median_ci95_hi_m": med_hi,
                "p90_mean_m": float(np.mean(p90)),
                "p90_ci95_lo_m": p90_lo,
                "p90_ci95_hi_m": p90_hi,
            }
        )

    return pd.DataFrame.from_records(rows)


def build_degradation_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, float | str]] = []
    for (grid_size, model_name, modality), group in summary_df.groupby(
        ["grid_size_m", "model_name", "modality"],
        sort=False,
    ):
        random_row = group[group["split_scheme"] == "random"]
        spatial_row = group[group["split_scheme"] == "spatial"]
        if random_row.empty or spatial_row.empty:
            continue

        mae_random = float(random_row["mae_mean_m"].iloc[0])
        mae_spatial = float(spatial_row["mae_mean_m"].iloc[0])
        delta = mae_spatial - mae_random
        relative_pct = (delta / mae_random * 100.0) if mae_random != 0 else math.nan

        rows.append(
            {
                "grid_size_m": float(grid_size),
                "model_name": str(model_name),
                "modality": str(modality),
                "mae_random_m": mae_random,
                "mae_spatial_m": mae_spatial,
                "delta_m": delta,
                "relative_degradation_pct": relative_pct,
            }
        )

    return pd.DataFrame.from_records(rows)


def compare_random_vs_spatial(fold_df: pd.DataFrame) -> pd.DataFrame:
    if fold_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, float | str]] = []
    for (grid_size, model_name, modality), group in fold_df.groupby(
        ["grid_size_m", "model_name", "modality"],
        sort=False,
    ):
        x = group.loc[group["split_scheme"] == "random", "mae_m"].to_numpy(dtype=float)
        y = group.loc[group["split_scheme"] == "spatial", "mae_m"].to_numpy(dtype=float)
        if len(x) == 0 or len(y) == 0:
            continue

        if len(x) == len(y):
            try:
                stat, pval = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
                test_name = "wilcoxon_signed_rank"
            except ValueError:
                # Happens when all paired differences are zero.
                stat, pval = 0.0, 1.0
                test_name = "wilcoxon_signed_rank_all_zero_diff"
        else:
            stat, pval = mannwhitneyu(x, y, alternative="two-sided")
            test_name = "mannwhitneyu"

        delta = cliffs_delta(y, x)

        rows.append(
            {
                "grid_size_m": float(grid_size),
                "model_name": str(model_name),
                "modality": str(modality),
                "test": test_name,
                "statistic": float(stat),
                "p_value": float(pval),
                "cliffs_delta_spatial_vs_random": float(delta),
            }
        )

    return pd.DataFrame.from_records(rows)


def compare_degradation_rssi_vs_ftm(
    fold_df: pd.DataFrame,
    bootstrap_iterations: int,
    random_state: int,
) -> pd.DataFrame:
    if fold_df.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(random_state)
    rows: list[dict[str, float | str]] = []

    for (grid_size, model_name), group in fold_df.groupby(["grid_size_m", "model_name"], sort=False):
        random_rssi = group[(group["split_scheme"] == "random") & (group["modality"] == "rssi")][
            "mae_m"
        ].to_numpy(dtype=float)
        spatial_rssi = group[(group["split_scheme"] == "spatial") & (group["modality"] == "rssi")][
            "mae_m"
        ].to_numpy(dtype=float)
        random_ftm = group[(group["split_scheme"] == "random") & (group["modality"] == "ftm")][
            "mae_m"
        ].to_numpy(dtype=float)
        spatial_ftm = group[(group["split_scheme"] == "spatial") & (group["modality"] == "ftm")][
            "mae_m"
        ].to_numpy(dtype=float)

        if min(len(random_rssi), len(spatial_rssi), len(random_ftm), len(spatial_ftm)) == 0:
            continue

        boot_delta_rssi = np.empty(bootstrap_iterations, dtype=float)
        boot_delta_ftm = np.empty(bootstrap_iterations, dtype=float)

        for i in range(bootstrap_iterations):
            rr = rng.choice(random_rssi, size=len(random_rssi), replace=True)
            sr = rng.choice(spatial_rssi, size=len(spatial_rssi), replace=True)
            rf = rng.choice(random_ftm, size=len(random_ftm), replace=True)
            sf = rng.choice(spatial_ftm, size=len(spatial_ftm), replace=True)
            boot_delta_rssi[i] = float(np.mean(sr) - np.mean(rr))
            boot_delta_ftm[i] = float(np.mean(sf) - np.mean(rf))

        diff = boot_delta_rssi - boot_delta_ftm

        # Compute two-sided bootstrap p-value: proportion of bootstrap samples
        # at least as extreme as the null hypothesis (diff = 0).
        # Uses the absolute distance from the bootstrap median to handle asymmetric distributions.
        observed_value = 0.0  # Null hypothesis: no difference in degradation
        bootstrap_median = float(np.median(diff))
        observed_distance = abs(observed_value - bootstrap_median)
        bootstrap_distances = np.abs(diff - bootstrap_median)
        p_two_sided = float(np.sum(bootstrap_distances >= observed_distance) / len(diff))

        rows.append(
            {
                "grid_size_m": float(grid_size),
                "model_name": str(model_name),
                "delta_rssi_mean_m": float(np.mean(boot_delta_rssi)),
                "delta_ftm_mean_m": float(np.mean(boot_delta_ftm)),
                "delta_diff_mean_m": float(np.mean(diff)),
                "delta_diff_ci95_lo_m": float(np.percentile(diff, 2.5)),
                "delta_diff_ci95_hi_m": float(np.percentile(diff, 97.5)),
                "p_bootstrap_two_sided": min(1.0, p_two_sided),
            }
        )

    return pd.DataFrame.from_records(rows)


# ---------------------------------------------------------------------------
# New analyses for strengthening the FTM vs RSSI differential
# ---------------------------------------------------------------------------


def compute_cdf_thresholds(
    predictions_df: pd.DataFrame,
    thresholds_m: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0),
) -> pd.DataFrame:
    """Fraction of predictions with error below each threshold, per setting."""
    if predictions_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    group_cols = ["grid_size_m", "split_scheme", "model_name", "modality"]
    for key, group in predictions_df.groupby(group_cols, sort=False):
        grid_size, split_scheme, model_name, modality = key
        errors = group["error_m"].to_numpy(dtype=float)
        n = len(errors)
        row: dict[str, object] = {
            "grid_size_m": float(grid_size),
            "split_scheme": str(split_scheme),
            "model_name": str(model_name),
            "modality": str(modality),
            "n_predictions": n,
        }
        for thr in thresholds_m:
            row[f"pct_below_{thr:.0f}m"] = float(np.sum(errors < thr) / n * 100.0) if n > 0 else math.nan
        rows.append(row)

    return pd.DataFrame.from_records(rows)


def analyze_error_distance_slope(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Linear regression slope of error vs nearest-train-distance, per setting.

    A steeper slope means the modality's error is more sensitive to distance
    from training data — i.e. more spatially dependent.
    """
    if predictions_df.empty:
        return pd.DataFrame()

    spatial = predictions_df[predictions_df["split_scheme"] == "spatial"]
    if spatial.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    group_cols = ["grid_size_m", "model_name", "modality"]
    for key, group in spatial.groupby(group_cols, sort=False):
        grid_size, model_name, modality = key
        dist = group["nearest_train_distance_m"].to_numpy(dtype=float)
        err = group["error_m"].to_numpy(dtype=float)

        valid = np.isfinite(dist) & np.isfinite(err)
        if valid.sum() < 10:
            continue

        result = linregress(dist[valid], err[valid])
        rows.append(
            {
                "grid_size_m": float(grid_size),
                "model_name": str(model_name),
                "modality": str(modality),
                "slope_m_per_m": float(result.slope),
                "intercept_m": float(result.intercept),
                "r_squared": float(result.rvalue ** 2),
                "p_value_slope": float(result.pvalue),
                "n_points": int(valid.sum()),
            }
        )

    return pd.DataFrame.from_records(rows)


def compute_importance_stability(feature_importances_df: pd.DataFrame) -> pd.DataFrame:
    """Spearman rank correlation of feature importances: random CV vs spatial CV.

    High correlation = stable model (same features matter regardless of CV scheme).
    Low correlation = the model relies on different features depending on whether
    spatially correlated information is available.
    """
    if feature_importances_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    group_cols = ["grid_size_m", "model_name", "modality"]
    for key, group in feature_importances_df.groupby(group_cols, sort=False):
        grid_size, model_name, modality = key

        random_imp = (
            group[group["split_scheme"] == "random"]
            .groupby("feature", as_index=False)["importance"]
            .mean()
        )
        spatial_imp = (
            group[group["split_scheme"] == "spatial"]
            .groupby("feature", as_index=False)["importance"]
            .mean()
        )
        if random_imp.empty or spatial_imp.empty:
            continue

        merged = random_imp.merge(spatial_imp, on="feature", suffixes=("_random", "_spatial"))
        if len(merged) < 3:
            continue

        corr, pval = spearmanr(merged["importance_random"], merged["importance_spatial"])
        rows.append(
            {
                "grid_size_m": float(grid_size),
                "model_name": str(model_name),
                "modality": str(modality),
                "spearman_rho": float(corr),
                "p_value": float(pval),
                "n_features": int(len(merged)),
            }
        )

    return pd.DataFrame.from_records(rows)


def compute_position_level_metrics(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-packet predictions to per-position mean error."""
    if predictions_df.empty:
        return pd.DataFrame()

    pdf = predictions_df.copy()
    pdf["position_key"] = (
        pdf["floor"].astype(str)
        + "_"
        + np.round(pdf["x_true"].to_numpy(dtype=float), 2).astype(str)
        + "_"
        + np.round(pdf["y_true"].to_numpy(dtype=float), 2).astype(str)
    )

    group_cols = ["grid_size_m", "split_scheme", "model_name", "modality", "position_key"]
    pos_agg = pdf.groupby(group_cols, as_index=False)["error_m"].agg(
        pos_mae_m="mean", pos_median_ae_m="median", n_packets="count"
    )

    summary_cols = ["grid_size_m", "split_scheme", "model_name", "modality"]
    rows: list[dict[str, object]] = []
    for key, group in pos_agg.groupby(summary_cols, sort=False):
        grid_size, split_scheme, model_name, modality = key
        mae_vals = group["pos_mae_m"].to_numpy(dtype=float)
        rows.append(
            {
                "grid_size_m": float(grid_size),
                "split_scheme": str(split_scheme),
                "model_name": str(model_name),
                "modality": str(modality),
                "n_positions": int(len(group)),
                "position_mae_mean_m": float(np.mean(mae_vals)),
                "position_mae_median_m": float(np.median(mae_vals)),
                "position_mae_std_m": float(np.std(mae_vals)),
            }
        )

    return pd.DataFrame.from_records(rows)
