from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def _save_current_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_spatial_blocks(df: pd.DataFrame, x_col: str, y_col: str, out_path: Path, sample_n_blocks: int = 40) -> None:
    if df.empty or "block_id" not in df.columns:
        return

    block_counts = df["block_id"].value_counts().head(sample_n_blocks).index
    plot_df = df[df["block_id"].isin(block_counts)].copy()

    plt.figure(figsize=(9, 7))
    sns.scatterplot(
        data=plot_df,
        x=x_col,
        y=y_col,
        hue="block_id",
        s=12,
        linewidth=0,
        alpha=0.8,
        legend=False,
    )
    plt.title("Spatial Block Assignment (sample of blocks)")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    _save_current_figure(out_path)


def plot_error_distribution(predictions_df: pd.DataFrame, out_path: Path) -> None:
    if predictions_df.empty:
        return

    plot_df = predictions_df.copy()
    plot_df["setting"] = plot_df["split_scheme"].astype(str) + " | " + plot_df["modality"].astype(str)

    plt.figure(figsize=(11, 6))
    sns.boxplot(data=plot_df, x="setting", y="error_m", hue="model_name", showfliers=False)
    plt.title("Per-point Error Distribution by Validation Scheme and Modality")
    plt.xlabel("Scheme | Modality")
    plt.ylabel("Position error (m)")
    plt.xticks(rotation=25, ha="right")
    plt.legend(title="Model", ncol=2)
    _save_current_figure(out_path)


def plot_distance_to_train_curve(predictions_df: pd.DataFrame, out_path: Path) -> None:
    if predictions_df.empty:
        return

    plot_df = predictions_df[predictions_df["split_scheme"] == "spatial"].copy()
    if plot_df.empty:
        return

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=plot_df,
        x="nearest_train_distance_m",
        y="error_m",
        hue="modality",
        style="model_name",
        alpha=0.15,
        s=14,
    )
    sns.regplot(
        data=plot_df[plot_df["modality"] == "rssi"],
        x="nearest_train_distance_m",
        y="error_m",
        scatter=False,
        lowess=True,
        line_kws={"color": "#d62728", "linewidth": 2},
    )
    sns.regplot(
        data=plot_df[plot_df["modality"] == "ftm"],
        x="nearest_train_distance_m",
        y="error_m",
        scatter=False,
        lowess=True,
        line_kws={"color": "#1f77b4", "linewidth": 2},
    )
    plt.title("Error vs Distance to Nearest Training Point (Spatial CV)")
    plt.xlabel("Nearest training-point distance (m)")
    plt.ylabel("Position error (m)")
    _save_current_figure(out_path)


def plot_degradation_bars(degradation_df: pd.DataFrame, out_path: Path) -> None:
    if degradation_df.empty:
        return

    plt.figure(figsize=(11, 6))
    sns.barplot(
        data=degradation_df,
        x="model_name",
        y="relative_degradation_pct",
        hue="modality",
        errorbar=None,
    )
    plt.axhline(0.0, color="black", linewidth=1)
    plt.title("Relative Degradation Under Spatial CV")
    plt.xlabel("Model")
    plt.ylabel("Relative degradation (%)")
    _save_current_figure(out_path)


def plot_cdf_comparison(predictions_df: pd.DataFrame, out_path: Path) -> None:
    """CDF of positioning errors under spatial CV: RSSI vs FTM vs Hybrid."""
    if predictions_df.empty:
        return

    spatial = predictions_df[predictions_df["split_scheme"] == "spatial"]
    if spatial.empty:
        return

    plt.figure(figsize=(9, 6))
    colors = {"rssi": "#d62728", "ftm": "#1f77b4", "hybrid": "#2ca02c"}
    for modality in ["rssi", "ftm", "hybrid"]:
        mod_data = spatial[spatial["modality"] == modality]
        if mod_data.empty:
            continue
        errors = np.sort(mod_data["error_m"].to_numpy(dtype=float))
        cdf = np.arange(1, len(errors) + 1) / len(errors)
        plt.plot(errors, cdf, label=modality.upper(), color=colors.get(modality, None), linewidth=2)

    plt.axhline(0.5, color="gray", linestyle="--", linewidth=0.7, alpha=0.5)
    plt.axhline(0.9, color="gray", linestyle="--", linewidth=0.7, alpha=0.5)
    plt.xlabel("Position error (m)")
    plt.ylabel("Cumulative probability")
    plt.title("CDF of Positioning Errors Under Spatial CV")
    plt.legend()
    plt.xlim(left=0)
    plt.ylim(0, 1.02)
    _save_current_figure(out_path)


def plot_distance_to_train_binned(predictions_df: pd.DataFrame, out_path: Path) -> None:
    """Binned mean error vs distance to nearest training point (spatial CV only)."""
    if predictions_df.empty:
        return

    spatial = predictions_df[predictions_df["split_scheme"] == "spatial"].copy()
    if spatial.empty:
        return

    # Create distance bins
    spatial["dist_bin"] = pd.cut(
        spatial["nearest_train_distance_m"],
        bins=[0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, float("inf")],
        labels=["0-0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", "3-5", "5+"],
    )

    agg = spatial.groupby(["dist_bin", "modality"], observed=True, as_index=False)["error_m"].agg(
        mean_error="mean", std_error="std", count="count"
    )

    # Use consistent bin positions across modalities
    all_bins = ["0-0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", "3-5", "5+"]
    bin_to_pos = {b: i for i, b in enumerate(all_bins)}

    plt.figure(figsize=(10, 6))
    colors = {"rssi": "#d62728", "ftm": "#1f77b4", "hybrid": "#2ca02c"}
    for modality in ["rssi", "ftm", "hybrid"]:
        mod_agg = agg[agg["modality"] == modality]
        if mod_agg.empty:
            continue
        x_pos = [bin_to_pos[str(b)] for b in mod_agg["dist_bin"]]
        plt.plot(
            x_pos,
            mod_agg["mean_error"].to_numpy(),
            marker="o",
            label=modality.upper(),
            color=colors.get(modality, None),
            linewidth=2,
        )
        plt.fill_between(
            x_pos,
            mod_agg["mean_error"].to_numpy() - mod_agg["std_error"].to_numpy(),
            mod_agg["mean_error"].to_numpy() + mod_agg["std_error"].to_numpy(),
            alpha=0.15,
            color=colors.get(modality, None),
        )

    # Show only bins that have data from any modality
    used_bins = sorted(set(bin_to_pos[str(b)] for b in agg["dist_bin"].unique()))
    plt.xticks(used_bins, [all_bins[i] for i in used_bins])
    plt.xlabel("Distance to nearest training point (m)")
    plt.ylabel("Mean position error (m)")
    plt.title("Error vs Distance to Training Data (Spatial CV)")
    plt.legend()
    _save_current_figure(out_path)


def plot_spatial_error_heatmap(
    predictions_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    out_path: Path,
) -> None:
    """Per-position mean error map for spatial CV, one panel per modality."""
    if predictions_df.empty:
        return

    spatial = predictions_df[predictions_df["split_scheme"] == "spatial"].copy()
    if spatial.empty:
        return

    modalities = [m for m in ["rssi", "ftm", "hybrid"] if m in spatial["modality"].unique()]
    if not modalities:
        return

    # Aggregate per position: use true coordinates as position key
    spatial["pos_key"] = spatial[f"{x_col}_true"].round(1).astype(str) + "_" + spatial[f"{y_col}_true"].round(1).astype(str)
    pos_error = spatial.groupby(["pos_key", "modality"], as_index=False).agg(
        x=(f"{x_col}_true", "first"),
        y=(f"{y_col}_true", "first"),
        mean_error=("error_m", "mean"),
    )

    # Consistent color scale across subplots with robust clipping.
    vmin = float(pos_error["mean_error"].quantile(0.02))
    vmax = float(pos_error["mean_error"].quantile(0.98))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or np.isclose(vmin, vmax):
        vmin = float(pos_error["mean_error"].min())
        vmax = float(pos_error["mean_error"].max())
    if np.isclose(vmin, vmax):
        vmin -= 1e-6
        vmax += 1e-6

    # Use one row per modality (stacked vertically) to avoid compressed panels.
    x_span = float(pos_error["x"].max() - pos_error["x"].min())
    y_span = float(pos_error["y"].max() - pos_error["y"].min())
    y_span = max(y_span, 1.0)
    data_aspect = max(x_span / y_span, 1.0)
    axis_width = 9.0
    axis_height = max(2.2, axis_width / data_aspect)
    fig_height = len(modalities) * axis_height + 1.8

    fig, axes = plt.subplots(
        len(modalities),
        1,
        figsize=(10.5, fig_height),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    sc = None
    for i, modality in enumerate(modalities):
        ax = axes[i, 0]
        mod_data = pos_error[pos_error["modality"] == modality]
        if mod_data.empty:
            ax.set_title(f"{modality.upper()} (no data)", loc="left")
            continue
        sc = ax.scatter(
            mod_data["x"], mod_data["y"],
            c=mod_data["mean_error"], cmap="RdYlGn_r",
            vmin=vmin, vmax=vmax, s=60, edgecolors="k", linewidths=0.35,
        )
        ax.set_title(f"{modality.upper()}", loc="left", fontweight="bold")
        ax.set_ylabel("Y (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linewidth=0.6, alpha=0.35)

    axes[-1, 0].set_xlabel("X (m)")

    if sc is not None:
        cbar = fig.colorbar(
            sc,
            ax=axes[:, 0].tolist(),
            orientation="vertical",
            fraction=0.03,
            pad=0.02,
            shrink=0.97,
        )
        cbar.set_label("Mean position error (m)")

    fig.suptitle("Spatial Error Distribution (Spatial CV)", fontsize=13, y=0.995)
    fig.subplots_adjust(hspace=0.35, top=0.93)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_buffer_ablation(
    results_by_buffer: dict[float, pd.DataFrame],
    out_path: Path,
) -> None:
    """MAE vs buffer radius per modality with 95% CI bands.

    Parameters
    ----------
    results_by_buffer : dict mapping buffer_radius (float) to a DataFrame
        with columns: modality, mae_m_mean, mae_m_ci_lo, mae_m_ci_hi
    """
    if not results_by_buffer:
        return

    rows = []
    for buf, df in sorted(results_by_buffer.items()):
        for _, row in df.iterrows():
            rows.append({"buffer_m": buf, **row.to_dict()})
    plot_df = pd.DataFrame(rows)

    colors = {"rssi": "#d62728", "ftm": "#1f77b4", "hybrid": "#2ca02c"}
    plt.figure(figsize=(8, 5))
    for modality in ["rssi", "ftm", "hybrid"]:
        mod = plot_df[plot_df["modality"] == modality].sort_values("buffer_m")
        if mod.empty:
            continue
        x = mod["buffer_m"].to_numpy()
        y = mod["mae_m_mean"].to_numpy()
        plt.plot(x, y, marker="o", label=modality.upper(), color=colors.get(modality), linewidth=2)
        if "mae_m_ci_lo" in mod.columns and "mae_m_ci_hi" in mod.columns:
            lo = mod["mae_m_ci_lo"].to_numpy()
            hi = mod["mae_m_ci_hi"].to_numpy()
            plt.fill_between(x, lo, hi, alpha=0.15, color=colors.get(modality))

    plt.xlabel("Buffer radius (m)")
    plt.ylabel("Mean Absolute Error (m)")
    plt.title("Buffer Radius Sensitivity: MAE by Modality (Spatial CV, 4.0m grid)")
    plt.legend()
    _save_current_figure(out_path)


def plot_hybrid_feature_ablation(fold_metrics_df: pd.DataFrame, out_path: Path) -> None:
    """MAE for hybrid vs hybrid_dropN per model under spatial CV.

    Shows how performance changes as top-importance RSSI features are removed,
    testing whether tree models preferentially overfit RSSI features.
    """
    if fold_metrics_df.empty:
        return

    spatial = fold_metrics_df[fold_metrics_df["split_scheme"] == "spatial"].copy()
    if spatial.empty:
        return

    # Select hybrid and hybrid_dropN modalities + pure ftm baseline
    hybrid_mods = [m for m in spatial["modality"].unique() if m.startswith("hybrid")]
    if not hybrid_mods:
        return

    # Add FTM as the "drop all RSSI" reference point
    plot_mods = sorted(hybrid_mods) + ["ftm"]
    plot_df = spatial[spatial["modality"].isin(plot_mods)].copy()
    if plot_df.empty:
        return

    # Compute mean MAE per model × modality
    agg = plot_df.groupby(["model_name", "modality"], as_index=False)["mae_m"].mean()

    # Map modality to x-axis (number of RSSI features dropped)
    def _mod_to_x(m: str) -> int:
        if m == "hybrid":
            return 0
        if m.startswith("hybrid_drop"):
            return int(m.replace("hybrid_drop", ""))
        if m == "ftm":
            return 8  # all RSSI dropped
        return -1

    agg["n_rssi_dropped"] = agg["modality"].apply(_mod_to_x)
    agg = agg[agg["n_rssi_dropped"] >= 0].sort_values("n_rssi_dropped")

    plt.figure(figsize=(9, 6))
    model_markers = {"knn": "o", "random_forest": "s", "xgboost": "D", "mlp": "^"}
    for model_name in agg["model_name"].unique():
        mod = agg[agg["model_name"] == model_name]
        plt.plot(
            mod["n_rssi_dropped"].to_numpy(),
            mod["mae_m"].to_numpy(),
            marker=model_markers.get(model_name, "o"),
            label=model_name,
            linewidth=2,
        )

    plt.xlabel("Number of top RSSI features dropped from hybrid")
    plt.ylabel("Mean Absolute Error (m)")
    plt.title("Hybrid Feature Ablation: Effect of Removing Top RSSI Features (Spatial CV)")
    plt.xticks(sorted(agg["n_rssi_dropped"].unique()))
    plt.legend()
    _save_current_figure(out_path)


def plot_grid_size_ablation(
    results_by_grid: dict[float, pd.DataFrame],
    out_path: Path,
) -> None:
    """MAE vs grid size per modality with 95% CI bands."""
    if not results_by_grid:
        return

    rows = []
    for grid, df in sorted(results_by_grid.items()):
        for _, row in df.iterrows():
            rows.append({"grid_m": grid, **row.to_dict()})
    plot_df = pd.DataFrame(rows)

    colors = {"rssi": "#d62728", "ftm": "#1f77b4", "hybrid": "#2ca02c"}
    plt.figure(figsize=(8, 5))
    for modality in ["rssi", "ftm", "hybrid"]:
        mod = plot_df[plot_df["modality"] == modality].sort_values("grid_m")
        if mod.empty:
            continue
        x = mod["grid_m"].to_numpy()
        y = mod["mae_m_mean"].to_numpy()
        plt.plot(x, y, marker="o", label=modality.upper(), color=colors.get(modality), linewidth=2)
        if "mae_m_ci_lo" in mod.columns and "mae_m_ci_hi" in mod.columns:
            lo = mod["mae_m_ci_lo"].to_numpy()
            hi = mod["mae_m_ci_hi"].to_numpy()
            plt.fill_between(x, lo, hi, alpha=0.15, color=colors.get(modality))

    plt.xlabel("Grid size (m)")
    plt.ylabel("Mean Absolute Error (m)")
    plt.title("Grid Size Sensitivity: MAE by Modality (Spatial CV)")
    plt.legend()
    _save_current_figure(out_path)


def plot_feature_importance_shift(feature_importances_df: pd.DataFrame, out_path: Path) -> None:
    if feature_importances_df.empty:
        return

    grouped = (
        feature_importances_df.groupby(["split_scheme", "model_name", "modality", "feature"], as_index=False)[
            "importance"
        ]
        .mean()
        .sort_values("importance", ascending=False)
    )

    top_features = grouped.groupby(["model_name", "modality"]).head(10)
    if top_features.empty:
        return

    plot_df = top_features.copy()
    plot_df["model_modality"] = plot_df["model_name"] + " | " + plot_df["modality"]

    plt.figure(figsize=(12, 8))
    sns.barplot(data=plot_df, x="importance", y="feature", hue="split_scheme")
    plt.title("Top Feature Importances: Random vs Spatial")
    plt.xlabel("Mean importance")
    plt.ylabel("Feature")
    _save_current_figure(out_path)
