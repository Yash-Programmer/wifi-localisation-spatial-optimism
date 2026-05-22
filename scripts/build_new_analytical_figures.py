from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
PAPER_FIGURES_DIR = ROOT / "paper" / "figures"
EXPERIMENT_MATRIX_PATH = ROOT / "latex" / "supplementary" / "manifest" / "experiment_matrix.csv"
PACKET_POSITION_PATH = ROOT / "latex" / "supplementary" / "generated" / "production_position_vs_packet_4m.csv"


MODEL_ORDER = ["knn", "random_forest", "xgboost", "mlp"]
MODEL_LABEL = {
    "knn": "kNN",
    "random_forest": "RF",
    "xgboost": "XGB",
    "mlp": "MLP",
}
MODALITY_ORDER = ["rssi", "ftm", "hybrid", "hybrid_drop2", "hybrid_drop4", "hybrid_drop6"]
MODALITY_LABEL = {
    "rssi": "RSSI",
    "ftm": "FTM",
    "hybrid": "Hybrid",
    "hybrid_drop2": "Hybrid-drop2",
    "hybrid_drop4": "Hybrid-drop4",
    "hybrid_drop6": "Hybrid-drop6",
}
MODALITY_COLOR = {
    "rssi": "#c0392b",
    "ftm": "#1f77b4",
    "hybrid": "#2ca25f",
    "hybrid_drop2": "#66a61e",
    "hybrid_drop4": "#9ecae1",
    "hybrid_drop6": "#6baed6",
}


@dataclass
class RunEntry:
    run_id: str
    label: str
    category: str
    results_dir: Path


def _save_figure(fig: plt.Figure, filename: str) -> None:
    PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PAPER_FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def _read_experiment_matrix() -> list[RunEntry]:
    matrix = pd.read_csv(EXPERIMENT_MATRIX_PATH)
    entries: list[RunEntry] = []
    for row in matrix.itertuples(index=False):
        entries.append(
            RunEntry(
                run_id=str(row.run_id),
                label=str(row.label),
                category=str(row.category),
                results_dir=(ROOT / str(row.results_dir)).resolve(),
            )
        )
    return entries


def _model_sort_key(model_name: str) -> int:
    return MODEL_ORDER.index(model_name) if model_name in MODEL_ORDER else len(MODEL_ORDER)


def _modality_sort_key(modality: str) -> int:
    return MODALITY_ORDER.index(modality) if modality in MODALITY_ORDER else len(MODALITY_ORDER)


def _grid_sort_value(grid_value: str) -> float:
    try:
        return float(grid_value)
    except ValueError:
        return 999.0


def _ordered_cell_key(grid_size_m: float, model_name: str, modality: str) -> str:
    grid_label = f"{int(grid_size_m)}m" if float(grid_size_m).is_integer() else f"{grid_size_m:g}m"
    return f"{grid_label} | {MODEL_LABEL.get(model_name, model_name)} | {MODALITY_LABEL.get(modality, modality)}"


def _iter_run_csv(entries: Iterable[RunEntry], filename: str) -> Iterable[tuple[RunEntry, Path]]:
    for entry in entries:
        csv_path = entry.results_dir / filename
        if csv_path.exists():
            yield entry, csv_path


def build_cross_run_effect_size_heatmap(entries: list[RunEntry]) -> None:
    rows: list[dict[str, object]] = []
    for entry, csv_path in _iter_run_csv(entries, "stats_random_vs_spatial.csv"):
        df = pd.read_csv(csv_path)
        for r in df.itertuples(index=False):
            rows.append(
                {
                    "run_id": entry.run_id,
                    "run_label": entry.label,
                    "grid_size_m": float(r.grid_size_m),
                    "model_name": str(r.model_name),
                    "modality": str(r.modality),
                    "cliffs_delta": float(r.cliffs_delta_spatial_vs_random),
                    "cell_key": _ordered_cell_key(float(r.grid_size_m), str(r.model_name), str(r.modality)),
                }
            )

    long_df = pd.DataFrame(rows)
    if long_df.empty:
        raise RuntimeError("No stats_random_vs_spatial.csv data found.")

    key_table = (
        long_df[["cell_key", "grid_size_m", "model_name", "modality"]]
        .drop_duplicates()
        .sort_values(
            by=["grid_size_m", "model_name", "modality"],
            key=lambda col: col.map(
                {
                    **{m: _model_sort_key(m) for m in long_df["model_name"].unique()},
                    **{md: _modality_sort_key(md) for md in long_df["modality"].unique()},
                }
            )
            if col.name in {"model_name", "modality"}
            else col,
        )
    )
    ordered_keys = key_table["cell_key"].tolist()

    run_order = [e.run_id for e in entries if (long_df["run_id"] == e.run_id).any()]
    run_label_map = {e.run_id: e.label for e in entries}

    heat_df = long_df.pivot_table(index="run_id", columns="cell_key", values="cliffs_delta", aggfunc="first")
    heat_df = heat_df.reindex(index=run_order, columns=ordered_keys)

    fig_w = max(16, 0.24 * max(1, heat_df.shape[1]))
    fig_h = max(6, 0.45 * max(1, heat_df.shape[0]) + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        heat_df,
        ax=ax,
        cmap="RdYlGn",
        vmin=-0.2,
        vmax=1.0,
        center=0.0,
        linewidths=0.15,
        linecolor="#f0f0f0",
        cbar_kws={"label": "Cliff's delta (spatial vs random)"},
        mask=heat_df.isna(),
    )

    yticks = [run_label_map.get(idx, idx) for idx in heat_df.index]
    ax.set_yticklabels(yticks, rotation=0, fontsize=9)
    for i, label in enumerate(ax.get_xticklabels()):
        if i % 4 != 0:
            label.set_visible(False)
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)

    boundary_df = long_df[long_df["cliffs_delta"] <= 0].copy()
    if not boundary_df.empty:
        b = boundary_df.iloc[0]
        row_idx = list(heat_df.index).index(str(b["run_id"]))
        col_idx = list(heat_df.columns).index(str(b["cell_key"]))
        ax.add_patch(Rectangle((col_idx, row_idx), 1, 1, fill=False, edgecolor="black", linewidth=2.5))
        ax.text(
            col_idx + 1.1,
            row_idx + 0.5,
            "Boundary case\n(corridor, 2m, MLP-FTM)",
            va="center",
            ha="left",
            fontsize=8,
            color="black",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "black", "alpha": 0.9},
        )

    n_total = int(long_df.shape[0])
    n_pos = int((long_df["cliffs_delta"] > 0).sum())
    ax.set_title(
        f"Cross-run Cliff's delta heatmap ({n_pos}/{n_total} positive; one boundary case)",
        fontsize=12,
        pad=10,
    )
    ax.set_xlabel("Grid | Model | Modality")
    ax.set_ylabel("Run")

    _save_figure(fig, "figure8_cross_run_effect_size_heatmap.png")


def build_cdf_threshold_drop_summary(entries: list[RunEntry]) -> None:
    rows: list[dict[str, object]] = []
    thresholds = [1, 2, 3, 5]

    for entry, csv_path in _iter_run_csv(entries, "cdf_thresholds.csv"):
        df = pd.read_csv(csv_path)

        key_cols = ["grid_size_m", "model_name", "modality"]
        grouped = df.groupby(key_cols, dropna=False)
        for (grid_size_m, model_name, modality), group in grouped:
            random_row = group[group["split_scheme"] == "random"]
            spatial_row = group[group["split_scheme"] == "spatial"]
            if random_row.empty or spatial_row.empty:
                continue
            random_row = random_row.iloc[0]
            spatial_row = spatial_row.iloc[0]
            for t in thresholds:
                col = f"pct_below_{t}m"
                drop_pp = float(random_row[col]) - float(spatial_row[col])
                rows.append(
                    {
                        "run_id": entry.run_id,
                        "grid_size_m": float(grid_size_m),
                        "model_name": str(model_name),
                        "modality": str(modality),
                        "threshold_m": int(t),
                        "drop_pp": drop_pp,
                    }
                )

    long_df = pd.DataFrame(rows)
    if long_df.empty:
        raise RuntimeError("No cdf_thresholds.csv data found.")

    core = long_df[long_df["modality"].isin(["rssi", "ftm", "hybrid"])].copy()
    summary = (
        core.groupby(["threshold_m", "modality"], as_index=False)["drop_pp"]
        .mean()
        .sort_values(["threshold_m", "modality"])
    )

    below2 = long_df[long_df["threshold_m"] == 2].copy().sort_values("drop_pp", ascending=False)
    below2["rank_idx"] = np.arange(len(below2))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.15, 1.35]})

    sns.barplot(
        data=summary,
        x="threshold_m",
        y="drop_pp",
        hue="modality",
        hue_order=["rssi", "ftm", "hybrid"],
        palette={m: MODALITY_COLOR[m] for m in ["rssi", "ftm", "hybrid"]},
        ax=axes[0],
    )
    axes[0].set_xlabel("CDF threshold (m)")
    axes[0].set_ylabel("Random - spatial drop (percentage points)")
    axes[0].set_title("Mean threshold-mass drop across runs")
    axes[0].legend(title="Modality", frameon=False)

    neg_mask = below2["drop_pp"] < 0
    axes[1].scatter(
        below2.loc[~neg_mask, "rank_idx"],
        below2.loc[~neg_mask, "drop_pp"],
        s=22,
        color="#1f77b4",
        alpha=0.75,
        label="Non-negative cells",
    )
    axes[1].scatter(
        below2.loc[neg_mask, "rank_idx"],
        below2.loc[neg_mask, "drop_pp"],
        s=50,
        color="#d62728",
        alpha=0.95,
        label="Boundary case",
        zorder=5,
    )
    axes[1].axhline(0.0, color="black", linewidth=1)
    mean_drop = float(below2["drop_pp"].mean())
    axes[1].axhline(mean_drop, color="#444444", linestyle="--", linewidth=1)
    axes[1].text(
        0.01,
        0.98,
        f"Mean drop <2m: {mean_drop:.2f} pp",
        transform=axes[1].transAxes,
        va="top",
        ha="left",
        fontsize=9,
    )

    if neg_mask.any():
        b = below2.loc[neg_mask].iloc[0]
        axes[1].annotate(
            "corridor, 2m, MLP-FTM\n(spatial slightly above random)",
            xy=(float(b["rank_idx"]), float(b["drop_pp"])),
            xytext=(float(b["rank_idx"]) + 18, float(b["drop_pp"]) + 10),
            arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.2},
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#333333", "alpha": 0.9},
        )

    axes[1].set_xlabel("Cell rank (sorted by drop at 2m threshold)")
    axes[1].set_ylabel("Random - spatial drop below 2m (pp)")
    axes[1].set_title("Cell-level threshold drop distribution (all runs)")
    axes[1].legend(frameon=False, loc="lower right")

    fig.suptitle("CDF threshold-drop summary across the 17-run matrix", y=1.02, fontsize=12)
    _save_figure(fig, "figure9_cdf_threshold_drop_summary.png")


def build_packet_vs_position_robustness() -> None:
    df = pd.read_csv(PACKET_POSITION_PATH)
    if df.empty:
        raise RuntimeError("production_position_vs_packet_4m.csv is empty.")

    df["model_order"] = df["model_name"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    df["modality_order"] = df["modality"].map({m: i for i, m in enumerate(["rssi", "ftm", "hybrid"])})
    df = df.sort_values(["split_scheme", "model_order", "modality_order"]).copy()
    df["pair_label"] = df["model_name"].map(MODEL_LABEL) + " | " + df["modality"].map(MODALITY_LABEL)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)

    for ax, scheme in zip(axes, ["random", "spatial"], strict=True):
        sub = df[df["split_scheme"] == scheme].copy()
        sub = sub.reset_index(drop=True)
        y = np.arange(len(sub))

        for idx, row in sub.iterrows():
            color = MODALITY_COLOR.get(str(row["modality"]), "#666666")
            packet = float(row["packet_mae_m"])
            position = float(row["position_mae_m"])
            ax.plot([packet, position], [idx, idx], color=color, linewidth=1.5, alpha=0.9)
            ax.scatter(packet, idx, color=color, marker="o", s=34, edgecolors="white", linewidth=0.5, zorder=3)
            ax.scatter(position, idx, color=color, marker="s", s=34, edgecolors="white", linewidth=0.5, zorder=3)

        mean_shift = float((sub["position_mae_m"] - sub["packet_mae_m"]).mean())
        ax.set_title(f"{scheme.capitalize()} CV\nmean position-packet shift: {mean_shift:.2f} m")
        ax.set_xlabel("MAE (m)")
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)

    axes[0].set_yticks(np.arange(len(df[df["split_scheme"] == "random"])))
    axes[0].set_yticklabels(df[df["split_scheme"] == "random"]["pair_label"].tolist(), fontsize=8)
    axes[0].set_ylabel("Model | Modality")

    fig.text(0.5, 0.015, "Markers: circle = packet-level MAE, square = position-level MAE", ha="center", fontsize=9)
    fig.suptitle("Packet-vs-position robustness check (ESP32 production, 4m grid)", y=1.02, fontsize=12)
    _save_figure(fig, "figure10_packet_vs_position_robustness.png")


def main() -> None:
    sns.set_theme(style="whitegrid")
    entries = _read_experiment_matrix()
    build_cross_run_effect_size_heatmap(entries)
    build_cdf_threshold_drop_summary(entries)
    build_packet_vs_position_robustness()


if __name__ == "__main__":
    main()
