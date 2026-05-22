import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Add repo root to sys.path so we can import src modules 
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

experiments_dir = Path("experiments")
output_dir = Path("latex") / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Impact Figure 1: Overlaid CDFs (Grid, APs, Buffer)
# ---------------------------------------------------------------------------
def load_predictions(exp_name):
    path = experiments_dir / exp_name / "predictions.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return None

def get_best_model(df, cv_type="spatial", modality="hybrid"):
    for m in ["mlp", "rf", "xgb", "knn"]:
        if len(df[(df["model_name"] == m) & (df["split_scheme"] == cv_type) & (df["modality"] == modality)]) > 0:
            return m
    return None

def plot_cdf_axis(ax, exp_list, labels, title, modality="hybrid", cv_type="spatial"):
    colors = ["#005388", "#C74634", "#4E7C5B", "#7A5C61"] # IBM/editorial colors
    
    for idx, (exp_name, label) in enumerate(zip(exp_list, labels)):
        df = load_predictions(exp_name)
        if df is None:
            print(f"Skipping {exp_name}")
            continue
            
        model = get_best_model(df, cv_type, modality)
        if model is None:
            continue
            
        subset = df[(df["model_name"] == model) & (df["split_scheme"] == cv_type) & (df["modality"] == modality)]
        
        if not subset.empty:
            errors = np.sort(subset["error_m"].dropna())
            cdf = np.arange(1, len(errors) + 1) / len(errors)
            ax.plot(errors, cdf, label=f"{label}", color=colors[idx % len(colors)], linewidth=2.5)
            
    ax.set_title(title, fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel("Spatial Localization Error (m)", fontsize=13, fontweight="medium")
    if ax.get_subplotspec().is_first_col():
        ax.set_ylabel("CDF $P(\mathrm{Error} \leq X)$", fontsize=13, fontweight="medium")
    
    # Improve axes visibility and limits
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis='both', which='major', labelsize=11)
    
    # Grid background improvement
    ax.set_facecolor('#fdfdfd')
    ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.6, color='#d3d3d3')
    ax.legend(loc="lower right", fontsize=12, framealpha=0.9, edgecolor="grey")

def generate_master_cdf():
    sns.set_style("white")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
    
    # 1. Grid Ablation
    grid_exps = ["results_ablation_grid_2m", "results_ablation_grid_8m", "results_ablation_grid_10m"]
    grid_labels = ["2m Grid", "8m Grid", "10m Grid"]
    plot_cdf_axis(axes[0], grid_exps, grid_labels, "A. Grid Size Imposed Leakage")

    # 2. Buffer Ablation
    buffer_exps = ["results_ablation_buffer_0_0", "results_ablation_buffer_1_0", "results_ablation_buffer_2_0", "results_ablation_buffer_3_0"]
    buffer_labels = ["0.0m Buffer", "1.0m Buffer", "2.0m Buffer", "3.0m Buffer"]
    plot_cdf_axis(axes[1], buffer_exps, buffer_labels, "B. Buffer Radius Imposed Gap")

    # 3. AP Count
    ap_exps = ["results_ablation_4ap", "results_ablation_6ap", "results_production"]
    ap_labels = ["4 APs", "6 APs", "8 APs (Production)"]
    plot_cdf_axis(axes[2], ap_exps, ap_labels, "C. Access Point Density Impact")
    
    fig.savefig(output_dir / "master_ablation_cdfs.png", dpi=300, facecolor='white', bbox_inches="tight")
    plt.close(fig)
    print("Saved master_ablation_cdfs.png")

# ---------------------------------------------------------------------------
# Impact Figure 2: The Heatmap Matrix
# ---------------------------------------------------------------------------
def generate_heatmap_matrix():
    
    exps = [
        ("results_ablation_grid_2m", "A. 2m Rectangular Blocks\n(High Leakage Potential)"),
        ("results_ablation_grid_10m", "B. 10m Rectangular Blocks\n(Reduced Leakage)"),
        ("results_ablation_buffer_0_0", "C. 0.0m Exclusion Margin\n(Baseline Spatial Split)"),
        ("results_ablation_buffer_3_0", "D. 3.0m Exclusion Margin\n(Strict Spatial Isolation)")
    ]
    
    sns.set_style("white")
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), constrained_layout=True)
    axes = axes.flatten()
    
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    
    # Use a clean sequential colormap emphasizing high errors in dark red
    cmap = "YlOrRd"
    norm = Normalize(vmin=0, vmax=6) # Cap at 6m for visual contrast across panels
    
    for i, (exp_name, title) in enumerate(exps):
        ax = axes[i]
        
        df = load_predictions(exp_name)
        if df is None:
            ax.set_title(f"{title}\n(Data missing)", fontsize=14, loc="center")
            ax.axis('off')
            continue
            
        model = get_best_model(df)
        if model is None:
            ax.set_title(f"{title}\n(No data)", fontsize=14, loc="center")
            ax.axis('off')
            continue
            
        # specifically pick floor ECS1stFloor
        floor = "ECS1stFloor"
        subset = df[(df["model_name"] == model) & (df["split_scheme"] == "spatial") & 
                    (df["modality"] == "hybrid") & (df["floor"] == floor)]
        
        if subset.empty:
            subset = df[(df["model_name"] == model) & (df["split_scheme"] == "spatial") & 
                        (df["modality"] == "hybrid")]
            if not subset.empty:
               floor = subset["floor"].iloc[0]
               subset = subset[subset["floor"] == floor]
               
        if subset.empty:
            ax.set_title(f"{title}\n(No positional data)", fontsize=14, loc="center")
            ax.axis('off')
            continue
        
        # Hexbin heatmap with higher resolution and clean edges
        hb = ax.hexbin(subset["x_true"], subset["y_true"], C=subset["error_m"], 
                       gridsize=35, cmap=cmap, norm=norm, 
                       reduce_C_function=np.mean, mincnt=1, edgecolors='none', linewidths=0.1)
        
        ax.set_title(title, fontsize=15, fontweight="bold", pad=15)
        ax.set_aspect('equal')
        
        # Clean up axes
        ax.margins(0.02)
        ax.set_xlabel("X coordinate (m)", fontsize=12, fontweight="medium")
        ax.set_ylabel("Y coordinate (m)", fontsize=12, fontweight="medium")
        ax.tick_params(axis='both', which='major', labelsize=10)
        
        # Add a subtle grid behind the hexbins
        ax.set_facecolor('#f8f9fa') # Light gray background to contrast with the colormap
        ax.grid(True, linestyle="--", alpha=0.4, color='white', zorder=0)
        
    # Unified Colorbar
    sm = ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), aspect=30, pad=0.03, shrink=0.8)
    cbar.set_label("Mean Spatial Localization Error (m)", rotation=270, labelpad=25, fontsize=15, fontweight="bold")
    cbar.ax.tick_params(labelsize=12)
    
    fig.savefig(output_dir / "master_ablation_heatmaps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved master_ablation_heatmaps.png")

if __name__ == "__main__":
    generate_master_cdf()
    generate_heatmap_matrix()
