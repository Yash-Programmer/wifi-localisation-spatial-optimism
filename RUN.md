# How to Run the Pipeline

## Setup

```cmd
pip install -r requirements.txt
```

## Quick Start

```cmd
set PYTHONPATH=src && python -m ftm_spatial_overfitting.cli --config experiments/configs/production.yaml
```

This produces all core paper numbers in `experiments\results_production\`.

---

## Full Reproduction (7 terminals, ~9-10 hrs)

Timed on i7-1360P (12 cores, 16 threads). All configs use n_jobs=3.
Open 7 Command Prompt windows in the project root. Paste one line per window.

### Terminal 1 — Main Results (~9 hrs)

```cmd
set PYTHONPATH=src && python -m ftm_spatial_overfitting.cli --config experiments/configs/production.yaml
```

### Terminal 2 — External Validation (~6 hrs)

```cmd
set PYTHONPATH=src && python -m ftm_spatial_overfitting.cli --config experiments/configs/xufeng_corridor.yaml && python -m ftm_spatial_overfitting.cli --config experiments/configs/xufeng_lecture_theatre.yaml && python -m ftm_spatial_overfitting.cli --config experiments/configs/xufeng_office.yaml
```

### Terminal 3 — Buffer Ablation part 1 (~7 hrs)

```cmd
set PYTHONPATH=src && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_buffer_0.0m.yaml && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_buffer_0.5m.yaml && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_buffer_1.0m.yaml
```

### Terminal 4 — Buffer Ablation part 2 (~9 hrs)

```cmd
set PYTHONPATH=src && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_buffer_1.5m.yaml && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_buffer_2.0m.yaml && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_buffer_2.5m.yaml && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_buffer_3.0m.yaml
```

### Terminal 5 — Grid Size Ablation (~7 hrs)

```cmd
set PYTHONPATH=src && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_grid_2m.yaml && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_grid_8m.yaml && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_grid_10m.yaml
```

### Terminal 6 — Per-AP Ablation (~5 hrs)

```cmd
set PYTHONPATH=src && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_4ap.yaml && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_6ap.yaml
```

### Terminal 7 — Hybrid Feature Ablation (~5 hrs)

```cmd
set PYTHONPATH=src && python -m ftm_spatial_overfitting.cli --config experiments/configs/ablation_hybrid_features.yaml
```

---

## Config Settings Summary

| Config | Models | n_iter | inner_cv | n_jobs | subsample | bootstrap | grids |
|---|---|---|---|---|---|---|---|
| production | KNN, RF, XGB, MLP | 20 | 3 | 3 | 15 | 5000 | 4m, 6m |
| xufeng (x3) | KNN, RF, XGB, MLP | 15 | 3 | 3 | 15 | 2000 | 2m, 4m |
| ablations (x13) | KNN, RF, XGB | 10 | 3 | 3 | 15 | 2000 | varies |

---

## After Running

1. Check `experiments\results_production\colocation_summary.csv` — `samples_ftm_only` should be 0
2. Check `experiments\results_production\fold_metrics.csv` — equal fold counts across modalities
3. Update manuscript tables from `paper\tables\table2_main_results.csv`
4. Recompile:
   ```cmd
   cd latex && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
   ```

---

## What Each Run Produces

| Run | Answers | Key File |
|---|---|---|
| Production | Core RSSI vs FTM comparison | `table2_main_results.csv` |
| XuFeng (x3) | Does the finding hold on different hardware? | `table2_main_results.csv` per env |
| Buffer sweep (x7) | Is 1.5m buffer cherry-picked? | MAE vs buffer radius |
| Grid sweep (x3) | Does the gap grow with holdout distance? | MAE vs grid size |
| AP count (x2) | Is overfitting a dimensionality artifact? | MAE at 4/6/8 APs |
| Hybrid feature drop | Do trees preferentially overfit RSSI? | MAE as top RSSI features removed |
