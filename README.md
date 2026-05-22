# Spatial Optimism Inflation in WiFi Indoor Positioning

Code and data for the study *"A Two-Axis Audit of WiFi Indoor Positioning
Benchmarks: Spatial Optimism Inflation across RSSI, FTM, and Hybrid Modalities."*

The project audits how grouped / random cross-validation inflates reported
indoor-positioning accuracy compared with leakage-safe **spatial-block**
cross-validation, across RSSI, FTM, and hybrid sensing modalities.

## Repository Scope

This repository contains the **code, experiment configs, datasets, results, and
paper figures/tables** needed to reproduce the study. The LaTeX manuscript source
(`latex/`, `references.bib`) and the `deprecated/` archive of superseded files are
maintained locally and are intentionally **not** published here.

## Project Layout

- `src/ftm_spatial_overfitting/` — Python package: data processing, spatial
  cross-validation, modeling, metrics, statistics, figures, and the CLI entrypoint.
- `tests/` — Unit and regression tests for the pipeline.
- `experiments/configs/` — Frozen YAML experiment definitions (production,
  external validation, and ablation runs).
- `experiments/results_*/` — Exported result artifacts from completed runs.
- `data/` — Raw and processed datasets used by the pipeline.
- `external datasets/` — Third-party datasets used for external validation.
- `ESP32C3_WiFi_FTM_RSSI/` — ESP32 collection source data and related raw assets.
- `paper/` — Exported tables and figures supporting the manuscript.
- `scripts/` — Helper scripts for regenerating analytical figures from frozen results.
- `RUN.md` — Full pipeline reproduction guide.
- `pyproject.toml` / `requirements.txt` — Python package metadata and dependencies.

## Quick Start

```cmd
pip install -r requirements.txt
set PYTHONPATH=src && python -m ftm_spatial_overfitting.cli --config experiments/configs/production.yaml
```

This produces the core paper numbers in `experiments\results_production\`.
See `RUN.md` for the full reproduction (17 experiment runs) and config details.

## Tests

```cmd
set PYTHONPATH=src && pytest
```

## Notes

- Large CSV assets under `external datasets/` and `ESP32C3_WiFi_FTM_RSSI/` are
  tracked with [Git LFS](https://git-lfs.com); install Git LFS before cloning.
- Generated, duplicate, or superseded files are kept under a local `deprecated/`
  folder rather than mixed into the active tree.

## License

Released under the MIT License — see [`LICENSE`](LICENSE).
