from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathsConfig:
    raw_data_path: Path
    processed_dir: Path
    results_dir: Path
    figures_dir: Path
    tables_dir: Path


@dataclass(frozen=True)
class SchemaConfig:
    id_col: str
    timestamp_col: str
    floor_col: str
    x_col: str
    y_col: str
    explicit_rssi_cols: list[str]
    explicit_ftm_cols: list[str]
    rssi_prefixes: list[str]
    ftm_prefixes: list[str]
    rtt_unit: str


@dataclass(frozen=True)
class PreprocessingConfig:
    rssi_noise_floor_dbm: float
    coordinate_scale_m_per_unit: float
    min_valid_ftm_distance_m: float
    max_valid_ftm_distance_m: float
    enable_spatial_ftm_imputation: bool
    ftm_spatial_radius_m: float
    subsample_per_position: int = 0
    floor_exclusions: list[str] | None = None


@dataclass(frozen=True)
class SpatialCVConfig:
    grid_sizes_m: list[float]
    min_samples_per_block: int
    use_buffer: bool
    buffer_radius_m: float


@dataclass(frozen=True)
class RandomCVConfig:
    n_repeats: int
    random_state: int
    match_spatial_fold_count: bool
    fallback_n_splits: int
    group_by_position: bool


@dataclass(frozen=True)
class ModelsConfig:
    include_models: list[str]
    inner_cv_splits: int
    n_iter_search: int
    random_state: int
    n_jobs: int


@dataclass(frozen=True)
class ExperimentConfig:
    modalities: list[str]
    target_cols: list[str]
    hybrid_feature_ablation: list[int] | None = None  # e.g. [2, 4, 6] = drop top-N RSSI features from hybrid


@dataclass(frozen=True)
class StatisticsConfig:
    bootstrap_iterations: int
    random_state: int


@dataclass(frozen=True)
class PipelineConfig:
    paths: PathsConfig
    schema: SchemaConfig
    preprocessing: PreprocessingConfig
    spatial_cv: SpatialCVConfig
    random_cv: RandomCVConfig
    models: ModelsConfig
    experiment: ExperimentConfig
    statistics: StatisticsConfig


def _validate_config(cfg: PipelineConfig) -> None:
    if cfg.schema.rtt_unit not in {"ns", "ps", "us", "mm"}:
        raise ValueError("schema.rtt_unit must be one of: ns, ps, us, mm")

    if cfg.preprocessing.min_valid_ftm_distance_m <= 0:
        raise ValueError("preprocessing.min_valid_ftm_distance_m must be > 0")
    if cfg.preprocessing.max_valid_ftm_distance_m <= cfg.preprocessing.min_valid_ftm_distance_m:
        raise ValueError("preprocessing.max_valid_ftm_distance_m must be greater than min_valid_ftm_distance_m")

    if not cfg.spatial_cv.grid_sizes_m or any(g <= 0 for g in cfg.spatial_cv.grid_sizes_m):
        raise ValueError("spatial_cv.grid_sizes_m must be a non-empty list of positive values")
    if cfg.spatial_cv.min_samples_per_block < 1:
        raise ValueError("spatial_cv.min_samples_per_block must be >= 1")

    if cfg.random_cv.n_repeats < 1:
        raise ValueError("random_cv.n_repeats must be >= 1")
    if cfg.random_cv.fallback_n_splits < 2:
        raise ValueError("random_cv.fallback_n_splits must be >= 2")

    if cfg.models.inner_cv_splits < 2:
        raise ValueError("models.inner_cv_splits must be >= 2")
    if cfg.models.n_iter_search < 1:
        raise ValueError("models.n_iter_search must be >= 1")

    allowed_modalities = {"rssi", "ftm", "hybrid"}
    if not cfg.experiment.modalities:
        raise ValueError("experiment.modalities must not be empty")
    unknown_modalities = [m for m in cfg.experiment.modalities if m not in allowed_modalities]
    if unknown_modalities:
        raise ValueError(f"Unsupported modalities in config: {unknown_modalities}")

    if len(cfg.experiment.target_cols) != 2:
        raise ValueError("experiment.target_cols must contain exactly two coordinates, e.g., [x, y]")

    if cfg.statistics.bootstrap_iterations < 100:
        raise ValueError("statistics.bootstrap_iterations must be >= 100")


def _resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base_dir / path)


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    raise ValueError(f"Expected list value, got: {type(value)}")


def load_config(config_path: str | Path) -> PipelineConfig:
    cfg_path = Path(config_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    base = cfg_path.parent.parent.parent if cfg_path.parent.name == "configs" else cfg_path.parent

    paths = raw["paths"]
    path_cfg = PathsConfig(
        raw_data_path=_resolve_path(base, paths["raw_data_path"]),
        processed_dir=_resolve_path(base, paths["processed_dir"]),
        results_dir=_resolve_path(base, paths["results_dir"]),
        figures_dir=_resolve_path(base, paths["figures_dir"]),
        tables_dir=_resolve_path(base, paths["tables_dir"]),
    )

    schema_raw = raw["schema"]
    schema_cfg = SchemaConfig(
        id_col=str(schema_raw["id_col"]),
        timestamp_col=str(schema_raw["timestamp_col"]),
        floor_col=str(schema_raw["floor_col"]),
        x_col=str(schema_raw["x_col"]),
        y_col=str(schema_raw["y_col"]),
        explicit_rssi_cols=_as_list(schema_raw.get("explicit_rssi_cols")),
        explicit_ftm_cols=_as_list(schema_raw.get("explicit_ftm_cols")),
        rssi_prefixes=_as_list(schema_raw.get("rssi_prefixes", ["rssi_"])),
        ftm_prefixes=_as_list(schema_raw.get("ftm_prefixes", ["ftm_", "rtt_"])),
        rtt_unit=str(schema_raw.get("rtt_unit", "ns")).lower(),
    )

    pp_raw = raw["preprocessing"]
    raw_exclusions = pp_raw.get("floor_exclusions")
    floor_exclusions = _as_list(raw_exclusions) if raw_exclusions else None

    pp_cfg = PreprocessingConfig(
        rssi_noise_floor_dbm=float(pp_raw["rssi_noise_floor_dbm"]),
        coordinate_scale_m_per_unit=float(pp_raw["coordinate_scale_m_per_unit"]),
        min_valid_ftm_distance_m=float(pp_raw["min_valid_ftm_distance_m"]),
        max_valid_ftm_distance_m=float(pp_raw["max_valid_ftm_distance_m"]),
        enable_spatial_ftm_imputation=bool(pp_raw["enable_spatial_ftm_imputation"]),
        ftm_spatial_radius_m=float(pp_raw["ftm_spatial_radius_m"]),
        subsample_per_position=int(pp_raw.get("subsample_per_position", 0)),
        floor_exclusions=floor_exclusions,
    )

    scv_raw = raw["spatial_cv"]
    scv_cfg = SpatialCVConfig(
        grid_sizes_m=[float(v) for v in scv_raw["grid_sizes_m"]],
        min_samples_per_block=int(scv_raw["min_samples_per_block"]),
        use_buffer=bool(scv_raw["use_buffer"]),
        buffer_radius_m=float(scv_raw["buffer_radius_m"]),
    )

    rcv_raw = raw["random_cv"]
    rcv_cfg = RandomCVConfig(
        n_repeats=int(rcv_raw["n_repeats"]),
        random_state=int(rcv_raw["random_state"]),
        match_spatial_fold_count=bool(rcv_raw["match_spatial_fold_count"]),
        fallback_n_splits=int(rcv_raw["fallback_n_splits"]),
        group_by_position=bool(rcv_raw.get("group_by_position", True)),
    )

    m_raw = raw["models"]
    m_cfg = ModelsConfig(
        include_models=_as_list(m_raw["include_models"]),
        inner_cv_splits=int(m_raw["inner_cv_splits"]),
        n_iter_search=int(m_raw["n_iter_search"]),
        random_state=int(m_raw["random_state"]),
        n_jobs=int(m_raw["n_jobs"]),
    )

    exp_raw = raw["experiment"]
    hfa_raw = exp_raw.get("hybrid_feature_ablation")
    hybrid_feature_ablation = [int(v) for v in hfa_raw] if hfa_raw else None
    exp_cfg = ExperimentConfig(
        modalities=_as_list(exp_raw["modalities"]),
        target_cols=_as_list(exp_raw["target_cols"]),
        hybrid_feature_ablation=hybrid_feature_ablation,
    )

    st_raw = raw["statistics"]
    st_cfg = StatisticsConfig(
        bootstrap_iterations=int(st_raw["bootstrap_iterations"]),
        random_state=int(st_raw["random_state"]),
    )

    cfg = PipelineConfig(
        paths=path_cfg,
        schema=schema_cfg,
        preprocessing=pp_cfg,
        spatial_cv=scv_cfg,
        random_cv=rcv_cfg,
        models=m_cfg,
        experiment=exp_cfg,
        statistics=st_cfg,
    )
    _validate_config(cfg)
    return cfg


def ensure_output_dirs(cfg: PipelineConfig) -> None:
    cfg.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.results_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.figures_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.tables_dir.mkdir(parents=True, exist_ok=True)
