from __future__ import annotations

from dataclasses import dataclass

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: object
    param_distributions: dict[str, list]


def _make_knn() -> ModelSpec:
    est = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", KNeighborsRegressor(weights="distance")),
        ]
    )
    params = {
        "regressor__n_neighbors": [3, 5, 7, 9, 11, 15],
        "regressor__p": [1, 2],
        "regressor__leaf_size": [20, 30, 50],
    }
    return ModelSpec(name="knn", estimator=est, param_distributions=params)


def _make_random_forest(random_state: int) -> ModelSpec:
    est = RandomForestRegressor(random_state=random_state, n_jobs=1)
    params = {
        "n_estimators": [200, 400, 600],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.6, 1.0],
    }
    return ModelSpec(name="random_forest", estimator=est, param_distributions=params)


def _make_xgboost_or_fallback(random_state: int) -> ModelSpec:
    try:
        from xgboost import XGBRegressor

        base = XGBRegressor(
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=1,
            tree_method="hist",
        )
        est = MultiOutputRegressor(base)
        params = {
            "estimator__n_estimators": [200, 400, 600],
            "estimator__max_depth": [4, 6, 8],
            "estimator__learning_rate": [0.03, 0.05, 0.1],
            "estimator__subsample": [0.8, 1.0],
            "estimator__colsample_bytree": [0.8, 1.0],
            "estimator__reg_lambda": [1.0, 3.0, 5.0],
        }
        return ModelSpec(name="xgboost", estimator=est, param_distributions=params)
    except Exception:
        base = HistGradientBoostingRegressor(random_state=random_state)
        est = MultiOutputRegressor(base)
        params = {
            "estimator__learning_rate": [0.03, 0.05, 0.1],
            "estimator__max_depth": [6, 10, None],
            "estimator__max_leaf_nodes": [31, 63, 127],
            "estimator__min_samples_leaf": [20, 30, 50],
        }
        return ModelSpec(name="xgboost", estimator=est, param_distributions=params)


def _make_mlp(random_state: int) -> ModelSpec:
    est = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "regressor",
                MLPRegressor(
                    random_state=random_state,
                    max_iter=500,
                    early_stopping=True,
                    validation_fraction=0.1,
                ),
            ),
        ]
    )
    params = {
        "regressor__hidden_layer_sizes": [(128, 64), (256, 128), (256, 128, 64)],
        "regressor__alpha": [1e-5, 1e-4, 1e-3],
        "regressor__learning_rate_init": [1e-4, 5e-4, 1e-3],
        "regressor__batch_size": [64, 128, 256],
    }
    return ModelSpec(name="mlp", estimator=est, param_distributions=params)


def build_model_specs(include_models: list[str], random_state: int) -> dict[str, ModelSpec]:
    all_specs = {
        "knn": _make_knn(),
        "random_forest": _make_random_forest(random_state=random_state),
        "xgboost": _make_xgboost_or_fallback(random_state=random_state),
        "mlp": _make_mlp(random_state=random_state),
    }

    unknown = [m for m in include_models if m not in all_specs]
    if unknown:
        raise ValueError(f"Unsupported model names in config: {unknown}")

    return {k: v for k, v in all_specs.items() if k in include_models}
