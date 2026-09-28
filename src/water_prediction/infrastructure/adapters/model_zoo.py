"""The eleven model families of the Fase 1 screening, in one place.

Extracted from `notebooks/03_model_comparison.ipynb` so the screening notebook, the feature-count
sweep, the reproducibility checks and any future re-run all share exactly one roster and one set
of Optuna search spaces instead of hand-kept copies drifting apart.

`random_state=0` is fixed (not tuned) on every estimator that takes it, so a model is
deterministic given its `best_params`; the hyperparameter search's own reproducibility comes from
`OptunaTuner(seed=...)`. `n_jobs=4` mirrors the XGBoost adapter's rationale (unbounded thread
pools contended badly on the dev machine).
"""

from collections.abc import Callable
from dataclasses import dataclass

from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR

from water_prediction.domain.ports.forecast_model import ForecastModel
from water_prediction.infrastructure.adapters.lightgbm_forecaster import (
    LightgbmForecaster,
    lightgbm_default_param_space,
)
from water_prediction.infrastructure.adapters.sklearn_forecaster import SklearnForecaster
from water_prediction.infrastructure.adapters.xgboost_forecaster import (
    XgboostForecaster,
    xgboost_default_param_space,
)


@dataclass(frozen=True)
class ModelSpec:
    factory: Callable[..., ForecastModel]  # (params) or (params, seed=...) -> model
    param_space: Callable[[object], dict]
    cost_tier: str  # "cheap" | "medium" | "expensive" — rough per-fit cost on this dataset


def build_mlp(params: dict, seed: int = 0) -> MLPRegressor:
    """Translate Optuna's flat `n_layers`/`units_1`/`units_2` into `hidden_layer_sizes`.
    `max_iter=200` + sklearn `early_stopping=True` (its own convergence stop, distinct from
    Optuna's between-trial early stopping) keep each fit bounded — the MLP is the priciest of
    the eleven per fit. `seed` feeds `random_state` for the multi-seed robustness check."""
    params = dict(params)
    n_layers = params.pop("n_layers")
    units_1 = params.pop("units_1")
    units_2 = params.pop("units_2")
    hidden_layer_sizes = (units_1,) if n_layers == 1 else (units_1, units_2)
    return MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        max_iter=200,
        early_stopping=True,
        random_state=seed,
        **params,
    )


def _scaled(estimator) -> SklearnForecaster:
    return SklearnForecaster(Pipeline([("scaler", StandardScaler()), ("model", estimator)]))


MODEL_ZOO: dict[str, ModelSpec] = {
    "xgboost": ModelSpec(
        factory=lambda p, seed=0: XgboostForecaster(random_state=seed, **p),
        param_space=xgboost_default_param_space,
        cost_tier="medium",
    ),
    "lightgbm": ModelSpec(
        factory=lambda p, seed=0: LightgbmForecaster(random_state=seed, **p),
        param_space=lightgbm_default_param_space,
        cost_tier="cheap",
    ),
    "random_forest": ModelSpec(
        factory=lambda p, seed=0: SklearnForecaster(
            RandomForestRegressor(random_state=seed, n_jobs=4, **p)
        ),
        param_space=lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 100, 300),
            "max_depth": t.suggest_int("max_depth", 5, 20),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
            "max_features": t.suggest_categorical("max_features", ["sqrt", "log2", None]),
        },
        cost_tier="expensive",
    ),
    "extra_trees": ModelSpec(
        factory=lambda p, seed=0: SklearnForecaster(
            ExtraTreesRegressor(random_state=seed, n_jobs=4, **p)
        ),
        param_space=lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 100, 300),
            "max_depth": t.suggest_int("max_depth", 5, 20),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
            "max_features": t.suggest_categorical("max_features", ["sqrt", "log2", None]),
        },
        cost_tier="medium",
    ),
    "gradient_boosting": ModelSpec(
        factory=lambda p, seed=0: SklearnForecaster(
            GradientBoostingRegressor(random_state=seed, **p)
        ),
        param_space=lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 50, 300),
            "max_depth": t.suggest_int("max_depth", 2, 8),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 20),
        },
        cost_tier="expensive",
    ),
    "hist_gb": ModelSpec(
        factory=lambda p, seed=0: SklearnForecaster(
            HistGradientBoostingRegressor(random_state=seed, **p)
        ),
        param_space=lambda t: {
            "max_iter": t.suggest_int("max_iter", 100, 400),
            "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 255),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "l2_regularization": t.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 50),
        },
        cost_tier="medium",
    ),
    "ridge": ModelSpec(
        factory=lambda p, seed=0: _scaled(Ridge(**p)),
        param_space=lambda t: {"alpha": t.suggest_float("alpha", 1e-3, 100.0, log=True)},
        cost_tier="cheap",
    ),
    "elastic_net": ModelSpec(
        # precompute + random selection: ElasticNet's default solver measured ~630s/fit on this
        # collinear 45-feature table, which would be ~22h at the real trial budget.
        factory=lambda p, seed=0: _scaled(
            ElasticNet(
                max_iter=1000,
                tol=1e-2,
                precompute=True,
                selection="random",
                random_state=seed,
                **p,
            )
        ),
        param_space=lambda t: {
            "alpha": t.suggest_float("alpha", 1e-4, 10.0, log=True),
            "l1_ratio": t.suggest_float("l1_ratio", 0.0, 1.0),
        },
        cost_tier="cheap",
    ),
    "knn": ModelSpec(
        factory=lambda p, seed=0: _scaled(KNeighborsRegressor(n_jobs=4, **p)),
        param_space=lambda t: {
            "n_neighbors": t.suggest_int("n_neighbors", 3, 40),
            "weights": t.suggest_categorical("weights", ["uniform", "distance"]),
            "p": t.suggest_int("p", 1, 2),
        },
        cost_tier="cheap",
    ),
    "linear_svr": ModelSpec(
        # kernel SVR (RBF) is O(n^2)-O(n^3), infeasible here; LinearSVR is the practical SVM
        # representative.
        factory=lambda p, seed=0: _scaled(LinearSVR(max_iter=5000, random_state=seed, **p)),
        param_space=lambda t: {
            "C": t.suggest_float("C", 1e-2, 100.0, log=True),
            "epsilon": t.suggest_float("epsilon", 0.0, 1.0),
            "loss": t.suggest_categorical(
                "loss", ["epsilon_insensitive", "squared_epsilon_insensitive"]
            ),
        },
        cost_tier="cheap",
    ),
    "mlp": ModelSpec(
        factory=lambda p, seed=0: _scaled(build_mlp(p, seed)),
        param_space=lambda t: {
            "n_layers": t.suggest_int("n_layers", 1, 2),
            "units_1": t.suggest_int("units_1", 16, 96),
            "units_2": t.suggest_int("units_2", 8, 64),
            "alpha": t.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "learning_rate_init": t.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        },
        cost_tier="expensive",
    ),
}
