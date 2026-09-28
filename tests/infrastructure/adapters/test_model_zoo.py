import numpy as np
import optuna
import pytest

from water_prediction.domain.ports.forecast_model import ForecastModel
from water_prediction.infrastructure.adapters.model_zoo import MODEL_ZOO

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _sample_params(name: str) -> dict:
    """A real Optuna trial from a seeded study — so `suggest_*` calls actually return a value,
    unlike a `FixedTrial` with no preset values."""
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    trial = study.ask()
    return MODEL_ZOO[name].param_space(trial)


_EXPECTED = {
    "xgboost",
    "lightgbm",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "hist_gb",
    "ridge",
    "elastic_net",
    "knn",
    "linear_svr",
    "mlp",
}


def test_zoo_has_exactly_the_eleven_documented_families():
    assert set(MODEL_ZOO) == _EXPECTED
    assert all(spec.cost_tier in {"cheap", "medium", "expensive"} for spec in MODEL_ZOO.values())


@pytest.mark.parametrize("name", sorted(_EXPECTED))
def test_each_param_space_returns_a_dict_of_hyperparameters(name):
    params = _sample_params(name)
    assert isinstance(params, dict) and params


@pytest.mark.parametrize("name", sorted(_EXPECTED))
def test_each_factory_builds_a_forecast_model_that_fits_and_predicts(name):
    spec = MODEL_ZOO[name]
    params = _sample_params(name)

    model = spec.factory(params)
    assert isinstance(model, ForecastModel)

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5))
    y = X[:, 0] * 2.0 + rng.normal(scale=0.1, size=40)
    model.fit(X, y)
    preds = model.predict(X[:10])
    assert np.asarray(preds).shape == (10,)
