from water_prediction.infrastructure.adapters.optuna_tuner import OptunaTuner


def test_tune_finds_near_optimal_value_of_a_simple_convex_objective():
    def param_space(trial):
        return {"x": trial.suggest_float("x", -10.0, 10.0)}

    def objective(params: dict) -> float:
        return (params["x"] - 3.0) ** 2

    tuner = OptunaTuner(param_space=param_space, min_trials=50, patience=50)
    result = tuner.tune(objective, n_trials=50)

    assert abs(result.best_params["x"] - 3.0) < 0.5
    assert result.n_trials_run == 50


def test_tune_respects_maximize_direction():
    def param_space(trial):
        return {"x": trial.suggest_float("x", -10.0, 10.0)}

    def objective(params: dict) -> float:
        return -((params["x"] - 3.0) ** 2)

    tuner = OptunaTuner(param_space=param_space, direction="maximize", min_trials=50, patience=50)
    result = tuner.tune(objective, n_trials=50)

    assert abs(result.best_params["x"] - 3.0) < 0.5


def test_tune_is_reproducible_given_the_same_seed():
    def param_space(trial):
        return {"x": trial.suggest_float("x", -10.0, 10.0)}

    def objective(params: dict) -> float:
        return (params["x"] - 3.0) ** 2

    result_a = OptunaTuner(param_space=param_space, seed=7).tune(objective, n_trials=20)
    result_b = OptunaTuner(param_space=param_space, seed=7).tune(objective, n_trials=20)

    assert result_a.best_params == result_b.best_params


def test_tune_stops_early_once_min_trials_and_patience_are_satisfied():
    def param_space(trial):
        return {"x": trial.suggest_float("x", -10.0, 10.0)}

    def constant_objective(params: dict) -> float:
        return 1.0  # never improves after the first trial, by construction

    tuner = OptunaTuner(param_space=param_space, min_trials=5, patience=3)
    result = tuner.tune(constant_objective, n_trials=50)

    assert result.n_trials_run == 5  # stalled counter already >= patience by trial 5


def test_tune_never_stops_before_min_trials_even_if_stalled():
    def param_space(trial):
        return {"x": trial.suggest_float("x", -10.0, 10.0)}

    def constant_objective(params: dict) -> float:
        return 1.0

    tuner = OptunaTuner(param_space=param_space, min_trials=12, patience=3)
    result = tuner.tune(constant_objective, n_trials=50)

    assert result.n_trials_run == 12


def test_tune_resumes_from_persistent_storage_instead_of_rerunning_completed_trials(tmp_path):
    """A model's search space might turn out too narrow after the fact — widening it and
    re-running should pick up from where the study left off (more trials, not from scratch)."""
    storage = f"sqlite:///{tmp_path / 'studies.db'}"
    call_count = {"n": 0}

    def param_space(trial):
        return {"x": trial.suggest_float("x", -10.0, 10.0)}

    def constant_objective(params: dict) -> float:
        call_count["n"] += 1
        return 1.0

    first = OptunaTuner(
        param_space=param_space,
        storage=storage,
        study_name="resumable",
        min_trials=20,
        patience=20,
    )
    result_first = first.tune(constant_objective, n_trials=5)
    assert result_first.n_trials_run == 5
    assert call_count["n"] == 5

    second = OptunaTuner(
        param_space=param_space,
        storage=storage,
        study_name="resumable",
        min_trials=20,
        patience=20,
    )
    result_second = second.tune(constant_objective, n_trials=8)

    assert result_second.n_trials_run == 8
    assert call_count["n"] == 8  # only 3 new objective evaluations, not 8 from scratch
