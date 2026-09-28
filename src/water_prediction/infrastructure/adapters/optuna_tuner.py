from collections.abc import Callable

import optuna
from optuna.samplers import TPESampler

from water_prediction.domain.ports.hyperparameter_tuner import HyperparameterTuner, TuningResult

optuna.logging.set_verbosity(optuna.logging.WARNING)


class _EarlyStoppingCallback:
    """Stops the study once at least `min_trials` have run (across this call *and any prior,
    resumed ones* — see `OptunaTuner.storage`) and `patience` trials in a row have failed to
    improve on the study's own best value. Reads `study.best_trial`/`study.trials` directly
    instead of tracking its own running state, so it works correctly whether the study is brand
    new or was just loaded from persistent storage with trials already in it.
    """

    def __init__(self, min_trials: int, patience: int):
        self._min_trials = min_trials
        self._patience = patience

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.value is None or not study.trials:
            return
        trials_since_best = len(study.trials) - 1 - study.best_trial.number
        if len(study.trials) >= self._min_trials and trials_since_best >= self._patience:
            study.stop()


class OptunaTuner(HyperparameterTuner):
    """Adapter: Optuna-backed hyperparameter search (TPE sampler by default).

    `seed` makes the search itself reproducible: without a fixed sampler seed, two runs over the
    same data and search space can return different `best_params`.

    `min_trials`/`patience` implement early stopping: at least `min_trials` trials always run —
    TPE's own default `n_startup_trials` is 10, so fewer trials than that never leaves pure
    random search — then the search stops once `patience` trials in a row fail to improve on the
    best value found so far, instead of always running all the way to `n_trials`.

    `storage`/`study_name`: if both are given, the study is persisted (e.g. to a SQLite file via
    `storage="sqlite:///path/to/studies.db"`) instead of living only in memory. Calling `tune`
    again with the same `storage`/`study_name` **resumes** that study — already-completed trials
    are kept, and `tune(..., n_trials=N)` only runs enough *additional* trials to reach a total of
    `N`, not N more on top. This is what makes it possible to notice a model's search space was
    too narrow, widen `param_space`'s ranges, and re-run just that model picking up from where it
    left off, instead of starting over or throwing away prior trials.
    """

    def __init__(
        self,
        param_space: Callable[[optuna.Trial], dict],
        direction: str = "minimize",
        seed: int = 42,
        min_trials: int = 25,
        patience: int = 15,
        storage: str | None = None,
        study_name: str | None = None,
    ):
        self._param_space = param_space
        self._direction = direction
        self._seed = seed
        self._min_trials = min_trials
        self._patience = patience
        self._storage = storage
        self._study_name = study_name

    def tune(self, objective: Callable[[dict], float], n_trials: int) -> TuningResult:
        def optuna_objective(trial: optuna.Trial) -> float:
            return objective(self._param_space(trial))

        study = optuna.create_study(
            direction=self._direction,
            sampler=TPESampler(seed=self._seed),
            storage=self._storage,
            study_name=self._study_name,
            load_if_exists=self._storage is not None,
        )
        remaining_trials = max(0, n_trials - len(study.trials))
        if remaining_trials > 0:
            callback = _EarlyStoppingCallback(min_trials=self._min_trials, patience=self._patience)
            study.optimize(optuna_objective, n_trials=remaining_trials, callbacks=[callback])
        return TuningResult(best_params=study.best_params, n_trials_run=len(study.trials))
