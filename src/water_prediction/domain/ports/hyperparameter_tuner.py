from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class TuningResult:
    best_params: dict
    n_trials_run: int


class HyperparameterTuner(ABC):
    """Port: searches for the hyperparameters that minimize an objective function.

    `objective` maps a hyperparameter dict to a score to minimize (e.g. mean CV error); the
    tuner decides how to search the space (grid, random, Bayesian...) and returns the best dict
    found within at most `n_trials` — the search space itself is the adapter's concern, not the
    caller's, so this stays free of any concrete tuning library's types. `n_trials_run` may be
    lower than the `n_trials` requested if the adapter stops early (e.g. no improvement for a
    while); callers that report how much tuning actually happened should use this, not the
    number they asked for.
    """

    @abstractmethod
    def tune(self, objective: Callable[[dict], float], n_trials: int) -> TuningResult:
        raise NotImplementedError
