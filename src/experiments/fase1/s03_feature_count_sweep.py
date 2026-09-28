"""Per-model feature-count sweep on the 30-day protocol.

For each sweep model and each ranking it has in `fase1_feature_sets.json`, tune it at every K in
`K_VALUES` (Design-B growing window, diagnostic Optuna budget, seed 42). This is what settles
"is the MLP unfairly disadvantaged by a tree-derived ranking" and "was GradientBoosting dropped
prematurely" — each model is swept on *its own* ranking, not a shared one.

At K=45 every ranking is the full table, so it is evaluated once as ranking `all`.

    python3 src/experiments/fase1/s03_feature_count_sweep.py [--smoke] [--models a,b]

Resumable: skips any `(model, ranking, k)` already in the output CSV.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402

from water_prediction.application.use_cases.tune_and_train import tune_and_train  # noqa: E402
from water_prediction.domain.services.feature_selection import select_columns  # noqa: E402
from water_prediction.infrastructure.adapters.feature_set_repository import (  # noqa: E402
    FeatureSetRepository,
)
from water_prediction.infrastructure.adapters.model_zoo import MODEL_ZOO  # noqa: E402
from water_prediction.infrastructure.adapters.optuna_tuner import OptunaTuner  # noqa: E402

OUT = cfg.RESULTS_DIR / "fase1_feature_sweep.csv"
OUT_SMOKE = cfg.RESULTS_DIR / "_smoke_feature_sweep.csv"


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--models", type=str, default=None)
    args = ap.parse_args()

    out = OUT_SMOKE if args.smoke else OUT
    models = cfg.SWEEP_MODELS if not args.models else [m.strip() for m in args.models.split(",")]
    budget = dict(min_trials=2, patience=1, max_trials=2) if args.smoke else cfg.SCREEN_BUDGET
    json_path = (
        cfg.RESULTS_DIR / "_smoke_feature_sets.json" if args.smoke else cfg.FEATURE_SETS_JSON
    )
    repo = FeatureSetRepository(json_path)

    X, y = cfg.load_full_features()
    if args.smoke:
        X, y = cfg.smoke_slice(X, y)
        min_train, test_size, gap, step = (
            cfg.SMOKE["min_train"],
            cfg.SMOKE["test_size"],
            cfg.SMOKE["gap"],
            cfg.SMOKE["step"],
        )
        k_values = [17, 25]
    else:
        min_train = cfg.design_b_min_train_size(X.index)
        test_size, gap, step = cfg.TEST_SIZE, cfg.GAP, cfg.SCREEN_STEP
        k_values = cfg.K_VALUES

    done = set()
    if out.exists():
        prev = pd.read_csv(out)
        done = set(zip(prev["model"], prev["ranking"], prev["k"], strict=True))

    for name in models:
        rankings = ["permutation"]
        try:
            if repo.has(name, "shap", k_values[0]):
                rankings.append("shap")
        except Exception:  # noqa: BLE001
            pass

        for k in k_values:
            for ranking in ["all"] if k >= X.shape[1] else rankings:
                if (name, ranking, k) in done:
                    print(f"skip {name} {ranking} k={k}")
                    continue
                if ranking == "all":
                    X_k = X
                else:
                    try:
                        X_k = select_columns(X, repo.load(name, ranking, k))
                    except KeyError:
                        print(f"no feature set for {name}/{ranking}/{k} — run s02")
                        continue

                print(f"\n=== {name} {ranking} k={X_k.shape[1]} ===", flush=True)
                t0 = time.perf_counter()
                tuner = OptunaTuner(
                    param_space=MODEL_ZOO[name].param_space,
                    seed=42,
                    min_trials=budget["min_trials"],
                    patience=budget["patience"],
                    storage=cfg.studies_db(args.smoke),
                    study_name=f"{name}_{ranking}_k{k}_b30d",
                )
                res = tune_and_train(
                    tuner=tuner,
                    model_factory_from_params=MODEL_ZOO[name].factory,
                    X=X_k,
                    y=y,
                    horizon=cfg.HORIZON,
                    step=step,
                    min_train_size=min_train,
                    n_trials=budget["max_trials"],
                    evaluate_kwargs={"test_size": test_size, "gap": gap},
                )
                cv = res.cv_result
                row = {
                    "model": name,
                    "ranking": ranking,
                    "k": k,
                    "n_features": X_k.shape[1],
                    "seed": 42,
                    "n_trials_run": res.n_trials_run,
                    "tuning_seconds": round(res.tuning_seconds, 2),
                    "pooled_mae": round(cv.pooled_metrics["mae"], 4),
                    "pooled_peak_mae_p95": round(cv.pooled_metrics["peak_mae_p95"], 4),
                    "std_mae": round(cv.std_metrics["mae"], 4),
                    "best_params": res.best_params,
                }
                _append(out, row)
                print(row, f"({time.perf_counter() - t0:.0f}s)", flush=True)

    print("\nDone.")


if __name__ == "__main__":
    main()
