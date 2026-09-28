"""CQR (conformalized quantile regression) on the 30-day protocol.

Both reference engines (XGBoost native multi-quantile, HistGB stacked) tuned to minimize pooled
CRPS over the full Design-B monthly backtest, alpha = 0.1, three Optuna seeds. With 720-hour test
blocks the PICP confidence interval is far tighter than under the old 24-hour windows, so the
"effective sample ~ 5" caveat mostly goes away.

    python3 src/experiments/fase1/s08_cqr_backtest30d.py [--smoke] [--deep]

Uses each reference model's frozen K feature subset (from _frozen).
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402
from _frozen import frozen_configs  # noqa: E402

from water_prediction.application.use_cases.evaluate_probabilistic_forecast import (  # noqa: E402
    evaluate_probabilistic_forecast,
)
from water_prediction.application.use_cases.tune_and_train import tune_and_train  # noqa: E402
from water_prediction.domain.services.feature_selection import select_columns  # noqa: E402
from water_prediction.infrastructure.adapters.cqr_forecaster import (  # noqa: E402
    CqrForecaster,
    cqr_default_param_space,
    histgb_cqr_default_param_space,
    histgb_quantile_model_factory,
    xgboost_quantile_model_factory,
)
from water_prediction.infrastructure.adapters.model_zoo import MODEL_ZOO  # noqa: E402
from water_prediction.infrastructure.adapters.optuna_tuner import OptunaTuner  # noqa: E402
from water_prediction.infrastructure.adapters.split_conformal_forecaster import (  # noqa: E402
    SplitConformalForecaster,
)

ALPHA = 0.1
OUT = cfg.RESULTS_DIR / "germany_cqr_backtest30d.csv"

_ENGINES = {
    "xgboost": dict(
        factory=lambda p, feats: CqrForecaster(
            xgboost_quantile_model_factory(**p), alpha=ALPHA, calibration_fraction=0.2
        ),
        param_space=cqr_default_param_space,
    ),
    "hist_gb": dict(
        factory=lambda p, feats: CqrForecaster(
            histgb_quantile_model_factory(random_state=0, **p),
            alpha=ALPHA,
            calibration_fraction=0.2,
        ),
        param_space=histgb_cqr_default_param_space,
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--deep", action="store_true")
    args = ap.parse_args()

    out = cfg.RESULTS_DIR / "_smoke_cqr.csv" if args.smoke else OUT
    budget = (
        dict(min_trials=2, patience=1, max_trials=2)
        if args.smoke
        else (cfg.CITABLE_BUDGET if args.deep else cfg.DIAGNOSTIC_BUDGET)
    )
    seeds = [42] if args.smoke else cfg.SEEDS

    X, y = cfg.load_full_features()
    if args.smoke:
        X, y = cfg.smoke_slice(X, y)
        min_train, test_size, gap, step = (
            cfg.SMOKE["min_train"],
            cfg.SMOKE["test_size"],
            cfg.SMOKE["gap"],
            cfg.SMOKE["step"],
        )
    else:
        min_train = cfg.design_b_min_train_size(X.index)
        test_size, gap, step = cfg.TEST_SIZE, cfg.GAP, cfg.DESIGN_B_STEP

    done = set()
    if out.exists():
        prev = pd.read_csv(out)
        done = set(zip(prev["model"], prev["seed"], strict=True))

    ev_kwargs = {"alpha": ALPHA, "test_size": test_size, "gap": gap}
    for model, (ranking, _k, bp, feats) in frozen_configs(smoke=args.smoke).items():
        X_k = select_columns(X, feats)

        if model not in _ENGINES:
            # No native quantile model (the MLP): split-conformal on the frozen point forecaster.
            # Constant-width interval, no Optuna, canonical seed 42 only.
            label = f"{model}_conformal"
            if (label, 42) in done:
                print(f"skip {label} seed42")
                continue
            t0 = time.perf_counter()
            res = evaluate_probabilistic_forecast(
                model_factory=lambda p=bp, m=model: SplitConformalForecaster(
                    MODEL_ZOO[m].factory(p, seed=42), alpha=ALPHA, calibration_fraction=0.2
                ),
                X=X_k,
                y=y,
                horizon=cfg.HORIZON,
                step=step,
                min_train_size=min_train,
                **ev_kwargs,
            )
            m = res.pooled_metrics
            row = {
                "model": label,
                "ranking": ranking,
                "k": X_k.shape[1],
                "n_features": X_k.shape[1],
                "seed": 42,
                "n_trials_run": 0,
                "pooled_picp": round(m["picp"], 4),
                "pooled_pinaw": round(m["pinaw"], 4),
                "pooled_crps": round(m["crps"], 4),
                "best_params": bp,
            }
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(row, f"({time.perf_counter() - t0:.0f}s)", flush=True)
            continue

        eng = _ENGINES[model]
        for seed in seeds:
            if (f"{model}_cqr", seed) in done:
                print(f"skip {model}_cqr seed{seed}")
                continue
            t0 = time.perf_counter()
            tuner = OptunaTuner(
                param_space=eng["param_space"],
                seed=seed,
                min_trials=budget["min_trials"],
                patience=budget["patience"],
                storage=cfg.studies_db(args.smoke),
                study_name=f"{model}_cqr_seed{seed}_b30d",
            )
            res = tune_and_train(
                tuner=tuner,
                model_factory_from_params=lambda p, _e=eng, _f=feats: _e["factory"](p, _f),
                X=X_k,
                y=y,
                horizon=cfg.HORIZON,
                step=step,
                min_train_size=min_train,
                n_trials=budget["max_trials"],
                metric=lambda r: r.pooled_metrics["crps"],
                evaluate_fn=evaluate_probabilistic_forecast,
                evaluate_kwargs={"alpha": ALPHA, "test_size": test_size, "gap": gap},
            )
            m = res.cv_result.pooled_metrics
            row = {
                "model": f"{model}_cqr",
                "ranking": ranking,
                "k": X_k.shape[1],
                "n_features": X_k.shape[1],
                "seed": seed,
                "n_trials_run": res.n_trials_run,
                "pooled_picp": round(m["picp"], 4),
                "pooled_pinaw": round(m["pinaw"], 4),
                "pooled_crps": round(m["crps"], 4),
                "best_params": res.best_params,
            }
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(row, f"({time.perf_counter() - t0:.0f}s)", flush=True)

    print("\nDone.")


if __name__ == "__main__":
    main()
