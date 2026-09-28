"""Screen the eleven model families on the full 45-feature table, under the 30-day protocol.

Design-B growing window: ~12 monthly partitions, each a 30-day test block (720 h), `gap = 24`
to purge the train/test overlap. One Optuna search per model (diagnostic budget by default,
`--deep` for the citable re-run). Writes one row per model plus a Wilcoxon signed-rank test on
the absolute errors of the top-3 by pooled MAE.

    python3 src/experiments/fase1/s01_screen_45feat.py [--smoke] [--deep] [--models a,b,...]

`best_params` from here feed s02 (feature rankings fit a model per family before ranking it).
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402

from water_prediction.application.use_cases.evaluate_forecast import evaluate_forecast  # noqa: E402
from water_prediction.application.use_cases.tune_and_train import tune_and_train  # noqa: E402
from water_prediction.domain.services.metrics import wilcoxon_signed_rank  # noqa: E402
from water_prediction.domain.services.time_series_split import growing_window_splits  # noqa: E402
from water_prediction.infrastructure.adapters.model_zoo import MODEL_ZOO  # noqa: E402
from water_prediction.infrastructure.adapters.optuna_tuner import OptunaTuner  # noqa: E402

OUT = cfg.RESULTS_DIR / "germany_screen_45feat.csv"
OUT_WILCOXON = cfg.RESULTS_DIR / "germany_screen_45feat_wilcoxon.csv"
OUT_SMOKE = cfg.RESULTS_DIR / "_smoke_screen_45feat.csv"


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def _abs_errors(model_name: str, params: dict, X, y, splits) -> tuple:
    result = evaluate_forecast(
        model_factory=lambda: MODEL_ZOO[model_name].factory(params),
        X=X,
        y=y,
        horizon=cfg.HORIZON,
        step=1,
        min_train_size=splits[0].train_end,
        splits=splits,
    )
    return abs(result.pooled_y_true - result.pooled_y_pred), result.pooled_metrics["mae"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="2 models, 2 trials, tiny")
    ap.add_argument("--deep", action="store_true", help="citable budget (min50/pat30/max200)")
    ap.add_argument("--models", type=str, default=None, help="comma-separated subset")
    args = ap.parse_args()

    global OUT
    budget = cfg.CITABLE_BUDGET if args.deep else cfg.SCREEN_BUDGET
    models = cfg.ALL_MODELS
    if args.models:
        models = [m.strip() for m in args.models.split(",")]
    if args.smoke:
        models = models[:2]
        budget = dict(min_trials=2, patience=1, max_trials=2)
        OUT = OUT_SMOKE
        OUT.unlink(missing_ok=True)

    X, y = cfg.load_full_features()
    if args.smoke:
        X, y = cfg.smoke_slice(X, y)
        min_train = cfg.SMOKE["min_train"]
        test_size, gap, step = cfg.SMOKE["test_size"], cfg.SMOKE["gap"], cfg.SMOKE["step"]
    else:
        min_train = cfg.design_b_min_train_size(X.index)
        test_size, gap, step = cfg.TEST_SIZE, cfg.GAP, cfg.SCREEN_STEP

    splits = growing_window_splits(
        len(X),
        horizon=cfg.HORIZON,
        step=step,
        min_train_size=min_train,
        test_size=test_size,
        gap=gap,
    )
    print(
        f"rows={len(X)} min_train={min_train} n_partitions={len(splits)} "
        f"first_test={X.index[splits[0].test_start]} last_test_end={X.index[splits[-1].test_end - 1]}"
    )

    done = set()
    if OUT.exists():
        done = set(pd.read_csv(OUT)["model"])

    suffix = "_deep" if args.deep else ""
    for name in models:
        if name in done:
            print(f"skip {name} (done)")
            continue
        print(f"\n=== {name} ===", flush=True)
        t0 = time.perf_counter()
        tuner = OptunaTuner(
            param_space=MODEL_ZOO[name].param_space,
            seed=42,
            min_trials=budget["min_trials"],
            patience=budget["patience"],
            storage=cfg.studies_db(args.smoke),
            study_name=f"{name}_screen45_b30d{suffix}",
        )
        res = tune_and_train(
            tuner=tuner,
            model_factory_from_params=MODEL_ZOO[name].factory,
            X=X,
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
            "ranking": "none",
            "k": 45,
            "n_features": X.shape[1],
            "n_trials_run": res.n_trials_run,
            "tuning_seconds": round(res.tuning_seconds, 2),
            "pooled_mae": round(cv.pooled_metrics["mae"], 4),
            "pooled_rmse": round(cv.pooled_metrics["rmse"], 4),
            "pooled_peak_mae_p95": round(cv.pooled_metrics["peak_mae_p95"], 4),
            "pooled_mean_error": round(cv.pooled_metrics["mean_error"], 4),
            "std_mae": round(cv.std_metrics["mae"], 4),
            "best_params": res.best_params,
        }
        _append(OUT, row)
        print(row, f"({time.perf_counter() - t0:.0f}s)", flush=True)

    # --- Wilcoxon on the top-3 by pooled MAE ---
    table = pd.read_csv(OUT)
    table = table[~table["model"].isin(["naive_persistence", "naive_weekly"])]
    top3 = table.nsmallest(3, "pooled_mae")["model"].tolist()
    if len(top3) == 3 and not args.smoke:
        import ast

        errs = {}
        for m in top3:
            p = ast.literal_eval(table.set_index("model").loc[m, "best_params"])
            errs[m], _ = _abs_errors(m, p, X, y, splits)
        for challenger in top3[1:]:
            w = wilcoxon_signed_rank(errs[top3[0]], errs[challenger])
            _append(
                OUT_WILCOXON,
                {
                    "comparison": f"{top3[0]}_vs_{challenger}",
                    "statistic": w.statistic,
                    "p_value": w.p_value,
                },
            )
        print(f"\nWilcoxon written for {top3[0]} vs {top3[1:]}")

    print("\nDone.")


if __name__ == "__main__":
    main()
