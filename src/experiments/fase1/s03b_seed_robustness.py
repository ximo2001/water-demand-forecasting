"""Cheap multi-seed robustness check on the sweep's frozen configs, before spending the deep
re-tune budget.

For each candidate (model, ranking, K), take the `best_params` the sweep already found and just
re-evaluate them across three seeds on the full Design-B backtest (~12 partitions, no Optuna).
This answers "does the MLP's K=29 dip survive a seed change" for a couple of CPU-hours instead of
the days a deep 3-seed re-tune would cost. The project has been bitten by a lucky K before
(HistGB K=17, previous protocol), so no headline config goes downstream without this.

    python3 src/experiments/fase1/s03b_seed_robustness.py [--smoke] [--configs mlp:permutation:29,...]

Default candidate list: the argmin-MAE config of each sweep model, plus the runner-up ranking for
mlp and extra_trees (their two rankings gave genuinely different feature sets).
"""

import argparse
import ast
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402

from water_prediction.application.use_cases.evaluate_forecast import evaluate_forecast  # noqa: E402
from water_prediction.domain.services.feature_selection import select_columns  # noqa: E402
from water_prediction.infrastructure.adapters.feature_set_repository import (  # noqa: E402
    FeatureSetRepository,
)
from water_prediction.infrastructure.adapters.model_zoo import MODEL_ZOO  # noqa: E402

SWEEP_CSV = cfg.RESULTS_DIR / "fase1_feature_sweep.csv"
OUT = cfg.RESULTS_DIR / "fase1_seed_robustness.csv"

DEFAULT_CONFIGS = [
    ("mlp", "permutation", 29),
    ("mlp", "shap", 21),
    ("extra_trees", "permutation", 29),
    ("extra_trees", "shap", 21),
    ("xgboost", "permutation", 17),
    ("hist_gb", "permutation", 17),
]


def _sweep_best_params(model: str, ranking: str, k: int) -> dict:
    df = pd.read_csv(SWEEP_CSV)
    row = df[(df["model"] == model) & (df["ranking"] == ranking) & (df["k"] == k)]
    if row.empty:
        raise SystemExit(f"no sweep row for {model}/{ranking}/{k}")
    return ast.literal_eval(row.iloc[0]["best_params"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--configs", type=str, default=None)
    ap.add_argument("--seeds", type=str, default=None, help="comma-separated, overrides cfg.SEEDS")
    args = ap.parse_args()

    out = cfg.RESULTS_DIR / "_smoke_seed_robustness.csv" if args.smoke else OUT
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",")]
    else:
        seeds = [42] if args.smoke else cfg.SEEDS
    configs = DEFAULT_CONFIGS
    if args.configs:
        configs = [
            (m, r, int(k)) for m, r, k in (c.split(":") for c in args.configs.split(","))
        ]

    repo = FeatureSetRepository(
        cfg.RESULTS_DIR / "_smoke_feature_sets.json" if args.smoke else cfg.FEATURE_SETS_JSON
    )
    X, y = cfg.load_full_features()
    if args.smoke:
        X, y = cfg.smoke_slice(X, y)
        configs = [("xgboost", "permutation", 25)]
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
        done = set(zip(prev["model"], prev["ranking"], prev["k"], prev["seed"], strict=True))

    for model, ranking, k in configs:
        params = _sweep_best_params(model, ranking, k)
        names = list(X.columns[:k]) if args.smoke else repo.load(model, ranking, k)
        X_k = select_columns(X, names)
        print(f"\n=== {model} {ranking} k={X_k.shape[1]} ===", flush=True)
        maes = []
        for seed in seeds:
            if (model, ranking, k, seed) in done:
                print(f"skip seed {seed}")
                continue
            t0 = time.perf_counter()
            r = evaluate_forecast(
                model_factory=lambda p=params, s=seed, m=model: MODEL_ZOO[m].factory(p, seed=s),
                X=X_k,
                y=y,
                horizon=cfg.HORIZON,
                step=step,
                min_train_size=min_train,
                test_size=test_size,
                gap=gap,
            )
            m = r.pooled_metrics
            row = {
                "model": model,
                "ranking": ranking,
                "k": k,
                "n_features": X_k.shape[1],
                "seed": seed,
                "n_partitions": len(r.splits),
                "pooled_mae": round(m["mae"], 4),
                "pooled_rmse": round(m["rmse"], 4),
                "pooled_peak_mae_p95": round(m["peak_mae_p95"], 4),
                "pooled_mean_error": round(m["mean_error"], 4),
                "std_mae_across_partitions": round(r.std_metrics["mae"], 4),
            }
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            maes.append(m["mae"])
            print(row, f"({time.perf_counter() - t0:.0f}s)", flush=True)
        if len(maes) > 1:
            print(f"  -> MAE {np.mean(maes):.2f} ± {np.std(maes):.2f}  (range {min(maes):.1f}-{max(maes):.1f})")

    print("\nDone.")


if __name__ == "__main__":
    main()
