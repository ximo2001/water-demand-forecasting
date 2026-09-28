"""Repite varias veces las evaluaciones de la Fase 2 que dependen de un modelo cuyo muestreo
interno no fija semilla (Chronos y Moirai), para reportar media y desviación en lugar de un solo
valor. TimesFM es determinista, así que no se repite.

Cubre las tres evaluaciones que alimentan tablas con Chronos o Moirai: el zero-shot sobre el
dataset alemán, la transferencia zero-shot a las DMA de BWDF, y el few-shot de Chronos (Alemania y
BWDF). Cada repetición recarga el checkpoint desde cero, de modo que la dispersión medida es
variabilidad real entre ejecuciones y no un artefacto de reutilizar estado ya caliente.

    python3 src/experiments/fase2/s05_multirun_stability.py --stage germany  [--runs 5] [--smoke]
    python3 src/experiments/fase2/s05_multirun_stability.py --stage bwdf     [--runs 5]
    python3 src/experiments/fase2/s05_multirun_stability.py --stage fewshot  [--runs 3]

Reanudable a nivel de fila: salta cualquier (run, model, horizon[, dma, variant]) ya en el CSV.
"""

import argparse
import os
import sys
import time
from pathlib import Path

_THREADS = os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", _THREADS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(int(_THREADS))

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402
from s03_tsfm_bwdf_transfer import (  # noqa: E402
    DMA_COLUMNS,
    NAIVE_SHIFT,
    STEP,
    longest_gap_free_run,
)
from s04_chronos_fewshot import BWDF_STEP  # noqa: E402
from s04_chronos_fewshot import run_series as fewshot_run_series  # noqa: E402

from water_prediction.application.use_cases.evaluate_foundation_model import (  # noqa: E402
    evaluate_foundation_model,
)
from water_prediction.domain.services.metrics import mae, mase, smape  # noqa: E402
from water_prediction.domain.services.time_series_split import growing_window_splits  # noqa: E402

# Horizontes por modelo: Chronos a los tres, Moirai solo a 24 (claramente el más flojo a 24).
HS = {"chronos": [24, 72, 168], "moirai": [24]}
STOCH = [
    ("chronos", "amazon/chronos-t5-small", 0.1),
    ("moirai", "Salesforce/moirai-1.1-R-small", 0.1),
]

SMOKE = False


def _out(name: str) -> Path:
    return cfg.RESULTS_DIR / (f"_smoke_{name}" if SMOKE else name)


def _done(path: Path, keys: list[str]) -> set:
    if not path.exists():
        return set()
    return set(map(tuple, pd.read_csv(path)[keys].to_numpy()))


def _append(path: Path, row: dict) -> None:
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def stage_germany(runs: int) -> None:
    out = _out("germany_tsfm_multirun.csv")
    y = cfg.germany_target()
    min_train, step = cfg.min_train_size(y.index), cfg.STEP
    if SMOKE:
        y, min_train, step = y.iloc[-2500:], 1400, 240
    done = _done(out, ["run", "model", "horizon"])
    for run in range(1, runs + 1):
        for name, ckpt, alpha in STOCH:
            hs = [24] if SMOKE else HS[name]
            hs = [h for h in hs if (run, name, h) not in done]
            if not hs:
                continue
            fc = cfg.load_forecaster(name, ckpt, max(hs))
            for horizon in hs:
                splits = growing_window_splits(
                    len(y), horizon=horizon, step=step, min_train_size=min_train, gap=cfg.GAP
                )
                t0 = time.perf_counter()
                res = evaluate_foundation_model(
                    fc, y.reset_index(drop=True), horizon=horizon, step=step,
                    min_train_size=min_train, alpha=alpha,
                    max_context_size=cfg.MAX_CONTEXT_SIZE, gap=cfg.GAP,
                )
                row = {
                    "run": run, "model": name, "horizon": horizon,
                    "n_origins": len(splits), "seconds": round(time.perf_counter() - t0, 1),
                    **{f"pooled_{k}": round(v, 4) for k, v in res.pooled_point_metrics.items()},
                    **{f"pooled_{k}": round(v, 4) for k, v in res.pooled_interval_metrics.items()},
                }
                _append(out, row)
                print(row, flush=True)


def stage_bwdf(runs: int) -> None:
    out = _out("bwdf_tsfm_transfer_multirun.csv")
    bwdf = pd.read_parquet(cfg.BWDF_PARQUET)
    dmas = DMA_COLUMNS[:2] if SMOKE else DMA_COLUMNS
    done = _done(out, ["run", "model", "dma", "horizon"])
    for run in range(1, runs + 1):
        for name, ckpt, alpha in STOCH:
            fc = None
            for dma_col in dmas:
                y_dma = longest_gap_free_run(bwdf[dma_col]).reset_index(drop=True)
                min_train = cfg.MAX_CONTEXT_SIZE
                for horizon in [24] if SMOKE else HS[name]:
                    if (run, name, dma_col, horizon) in done:
                        continue
                    if len(y_dma) < min_train + horizon + STEP:
                        continue
                    if fc is None:
                        fc = cfg.load_forecaster(name, ckpt, max(HS[name]))
                    res = evaluate_foundation_model(
                        fc, y_dma, horizon=horizon, step=STEP, min_train_size=min_train,
                        alpha=alpha, max_context_size=cfg.MAX_CONTEXT_SIZE, gap=cfg.GAP,
                    )
                    splits = growing_window_splits(
                        len(y_dma), horizon=horizon, step=STEP, min_train_size=min_train,
                        gap=cfg.GAP,
                    )
                    naive = np.concatenate(
                        [y_dma.shift(NAIVE_SHIFT).iloc[s.test_start : s.test_end].to_numpy()
                         for s in splits]
                    )
                    finite = np.isfinite(naive)
                    naive_mae = mae(res.pooled_y_true[finite], naive[finite])
                    m = res.pooled_point_metrics
                    row = {
                        "run": run, "model": name, "dma": dma_col, "horizon": horizon,
                        "n_origins": len(res.splits), "mae": round(m["mae"], 3),
                        "smape": round(smape(res.pooled_y_true, res.pooled_y_pred), 2),
                        "mase": round(
                            mase(res.pooled_y_true, res.pooled_y_pred, naive_mae=naive_mae), 3
                        ),
                        "picp": round(res.pooled_interval_metrics["picp"], 3),
                        "pinaw": round(res.pooled_interval_metrics["pinaw"], 3),
                    }
                    _append(out, row)
                    print(row, flush=True)


def stage_fewshot(runs: int) -> None:
    """Cada run escribe su propio CSV con la lógica de s04 (recalcula el zero-shot sobre los mismos
    orígenes que el few-shot), y luego se etiqueta con el número de run y se vuelca en el
    consolidado."""
    consolidated = _out("tsfm_chronos_fewshot_multirun.csv")
    germany = cfg.germany_target()
    y_de = germany.to_numpy()
    t_split_de, de_steps = cfg.min_train_size(germany.index), 1500
    if SMOKE:
        y_de, t_split_de, de_steps = y_de[-3000:], 2000, 30
    bwdf = pd.read_parquet(cfg.BWDF_PARQUET)
    dmas = DMA_COLUMNS[:1] if SMOKE else DMA_COLUMNS
    bwdf_steps = 30 if SMOKE else 150

    for run in range(1, runs + 1):
        per_run = cfg.RESULTS_DIR / f"_mr_fewshot_run{run}{'_smoke' if SMOKE else ''}.csv"
        pairs = (
            set(map(tuple, pd.read_csv(per_run)[["variant", "series"]].to_numpy()))
            if per_run.exists() else set()
        )
        if ("few_shot", "germany") not in pairs:
            fewshot_run_series("germany", y_de, t_split_de, de_steps, per_run)
        for dma_col in dmas:
            if ("few_shot", dma_col) in pairs:
                continue
            y_dma = longest_gap_free_run(bwdf[dma_col]).reset_index(drop=True).to_numpy()
            if SMOKE:
                y_dma = y_dma[:3000]
            if len(y_dma) - cfg.MAX_CONTEXT_SIZE < 24 + cfg.GAP + BWDF_STEP:
                continue
            fewshot_run_series(dma_col, y_dma, cfg.MAX_CONTEXT_SIZE, bwdf_steps, per_run,
                               step=BWDF_STEP)

        done = _done(consolidated, ["run", "variant", "series"])
        tagged = pd.read_csv(per_run)
        tagged.insert(0, "run", run)
        for _, rr in tagged.iterrows():
            if (run, rr["variant"], rr["series"]) not in done:
                _append(consolidated, rr.to_dict())


def main() -> None:
    global SMOKE
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["germany", "bwdf", "fewshot"], required=True)
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    SMOKE = args.smoke
    runs = args.runs or (2 if SMOKE else {"germany": 5, "bwdf": 5, "fewshot": 3}[args.stage])
    {"germany": stage_germany, "bwdf": stage_bwdf, "fewshot": stage_fewshot}[args.stage](runs)
    print("\nDone.")


if __name__ == "__main__":
    main()
