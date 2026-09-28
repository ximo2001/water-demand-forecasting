"""Orchestrator for the Fase 1 pipeline (30-day protocol). Runs the sNN scripts in dependency
order, each idempotent/resumable on its own.

    python3 src/experiments/fase1/run_fase1.py                # everything, in order
    python3 src/experiments/fase1/run_fase1.py --from s03     # from s03 onwards
    python3 src/experiments/fase1/run_fase1.py --only s02     # just one
    python3 src/experiments/fase1/run_fase1.py --smoke        # tiny end-to-end sanity pass

Single process on purpose (XGBoost/LightGBM thread pools oversubscribe badly if several run at
once on this machine).
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent

STAGES = [
    ("s01", "s01_screen_45feat.py", "11-model screening at K=45"),
    ("s02", "s02_feature_rankings.py", "per-model importance rankings + feature sets JSON"),
    ("s03", "s03_feature_count_sweep.py", "per-model K-sweep (screening budget)"),
    ("s04", "s04_reference_models.py", "deep re-tune of finalists + Wilcoxon + log/peak variants"),
    ("s05", "s05_backtest_design_a.py", "aging backtest, two anchors, per-day MAE"),
    ("s06", "s06_backtest_design_b.py", "monthly-retrain backtest, h24/72/168"),
    ("s07", "s07_volume_aggregation.py", "daily/weekly volume error"),
    ("s08", "s08_cqr_backtest30d.py", "CQR on 30-day windows"),
    ("s09", "s09_cross_utility.py", "zero-shot Germany->BWDF"),
    ("s10", "s10_cross_utility_mitigations.py", "scale recalibration + few-shot on BWDF"),
    ("s11", "s11_horizon_indicators.py", "first-day-vs-week indicators (consolidation)"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="from_stage", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--deep", action="store_true", help="pass --deep to stages that accept it")
    args = ap.parse_args()

    stages = STAGES
    if args.only:
        stages = [s for s in STAGES if s[0] == args.only]
    elif args.from_stage:
        idx = next(i for i, s in enumerate(STAGES) if s[0] == args.from_stage)
        stages = STAGES[idx:]

    for tag, script, desc in stages:
        path = HERE / script
        if not path.exists():
            print(f"[{tag}] {script} not written yet — stopping.")
            break
        cmd = [sys.executable, str(path)]
        if args.smoke:
            cmd.append("--smoke")
        if args.deep and tag in {"s01", "s04", "s08"}:
            cmd.append("--deep")
        print(f"\n{'=' * 70}\n[{tag}] {desc}\n{'=' * 70}", flush=True)
        result = subprocess.run(cmd, cwd=Path.cwd())
        if result.returncode != 0:
            print(f"[{tag}] failed (exit {result.returncode}) — stopping.")
            sys.exit(result.returncode)

    print("\nAll requested stages done.")


if __name__ == "__main__":
    main()
