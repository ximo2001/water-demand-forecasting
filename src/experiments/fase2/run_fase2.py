"""Orchestrator for the Fase 2 (TSFM) pipeline on the 30-day protocol.

    python3 src/experiments/fase2/run_fase2.py            # everything, in order
    python3 src/experiments/fase2/run_fase2.py --only s02
    python3 src/experiments/fase2/run_fase2.py --smoke

Each stage is idempotent/resumable on its own. Single process (the TSFM checkpoints already use
every core during inference).
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent

STAGES = [
    ("s01", "s01_tsfm_backtest30d.py", "rolling-origin backtest, h24/72/168"),
    ("s02", "s02_tsfm_volume_aggregation.py", "daily/weekly volume error"),
    ("s03", "s03_tsfm_bwdf_transfer.py", "zero-shot transfer to the BWDF DMAs, h24"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="from_stage", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--smoke", action="store_true")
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
        print(f"\n{'=' * 70}\n[{tag}] {desc}\n{'=' * 70}", flush=True)
        result = subprocess.run(cmd, cwd=Path.cwd())
        if result.returncode != 0:
            print(f"[{tag}] failed (exit {result.returncode}) — stopping.")
            sys.exit(result.returncode)

    print("\nAll requested stages done.")


if __name__ == "__main__":
    main()
