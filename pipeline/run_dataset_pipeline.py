"""Единый запуск шагов 01-04 подготовки датасета."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


STEPS = {
    1: "pipeline.01_download_audio",
    2: "pipeline.02_separate_vocals",
    3: "pipeline.03_slice_and_normalize",
    4: "pipeline.04_transcribe_and_stress",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Оркестратор подготовки датасета (шаги 1..4)")
    parser.add_argument("--from-step", type=int, default=1, choices=[1, 2, 3, 4])
    parser.add_argument("--to-step", type=int, default=4, choices=[1, 2, 3, 4])
    args = parser.parse_args()

    if args.from_step > args.to_step:
        parser.error("--from-step не может быть больше --to-step")

    root = Path(__file__).resolve().parent.parent
    for step_num in range(args.from_step, args.to_step + 1):
        module = STEPS[step_num]
        print(f"\n=== Шаг {step_num}: {module} ===")
        subprocess.run([sys.executable, "-m", module], cwd=str(root), check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
