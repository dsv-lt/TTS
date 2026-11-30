"""Шаг 2: выделение чистого голоса (BS-RoFormer) и опциональный De-Reverb."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf  # type: ignore

from pipeline.common import load_pipeline_config, resolve_path


def run_separator(input_wav: Path, output_dir: Path, model_filename: str, stem: str | None) -> Path:
    """Запускает audio-separator и возвращает путь к созданному WAV-файлу."""
    output_dir.mkdir(parents=True, exist_ok=True)
    before = set(output_dir.glob("*.wav"))
    cmd = [
        "audio-separator",
        str(input_wav),
        "--model_filename",
        model_filename,
        "--output_dir",
        str(output_dir),
        "--output_format",
        "WAV",
        "--chunk_duration",
        "300",
    ]
    if stem:
        cmd.extend(["--single_stem", stem])

    print("Запуск:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    after = sorted(set(output_dir.glob("*.wav")) - before, key=lambda p: p.stat().st_mtime)
    if not after:
        raise FileNotFoundError(f"audio-separator не создал WAV для {input_wav} в {output_dir}")
    return after[-1]


def main() -> int:
    cfg = load_pipeline_config()
    sep_cfg = cfg["separation"]

    parser = argparse.ArgumentParser(description="Очистка вокала от музыки и реверберации")
    parser.add_argument("--input-dir", type=Path, default=resolve_path(cfg["paths"]["raw_dir"]))
    parser.add_argument("--output-dir", type=Path, default=resolve_path(cfg["paths"]["vocals_dir"]))
    parser.add_argument("--vocals-model", default=sep_cfg["vocals_model"])
    parser.add_argument("--dereverb", action="store_true", default=bool(sep_cfg["dereverb_enabled"]))
    parser.add_argument("--dereverb-model", default=sep_cfg["dereverb_model"])
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=float(cfg["audio"].get("max_total_minutes", 0)),
        help="Максимум минут исходного аудио для обработки (0 — без ограничения)",
    )
    parser.add_argument("--force", action="store_true", help="Перезаписать существующие файлы")
    args = parser.parse_args()

    raw_files = sorted(args.input_dir.glob("*.wav"))
    if not raw_files:
        raise FileNotFoundError(f"Не найдено WAV-файлов в {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    max_sec = args.max_minutes * 60.0 if args.max_minutes > 0 else 0.0
    processed_sec = 0.0

    for raw_wav in raw_files:
        if max_sec > 0 and processed_sec >= max_sec:
            print(f"Достигнут лимит {args.max_minutes:.1f} мин, остальные файлы пропущены.")
            break

        target_wav = args.output_dir / f"{raw_wav.stem}_vocals.wav"
        raw_dur = float(sf.info(raw_wav).duration)
        if target_wav.exists() and not args.force:
            print(f"Пропуск (уже существует): {target_wav.name}")
            processed_sec += float(sf.info(target_wav).duration)
            continue

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            src_wav = raw_wav
            clip_dur = raw_dur
            if max_sec > 0 and processed_sec + raw_dur > max_sec:
                remaining_sec = max(1.0, max_sec - processed_sec)
                trimmed_wav = tmp_dir / f"{raw_wav.stem}_trim.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(raw_wav), "-t", f"{remaining_sec:.2f}", "-c", "copy", str(trimmed_wav)],
                    check=True,
                )
                src_wav = trimmed_wav
                clip_dur = remaining_sec
                print(f"Обрезан {raw_wav.name} до {remaining_sec / 60.0:.2f} мин (лимит {args.max_minutes:.1f} мин)")

            vocals_wav = run_separator(src_wav, tmp_dir, args.vocals_model, stem="Vocals")
            final_wav = vocals_wav

            if args.dereverb:
                dereverb_dir = tmp_dir / "dereverb"
                final_wav = run_separator(vocals_wav, dereverb_dir, args.dereverb_model, stem="No Reverb")

            shutil.move(str(final_wav), str(target_wav))
            processed_sec += clip_dur
            print(f"Сохранено: {target_wav}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
