"""Шаг 5: проверка датасета и запуск обучения Piper VITS (phoneme_type=text) на GPU."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from pipeline.common import load_phoneme_map, load_pipeline_config, resolve_path


def validate_metadata_chars(csv_path: Path, phoneme_map: dict[str, list[int]]) -> set[str]:
    """Проверяет, что все символы в metadata.csv есть в phoneme_id_map."""
    allowed = set(phoneme_map.keys()) - {"_", "^", "$"}
    unexpected: set[str] = set()
    for line in csv_path.read_text(encoding="utf-8").splitlines():
        if "|" not in line:
            continue
        _, text = line.split("|", 1)
        for ch in text:
            if ch not in allowed:
                unexpected.add(ch)
    return unexpected


def build_train_command(
    cfg: dict,
    phonemes_path: Path,
    num_symbols: int,
    ckpt_path: Path | None = None,
    batch_size: int | None = None,
    max_epochs: int | None = None,
) -> list[str]:
    """Собирает CLI-команду для Piper VITS."""
    paths = cfg["paths"]
    tr = cfg["training"]

    cmd = [
        sys.executable,
        "-m",
        "piper.train",
        "fit",
        "--data.voice_name",
        str(tr["voice_name"]),
        "--data.csv_path",
        str(resolve_path(paths["metadata_csv"])),
        "--data.audio_dir",
        str(resolve_path(paths["wavs_dir"])),
        "--data.config_path",
        str(resolve_path(paths["dataset_config"])),
        "--data.cache_dir",
        str(resolve_path(paths["cache_dir"])),
        "--data.phoneme_type",
        str(tr["phoneme_type"]),
        "--data.phonemes_path",
        str(phonemes_path),
        "--data.num_symbols",
        str(num_symbols),
        "--data.trim_silence",
        "false",
        "--data.espeak_voice",
        str(tr["espeak_voice"]),
        "--data.batch_size",
        str(batch_size or tr["batch_size"]),
        "--data.num_workers",
        str(tr["num_workers"]),
        "--model.sample_rate",
        str(cfg["audio"]["sample_rate"]),
        "--trainer.accelerator",
        str(tr["accelerator"]),
        "--trainer.devices",
        str(tr["devices"]),
        "--trainer.precision",
        str(tr["precision"]),
        "--trainer.max_epochs",
        str(max_epochs or tr["max_epochs"]),
        "--trainer.default_root_dir",
        str(resolve_path(paths["checkpoints_dir"])),
    ]
    if ckpt_path is not None:
        cmd.extend(["--ckpt_path", str(ckpt_path)])
    return cmd


def main() -> int:
    cfg = load_pipeline_config()
    paths = cfg["paths"]

    parser = argparse.ArgumentParser(description="Обучение Piper VITS на GPU")
    parser.add_argument("--ckpt-path", type=Path, default=None, help="Путь к .ckpt для дообучения/возобновления")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--ignore-char-check", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Показать команду без запуска обучения")
    args = parser.parse_args()

    phoneme_src = resolve_path(paths["phoneme_config"])
    dataset_cfg = resolve_path(paths["dataset_config"])
    phonemes_map_path = dataset_cfg.parent / "phoneme_map.json"
    metadata_csv = resolve_path(paths["metadata_csv"])
    cache_dir = resolve_path(paths["cache_dir"])
    ckpt_dir = resolve_path(paths["checkpoints_dir"])

    dataset_cfg.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(phoneme_src, dataset_cfg)

    phoneme_map = load_phoneme_map(dataset_cfg)
    with phonemes_map_path.open("w", encoding="utf-8") as f:
        json.dump(phoneme_map, f, ensure_ascii=False, indent=2)

    if not args.dry_run:
        if not metadata_csv.exists():
            raise FileNotFoundError(f"Не найден датасет: {metadata_csv}. Сначала выполните шаги 1-4.")
        unexpected = validate_metadata_chars(metadata_csv, phoneme_map)
        if unexpected and not args.ignore_char_check:
            raise ValueError(
                f"В {metadata_csv} найдены символы вне phoneme_id_map: {sorted(unexpected)}. "
                "Исправьте metadata.csv или передайте --ignore-char-check."
            )

    cmd = build_train_command(
        cfg,
        phonemes_path=phonemes_map_path,
        num_symbols=len(phoneme_map),
        ckpt_path=args.ckpt_path,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
    )
    print("Команда обучения:\n ", " ".join(cmd))
    if args.dry_run:
        return 0

    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
