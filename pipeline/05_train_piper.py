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


def download_russian_base_checkpoint(voice: str, dest_dir: Path) -> Path:
    """Скачивает базовый русский чекпоинт (medium) из rhasspy/piper-checkpoints для warmstart."""
    from huggingface_hub import HfApi, hf_hub_download  # type: ignore

    dest_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"ru/ru_RU/{voice}/medium/"
    files = HfApi().list_repo_files("rhasspy/piper-checkpoints", repo_type="dataset")
    ckpts = sorted(f for f in files if f.startswith(prefix) and f.endswith(".ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"Чекпоинт для {prefix} не найден в rhasspy/piper-checkpoints")

    last_ckpts = [f for f in ckpts if f.endswith("last.ckpt")]
    target_file = last_ckpts[-1] if last_ckpts else ckpts[-1]
    local_path = Path(
        hf_hub_download(
            repo_id="rhasspy/piper-checkpoints",
            repo_type="dataset",
            filename=target_file,
            local_dir=str(dest_dir),
        )
    )
    print(f"Базовый чекпоинт для warmstart: {local_path}")
    return local_path


def build_train_command(
    cfg: dict,
    phonemes_path: Path,
    num_symbols: int,
    ckpt_path: Path | None = None,
    warmstart_ckpt: Path | None = None,
    warmstart_mode: str | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    max_epochs: int | None = None,
    val_every: int | None = None,
    mos_metric: str | None = None,
    preset: str | None = None,
) -> list[str]:
    """Собирает CLI-команду для Piper VITS."""
    paths = cfg["paths"]
    tr = cfg["training"]

    active_preset = preset or str(tr.get("preset", "medium"))
    active_val_every = val_every if val_every is not None else int(tr.get("check_val_every_n_epoch", 5))
    active_mos = mos_metric if mos_metric is not None else str(tr.get("mos_metric", "none"))
    active_ws_mode = warmstart_mode or str(tr.get("warmstart_mode", "full"))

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
        str(num_workers if num_workers is not None else tr["num_workers"]),
        "--model.sample_rate",
        str(cfg["audio"]["sample_rate"]),
        "--model.mos_metric",
        active_mos,
        "--trainer.accelerator",
        str(tr["accelerator"]),
        "--trainer.devices",
        str(tr["devices"]),
        "--trainer.precision",
        str(tr["precision"]),
        "--trainer.max_epochs",
        str(max_epochs or tr["max_epochs"]),
        "--trainer.check_val_every_n_epoch",
        str(active_val_every),
        "--trainer.default_root_dir",
        str(resolve_path(paths["checkpoints_dir"])),
    ]

    if active_mos.lower() == "none":
        callbacks_json = json.dumps(
            [
                {
                    "class_path": "lightning.pytorch.callbacks.ModelCheckpoint",
                    "init_args": {
                        "monitor": "val_mel",
                        "mode": "min",
                        "save_top_k": 5,
                        "save_last": True,
                        "filename": "epoch={epoch}-val_mel={val_mel:.4f}",
                        "auto_insert_metric_name": False,
                    },
                }
            ]
        )
        cmd.extend(["--trainer.callbacks", callbacks_json])

    if active_preset == "low":
        cmd.extend(
            [
                "--model.hidden_channels",
                "128",
                "--model.inter_channels",
                "128",
                "--model.filter_channels",
                "512",
                "--model.upsample_initial_channel",
                "128",
            ]
        )

    if warmstart_ckpt is not None:
        ws_flag = "--model.vocoder_warmstart_ckpt" if active_ws_mode == "vocoder" else "--model.warmstart_ckpt"
        cmd.extend([ws_flag, str(warmstart_ckpt)])

    if ckpt_path is not None:
        cmd.extend(["--ckpt_path", str(ckpt_path)])
    return cmd


def main() -> int:
    cfg = load_pipeline_config()
    paths = cfg["paths"]
    tr = cfg["training"]
    default_ws = str(tr.get("warmstart_ckpt", "")).strip()

    parser = argparse.ArgumentParser(description="Обучение Piper VITS на GPU")
    parser.add_argument("--ckpt-path", type=Path, default=None, help="Путь к .ckpt для возобновления обучения")
    parser.add_argument(
        "--warmstart-ckpt",
        type=Path,
        default=Path(default_ws) if default_ws else None,
        help="Базовый .ckpt для ускоренного дообучения (warmstart)",
    )
    parser.add_argument(
        "--warmstart-mode",
        choices=["full", "vocoder"],
        default=str(tr.get("warmstart_mode", "full")),
        help="full — перенос всей совместимой архитектуры; vocoder — только декодер и flow",
    )
    parser.add_argument(
        "--download-base-voice",
        choices=["dmitri", "ruslan", "irina"],
        default=None,
        help="Скачать русский базовый medium-чекпоинт из rhasspy/piper-checkpoints для warmstart",
    )
    parser.add_argument(
        "--preset",
        choices=["medium", "low"],
        default=str(tr.get("preset", "medium")),
        help="medium (совместим с warmstart) или low (облегчённая модель для быстрого обучения с нуля)",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None, help="Число процессов DataLoader (снизьте при нехватке RAM)")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--val-every", type=int, default=None, help="Как часто (в эпохах) запускать валидацию")
    parser.add_argument("--mos-metric", default=None, help="Метрика качества на валидации (none отключает UTMOS)")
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

    warmstart_ckpt = args.warmstart_ckpt
    if args.download_base_voice and not args.dry_run:
        if args.preset != "medium":
            print("Предупреждение: базовые голоса используют архитектуру medium; для полного warmstart рекомендуется --preset medium.")
        warmstart_ckpt = download_russian_base_checkpoint(args.download_base_voice, ckpt_dir / "base")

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
        warmstart_ckpt=warmstart_ckpt,
        warmstart_mode=args.warmstart_mode,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_epochs=args.max_epochs,
        val_every=args.val_every,
        mos_metric=args.mos_metric,
        preset=args.preset,
    )
    print("Команда обучения:\n ", " ".join(cmd))
    if args.dry_run:
        return 0

    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
