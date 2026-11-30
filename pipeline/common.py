"""Общие вспомогательные функции для скриптов пайплайна."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_pipeline_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Загружает config/pipeline.yaml."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config" / "pipeline.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Преобразует путь относительно корня проекта в абсолютный."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def load_phoneme_map(config_path: str | Path) -> dict[str, list[int]]:
    """Читает phoneme_id_map из phoneme_config_ru.json."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data["phoneme_id_map"]
