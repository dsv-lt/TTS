"""Шаг 1: скачивание аудио из YouTube по списку URL из config/sources.txt."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from pipeline.common import load_pipeline_config, resolve_path


def read_sources(sources_path: Path) -> list[str]:
    """Читает URL из текстового файла, игнорируя пустые строки и комментарии '#'."""
    urls: list[str] = []
    for raw_line in sources_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        urls.append(line)
    return urls


def main() -> int:
    cfg = load_pipeline_config()
    parser = argparse.ArgumentParser(description="Скачивание аудио с YouTube через yt-dlp")
    parser.add_argument("--sources", type=Path, default=resolve_path(cfg["paths"]["sources_file"]))
    parser.add_argument("--output-dir", type=Path, default=resolve_path(cfg["paths"]["raw_dir"]))
    parser.add_argument("--force", action="store_true", help="Скачать заново, игнорируя архив скачанных")
    args = parser.parse_args()

    urls = read_sources(args.sources)
    if not urls:
        print(f"В {args.sources} не найдено ни одного URL.", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive_file = args.output_dir / "downloaded.txt"

    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-x",
        "--audio-format",
        "wav",
        "--audio-quality",
        "0",
        "-o",
        str(args.output_dir / "%(id)s.%(ext)s"),
    ]
    if not args.force:
        cmd.extend(["--download-archive", str(archive_file)])
    cmd.extend(urls)

    print("Запуск:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Готово. Исходные WAV сохранены в {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
