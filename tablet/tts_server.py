"""Локальный HTTP TTS-сервер для Android / ПК (127.0.0.1:5000)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from typing import Any

# Добавляем корень репозитория в sys.path при прямом запуске из Termux.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arknights_dict.text_processor import ArknightsTextProcessor  # noqa: E402
from tablet.onnx_tts import PiperOnnxTTS  # noqa: E402
from tablet.silero_tts import SileroOnnxTTS  # noqa: E402


class TTSServiceState:
    """Потокобезопасное состояние сервера (движок TTS + процессор словаря)."""

    def __init__(self, tts: Any, processor: ArknightsTextProcessor, engine_name: str = "piper") -> None:
        self.tts = tts
        self.processor = processor
        self.engine_name = engine_name
        self.lock = threading.Lock()


def make_handler(state: TTSServiceState) -> type[BaseHTTPRequestHandler]:
    class TTSHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_wav(self, wav_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)

        def _synthesize_response(self, text: str, speed: float, speaker: str | None = None) -> None:
            if not text.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Параметр text пуст"})
                return

            safe_speed = max(0.4, min(2.5, speed))
            with state.lock:
                prepared = state.processor.process(text, allowed_chars=state.tts.allowed_chars)
                if state.engine_name == "silero":
                    wav_bytes = state.tts.synthesize_wav_bytes(prepared, speed=safe_speed, speaker=speaker)
                else:
                    length_scale = state.tts.length_scale / safe_speed
                    wav_bytes = state.tts.synthesize_wav_bytes(prepared, length_scale=length_scale)
            self._send_wav(wav_bytes)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "engine": state.engine_name,
                        "model": str(state.tts.model_path),
                        "sample_rate": state.tts.sample_rate,
                        "speaker": getattr(state.tts, "default_speaker", None),
                        "speakers": getattr(state.tts, "speakers", []),
                        "dict_entries": len(state.processor.stress_dict),
                        "ruaccent": state.processor.use_ruaccent,
                    },
                )
                return

            if parsed.path == "/tts":
                params = parse_qs(parsed.query)
                text = params.get("text", [""])[0]
                speaker = (params.get("speaker") or params.get("voice") or [None])[0]
                try:
                    speed = float(params.get("speed", ["1.0"])[0])
                except ValueError:
                    speed = 1.0
                self._synthesize_response(text, speed, speaker=speaker)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Неизвестный маршрут"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/reload-dict":
                with state.lock:
                    state.processor.reload()
                    count = len(state.processor.stress_dict)
                self._send_json(HTTPStatus.OK, {"status": "reloaded", "dict_entries": count})
                return

            if parsed.path != "/tts":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Неизвестный маршрут"})
                return

            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len).decode("utf-8", errors="replace") if content_len > 0 else ""
            ctype = self.headers.get("Content-Type", "").lower()

            text = ""
            speed = 1.0
            speaker: str | None = None
            if "application/json" in ctype:
                try:
                    data = json.loads(raw_body or "{}")
                    text = str(data.get("text", ""))
                    speed = float(data.get("speed", 1.0))
                    raw_speaker = data.get("speaker") or data.get("voice")
                    speaker = str(raw_speaker).strip() if raw_speaker else None
                except (json.JSONDecodeError, TypeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Некорректный JSON"})
                    return
            elif "application/x-www-form-urlencoded" in ctype:
                form = parse_qs(raw_body)
                text = form.get("text", [""])[0]
                speaker = (form.get("speaker") or form.get("voice") or [None])[0]
                try:
                    speed = float(form.get("speed", ["1.0"])[0])
                except ValueError:
                    speed = 1.0
            else:
                text = raw_body

            self._synthesize_response(text, speed, speaker=speaker)

        def log_message(self, format: str, *args: object) -> None:
            sys.stdout.write(f"[TTS] {self.address_string()} - {format % args}\n")
            sys.stdout.flush()

    return TTSHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Локальный HTTP TTS-сервер для Android / ПК")
    parser.add_argument("--engine", choices=["piper", "silero"], default="piper", help="Движок синтеза речи")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "vampirum_ru.onnx")
    parser.add_argument("--config", type=Path, default=None, help="Путь к .onnx.json (по умолчанию <model>.json)")
    parser.add_argument("--speaker", default="eugene", help="Голос по умолчанию для Silero (eugene, aidar, xenia, baya, kseniya)")
    parser.add_argument("--silero-version", default="v5_6_ru", help="Версия модели silero-onnx")
    parser.add_argument("--silero-model-dir", type=Path, default=None, help="Папка с ONNX-файлами Silero (по умолчанию ~/.local/share/silero-onnx)")
    parser.add_argument("--lower-memory", action="store_true", help="Экономичный режим ОЗУ для ONNX-сессий Silero")
    parser.add_argument("--dict-dir", type=Path, default=PROJECT_ROOT / "arknights_dict")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ruaccent-model", default="tiny2.1")
    parser.add_argument("--no-ruaccent", action="store_true", help="Отключить RUAccent (только словарь)")
    parser.add_argument("--use-ruaccent", action="store_true", help="Включить RUAccent даже для Silero (обычно не требуется)")
    parser.add_argument(
        "--unknown-log",
        type=Path,
        default=PROJECT_ROOT / "unknown_words.txt",
        help="Файл для записи незнакомых имён с заглавной буквы",
    )
    args = parser.parse_args()

    if args.engine == "silero":
        use_ruaccent = args.use_ruaccent and not args.no_ruaccent
        tts: Any = SileroOnnxTTS(
            model_dir=args.silero_model_dir,
            version=args.silero_version,
            speaker=args.speaker,
            lower_memory=args.lower_memory,
        )
    else:
        use_ruaccent = not args.no_ruaccent
        if not args.model.exists():
            raise FileNotFoundError(f"ONNX-модель не найдена: {args.model}")
        tts = PiperOnnxTTS(args.model, config_path=args.config, num_threads=args.threads)

    processor = ArknightsTextProcessor(
        dict_dir=args.dict_dir,
        use_ruaccent=use_ruaccent,
        ruaccent_model=args.ruaccent_model,
        device="CPU",
        unknown_words_log=args.unknown_log,
    )
    state = TTSServiceState(tts=tts, processor=processor, engine_name=args.engine)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(
        f"TTS-сервер ({args.engine}) запущен на http://{args.host}:{args.port} "
        f"(словарь: {len(processor.stress_dict)} форм, RUAccent: {use_ruaccent})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановка сервера...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
