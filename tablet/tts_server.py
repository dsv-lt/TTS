"""Локальный HTTP TTS-сервер для Termux на Honor Pad 10 (127.0.0.1:5000)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# Добавляем корень репозитория в sys.path при прямом запуске из Termux.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arknights_dict.text_processor import ArknightsTextProcessor  # noqa: E402
from tablet.onnx_tts import PiperOnnxTTS  # noqa: E402


class TTSServiceState:
    """Потокобезопасное состояние сервера (модель ONNX + процессор словаря)."""

    def __init__(self, tts: PiperOnnxTTS, processor: ArknightsTextProcessor) -> None:
        self.tts = tts
        self.processor = processor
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

        def _synthesize_response(self, text: str, speed: float) -> None:
            if not text.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Параметр text пуст"})
                return

            safe_speed = max(0.4, min(2.5, speed))
            with state.lock:
                length_scale = state.tts.length_scale / safe_speed
                prepared = state.processor.process(text, allowed_chars=state.tts.allowed_chars)
                wav_bytes = state.tts.synthesize_wav_bytes(prepared, length_scale=length_scale)
            self._send_wav(wav_bytes)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "model": str(state.tts.model_path),
                        "sample_rate": state.tts.sample_rate,
                        "dict_entries": len(state.processor.stress_dict),
                        "ruaccent": state.processor.use_ruaccent,
                    },
                )
                return

            if parsed.path == "/tts":
                params = parse_qs(parsed.query)
                text = params.get("text", [""])[0]
                try:
                    speed = float(params.get("speed", ["1.0"])[0])
                except ValueError:
                    speed = 1.0
                self._synthesize_response(text, speed)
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
            if "application/json" in ctype:
                try:
                    data = json.loads(raw_body or "{}")
                    text = str(data.get("text", ""))
                    speed = float(data.get("speed", 1.0))
                except (json.JSONDecodeError, TypeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Некорректный JSON"})
                    return
            elif "application/x-www-form-urlencoded" in ctype:
                form = parse_qs(raw_body)
                text = form.get("text", [""])[0]
                try:
                    speed = float(form.get("speed", ["1.0"])[0])
                except ValueError:
                    speed = 1.0
            else:
                text = raw_body

            self._synthesize_response(text, speed)

        def log_message(self, format: str, *args: object) -> None:
            sys.stdout.write(f"[TTS] {self.address_string()} - {format % args}\n")
            sys.stdout.flush()

    return TTSHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Локальный HTTP TTS-сервер для Honor Pad 10 (Termux)")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "vampirum_ru.onnx")
    parser.add_argument("--config", type=Path, default=None, help="Путь к .onnx.json (по умолчанию <model>.json)")
    parser.add_argument("--dict-dir", type=Path, default=PROJECT_ROOT / "arknights_dict")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ruaccent-model", default="tiny2.1")
    parser.add_argument("--no-ruaccent", action="store_true", help="Отключить RUAccent (только словарь)")
    parser.add_argument(
        "--unknown-log",
        type=Path,
        default=PROJECT_ROOT / "unknown_words.txt",
        help="Файл для записи незнакомых имён с заглавной буквы",
    )
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"ONNX-модель не найдена: {args.model}")

    processor = ArknightsTextProcessor(
        dict_dir=args.dict_dir,
        use_ruaccent=not args.no_ruaccent,
        ruaccent_model=args.ruaccent_model,
        device="CPU",
        unknown_words_log=args.unknown_log,
    )
    tts = PiperOnnxTTS(args.model, config_path=args.config, num_threads=args.threads)
    state = TTSServiceState(tts=tts, processor=processor)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(
        f"TTS-сервер запущен на http://{args.host}:{args.port} "
        f"(словарь: {len(processor.stress_dict)} форм, RUAccent: {not args.no_ruaccent})"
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
