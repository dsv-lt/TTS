"""Модульные тесты словаря Arknights, движка Silero ONNX и локального HTTP-сервера."""

from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import threading
import unittest
import urllib.request
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arknights_dict.build_dict import build_stress_dictionary  # noqa: E402
from arknights_dict.text_processor import ArknightsTextProcessor  # noqa: E402
from tablet.silero_tts import SileroOnnxTTS  # noqa: E402
from tablet.tts_server import TTSServiceState, make_handler  # noqa: E402
from http.server import ThreadingHTTPServer  # noqa: E402


class _MockAccentizer:
    """Имитирует внешний акцентизатор, пытаясь испортить ударение в термине Arknights."""

    def process_all(self, text: str) -> str:
        text = text.replace("Ориджиниума", "Ориджини+ума")
        text = text.replace("появился", "появ+ился")
        text = text.replace("Елка", "Ёлка")
        return text


class _MockSileroEngine:
    speakers = ["aidar", "baya", "eugene", "kseniya", "xenia"]

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bool]] = []

    def synthesize(self, text: str, speaker: str = "xenia", ssml: bool = False):
        self.calls.append((text, speaker, ssml))
        n = 2400 if ssml else 4800
        audio = [0.2 * math.sin(20.0 * i / n) for i in range(n)]
        return audio, [1] * len(text)


class TestArknightsSileroTTS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dict_dir = PROJECT_ROOT / "arknights_dict"

    def test_build_dict_generates_inflections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "stress.json"
            built = build_stress_dictionary(self.dict_dir / "base_terms.json", out)
            self.assertGreater(len(built), 400)
            self.assertEqual(built["ориджиниума"], "оридж+иниума")
            self.assertEqual(built["сарказов"], "сарк+азов")
            self.assertEqual(built["кальцита"], "кальц+ита")
            self.assertEqual(built["айлэнда"], "+айлэнда")

    def test_layer1_and_layer2_replacements(self) -> None:
        proc = ArknightsTextProcessor(self.dict_dir, use_ruaccent=False)
        text = "Dr. Kal'tsit и Amiya покинули Rhodes Island ради L.G.D. и W."
        out = proc.process(text)
        self.assertIn("Д+октор", out)
        self.assertIn("Кальц+ит", out)
        self.assertIn("Ам+ия", out)
        self.assertIn("Р+одос +Айлэнд", out)
        self.assertIn("Эл Джи Ди", out)
        self.assertIn("Ви", out)

        inflected = proc.process("Опасность Ориджиниума и Орипатии для Сарказов, Амии и Казделя.")
        self.assertIn("Оридж+иниума", inflected)
        self.assertIn("Орип+атии", inflected)
        self.assertIn("Сарк+азов", inflected)
        self.assertIn("Ам+ии", inflected)
        self.assertIn("Казд+еля", inflected)

        ru_rhodes = proc.process("Мы прибыли на Родос Айленд вчера.")
        self.assertIn("Р+одос +Айлэнд", ru_rhodes)

    def test_ruaccent_protection_preserves_custom_stress(self) -> None:
        proc = ArknightsTextProcessor(
            self.dict_dir,
            use_ruaccent=True,
            accentizer=_MockAccentizer(),
        )
        out = proc.process("Источник Ориджиниума появился вчера. Елка рядом.")
        self.assertIn("Оридж+иниума", out)
        self.assertNotIn("Ориджини+ума", out)
        self.assertIn("появ+ился", out)
        self.assertIn("Ёлка", out)

    def test_unknown_capitalized_logging_deduplicated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "unknown_words.txt"
            proc = ArknightsTextProcessor(
                self.dict_dir,
                use_ruaccent=False,
                unknown_words_log=log_path,
            )
            proc.process("Начало Ксеноморф и Кальцит. Второй Ксеноморф ушёл.")
            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines, ["Ксеноморф"])

    def test_silero_tts_wrapper_and_ssml_rate(self) -> None:
        mock_engine = _MockSileroEngine()
        silero = SileroOnnxTTS(speaker="eugene", engine=mock_engine)
        self.assertEqual(silero.sample_rate, 48000)
        self.assertIsNone(silero.allowed_chars)
        self.assertEqual(silero.resolve_speaker("aidar"), "aidar")
        self.assertEqual(silero.resolve_speaker("unknown"), "eugene")

        proc = ArknightsTextProcessor(self.dict_dir, use_ruaccent=False)
        prepared = proc.process("Родос Айленд & друзья.", allowed_chars=silero.allowed_chars)
        self.assertEqual(prepared, "Р+одос +Айлэнд & друзья.")

        wav_plain = silero.synthesize_wav_bytes(prepared, speed=1.0)
        wav_fast = silero.synthesize_wav_bytes(prepared, speed=1.3, speaker="aidar")

        self.assertEqual(mock_engine.calls[0], ("Р+одос +Айлэнд & друзья.", "eugene", False))
        self.assertEqual(
            mock_engine.calls[1],
            ('<speak><prosody rate="130%">Р+одос +Айлэнд &amp; друзья.</prosody></speak>', "aidar", True),
        )
        with wave.open(io.BytesIO(wav_plain), "rb") as wf:
            self.assertEqual(wf.getframerate(), 48000)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertGreater(wf.getnframes(), 4000)
        self.assertLess(len(wav_fast), len(wav_plain))

    def test_http_server_health_and_tts(self) -> None:
        mock_engine = _MockSileroEngine()
        silero = SileroOnnxTTS(speaker="eugene", engine=mock_engine)
        proc = ArknightsTextProcessor(self.dict_dir, use_ruaccent=False)
        state = TTSServiceState(tts=silero, processor=proc)

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health").read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["engine"], "silero")
            self.assertEqual(health["sample_rate"], 48000)
            self.assertEqual(health["speaker"], "eugene")

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/tts",
                data=json.dumps({"text": "Родос Айленд.", "speed": 1.4, "speaker": "xenia"}).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
            )
            wav_bytes = urllib.request.urlopen(req).read()
            self.assertTrue(wav_bytes.startswith(b"RIFF"))
            self.assertEqual(
                mock_engine.calls[-1],
                ('<speak><prosody rate="140%">Р+одос +Айлэнд.</prosody></speak>', "xenia", True),
            )
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
