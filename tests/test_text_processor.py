"""Модульные тесты словаря Arknights, текстового процессора и ONNX-инференса."""

from __future__ import annotations

import importlib
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arknights_dict.build_dict import build_stress_dictionary  # noqa: E402
from arknights_dict.text_processor import ArknightsTextProcessor, normalize_for_tts  # noqa: E402
from tablet.onnx_tts import PiperOnnxTTS, split_sentences  # noqa: E402
from tablet.silero_tts import SileroOnnxTTS  # noqa: E402


class _MockAccentizer:
    """Имитирует RUAccent, намеренно пытаясь испортить ударение в термине Arknights."""

    def process_all(self, text: str) -> str:
        text = text.replace("Ориджиниума", "Ориджини+ума")
        text = text.replace("появился", "появ+ился")
        text = text.replace("Елка", "Ёлка")
        return text


class _MockOnnxSession:
    def get_inputs(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(name="input"),
            SimpleNamespace(name="input_lengths"),
            SimpleNamespace(name="scales"),
        ]

    def run(self, _outputs: object, inputs: dict[str, object]) -> list[list[list[float]]]:
        lengths = inputs["input_lengths"]
        n_tokens = int(lengths[0])  # type: ignore[index]
        n_samples = max(160, n_tokens * 64)
        audio = [0.25 * math.sin(20.0 * i / n_samples) for i in range(n_samples)]
        return [[audio]]


class TestArknightsPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dict_dir = PROJECT_ROOT / "arknights_dict"
        cls.phoneme_cfg_path = PROJECT_ROOT / "config" / "phoneme_config_ru.json"
        with cls.phoneme_cfg_path.open("r", encoding="utf-8") as f:
            cls.phoneme_cfg = json.load(f)
        cls.allowed_chars = set(cls.phoneme_cfg["phoneme_id_map"].keys()) - {"_", "^", "$"}

    def test_phoneme_config_integrity(self) -> None:
        pmap = self.phoneme_cfg["phoneme_id_map"]
        self.assertEqual(self.phoneme_cfg["phoneme_type"], "text")
        self.assertEqual(self.phoneme_cfg["num_symbols"], len(pmap))
        ids = [vals[0] for vals in pmap.values()]
        self.assertEqual(sorted(ids), list(range(len(pmap))))
        self.assertIn("+", pmap)
        self.assertIn("ё", pmap)

    def test_build_dict_generates_inflections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "stress.json"
            built = build_stress_dictionary(self.dict_dir / "base_terms.json", out)
            self.assertGreater(len(built), 400)
            self.assertEqual(built["ориджиниума"], "оридж+иниума")
            self.assertEqual(built["сарказов"], "сарк+азов")
            self.assertEqual(built["кальцита"], "кальц+ита")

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

    def test_normalize_for_tts_matches_phoneme_map(self) -> None:
        proc = ArknightsTextProcessor(self.dict_dir, use_ruaccent=False)
        sample = '«Rhodes Island» — эвакуация Кальцита и Амии из Чернобога... (срочно)!'
        norm = proc.process(sample, allowed_chars=self.allowed_chars)
        for ch in norm:
            self.assertIn(ch, self.allowed_chars, f"Недопустимый символ {ch!r} в {norm!r}")

    def test_onnx_tts_encoding_and_wav_output(self) -> None:
        sentences = split_sentences("Первая фраза! Вторая фраза? И третья…")
        self.assertEqual(len(sentences), 3)

        tts = PiperOnnxTTS(
            model_path=PROJECT_ROOT / "models" / "dummy.onnx",
            config_path=self.phoneme_cfg_path,
            session=_MockOnnxSession(),
        )
        ids = tts.text_to_ids("а+б")
        # ^, _, а, _, +, _, б, _, $
        self.assertEqual(ids[0], tts.bos_id)
        self.assertEqual(ids[1], tts.pad_id)
        self.assertEqual(ids[-1], tts.eos_id)
        self.assertEqual(len(ids), 9)

        nfd_ids = tts.text_to_ids("ёй")
        # ^, _, е, _, \u0308, _, и, _, \u0306, _, $
        self.assertIn(tts.phoneme_id_map["\u0308"][0], nfd_ids)
        self.assertIn(tts.phoneme_id_map["\u0306"][0], nfd_ids)

        wav_bytes = tts.synthesize_wav_bytes("д+октор. кальц+ит!")
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 22050)
            self.assertGreater(wf.getnframes(), 300)

    def test_train_dry_run(self) -> None:
        res = subprocess.run(
            [sys.executable, "-m", "pipeline.05_train_piper", "--dry-run"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("--data.phoneme_type text", res.stdout)
        self.assertIn("--data.phonemes_path", res.stdout)
        self.assertIn("--model.mos_metric none", res.stdout)
        self.assertIn("--trainer.check_val_every_n_epoch 5", res.stdout)
        self.assertIn("pipeline.piper_runner", res.stdout)

        res_low = subprocess.run(
            [
                sys.executable,
                "-m",
                "pipeline.05_train_piper",
                "--dry-run",
                "--preset",
                "low",
                "--warmstart-ckpt",
                "/tmp/base.ckpt",
                "--warmstart-mode",
                "vocoder",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_low.returncode, 0, msg=res_low.stderr)
        self.assertIn("--model.hidden_channels 128", res_low.stdout)
        self.assertIn("--model.upsample_initial_channel 128", res_low.stdout)
        self.assertIn("--model.vocoder_warmstart_ckpt /tmp/base.ckpt", res_low.stdout)

        res_ws = subprocess.run(
            [
                sys.executable,
                "-m",
                "pipeline.05_train_piper",
                "--dry-run",
                "--warmstart-ckpt",
                "/tmp/base.ckpt",
                "--warmstart-mode",
                "full",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_ws.returncode, 0, msg=res_ws.stderr)
        self.assertIn("--model.warmstart_ckpt /tmp/base.ckpt", res_ws.stdout)

    def test_vocal_separation_segment_planning(self) -> None:
        mod = importlib.import_module("pipeline.02_separate_vocals")
        out_dir = PROJECT_ROOT / "data" / "vocals"
        raw_path = PROJECT_ROOT / "data" / "raw" / "sample.wav"

        short_segs = mod.iter_segments(raw_path, out_dir, raw_dur=600.0, segment_sec=1200.0)
        self.assertEqual(short_segs, [(0.0, 600.0, out_dir / "sample_vocals.wav")])

        long_segs = mod.iter_segments(raw_path, out_dir, raw_dur=3600.0, segment_sec=1200.0)
        self.assertEqual(
            long_segs,
            [
                (0.0, 1200.0, out_dir / "sample_part000_vocals.wav"),
                (1200.0, 1200.0, out_dir / "sample_part001_vocals.wav"),
                (2400.0, 1200.0, out_dir / "sample_part002_vocals.wav"),
            ],
        )

        capped_segs = mod.iter_segments(
            raw_path,
            out_dir,
            raw_dur=3600.0,
            segment_sec=1200.0,
            max_remaining_sec=1500.0,
        )
        self.assertEqual(
            capped_segs,
            [
                (0.0, 1200.0, out_dir / "sample_part000_vocals.wav"),
                (1200.0, 300.0, out_dir / "sample_part001_vocals.wav"),
            ],
        )

    def test_silero_tts_wrapper_and_ssml_rate(self) -> None:
        calls: list[tuple[str, str, bool]] = []

        class _MockSileroEngine:
            speakers = ["aidar", "baya", "eugene", "kseniya", "xenia"]

            def synthesize(self, text: str, speaker: str = "xenia", ssml: bool = False):
                calls.append((text, speaker, ssml))
                n = 2400 if ssml else 4800
                audio = [0.2 * math.sin(20.0 * i / n) for i in range(n)]
                return audio, [1] * len(text)

        silero = SileroOnnxTTS(speaker="eugene", engine=_MockSileroEngine())
        self.assertEqual(silero.sample_rate, 48000)
        self.assertIsNone(silero.allowed_chars)
        self.assertEqual(silero.resolve_speaker("aidar"), "aidar")
        self.assertEqual(silero.resolve_speaker("unknown"), "eugene")

        proc = ArknightsTextProcessor(self.dict_dir, use_ruaccent=False)
        prepared = proc.process("Родос Айленд & друзья.", allowed_chars=silero.allowed_chars)
        self.assertEqual(prepared, "Р+одос +Айлэнд & друзья.")

        wav_plain = silero.synthesize_wav_bytes(prepared, speed=1.0)
        wav_fast = silero.synthesize_wav_bytes(prepared, speed=1.3, speaker="aidar")

        self.assertEqual(calls[0], ("Р+одос +Айлэнд & друзья.", "eugene", False))
        self.assertEqual(
            calls[1],
            ('<speak><prosody rate="130%">Р+одос +Айлэнд &amp; друзья.</prosody></speak>', "aidar", True),
        )
        with wave.open(io.BytesIO(wav_plain), "rb") as wf:
            self.assertEqual(wf.getframerate(), 48000)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertGreater(wf.getnframes(), 4000)
        self.assertLess(len(wav_fast), len(wav_plain))


if __name__ == "__main__":
    unittest.main()
