"""Лёгкий инференс Piper VITS (phoneme_type=text) поверх ONNX Runtime и NumPy."""

from __future__ import annotations

import io
import json
import re
import unicodedata
import wave
from array import array
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - только для сред без numpy
    np = None  # type: ignore[assignment]


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


def split_sentences(text: str, max_len: int = 220) -> list[str]:
    """Разбивает длинный текст на предложения и короткие фразы для низкой задержки."""
    raw_parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text.strip()) if p.strip()]
    chunks: list[str] = []
    for part in raw_parts:
        if len(part) <= max_len:
            chunks.append(part)
            continue
        words = part.split()
        buf: list[str] = []
        buf_len = 0
        for w in words:
            add_len = len(w) + (1 if buf else 0)
            if buf and buf_len + add_len > max_len:
                chunks.append(" ".join(buf))
                buf = [w]
                buf_len = len(w)
            else:
                buf.append(w)
                buf_len += add_len
        if buf:
            chunks.append(" ".join(buf))
    return chunks


def pcm16_to_wav_bytes(pcm: Any, sample_rate: int) -> bytes:
    """Упаковывает моно PCM16 массив в WAV-байты без внешних зависимостей."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        if np is not None and isinstance(pcm, np.ndarray):
            wf.writeframes(pcm.astype(np.int16).tobytes())
        elif isinstance(pcm, array):
            wf.writeframes(pcm.tobytes())
        else:
            wf.writeframes(array("h", pcm).tobytes())
    return buf.getvalue()


class PiperOnnxTTS:
    """Движок синтеза речи из ONNX-модели Piper (режим phoneme_type=text)."""

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path | None = None,
        num_threads: int = 4,
        sentence_pause_sec: float = 0.18,
        session: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.config_path = Path(config_path) if config_path else Path(f"{self.model_path}.json")
        self.sentence_pause_sec = sentence_pause_sec

        with self.config_path.open("r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.sample_rate: int = int(self.config["audio"]["sample_rate"])
        self.phoneme_id_map: dict[str, list[int]] = self.config["phoneme_id_map"]
        inf = self.config.get("inference", {})
        self.noise_scale: float = float(inf.get("noise_scale", 0.667))
        self.length_scale: float = float(inf.get("length_scale", 1.0))
        self.noise_w: float = float(inf.get("noise_w", 0.8))

        self.pad_id = int(self.phoneme_id_map["_"][0])
        self.bos_id = int(self.phoneme_id_map["^"][0])
        self.eos_id = int(self.phoneme_id_map["$"][0])
        self.allowed_chars = set(self.phoneme_id_map.keys()) - {"_", "^", "$"}

        if session is not None:
            self.session = session
        else:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = num_threads
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )

        self._input_names = {inp.name for inp in self.session.get_inputs()}

    def text_to_ids(self, sentence: str) -> list[int]:
        """Кодирует подготовленную строку с '+' в последовательность ID Piper VITS."""
        ids = [self.bos_id, self.pad_id]
        for ch in unicodedata.normalize("NFD", sentence):
            mapped = self.phoneme_id_map.get(ch)
            if mapped is None:
                continue
            for token_id in mapped:
                ids.append(int(token_id))
                ids.append(self.pad_id)
        ids.append(self.eos_id)
        return ids

    def synthesize_sentence_pcm16(
        self,
        sentence: str,
        length_scale: float | None = None,
        speaker_id: int = 0,
    ) -> Any:
        """Синтезирует одно предложение в int16 PCM массив."""
        ids = self.text_to_ids(sentence)
        if len(ids) <= 3:
            return np.zeros(0, dtype=np.int16) if np is not None else array("h")

        l_scale = self.length_scale if length_scale is None else float(length_scale)
        if np is not None:
            inputs: dict[str, Any] = {
                "input": np.array([ids], dtype=np.int64),
                "input_lengths": np.array([len(ids)], dtype=np.int64),
                "scales": np.array([self.noise_scale, l_scale, self.noise_w], dtype=np.float32),
            }
            if "sid" in self._input_names:
                inputs["sid"] = np.array([speaker_id], dtype=np.int64)
            audio = self.session.run(None, inputs)[0]
            audio_1d = np.asarray(audio, dtype=np.float32).squeeze()
            return (np.clip(audio_1d, -1.0, 1.0) * 32767.0).astype(np.int16)

        inputs = {
            "input": [ids],
            "input_lengths": [len(ids)],
            "scales": [self.noise_scale, l_scale, self.noise_w],
        }
        if "sid" in self._input_names:
            inputs["sid"] = [speaker_id]
        audio = self.session.run(None, inputs)[0]
        flat = audio[0] if isinstance(audio, (list, tuple)) and audio and isinstance(audio[0], (list, tuple)) else audio
        return array("h", (int(max(-1.0, min(1.0, float(x))) * 32767.0) for x in flat))

    def synthesize_pcm16(
        self,
        text: str,
        length_scale: float | None = None,
        speaker_id: int = 0,
    ) -> Any:
        """Синтезирует произвольный текст с разбивкой по предложениям и паузами."""
        sentences = split_sentences(text)
        if not sentences:
            n_empty = int(0.1 * self.sample_rate)
            return np.zeros(n_empty, dtype=np.int16) if np is not None else array("h", [0] * n_empty)

        n_pause = int(self.sentence_pause_sec * self.sample_rate)
        if np is not None:
            pause = np.zeros(n_pause, dtype=np.int16)
            parts: list[Any] = []
            for idx, sent in enumerate(sentences):
                pcm = self.synthesize_sentence_pcm16(sent, length_scale=length_scale, speaker_id=speaker_id)
                if len(pcm) == 0:
                    continue
                if idx > 0 and len(pause) > 0 and parts:
                    parts.append(pause)
                parts.append(pcm)
            if not parts:
                return np.zeros(int(0.1 * self.sample_rate), dtype=np.int16)
            return np.concatenate(parts)

        merged = array("h")
        pause_list = [0] * n_pause
        for idx, sent in enumerate(sentences):
            pcm = self.synthesize_sentence_pcm16(sent, length_scale=length_scale, speaker_id=speaker_id)
            if not pcm:
                continue
            if idx > 0 and n_pause > 0 and len(merged) > 0:
                merged.extend(pause_list)
            merged.extend(pcm)
        if not merged:
            merged.extend([0] * int(0.1 * self.sample_rate))
        return merged

    def synthesize_wav_bytes(
        self,
        text: str,
        length_scale: float | None = None,
        speaker_id: int = 0,
    ) -> bytes:
        """Возвращает готовый WAV-файл в байтах."""
        pcm = self.synthesize_pcm16(text, length_scale=length_scale, speaker_id=speaker_id)
        return pcm16_to_wav_bytes(pcm, self.sample_rate)
