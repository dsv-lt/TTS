"""Шаг 4: транскрибация через faster-whisper, фильтрация брака и разметка ударений."""

from __future__ import annotations

import argparse
import re
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore
from scipy.signal import resample_poly  # type: ignore
from tqdm import tqdm  # type: ignore

from arknights_dict.text_processor import ArknightsTextProcessor
from pipeline.common import load_phoneme_map, load_pipeline_config, resolve_path


CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")


def main() -> int:
    from faster_whisper import WhisperModel  # type: ignore

    cfg = load_pipeline_config()
    tr_cfg = cfg["transcription"]
    acc_cfg = cfg["accent"]

    parser = argparse.ArgumentParser(description="Транскрибация датасета и расстановка ударений")
    parser.add_argument("--wavs-dir", type=Path, default=resolve_path(cfg["paths"]["wavs_dir"]))
    parser.add_argument("--raw-csv", type=Path, default=resolve_path(cfg["paths"]["metadata_raw_csv"]))
    parser.add_argument("--out-csv", type=Path, default=resolve_path(cfg["paths"]["metadata_csv"]))
    parser.add_argument("--phoneme-config", type=Path, default=resolve_path(cfg["paths"]["phoneme_config"]))
    parser.add_argument("--dict-dir", type=Path, default=resolve_path(cfg["paths"]["dict_dir"]))
    parser.add_argument("--whisper-model", default=tr_cfg["model"])
    parser.add_argument("--device", default=tr_cfg["device"])
    parser.add_argument("--compute-type", default=tr_cfg["compute_type"])
    parser.add_argument("--ruaccent-model", default=acc_cfg["pc_model_size"])
    args = parser.parse_args()

    wav_files = sorted(args.wavs_dir.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"Нет клипов для транскрибации в {args.wavs_dir}")

    phoneme_map = load_phoneme_map(args.phoneme_config)
    allowed_chars = set(phoneme_map.keys()) - {"_", "^", "$"}

    whisper = WhisperModel(args.whisper_model, device=args.device, compute_type=args.compute_type)
    processor = ArknightsTextProcessor(
        dict_dir=args.dict_dir,
        use_ruaccent=True,
        ruaccent_model=args.ruaccent_model,
        device=acc_cfg.get("device", "CPU"),
    )

    raw_rows: list[str] = []
    stressed_rows: list[str] = []
    kept_sec = 0.0
    filtered = 0

    for wav_path in tqdm(wav_files, desc="Транскрибация"):
        audio, orig_sr = sf.read(wav_path, dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        duration = float(len(audio)) / float(orig_sr)
        if orig_sr != 16000:
            div = gcd(orig_sr, 16000)
            audio_16k = resample_poly(audio, 16000 // div, orig_sr // div).astype(np.float32)
        else:
            audio_16k = audio.astype(np.float32)

        segments, _ = whisper.transcribe(
            audio_16k,
            language=tr_cfg["language"],
            beam_size=int(tr_cfg["beam_size"]),
            vad_filter=False,
        )
        segs = list(segments)
        if not segs:
            filtered += 1
            continue

        avg_logprob = sum(s.avg_logprob for s in segs) / len(segs)
        max_no_speech = max(s.no_speech_prob for s in segs)
        raw_text = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()

        if (
            not raw_text
            or not CYRILLIC_RE.search(raw_text)
            or avg_logprob < float(tr_cfg["min_avg_logprob"])
            or max_no_speech > float(tr_cfg["max_no_speech_prob"])
        ):
            filtered += 1
            continue

        chars_per_sec = len(raw_text) / max(duration, 0.1)
        if chars_per_sec < float(tr_cfg["min_chars_per_sec"]) or chars_per_sec > float(tr_cfg["max_chars_per_sec"]):
            filtered += 1
            continue

        stressed_text = processor.process(raw_text, allowed_chars=allowed_chars)
        if not stressed_text:
            filtered += 1
            continue

        raw_rows.append(f"{wav_path.name}|{raw_text}")
        stressed_rows.append(f"{wav_path.name}|{stressed_text}")
        kept_sec += duration

    args.raw_csv.parent.mkdir(parents=True, exist_ok=True)
    args.raw_csv.write_text("\n".join(raw_rows) + ("\n" if raw_rows else ""), encoding="utf-8")
    args.out_csv.write_text("\n".join(stressed_rows) + ("\n" if stressed_rows else ""), encoding="utf-8")

    print(
        f"Готово: сохранено {len(stressed_rows)} клипов ({kept_sec / 60.0:.2f} мин), "
        f"отфильтровано {filtered}. Файлы: {args.raw_csv}, {args.out_csv}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
