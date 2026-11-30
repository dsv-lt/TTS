"""Шаг 3: нарезка речи через Silero VAD и нормализация в 22050 Hz моно PCM16."""

from __future__ import annotations

import argparse
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore
from scipy.signal import resample_poly  # type: ignore

from pipeline.common import load_pipeline_config, resolve_path


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Преобразует аудио в моно float32."""
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Передискретизирует сигнал через полифазный фильтр."""
    if orig_sr == target_sr:
        return audio
    divisor = gcd(orig_sr, target_sr)
    return resample_poly(audio, target_sr // divisor, orig_sr // divisor).astype(np.float32)


def normalize_clip(audio: np.ndarray, target_dbfs: float, peak_limit: float) -> np.ndarray:
    """Нормализует клип по RMS с защитой от клиппинга."""
    rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = target_rms / rms
    scaled = audio * gain
    peak = float(np.max(np.abs(scaled)) + 1e-12)
    if peak > peak_limit:
        scaled = scaled * (peak_limit / peak)
    return np.clip(scaled, -1.0, 1.0)


def split_long_segment(
    audio_sr: np.ndarray,
    start_sample: int,
    end_sample: int,
    sr: int,
    max_sec: float,
    min_sec: float,
) -> list[tuple[int, int]]:
    """Делит слишком длинный сегмент в точке минимальной энергии около середины."""
    max_samples = int(max_sec * sr)
    min_samples = int(min_sec * sr)
    if end_sample - start_sample <= max_samples:
        return [(start_sample, end_sample)]

    mid_lo = start_sample + int((end_sample - start_sample) * 0.35)
    mid_hi = start_sample + int((end_sample - start_sample) * 0.65)
    win = max(1, int(0.05 * sr))

    best_split = (start_sample + end_sample) // 2
    best_energy = float("inf")
    for pos in range(mid_lo, max(mid_lo + 1, mid_hi - win), win // 2 or 1):
        energy = float(np.mean(np.square(audio_sr[pos : pos + win])))
        if energy < best_energy:
            best_energy = energy
            best_split = pos + win // 2

    chunks: list[tuple[int, int]] = []
    for sub_start, sub_end in ((start_sample, best_split), (best_split, end_sample)):
        if sub_end - sub_start >= min_samples:
            chunks.extend(split_long_segment(audio_sr, sub_start, sub_end, sr, max_sec, min_sec))
    return chunks


def merge_and_filter_segments(
    timestamps: list[dict[str, int]],
    audio_22k: np.ndarray,
    sr: int,
    min_sec: float,
    max_sec: float,
    pad_ms: int,
) -> list[tuple[int, int]]:
    """Объединяет короткие фразы до max_sec и дробит слишком длинные."""
    pad_samples = int(pad_ms / 1000.0 * sr)
    max_samples = int(max_sec * sr)
    min_samples = int(min_sec * sr)
    total_len = len(audio_22k)

    # Переводим сэмплы 16 kHz -> target sr.
    scale = sr / 16000.0
    raw_spans = [
        (
            max(0, int(ts["start"] * scale) - pad_samples),
            min(total_len, int(ts["end"] * scale) + pad_samples),
        )
        for ts in timestamps
    ]
    if not raw_spans:
        return []

    merged: list[tuple[int, int]] = [raw_spans[0]]
    for st, en in raw_spans[1:]:
        prev_st, prev_en = merged[-1]
        if en - prev_st <= max_samples and (st - prev_en) <= int(0.8 * sr):
            merged[-1] = (prev_st, en)
        else:
            merged.append((st, en))

    final_spans: list[tuple[int, int]] = []
    for st, en in merged:
        if en - st < min_samples:
            continue
        final_spans.extend(split_long_segment(audio_22k, st, en, sr, max_sec, min_sec))
    return final_spans


def main() -> int:
    import torch  # type: ignore
    from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore

    cfg = load_pipeline_config()
    aud = cfg["audio"]

    parser = argparse.ArgumentParser(description="Нарезка речи через Silero VAD и нормализация")
    parser.add_argument("--input-dir", type=Path, default=resolve_path(cfg["paths"]["vocals_dir"]))
    parser.add_argument("--output-dir", type=Path, default=resolve_path(cfg["paths"]["wavs_dir"]))
    parser.add_argument("--sample-rate", type=int, default=int(aud["sample_rate"]))
    parser.add_argument("--min-sec", type=float, default=float(aud["min_clip_sec"]))
    parser.add_argument("--max-sec", type=float, default=float(aud["max_clip_sec"]))
    parser.add_argument("--min-silence-ms", type=int, default=int(aud["min_silence_ms"]))
    parser.add_argument("--pad-ms", type=int, default=int(aud["pad_ms"]))
    parser.add_argument("--target-dbfs", type=float, default=float(aud["target_dbfs"]))
    parser.add_argument("--peak-limit", type=float, default=float(aud["peak_limit"]))
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=float(aud.get("max_total_minutes", 0)),
        help="Максимум минут нарезанной речи (0 — без ограничения)",
    )
    parser.add_argument(
        "--block-minutes",
        type=float,
        default=10.0,
        help="Размер потокового блока чтения длинных WAV в минутах",
    )
    parser.add_argument("--clear", action="store_true", help="Очистить папку wavs перед нарезкой")
    args = parser.parse_args()

    vocal_files = sorted(args.input_dir.glob("*.wav"))
    if not vocal_files:
        raise FileNotFoundError(f"Нет вокальных файлов в {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.clear:
        for old_wav in args.output_dir.glob("*.wav"):
            old_wav.unlink()

    vad_model = load_silero_vad()
    clip_idx = 1
    total_sec = 0.0
    max_sec = args.max_minutes * 60.0 if args.max_minutes > 0 else 0.0

    for vocal_wav in vocal_files:
        if max_sec > 0 and total_sec >= max_sec:
            break

        saved_from_file = 0
        with sf.SoundFile(vocal_wav, mode="r") as snd:
            orig_sr = int(snd.samplerate)
            block_frames = max(1, int(args.block_minutes * 60.0 * orig_sr))
            while True:
                if max_sec > 0 and total_sec >= max_sec:
                    break
                block = snd.read(block_frames, dtype="float32", always_2d=False)
                if len(block) == 0:
                    break

                mono = to_mono_float32(block)
                audio_16k = resample_audio(mono, orig_sr, 16000)
                audio_target = resample_audio(mono, orig_sr, args.sample_rate)

                timestamps = get_speech_timestamps(
                    torch.from_numpy(audio_16k),
                    vad_model,
                    sampling_rate=16000,
                    min_silence_duration_ms=args.min_silence_ms,
                )
                spans = merge_and_filter_segments(
                    timestamps,
                    audio_target,
                    args.sample_rate,
                    min_sec=args.min_sec,
                    max_sec=args.max_sec,
                    pad_ms=args.pad_ms,
                )

                for st, en in spans:
                    if max_sec > 0 and total_sec >= max_sec:
                        break
                    clip = normalize_clip(audio_target[st:en], args.target_dbfs, args.peak_limit)
                    out_path = args.output_dir / f"utt_{clip_idx:05d}.wav"
                    sf.write(out_path, clip, args.sample_rate, subtype="PCM_16")
                    total_sec += len(clip) / args.sample_rate
                    clip_idx += 1
                    saved_from_file += 1

                del block, mono, audio_16k, audio_target

        print(f"{vocal_wav.name}: нарезано {saved_from_file} клипов")

    print(f"Итого: {clip_idx - 1} клипов, общая длительность {total_sec / 60.0:.2f} мин -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
