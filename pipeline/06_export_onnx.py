"""Шаг 6: экспорт обученного чекпоинта Piper в ONNX (+ int8 и тест синтеза)."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from pipeline.common import load_pipeline_config, resolve_path


def export_checkpoint_to_onnx(ckpt: Path, onnx_path: Path) -> None:
    """Экспортирует .ckpt в ONNX через классический TorchScript-экспортёр (dynamo=False)."""
    import torch  # type: ignore
    from piper.train import export_onnx as piper_export  # type: ignore

    orig_export = torch.onnx.export
    orig_argv = sys.argv

    def _legacy_export(*args: object, **kwargs: object) -> object:
        kwargs.setdefault("dynamo", False)
        return orig_export(*args, **kwargs)

    torch.onnx.export = _legacy_export  # type: ignore[assignment]
    sys.argv = [
        "piper.train.export_onnx",
        "--checkpoint",
        str(ckpt),
        "--output-file",
        str(onnx_path),
    ]
    try:
        piper_export.main()
    finally:
        torch.onnx.export = orig_export
        sys.argv = orig_argv


def find_latest_checkpoint(checkpoints_dir: Path) -> Path:
    """Находит самый свежий .ckpt в каталоге чекпоинтов (игнорируя базовые warmstart-веса)."""
    ckpts = [
        p
        for p in checkpoints_dir.rglob("*.ckpt")
        if "base" not in p.relative_to(checkpoints_dir).parts
    ]
    ckpts.sort(key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise FileNotFoundError(f"В {checkpoints_dir} не найдено ни одного обученного .ckpt файла.")
    return ckpts[-1]


def main() -> int:
    cfg = load_pipeline_config()
    paths = cfg["paths"]
    voice_name = cfg["training"]["voice_name"]

    parser = argparse.ArgumentParser(description="Экспорт Piper VITS в ONNX и проверка синтеза")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Путь к .ckpt (по умолчанию последний)")
    parser.add_argument("--output-dir", type=Path, default=resolve_path(paths["models_dir"]))
    parser.add_argument("--quantize-int8", action="store_true", help="Создать сжатую int8-версию модели")
    parser.add_argument(
        "--ruaccent-model",
        default=cfg["accent"]["pc_model_size"],
        help="Модель RUAccent для тестового синтеза (по умолчанию turbo3.1)",
    )
    parser.add_argument("--skip-smoke-test", action="store_true", help="Не запускать тестовый синтез")
    args = parser.parse_args()

    ckpt = args.checkpoint or find_latest_checkpoint(resolve_path(paths["checkpoints_dir"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = args.output_dir / f"{voice_name}.onnx"
    onnx_json_path = args.output_dir / f"{voice_name}.onnx.json"

    print(f"Экспорт ONNX: {ckpt} -> {onnx_path}")
    export_checkpoint_to_onnx(ckpt, onnx_path)

    dataset_cfg = resolve_path(paths["dataset_config"])
    src_cfg = dataset_cfg if dataset_cfg.exists() else resolve_path(paths["phoneme_config"])
    shutil.copy2(src_cfg, onnx_json_path)
    print(f"Модель и конфиг сохранены:\n  {onnx_path}\n  {onnx_json_path}")

    if args.quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

        int8_path = args.output_dir / f"{voice_name}_int8.onnx"
        int8_json_path = args.output_dir / f"{voice_name}_int8.onnx.json"
        quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QUInt8)
        shutil.copy2(onnx_json_path, int8_json_path)
        print(f"Квантованная int8 модель: {int8_path}")

    if not args.skip_smoke_test:
        from arknights_dict.text_processor import ArknightsTextProcessor
        from tablet.onnx_tts import PiperOnnxTTS

        processor = ArknightsTextProcessor(
            dict_dir=resolve_path(paths["dict_dir"]),
            use_ruaccent=True,
            ruaccent_model=args.ruaccent_model,
            device="CPU",
        )
        tts = PiperOnnxTTS(onnx_path, onnx_json_path)
        sample_text = (
            "Доктор, Кальцит и Амия прибыли на Родос Айленд. "
            "Ориджиниум и Орипатия угрожают Чернобогу."
        )
        prepared = processor.process(sample_text, allowed_chars=tts.allowed_chars)
        wav_bytes = tts.synthesize_wav_bytes(prepared)
        sample_wav = args.output_dir / "test_sample.wav"
        sample_wav.write_bytes(wav_bytes)
        print(f"Тестовый текст: {prepared}\nТестовое аудио сохранено: {sample_wav}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
