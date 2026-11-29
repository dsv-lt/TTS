# Кастомный русский TTS для Arknights

Полный автономный пайплайн для обучения компактной русской модели **Piper VITS** (`phoneme_type=text`, ~35–60 МБ ONNX) на голосе с YouTube-канала `@Vampirum777` (или любом другом дикторе) с точными ударениями через **RUAccent** и расширяемым словарём терминов и имён **Arknights**.

> Подробное пошаговое руководство по запуску всех этапов, управлению обучением и обновлению словаря см. в [USAGE.md](USAGE.md).

## Архитектура

1. **ПК с GPU** — скачивание видео с YouTube (`yt-dlp`), отделение чистого голоса (`BS-RoFormer`), нарезка по паузам (`Silero VAD`), транскрибация (`faster-whisper large-v3`), расстановка ударений (`словарь Arknights` + `RUAccent turbo3.1`), обучение лёгкой модели **Piper VITS** напрямую на кириллице со знаком `+` (без `espeak-ng`, который ломает русские ударения) и экспорт в `.onnx`.
2. **Android-устройство (Termux)** — локальный HTTP-сервер на `127.0.0.1:5000`:
   - Уровень 1 (`arknights_dict/replacements.json`): латиница и аббревиатуры (`Rhodes Island`, `L.G.D.`, `Dr.`).
   - Уровень 2 (`arknights_dict/regex_rules.json` + `arknights_stress_dict.json`): термины и падежные формы Arknights.
   - Уровень 3 (`RUAccent tiny2.1`): автоударения и восстановление `ё` для остальных русских слов с защитой уже размеченных терминов Arknights.
   - Синтез (`tablet/onnx_tts.py`) поверх `onnxruntime` + `numpy`.

---

## Быстрый старт на ПК

> **Примечание:** установите PyTorch под версию CUDA вашего NVIDIA GPU (для современных GPU рекомендуется сборка с CUDA 12.8+).

```bash
python3 -m venv .venv
source .venv/bin/activate

# 1. PyTorch с поддержкой CUDA (пример для CUDA 12.8+)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 2. Зависимости подготовки датасета и обучения
pip install -r requirements/pc_dataset.txt
pip install -r requirements/pc_train.txt
```

### 1. Сборка словаря Arknights
В `config/sources.txt` уже добавлены ролики с канала `@Vampirum777`.
Пересобрать словарь падежей Arknights:
```bash
python3 arknights_dict/build_dict.py
```
Опционально выгрузить список имён/фракций/рас с русскоязычной Arknights Вики в `arknights_dict/wiki_candidates.txt`:
```bash
python3 arknights_dict/build_dict.py --scrape-wiki
```
Подробный разбор работы с терминами, именами, локациями и типичных проблем словаря см. в [arknights_dict/GLOSSARY_GUIDE.md](arknights_dict/GLOSSARY_GUIDE.md).

### 2. Подготовка датасета (шаги 01–04)
```bash
python3 -m pipeline.run_dataset_pipeline
```
Или пошагово:
- `python3 -m pipeline.01_download_audio` — скачивание WAV из `config/sources.txt`
- `python3 -m pipeline.02_separate_vocals` — выделение чистого голоса (`--dereverb` при наличии эха)
- `python3 -m pipeline.03_slice_and_normalize` — нарезка Silero VAD (2.5–10 сек, 22050 Гц моно)
- `python3 -m pipeline.04_transcribe_and_stress` — `faster-whisper` + словарь Arknights + `RUAccent`

После шага 4 проверьте выборочно `data/dataset/metadata_raw.csv` и `data/dataset/metadata.csv`.

### 3. Обучение и экспорт в ONNX (шаги 05–06)
```bash
# Проверка команды и символов без запуска обучения:
python3 -m pipeline.05_train_piper --dry-run

# Запуск обучения:
python3 -m pipeline.05_train_piper

# Экспорт лучшего чекпоинта в ONNX (+ сжатая int8-версия и тестовый WAV):
python3 -m pipeline.06_export_onnx --quantize-int8
```

---

## Развёртывание на Android (Termux)

Подробная пошаговая инструкция по установке Termux, системного TTS-моста, настройке работы в фоне и озвучке YouTube находится в [tablet/ANDROID_SETUP.md](tablet/ANDROID_SETUP.md).

---

## Тесты

```bash
python3 -m unittest discover -s tests -v
```
