# Кастомный русский TTS для Arknights

> Изначальная задумка проекта провалилась: развернуть локальную модель (F5-TTS-Russian / Fish Speech / XTTS-v2) на телефоне накладно, и не всегда возможно, а обучение на архитектуре Piper VITS с dereverb_enabled: false без идеально записанного голоса без шумов дает слабый результат - голос звучит слишком неестественно и машинно, так на это еще и накладываются ошибки автотранскрибации Whisper.
>
> Дальнейшая разработка проекта перенесена в https://github.com/dsv-lt/TTS_OCR.

Полный автономный пайплайн для обучения компактной русской модели **Piper VITS** (`phoneme_type=text`, ~35–60 МБ ONNX) на голосе с YouTube-канала `@Vampirum777` (или любом другом дикторе) с точными ударениями через **RUAccent** и расширяемым словарём терминов и имён **Arknights**.

> На Windows пайплайн запускается в **WSL2 (Ubuntu)**. Подробная инструкция по работе в Windows/WSL2, управлению обучением и масштабированию на все ~6 часов записи находится в [USAGE.md](USAGE.md).

## Статус проекта (что уже сделано)

- Настроено окружение `.venv` (PyTorch с CUDA 12.8+, `piper-tts` со скомпилированным `monotonic_align`, `audio-separator`, `faster-whisper`, `silero-vad`, `ruaccent`, `pymorphy3`, встроенный `ffmpeg`).
- Скачаны оба исходных видео с YouTube из [`config/sources.txt`](config/sources.txt) (~6.6 часа аудио в `data/raw/`).
- Собран словарь Arknights ([`arknights_dict/arknights_stress_dict.json`](arknights_dict/arknights_stress_dict.json), 1211 словоформ + разбор нюансов в [GLOSSARY_GUIDE.md](arknights_dict/GLOSSARY_GUIDE.md)).
- Подготовлен полный ~6.6-часовой датасет (**3452 клипа**, `387.43` мин чистой речи) на базе обоих видео и выполнена транскрибация + разметка ударений.
- Проведено обучение модели Piper VITS (`warmstart` с `dmitri/medium` → 60-минутный этап `epoch=184-val_mel=0.4039.ckpt` → дообучение на всех ~6.6 часах до плато, лучший чекпоинт `epoch=69-val_mel=0.4151.ckpt`).
- Готовая модель экспортирована и загружена в репозиторий: [`models/vampirum_ru.onnx`](models/vampirum_ru.onnx) (`fp32`), [`models/vampirum_ru_int8.onnx`](models/vampirum_ru_int8.onnx) (`int8`) и тестовый WAV [`models/test_sample.wav`](models/test_sample.wav).

---

## Архитектура

1. **ПК с GPU (Linux / Windows WSL2 Ubuntu)** — скачивание видео с YouTube (`yt-dlp`), отделение чистого голоса (`BS-RoFormer` с разбивкой по 20-минутным сегментам и 5-минутным чанкам), потоковая нарезка по паузам (`Silero VAD`), транскрибация (`faster-whisper large-v3-turbo`), расстановка ударений (`словарь Arknights` + `RUAccent turbo3.1`), обучение лёгкой модели **Piper VITS** напрямую на кириллице со знаком `+` (без `espeak-ng`, который ломает русские ударения) и экспорт в `.onnx`.
2. **Android (Termux) и ПК (Intel / AMD CPU)** — локальный HTTP-сервер на `127.0.0.1:5000`:
   - Уровень 1 (`arknights_dict/replacements.json`): латиница и аббревиатуры (`Rhodes Island`, `L.G.D.`, `Dr.`).
   - Уровень 2 (`arknights_dict/regex_rules.json` + `arknights_stress_dict.json`): термины и падежные формы Arknights.
   - Уровень 3 (`RUAccent tiny2.1`): автоударения и восстановление `ё` для остальных русских слов с защитой уже размеченных терминов Arknights.
   - Синтез (`tablet/onnx_tts.py`) поверх `onnxruntime` + `numpy`.

---

## Быстрый старт на ПК (WSL2 Ubuntu / Linux)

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
- `python3 -m pipeline.02_separate_vocals` — выделение чистого голоса (`--dereverb` при наличии эха, `--max-minutes 0` для всех ~6 часов)
- `python3 -m pipeline.03_slice_and_normalize --clear` — нарезка Silero VAD (2.5–10 сек, 22050 Гц моно)
- `python3 -m pipeline.04_transcribe_and_stress` — `faster-whisper` + словарь Arknights + `RUAccent`

### 3. Обучение и экспорт в ONNX (шаги 05–06)
```bash
# Проверка команды и символов без запуска обучения:
python3 -m pipeline.05_train_piper --dry-run

# Быстрое обучение с warmstart от русского базового голоса:
python3 -m pipeline.05_train_piper --download-base-voice dmitri

# Экспорт лучшего чекпоинта в ONNX (+ сжатая int8-версия и тестовый WAV):
python3 -m pipeline.06_export_onnx --quantize-int8
```

---

## Развёртывание на Android (Termux) и ПК (Intel / AMD)

- **ПК с Intel и AMD (встроенная графика / CPU, без CUDA и переобучения):** запуск через `Silero v5.6 ONNX` (`48 кГц`, 5 чистых голосов) или готовую `.onnx`-модель описан в [PC_INTEL_AMD.md](PC_INTEL_AMD.md).
- **Android (Termux):** подробная пошаговая инструкция по установке Termux, запуску `Silero v5.6 ONNX` и `Piper`, настройке системного TTS-моста, работы в фоне и озвучке YouTube находится в [tablet/ANDROID_SETUP.md](tablet/ANDROID_SETUP.md).

---

## Тесты

```bash
python3 -m unittest discover -s tests -v
```
