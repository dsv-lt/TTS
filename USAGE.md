# Подробная инструкция по использованию

Это руководство описывает полный цикл работы с проектом: от подготовки аудио с YouTube и обучения голосовой модели **Piper VITS** на ПК с GPU до экспорта в ONNX, обновления словаря **Arknights** и запуска автономной озвучки на Android через Termux.

---

## 1. Структура проекта

| Путь | Назначение |
| :--- | :--- |
| `config/sources.txt` | Список URL видео на YouTube (по одному на строку, `#` — комментарий) |
| `config/pipeline.yaml` | Основные настройки: частота дискретизации, модели очистки/транскрибации/ударений, параметры обучения и сервера |
| `config/phoneme_config_ru.json` | Алфавит модели (`phoneme_type: "text"`): кириллица, `ё`, `+`, NFD-модификаторы (`\u0306`, `\u0308`) и базовая пунктуация |
| `arknights_dict/` | Словарь произношения и текстовый процессор ([`GLOSSARY_GUIDE.md`](arknights_dict/GLOSSARY_GUIDE.md)) |
| `pipeline/` | Скрипты подготовки датасета (шаги `01–04`), обучения (`05`) и экспорта (`06`) |
| `tablet/` | Автономный ONNX-рантайм и HTTP TTS-сервер для Android / Termux ([`ANDROID_SETUP.md`](tablet/ANDROID_SETUP.md)) |
| `data/` | Рабочие данные: `raw/` (исходные WAV), `vocals/` (очищенный голос), `dataset/` (`wavs/`, `metadata.csv`, `config.json`) |
| `checkpoints/` | Чекпоинты обучения и логи TensorBoard (`lightning_logs/`) |
| `models/` | Экспортированные `.onnx`, `.onnx.json` и тестовый `test_sample.wav` |

---

## 2. Активация окружения на ПК

Перед запуском любых скриптов перейдите в корень проекта и активируйте виртуальное окружение (чтобы в `PATH` были доступны `python`, `yt-dlp`, `audio-separator` и встроенный `ffmpeg`):

```bash
cd /path/to/TTS
source .venv/bin/activate
export PATH="$PWD/.venv/bin:$PATH"
```

---

## 3. Подготовка датасета (шаги 01–04)

### Шаг 0. Настройка источников и параметров
1. При необходимости добавьте или замените ссылки в [`config/sources.txt`](config/sources.txt).
2. При необходимости подправьте параметры в [`config/pipeline.yaml`](config/pipeline.yaml) (например, `dereverb_enabled: true`, если в видео заметное комнатное эхо).

### Запуск по шагам

- **Шаг 01 — Скачивание аудио с YouTube (`data/raw/`):**
  ```bash
  python -m pipeline.01_download_audio
  ```
  Уже скачанные ролики фиксируются в `data/raw/downloaded.txt` и при повторном запуске пропускаются. Для принудительной перезагрузки добавьте `--force`.

- **Шаг 02 — Отделение чистого голоса от музыки и эффектов (`data/vocals/`):**
  ```bash
  python -m pipeline.02_separate_vocals
  ```
  По умолчанию в `config/pipeline.yaml` включён лимит `max_total_minutes: 60` (60 минут чистой речи более чем достаточно для одного диктора и экономит часы обработки; передать `--max-minutes 0` можно, если нужно обработать все исходники целиком).
  Если на записи слышна реверберация (эхо), добавьте второй проход очистки:
  ```bash
  python -m pipeline.02_separate_vocals --dereverb
  ```

- **Шаг 03 — Нарезка по паузам и нормализация (`data/dataset/wavs/`):**
  ```bash
  python -m pipeline.03_slice_and_normalize
  ```
  Режет речь через Silero VAD на фрагменты 2.5–10 сек (до `max_total_minutes`), переводит в 22050 Гц моно PCM16 и выравнивает громкость. Чтобы очистить старую нарезку перед новым запуском, используйте `--clear`.

- **Шаг 04 — Транскрибация и расстановка ударений (`data/dataset/metadata.csv`):**
  ```bash
  python -m pipeline.04_transcribe_and_stress
  ```
  По умолчанию используется быстрая модель `large-v3-turbo` (`beam_size: 2`). Создаёт два файла:
  - `data/dataset/metadata_raw.csv` — сырой текст из `faster-whisper` (удобно просматривать глазами);
  - `data/dataset/metadata.csv` — нормализованный текст со знаком `+` перед ударными гласными (идёт в обучение).

### Единый запуск всех или части шагов
```bash
# Запустить шаги 01..04 подряд:
python -m pipeline.run_dataset_pipeline

# Или продолжить, например, с шага 2 по шаг 4 (если аудио уже скачано в data/raw/):
python -m pipeline.run_dataset_pipeline --from-step 2 --to-step 4
```

> **Рекомендация перед обучением:** просмотрите первые 30–50 строк `data/dataset/metadata_raw.csv` и `data/dataset/metadata.csv`, а также прослушайте несколько клипов из `data/dataset/wavs/` — убедитесь, что музыка вырезана чисто, а фразы не обрываются на середине слова.

---

## 4. Обучение модели (шаг 05)

1. **Проверка команды и символов датасета (без старта обучения):**
   ```bash
   python -m pipeline.05_train_piper --dry-run
   ```
   Скрипт скопирует конфиг алфавита в `data/dataset/config.json`, создаст `data/dataset/phoneme_map.json` и выведет итоговую команду `piper.train fit`.

2. **Пробный прогон на 2 эпохи** (убедиться, что кэширование датасета, `monotonic_align` и шаг на GPU проходят без ошибок):
   ```bash
   python -m pipeline.05_train_piper --max-epochs 2
   ```

3. **Полноценное обучение (оптимизировано по скорости):**
   По умолчанию в `config/pipeline.yaml` включены `batch_size: 32`, `max_epochs: 250`, проверка валидации раз в 5 эпох (`check_val_every_n_epoch: 5`) и отключён тяжёлый расчёт UTMOS (`mos_metric: "none"`).

   - **Быстрый старт через warmstart с готового русского голоса (рекомендуется — в разы быстрее, чем с нуля):**
     ```bash
     python -m pipeline.05_train_piper --download-base-voice dmitri
     ```
     Доступные базовые мужские/женские голоса: `dmitri`, `ruslan`, `irina`. Чекпоинт скачается в `checkpoints/base/`, а вокодер и внутренние слои сразу стартуют с уже обученной русской речи.
   - **Облегчённая модель с нуля (`--preset low` — меньше каналов и примерно вдвое быстрее эпоха):**
     ```bash
     python -m pipeline.05_train_piper --preset low
     ```
   - **Обычный запуск `medium` с нуля:**
     ```bash
     python -m pipeline.05_train_piper
     ```
   - Если не хватает видеопамяти (VRAM), уменьшите размер батча:
     ```bash
     python -m pipeline.05_train_piper --batch-size 16
     ```
   - Для **продолжения** с сохранённого чекпоинта (или ручного `--warmstart-ckpt`):
     ```bash
     python -m pipeline.05_train_piper --ckpt-path checkpoints/lightning_logs/version_0/checkpoints/last.ckpt
     ```
   - Для фонового запуска с логом:
     ```bash
     mkdir -p logs
     nohup python -m pipeline.05_train_piper > logs/train.log 2>&1 &
     tail -f logs/train.log
     ```

4. **Мониторинг метрик через TensorBoard:**
   ```bash
   tensorboard --logdir checkpoints
   ```
   Не останавливайтесь только по выходу `val_mel` на плато: в VITS качество дикции и чистота тембра продолжают улучшаться за счёт GAN-лоссов. Регулярно экспортируйте промежуточный чекпоинт и оценивайте голос на слух.

---

## 5. Экспорт в ONNX и проверка синтеза (шаг 06)

```bash
# Экспорт последнего чекпоинта в models/vampirum_ru.onnx (+ int8-версия и test_sample.wav):
python -m pipeline.06_export_onnx --quantize-int8

# Или экспорт конкретного чекпоинта:
python -m pipeline.06_export_onnx --checkpoint checkpoints/lightning_logs/version_0/checkpoints/last.ckpt --quantize-int8
```

На выходе в папке `models/` появятся:
- `vampirum_ru.onnx` и `vampirum_ru.onnx.json` — основная модель;
- `vampirum_ru_int8.onnx` и `vampirum_ru_int8.onnx.json` — облегчённая квантованная версия (если передан `--quantize-int8`);
- `test_sample.wav` — контрольный аудиофайл, синтезированный на фразе с терминами Arknights.

---

## 6. Работа со словарём Arknights

- `arknights_dict/replacements.json` — латиница и аббревиатуры (`Rhodes Island`, `Kal'tsit`, `L.G.D.`).
- `arknights_dict/base_terms.json` — базовые русские термины, имена, расы и локации с `+` перед ударной гласной.
- `arknights_dict/regex_rules.json` — шаблоны по основам слов для сложных склонений.

После любых правок пересоберите развёрнутый словарь падежей:
```bash
python arknights_dict/build_dict.py
```

Если локальный TTS-сервер уже запущен, обновите словарь без перезапуска процесса:
```bash
curl -X POST http://127.0.0.1:5000/reload-dict
```

Незнакомые слова с заглавной буквы в середине предложений автоматически записываются в `unknown_words.txt`. Подробный разбор всех нюансов словаря см. в [`arknights_dict/GLOSSARY_GUIDE.md`](arknights_dict/GLOSSARY_GUIDE.md).

---

## 7. Использование на Android (Termux)

1. Скопируйте на устройство в папку `models/` файлы `vampirum_ru.onnx` и `vampirum_ru.onnx.json` (или `_int8`-пару).
2. Запустите локальный сервер:
   ```bash
   chmod +x tablet/start_termux.sh
   ./tablet/start_termux.sh
   ```
3. Проверьте работу:
   - `http://127.0.0.1:5000/health` — статус сервера и число форм в словаре;
   - `http://127.0.0.1:5000/tts?text=Доктор+и+Кальцит+на+Родос+Айленд` — синтез WAV.
4. Полная настройка Termux, системного TTS-моста, работы в фоне и озвучки текста с YouTube описана в [`tablet/ANDROID_SETUP.md`](tablet/ANDROID_SETUP.md).

---

## 8. Частые проблемы и решения

| Ситуация | Что делать |
| :--- | :--- |
| Нехватка видеопамяти (CUDA OOM) при обучении | Запустите `05_train_piper` с `--batch-size 8` (или `4`). |
| В синтезированном голосе слышно эхо или остатки музыки | Перезапустите шаг `02_separate_vocals` с флагом `--dereverb` и перенарежьте датасет (`03` с `--clear` → `04`). |
| Ошибка символов при проверке `metadata.csv` | Не запускайте с `--ignore-char-check` без понимания причины — проверьте, что в [`config/phoneme_config_ru.json`](config/phoneme_config_ru.json) нет пропущенных знаков, или заново прогоните шаг `04_transcribe_and_stress`. |
| Нужно проверить работоспособность кода после правок | Запустите модульные тесты: `python -m unittest discover -s tests -v`. |
