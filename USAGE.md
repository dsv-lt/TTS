# Подробная инструкция по использованию

Это руководство описывает полный цикл работы с проектом на Windows через **WSL2 (Ubuntu)** или напрямую в Linux: от подготовки аудио с YouTube и обучения голосовой модели **Piper VITS** на GPU до экспорта в ONNX, обновления словаря **Arknights** и запуска автономной озвучки на Android через Termux.

---

## 1. Что уже сделано

- **Окружение и инструменты (`.venv` в WSL2 Ubuntu):** установлены PyTorch с CUDA 12.8, `piper-tts` со скомпилированным расширением `monotonic_align`, `audio-separator`, `faster-whisper`, `silero-vad`, `ruaccent`, `pymorphy3` и встроенный `ffmpeg`.
- **Исходные аудиодорожки с YouTube (`data/raw/`):** скачаны оба видео из [`config/sources.txt`](config/sources.txt) (`0RcE-qLrWPs.wav` — 98.4 мин, `LM85Q9eN9PE.wav` — 299.3 мин, суммарно ~6.6 часов).
- **Словарь произношения Arknights (`arknights_dict/`):** собрано 1211 падежных форм в `arknights_stress_dict.json`, исправлен конфликт омонима «ли» и добавлен подробный разбор в [`GLOSSARY_GUIDE.md`](arknights_dict/GLOSSARY_GUIDE.md).
- **Подготовка полного ~6.6-часового датасета:** после первого 60-минутного прогона (`503` клипа, `epoch=184-val_mel=0.4039.ckpt`, архивирован локально в `models/archive_60m/`) выполнен прогон обоих видео (`data/raw/`) с разбивкой на 20-минутные сегменты, потоковой VAD-нарезкой (**3452 клипа**, `387.43` минут) и транскрибацией + расстановкой ударений в `data/dataset/metadata.csv`.
- **Обучение и экспорт (~6.6-часовая модель):** выполнено дообучение (`warmstart` с чекпоинта 60-минутной модели при `--num-workers 0 --batch-size 8`), лучший чекпоинт на плато — `epoch=69-val_mel=0.4151.ckpt`. Финальные [`models/vampirum_ru.onnx`](models/vampirum_ru.onnx), [`models/vampirum_ru_int8.onnx`](models/vampirum_ru_int8.onnx) и [`models/test_sample.wav`](models/test_sample.wav) экспортированы и загружены в Git-репозиторий.

---

## 2. Структура проекта

| Путь | Назначение |
| :--- | :--- |
| `config/sources.txt` | Список URL видео на YouTube (по одному на строку, `#` — комментарий) |
| `config/pipeline.yaml` | Основные настройки: частота дискретизации, лимит длительности, модели очистки/транскрибации/ударений, параметры обучения и сервера |
| `config/phoneme_config_ru.json` | Алфавит модели (`phoneme_type: "text"`): кириллица, `ё`, `+`, NFD-модификаторы (`\u0306`, `\u0308`) и базовая пунктуация |
| `arknights_dict/` | Словарь произношения и текстовый процессор ([`GLOSSARY_GUIDE.md`](arknights_dict/GLOSSARY_GUIDE.md)) |
| `pipeline/` | Скрипты подготовки датасета (шаги `01–04`), обучения (`05` + `piper_runner`) и экспорта (`06`) |
| `tablet/` | Автономный ONNX-рантайм и HTTP TTS-сервер для Android / Termux ([`ANDROID_SETUP.md`](tablet/ANDROID_SETUP.md)) |
| `data/` | Рабочие данные: `raw/` (исходные WAV), `vocals/` (очищенный голос), `dataset/` (`wavs/`, `metadata.csv`, `config.json`) |
| `checkpoints/` | Базовый warmstart-чекпоинт (`base/`), чекпоинты обучения и логи TensorBoard (`lightning_logs/`) |
| `models/` | Экспортированные `.onnx`, `.onnx.json` и тестовый `test_sample.wav` |

---

## 3. Работа из Windows через WSL2 (Ubuntu)

Для Windows рекомендуется запускать весь пайплайн внутри **WSL2 (Ubuntu)** — это избавляет от проблем со сборкой Cython-расширения `monotonic_align` под MSVC и позволяет напрямую использовать Linux-бинарники и GPU. *(Запуск в нативном Windows PowerShell через `.venv\Scripts\Activate.ps1` тоже возможен, но требует Visual Studio Build Tools с C++ для сборки `monotonic_align`.)*

1. **Открыть терминал WSL2 Ubuntu и активировать окружение:**
   ```bash
   wsl -d Ubuntu
   cd ~/.gemini/antigravity/scratch/TTS
   source .venv/bin/activate
   export PATH="$PWD/.venv/bin:$PATH"
   ```
   *(Если проект клонирован в другую папку — перейдите в неё.)*

2. **Прослушать тестовый WAV и забрать файлы моделей из Проводника Windows:**
   Откройте в адресной строке Проводника Windows:
   ```text
   \\wsl.localhost\Ubuntu\home\<пользователь_wsl>\.gemini\antigravity\scratch\TTS\models
   ```
   Оттуда можно сразу прослушать `test_sample.wav` или скопировать `vampirum_ru.onnx` / `vampirum_ru_int8.onnx` и соответствующие `.onnx.json` на Android-устройство по USB.

3. **Просмотр графиков TensorBoard в браузере Windows:**
   В терминале WSL2 выполните:
   ```bash
   tensorboard --logdir checkpoints --host 0.0.0.0
   ```
   После этого откройте в браузере Windows `http://localhost:6006`.

4. **Оперативная память WSL2 (`.wslconfig`):**
   По умолчанию в файле настроек WSL2 может быть выделено мало RAM (например, 4 ГБ). Текущие настройки (`--chunk_duration 300`, `num_workers: 2`, `batch_size: 16`) уже рассчитаны на работу при 4 ГБ RAM. Если захотите ускорить обучение (увеличить `batch_size` до 32 и `num_workers` до 4–6) при обработке полного 6-часового датасета, создайте/отредактируйте `C:\Users\<ИмяПользователя>\.wslconfig`:
   ```ini
   [wsl2]
   memory=12GB
   swap=4GB
   ```
   И перезапустите WSL2 в PowerShell: `wsl --shutdown`.

---

## 4. Подготовка датасета (шаги 01–04)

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
  По умолчанию в `config/pipeline.yaml` включён лимит `max_total_minutes: 60` (передайте `--max-minutes 0`, чтобы обработать все исходники целиком). Скрипт режет длинные файлы внешне на 20-минутные сегменты (`--segment-minutes 20`, удобно для докачки) и по 5 минут внутри `audio-separator`, чтобы не переполнять ОЗУ.
  Если на записи слышна реверберация (эхо), добавьте второй проход очистки:
  ```bash
  python -m pipeline.02_separate_vocals --dereverb
  ```

- **Шаг 03 — Нарезка по паузам и нормализация (`data/dataset/wavs/`):**
  ```bash
  python -m pipeline.03_slice_and_normalize --clear
  ```
  Режет речь через Silero VAD потоковыми блоками (`--block-minutes 10`) на фрагменты 2.5–10 сек (до `max_total_minutes`), переводит в 22050 Гц моно PCM16 и выравнивает громкость. Флаг `--clear` очищает старую нарезку перед новым запуском.

- **Шаг 04 — Транскрибация и расстановка ударений (`data/dataset/metadata.csv`):**
  Перед запуском в WSL2 пробросьте пути к CUDA-библиотекам `cublas`/`cudnn` из `.venv` (чтобы `faster-whisper` гарантированно нашёл их) и при наличии локального кэша моделей используйте `HF_HUB_OFFLINE=1`:
  ```bash
  export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH"
  HF_HUB_OFFLINE=1 python -m pipeline.04_transcribe_and_stress
  ```
  По умолчанию используется быстрая модель `large-v3-turbo` (`beam_size: 2`). Создаются два файла:
  - `data/dataset/metadata_raw.csv` — сырой текст из `faster-whisper` (удобно проверять глазами);
  - `data/dataset/metadata.csv` — нормализованный текст со знаком `+` перед ударными гласными (идёт в обучение).

### Единый запуск всех или части шагов
```bash
# Запустить шаги 01..04 подряд:
python -m pipeline.run_dataset_pipeline

# Или продолжить, например, с шага 2 по шаг 4:
python -m pipeline.run_dataset_pipeline --from-step 2 --to-step 4
```

---

## 5. Обучение модели (шаг 05)

1. **Проверка команды и символов датасета (без старта обучения):**
   ```bash
   python -m pipeline.05_train_piper --dry-run
   ```
   Скрипт скопирует конфиг алфавита в `data/dataset/config.json`, создаст `data/dataset/phoneme_map.json` и выведет итоговую команду `pipeline.piper_runner fit`.

2. **Пробный прогон на 1–2 эпохи** (убедиться, что кэширование датасета, валидация и шаг на GPU проходят без ошибок):
   ```bash
   python -m pipeline.05_train_piper --download-base-voice dmitri --max-epochs 1 --val-every 1
   ```

3. **Полноценное обучение:**
   По умолчанию в `config/pipeline.yaml` включены `batch_size: 16`, `num_workers: 2`, `max_epochs: 250`, проверка валидации раз в 5 эпох (`check_val_every_n_epoch: 5`) и отключён тяжёлый расчёт UTMOS (`mos_metric: "none"`).

   - **Быстрый старт через warmstart с готового русского голоса (рекомендуется):**
     ```bash
     python -m pipeline.05_train_piper --warmstart-ckpt checkpoints/base/ru/ru_RU/dmitri/medium/epoch=1999-step=92000.ckpt
     ```
     *(Если базовый чекпоинт ещё не скачан — добавьте `--download-base-voice dmitri`, доступны также `ruslan` и `irina`.)*
   - **Облегчённая модель с нуля (`--preset low` — меньше каналов и примерно вдвое быстрее эпоха):**
     ```bash
     python -m pipeline.05_train_piper --preset low
     ```
   - **Продолжение прерванного обучения:**
     ```bash
     python -m pipeline.05_train_piper --ckpt-path checkpoints/lightning_logs/version_0/checkpoints/last.ckpt
     ```
   - **Фоновый запуск с логом:**
     ```bash
     mkdir -p logs
     nohup python -u -m pipeline.05_train_piper --warmstart-ckpt checkpoints/base/ru/ru_RU/dmitri/medium/epoch=1999-step=92000.ckpt > logs/train.log 2>&1 &
     tail -f logs/train.log
     ```

---

## 6. Переобучение или дообучение на полном 6-часовом датасете

Полный ~6.6-часовой датасет (`3452` клипа) уже собран и обучен в этом проекте (`epoch=69-val_mel=0.4151.ckpt`). Если вам нужно повторить полный цикл с нуля (например, на новом голосе или после `--dereverb`):

1. **Сохраните текущую модель и чекпоинты (при необходимости):**
   ```bash
   mkdir -p models/archive_prev
   cp models/vampirum_ru*.onnx models/vampirum_ru*.onnx.json models/archive_prev/
   ```

2. **Очистите вокал для всех исходников (шаг 2 с `--max-minutes 0 --segment-minutes 20`):**
   ```bash
   python -m pipeline.02_separate_vocals --max-minutes 0 --segment-minutes 20
   ```
   *(Уже обработанные 20-минутные сегменты автоматически пропускаются; для принудительной перезаписи добавьте `--force`, от эха — `--dereverb`.)*

3. **Нарежьте и нормализуйте весь объём потоково (шаг 3):**
   ```bash
   python -m pipeline.03_slice_and_normalize --clear --max-minutes 0 --block-minutes 10
   ```

4. **Транскрибируйте и разметьте ударения (шаг 4):**
   ```bash
   export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH"
   HF_HUB_OFFLINE=1 python -m pipeline.04_transcribe_and_stress
   ```
   *(Ориентировочное время для ~6 часов: ~12–15 минут.)*

5. **Запустите обучение на полном датасете (шаг 5):**
   При 4 ГБ ОЗУ в WSL2 на 6-часовом датасете рекомендуется передавать `--num-workers 0 --batch-size 8`, чтобы отключить постоянные воркеры обучения и валидации и не ловить OOM (`SIGKILL: 9`):
   ```bash
   mkdir -p logs
   nohup python -u -m pipeline.05_train_piper \
     --download-base-voice dmitri \
     --num-workers 0 --batch-size 8 --max-epochs 120 > logs/train_full6h.log 2>&1 &
   tail -f logs/train_full6h.log
   ```
   *(Если в `.wslconfig` увеличена ОЗУ до 12+ ГБ, можно оставить `--batch-size 16 --num-workers 2` или поднять их для ускорения эпох.)*

6. **Экспортируйте обновлённую модель (шаг 6):**
   ```bash
   HF_HUB_OFFLINE=1 python -m pipeline.06_export_onnx --quantize-int8
   ```

---

## 7. Экспорт в ONNX и проверка синтеза (шаг 06)

```bash
# Экспорт лучшего/последнего чекпоинта в models/vampirum_ru.onnx (+ int8-версия и test_sample.wav):
HF_HUB_OFFLINE=1 python -m pipeline.06_export_onnx --quantize-int8

# Или экспорт конкретного чекпоинта:
HF_HUB_OFFLINE=1 python -m pipeline.06_export_onnx \
  --checkpoint checkpoints/lightning_logs/version_1/checkpoints/epoch=69-val_mel=0.4151.ckpt \
  --quantize-int8
```

На выходе в папке `models/` появятся:
- `vampirum_ru.onnx` и `vampirum_ru.onnx.json` — основная модель;
- `vampirum_ru_int8.onnx` и `vampirum_ru_int8.onnx.json` — облегчённая квантованная версия;
- `test_sample.wav` — контрольный аудиофайл, синтезированный на фразе с терминами Arknights.

---

## 8. Работа со словарём Arknights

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

## 9. Использование на Android (Termux)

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
5. Запуск готовой ONNX-модели на ПК с процессорами Intel и AMD (без CUDA и переобучения) описан в [`PC_INTEL_AMD.md`](PC_INTEL_AMD.md).

---

## 10. Частые проблемы и решения

| Ситуация | Что делать |
| :--- | :--- |
| Процесс «убивается» (`SIGKILL: 9`) в WSL2 | Недостаточно ОЗУ. Запускайте с `num_workers: 2`, `batch_size: 16` (или `--num-workers 0 --batch-size 8`) либо увеличьте `memory` в `.wslconfig`. |
| Нехватка видеопамяти (CUDA OOM) при обучении | Запустите `05_train_piper` с `--batch-size 8` (или `4`). |
| Ошибка `libcublas.so.12` на шаге 4 | Экспортируйте `LD_LIBRARY_PATH` на `nvidia/*/lib` внутри `.venv` (см. раздел 4, шаг 04). |
| В синтезированном голосе слышно эхо или остатки музыки | Перезапустите шаг `02_separate_vocals` с флагом `--dereverb` и перенарежьте датасет (`03` с `--clear` → `04`). |
| Ошибка символов при проверке `metadata.csv` | Проверьте, что в [`config/phoneme_config_ru.json`](config/phoneme_config_ru.json) есть все нужные символы, или заново прогоните шаг `04_transcribe_and_stress`. |
| Нужно проверить работоспособность кода после правок | Запустите модульные тесты: `python -m unittest discover -s tests -v`. |
