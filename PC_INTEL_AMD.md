# Запуск готовой модели на ПК с Intel и AMD (встроенная графика / CPU)

Для запуска **уже обученной** ONNX-модели (`vampirum_ru.onnx` или `vampirum_ru_int8.onnx`) **не нужны** видеокарта NVIDIA, CUDA, PyTorch или переобучение.

Существующий сервер [`tablet/tts_server.py`](tablet/tts_server.py) работает через **ONNX Runtime** на любом процессоре **Intel** или **AMD** (включая ноутбуки со встроенной графикой) — синтез речи занимает доли секунды.

---

## 1. Где взять обученную модель

Готовая модель (обученная на ~6.6 часах речи) **уже включена в репозиторий Git** и скачивается автоматически при `git clone`:
- `models/vampirum_ru.onnx` и `models/vampirum_ru.onnx.json` *(полная `fp32`-версия, ~60 МБ)*
- `models/vampirum_ru_int8.onnx` и `models/vampirum_ru_int8.onnx.json` *(облегчённая `int8`-версия, ~18 МБ)*

Ручное копирование в `models/` понадобится только в том случае, если вы самостоятельно переобучите модель на другом голосе на ПК с GPU и захотите перенести её на этот компьютер.

---

## 2. Установка зависимостей (без PyTorch и CUDA)

Нужны только 4 лёгких пакета из [`requirements/tablet_termux.txt`](requirements/tablet_termux.txt) (`onnxruntime`, `ruaccent`, `numpy`, `pyyaml`).

### Windows (PowerShell)
```powershell
git clone https://github.com/dsv-lt/TTS.git
cd TTS

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements/tablet_termux.txt
```

### Linux (Ubuntu / Debian / Arch / др.)
```bash
git clone https://github.com/dsv-lt/TTS.git
cd TTS

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/tablet_termux.txt
```

*(Если на Windows команда `python` не найдена, используйте `py` вместо `python`.)*

---

## 3. Запуск локального TTS-сервера

### Silero TTS v5.6 ONNX (рекомендуется — студийный чистый голос 48 кГц, 5 дикторов)
Перед первым запуском установите `num2words`, `soundfile` и `silero-onnx-tts`, затем скачайте модель `v5_6_ru`:
```bash
pip install num2words soundfile
pip install --no-deps "git+https://github.com/some1-in-here/silero-tts-onnx.git@v0.10.0"
silero-onnx models download v5_6_ru
python tablet/tts_server.py --engine silero --speaker eugene
```
*(Доступные голоса: `eugene`, `aidar`, `xenia`, `baya`, `kseniya`. Голос можно также менять на лету параметром `&speaker=aidar` в URL или `"speaker": "aidar"` в JSON.)*

### Основная модель Piper (`vampirum_ru.onnx`)
```bash
python tablet/tts_server.py --model models/vampirum_ru.onnx --threads 4
```

### Сжатая модель Piper (`vampirum_ru_int8.onnx`)
```bash
python tablet/tts_server.py --model models/vampirum_ru_int8.onnx --threads 4
```

Полезные флаги:
- `--threads 4` — число потоков CPU (на современных Intel/AMD можно поставить `4`–`8`);
- `--ruaccent-model turbo3.1` — более точные ударения на ПК (по умолчанию используется быстрая `tiny2.1`; при первом запуске модель RUAccent скачается автоматически);
- `--no-ruaccent` — отключить RUAccent (использовать только словарь Arknights, мгновенный старт);
- `--host 0.0.0.0 --port 5000` — открыть доступ к серверу из локальной сети (по умолчанию слушает только `127.0.0.1:5000`).

---

## 4. Проверка работы

1. **Статус сервера** — откройте в браузере:
   ```text
   http://127.0.0.1:5000/health
   ```
2. **Тестовый синтез WAV:**
   - В браузере:
     ```text
     http://127.0.0.1:5000/tts?text=Доктор,+Кальцит+и+Амия+прибыли+на+Родос+Айленд
     ```
   - В Windows PowerShell (сохранить в `test.wav`):
     ```powershell
     $body = [System.Text.Encoding]::UTF8.GetBytes('{"text": "Доктор, Кальцит и Амия прибыли на Родос Айленд.", "speed": 1.0}')
     Invoke-WebRequest -Method Post -Uri "http://127.0.0.1:5000/tts" `
       -ContentType "application/json; charset=utf-8" `
       -Body $body `
       -OutFile test.wav
     ```
   - В Linux (`curl`):
     ```bash
     curl -X POST http://127.0.0.1:5000/tts \
       -H "Content-Type: application/json" \
       -d '{"text": "Доктор, Кальцит и Амия прибыли на Родос Айленд.", "speed": 1.0}' \
       --output test.wav
     ```
3. **Перезагрузка словаря Arknights без перезапуска сервера** (после правок и `python arknights_dict/build_dict.py` — сам скрипт работает сразу, а для автоматической генерации русских падежных форм новых терминов опционально установите `pip install pymorphy3`):
   ```bash
   curl -X POST http://127.0.0.1:5000/reload-dict
   ```
