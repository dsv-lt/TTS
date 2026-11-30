# Подробная инструкция по настройке на Android (Termux)

Эта инструкция описывает полный перенос обученной ONNX-модели на Android-устройство и настройку полностью автономной озвучки экрана и текста без интернета и без обращения к ПК.

---

## Что понадобится

1. **APK-файл Termux** — с официального GitHub (`termux/termux-app`).
2. **APK-файл системного TTS-моста** — **TTS Server** (`jing332/tts-server-android`).
3. **Готовые файлы обученной модели** *(уже включены в репозиторий в папке `models/` и скачиваются вместе с `git clone`)*:
   - `models/vampirum_ru_int8.onnx` и `models/vampirum_ru_int8.onnx.json` *(рекомендуется для Android — ~18 МБ, работает быстрее на CPU)*
   - **или** `models/vampirum_ru.onnx` и `models/vampirum_ru.onnx.json` *(полная `fp32`-версия — ~60 МБ)*.
4. *(Опционально для 100% офлайн-установки без скачивания моделей RUAccent на устройстве)* — папка `cache/ruaccent_turbo3.1` с ПК.

---

## Шаг 1. Скачивание и установка Termux с GitHub

> **Важно:** не устанавливайте Termux из Google Play (версия там устарела и не получает обновления пакетов). Также **не смешивайте** сборки из F-Droid и GitHub: все приложения семейства Termux должны быть подписаны одним ключом. Если Termux у вас уже стоял из F-Droid или Google Play — предварительно полностью удалите его.

1. Откройте на Android-устройстве (или скачайте на ПК и перенесите по USB) страницу релизов официального репозитория Termux:
   `https://github.com/termux/termux-app/releases`
2. В самом верхнем (свежем) релизе раскройте список **Assets** и скачайте один из APK-файлов:
   - **`termux-app_vX.XX.X+github-debug_arm64-v8a.apk`** — оптимальный вариант для современных 64-битных Android-устройств;
   - **или `termux-app_vX.XX.X+github-debug_universal.apk`** — универсальный пакет (если не уверены в архитектуре).
3. Нажмите на скачанный `.apk` файл в диспетчере файлов или браузере. Если система запросит разрешение на установку из неизвестных источников для этого приложения — разрешите и завершите установку.
4. Откройте **Termux** и дождитесь завершения первичной инициализации (`Installing bootstrap packages...`).
5. Выдайте Termux доступ к общей памяти устройства (папка `Download`), чтобы удобно копировать файлы с ПК:
   ```bash
   termux-setup-storage
   ```
   В появившемся системном окне нажмите **«Разрешить»**. После этого папка «Загрузки» Android будет доступна в Termux по пути `/sdcard/Download` (и `~/storage/downloads`).

---

## Шаг 2. Установка Python, библиотек и репозитория

Выполните по порядку в Termux:

1. Обновите базовые пакеты и установите Python, Git, curl и репозиторий `tur-repo` (в нём лежат готовые скомпилированные пакеты `onnxruntime` и `numpy` под Android ARM64, благодаря чему ничего не придётся компилировать с нуля):
   ```bash
   pkg update && pkg upgrade -y
   pkg install -y python git curl tur-repo
   pkg install -y python-onnxruntime python-numpy
   ```
   *(Если `pkg` спросит подтверждение о замене конфигов по умолчанию во время `pkg upgrade`, нажмите `Enter` — выбрать вариант `N`.)*

2. Склонируйте проект на устройство:
   ```bash
   git clone https://github.com/dsv-lt/TTS.git ~/TTS
   cd ~/TTS
   ```

3. **Установите остальные Python-зависимости (`ruaccent` + `transformers`):**

   Обычный `pip install ruaccent` в Termux часто падает на сборке Rust-пакета `hf-xet` (его тянет `huggingface_hub >= 1.0`, а `maturin` пытается скачать `rustup`, который не поддерживает `aarch64-unknown-linux-android`). Также `transformers` использует Rust-пакеты `tokenizers` и `safetensors`, для которых на стандартном PyPI нет Android-колёс. Выберите подходящий способ:

   - **Вариант А — быстро, без компиляции (попробуйте первым):**
     Используйте, если для вашей версии Python в Termux `pkg` или TUR PyPI уже есть готовые бинарники `tokenizers` и `safetensors`. Ограничение `"huggingface_hub<1.0"` полностью убирает проблемный `hf-xet`, а `pyyaml` ставится через `pip`:
     ```bash
     pkg install -y python-tokenizers python-safetensors || true
     pip install --extra-index-url https://termux-user-repository.github.io/pypi/ "huggingface_hub<1.0" "transformers<5.0" ruaccent pyyaml
     ```

   - **Вариант Б — через нативный Rust в Termux (если Вариант А не нашёл готовые wheel):**
     Используйте, если на свежем Python (например, `3.14`) Вариант А споткнулся о сборку `tokenizers` / `safetensors` с ошибкой `maturin` / `Target triple not supported by rustup` — системные `rust` и инструменты сборки из `pkg` позволят `pip` собрать их локально без вызова `rustup`:
     ```bash
     pkg install -y rust clang binutils make maturin
     export ANDROID_API_LEVEL=$(getprop ro.build.version.sdk)
     export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1
     export CXXFLAGS="-lpthread -D__ANDROID_API__=${ANDROID_API_LEVEL:-30}"
     pip install safetensors tokenizers
     pip install "huggingface_hub<1.0" "transformers<5.0" ruaccent pyyaml
     ```

   - **Быстрый запуск без `RUAccent` (только со словарём Arknights):**
     Если нужно сразу проверить голос или не ставить `transformers`/`rust` на устройство, сервер уже работает поверх установленных `python-onnxruntime` и `python-numpy`:
     ```bash
     python3 tablet/tts_server.py --model models/vampirum_ru_int8.onnx --no-ruaccent
     ```
     *(В этом режиме имена и термины Arknights читаются с правильными ударениями по словарю, но автоматическая расстановка ударений для обычных русских слов отключается.)*

---

## Шаг 3. Проверка файлов модели (и перенос своей модели при переобучении)

После `git clone https://github.com/dsv-lt/TTS.git ~/TTS` (Шаг 2) готовые файлы обученной 6-часовой модели **уже лежат в `~/TTS/models/`**. Проверьте их наличие в Termux:
```bash
ls -lh ~/TTS/models/
```

Если вы самостоятельно переобучали модель на ПК (Windows + WSL2) и хотите заменить файлы на свои:

1. На ПК откройте Проводник Windows и перейдите в папку моделей внутри WSL2:
   ```text
   \\wsl.localhost\Ubuntu\home\<пользователь_wsl>\.gemini\antigravity\scratch\TTS\models
   ```
2. Подключите Android-устройство по USB (режим **«Передача файлов» / MTP**) или передайте файлы любым удобным способом в папку **Download** на устройстве:
   - `vampirum_ru_int8.onnx`
   - `vampirum_ru_int8.onnx.json`
   *(Либо `vampirum_ru.onnx` и `vampirum_ru.onnx.json` — при желании можно скопировать обе пары и сравнить скорость/качество.)*

3. Внутри Termux перенесите файлы из загрузок в папку моделей проекта:
   ```bash
   mkdir -p ~/TTS/models
   cp /sdcard/Download/vampirum_ru* ~/TTS/models/
   ls -lh ~/TTS/models/
   ```

4. *(Опционально — полностью без интернета на устройстве)*
   При первом запуске `RUAccent` с флагом `tiny2.1` (~512 МБ ОЗУ) автоматически скачает свои компактные веса с HuggingFace. Если на устройстве вообще не должно быть интернета или хотите использовать ту же кэшированную модель `turbo3.1`, скопируйте с ПК папку `cache/ruaccent_turbo3.1` в `~/TTS/cache/ruaccent_turbo3.1` и запускайте сервер с переменной `RUACCENT_MODEL=turbo3.1`.

---

## Шаг 4. Запуск и проверка локального TTS-сервера

1. Выдайте права на запуск и стартаните сервер (укажите имя выбранного `.onnx` файла, по умолчанию берётся `models/vampirum_ru.onnx`):
   ```bash
   cd ~/TTS
   chmod +x tablet/start_termux.sh
   ./tablet/start_termux.sh models/vampirum_ru_int8.onnx
   ```
   При первом запуске `RUAccent` скачает компактную модель расстановки ударений (`tiny2.1`), после чего появится строка:
   `TTS-сервер запущен на http://127.0.0.1:5000 ...`

2. **Проверка работы (не закрывая первую вкладку Termux):**
   Смахните от левого края экрана вправо → нажмите **New session** (откроется вторая вкладка) и проверьте:
   ```bash
   curl http://127.0.0.1:5000/health
   ```
   Должен вернуться JSON со статусом `"status": "ok"` и количеством форм в словаре Arknights (`dict_entries`).

3. Проверка генерации речи в WAV:
   ```bash
   curl -G "http://127.0.0.1:5000/tts" --data-urlencode "text=Доктор, Кальцит и Амия прибыли на Родос Айленд." -o /sdcard/Download/test_android.wav
   ```
   Откройте `/sdcard/Download/test_android.wav` в любом аудиоплеере на устройстве и убедитесь, что голос звучит чисто и ударения верны.

---

## Шаг 5. Подключение к системному синтезу речи Android (`TTS Server 0.9`)

Чтобы вашим голосом говорили встроенные функции Android («Озвучивание при нажатии», браузеры, читалки и т.д.), нужен системный TTS-мост.

1. Скачайте последний стабильный APK **TTS Server** (`0.9_202307261647`) со страницы релизов:
   `https://github.com/jing332/tts-server-android/releases`
   Установите APK на устройство.

2. Откройте **TTS Server** → на главном экране **System TTS** откройте **верхнее меню** (справа вверху) → выберите **Plugin Manager** *(в левой шторке плагинов нет — там только `System TTS`, `System TTS forwarder`, `Microsoft TTS forwarder` и `Settings`)*. Нажмите **«+»** для добавления нового плагина.

3. Вставьте содержимое файла [`tablet/tts_server_plugin.js`](tts_server_plugin.js) из этого репозитория (или скопируйте блок ниже):
   ```javascript
   var PluginJS = {
       "name": "Arknights Local Piper TTS (Termux)",
       "id": "arknights.local.piper.termux",
       "author": "dsv-lt",
       "description": "Локальный TTS-сервер в Termux (словарь Arknights + RUAccent + Piper ONNX)",
       "version": 2,

       "vars": {
           baseUrl: {
               label: "URL локального сервера",
               hint: "http://127.0.0.1:5000/tts"
           }
       },

       "getAudio": function (text, locale, voice, rate, volume, pitch) {
           var host = (typeof ttsrv !== "undefined" && ttsrv.userVars && ttsrv.userVars["baseUrl"])
               ? ttsrv.userVars["baseUrl"]
               : "http://127.0.0.1:5000/tts";

           // В TTS Server 0.9 ползунок Rate имеет шкалу 0..100, где 50 = 1.0x
           var speed = Number(rate);
           if (isNaN(speed) || speed <= 0) {
               speed = 1.0;
           } else if (speed > 5.0) {
               speed = speed / 50.0;
           }
           if (speed < 0.4) speed = 0.4;
           if (speed > 2.5) speed = 2.5;

           var payload = JSON.stringify({
               text: String(text || ""),
               speed: speed
           });

           var headers = {
               "Content-Type": "application/json; charset=utf-8",
               "Accept": "audio/wav"
           };

           var resp = ttsrv.httpPost(host, payload, headers);
           if (resp.isSuccessful()) {
               return resp.body().byteStream();
           }
           throw "Local Termux TTS error: HTTP " + resp.code();
       }
   };

   var EditorJS = {
       "getAudioSampleRate": function (locale, voice) {
           return 22050;
       },

       "isNeedDecode": function (locale, voice) {
           return true;
       },

       "getLocales": function () {
           return ["ru-RU"];
       },

       "getVoices": function (locale) {
           return {
               "vampirum": "Vampirum (Local Piper)"
           };
       },

       "onLoadData": function () {},
       "onLoadUI": function (ctx, linerLayout) {},
       "onVoiceChanged": function (locale, voice) {}
   };
   ```
   Сохраните плагин и включите его переключателем в списке **Plugin Manager**. После сохранения нажмите появившуюся надпись **`Please click here to set variables`** (красный значок **`1`**), введите `http://127.0.0.1:5000/tts` и сохраните.

4. Вернитесь на главный экран **System TTS**:
   - Нажмите **`+` → `Add plugin TTS`** → выберите добавленный плагин **Arknights Local Piper TTS (Termux)**.
   - *(Примечание: в сборке `0.9_202307261647` при открытии экрана `Edit the plugin TTS` всплывает окно `NoSuchMethodException: no such method: onLoadData (PluginTtsEditActivity)` — просто нажмите **OK**, это особенность данной сборки и на выбор голоса или работу TTS не влияет.)*
   - Убедитесь, что выбраны **Locale: `русский (Россия)`** и **Voice: `Vampirum (Local Piper)`** (`Rate: 50` соответствует скорости `1.0x`, `75` — `1.5x`, `100` — `2.0x`), нажмите кнопку воспроизведения для теста и сохраните голос.
   - На главном экране **System TTS** **снимите галочки с китайской группы по умолчанию** (`示例-旁白对话BGM` / `Edge` / `bgm`) и оставьте галочку только на добавленном голосе **Vampirum**.

5. Назначьте TTS Server системным движком Android:
   - Откройте **Настройки Android → Специальные возможности → Синтез речи** (или **Система → Язык и ввод → Синтез речи**).
   - В пункте **Предпочитаемый модуль** выберите **TTS Server**.
   - Нажмите **«Прослушать пример»**, чтобы убедиться, что система использует ваш голос.

---

## Шаг 6. Настройка фоновой работы и батареи

Android активно выгружает фоновые процессы ради экономии заряда. Чтобы озвучка не обрывалась во время просмотра видео:

1. **Исключения энергосбережения:**
   - Откройте **Настройки → Приложения → Termux → Батарея** (или **Настройки → Батарея → Запуск приложений**) → выберите **«Не ограничивать» / «Управление вручную»** и включите автозапуск и работу в фоне.
   - Повторите то же самое для приложения **TTS Server**.
2. **Wakelock в Termux:**
   - Скрипт `start_termux.sh` автоматически вызывает `termux-wake-lock`. Убедитесь, что в шторке уведомлений Android висит постоянное уведомление Termux со статусом `wake lock held`.
3. **Если на Android 12+ процесс неожиданно завершается с `[Process completed (signal 9)]`:**
   - Это системный *Phantom Process Killer*. Откройте **Настройки → Для разработчиков** и включите пункт **«Отключить ограничение дочерних процессов»** (*Disable child process restrictions*).

---

## Шаг 7. Озвучка текста с YouTube

- **Если текст «вшит» в само видео (запись сюжета игры):**
  1. Откройте **Настройки → Специальные возможности → Озвучивание при нажатии** (*Select to Speak*).
  2. Включите сам ярлык (плавающая кнопка на экране), а в **Настройках функции** включите **«Чтение текста на изображениях»** (OCR).
  3. Во время просмотра видео поставьте ролик на паузу, нажмите плавающую кнопку «Озвучивание при нажатии» и обведите пальцем нужный блок текста — система распознает его и зачитает вашим голосом через локальный сервер в Termux.
- **Если на видео есть подключаемые субтитры (`CC`):**
  - В браузере для Android с поддержкой расширений (например, Firefox или Edge Canary) можно установить расширение для озвучки субтитров через системный Android TTS.

---

## Шаг 8. Пополнение словаря Arknights прямо на устройстве

Все незнакомые слова с заглавной буквы в середине предложений сервер автоматически записывает в `~/TTS/unknown_words.txt`.

1. Просмотрите накопленные за серию имена:
   ```bash
   cat ~/TTS/unknown_words.txt
   ```
2. Добавьте новые слова (со знаком `+` перед ударной гласной) в `~/TTS/arknights_dict/base_terms.json` или `replacements.json` и пересоберите словарь *(работает без доп. пакетов; если нужна автогенерация русских падежных форм, предварительно установите `pip install pymorphy3`)*:
   ```bash
   cd ~/TTS
   python3 arknights_dict/build_dict.py
   ```
3. Обновите словарь работающего сервера без перезапуска:
   ```bash
   curl -X POST http://127.0.0.1:5000/reload-dict
   ```

---

## Шаг 9. Частые проблемы и решения

| Проблема | Причина и решение |
| :--- | :--- |
| Ошибка «Приложение не установлено» / конфликт подписи при установке Termux с GitHub | Ранее был установлен Termux из F-Droid или Google Play. Полностью удалите старый Termux и установите `.apk` с GitHub заново. |
| `pip install onnxruntime` пытается компилироваться или не находит wheel | Используйте готовые бинарники Termux: `pkg install tur-repo && pkg install python-onnxruntime python-numpy`. |
| `Failed to build 'hf-xet'` / `maturin` / `Target triple not supported by rustup` при установке `ruaccent` | Пакет `huggingface_hub >= 1.0` тянет Rust-пакет `hf-xet`. Зафиксируйте `"huggingface_hub<1.0" "transformers<5.0"` (Вариант А в Шаге 2); если под свежий Python всё равно требуется сборка `tokenizers`/`safetensors`, поставьте системный Rust и инструменты сборки `pkg install -y rust clang binutils make maturin` и соберите их с переменными среды из Варианта Б. |
| Ошибка `dlopen failed: cannot locate symbol "_Py_FalseStruct"` или `ValueError: ... hf_xet` при первом запуске сервера | Стоит битый `hf-xet` под другую ABI-версию Python. Удалите его (`pip uninstall -y hf-xet`) и запускайте с `HF_HUB_DISABLE_XET=1` (уже включено в `tablet/start_termux.sh`). |
| Ошибка `Connection refused` на `127.0.0.1:5000` | Сервер в Termux не запущен или был закрыт системой. Запустите `./tablet/start_termux.sh models/vampirum_ru_int8.onnx` и проверьте настройки батареи (Шаг 6). |
| Задержка перед началом речи слишком большая | Используйте квантованную модель `vampirum_ru_int8.onnx` (~19 МБ) вместо полной `vampirum_ru.onnx` (~61 МБ) и модель ударений `tiny2.1`. |
| Процесс в Termux падает с `signal 9` на Android 12+ | Включите в **Настройках для разработчиков** опцию **«Отключить ограничение дочерних процессов»**. |







function onLoadData() {}

var PluginJS = {
    "name": "Arknights Local Piper TTS (Termux)",
    "id": "arknights.local.piper.termux",
    "author": "dsv-lt",
    "description": "Локальный TTS-сервер в Termux (словарь Arknights + RUAccent + Piper ONNX)",
    "version": 1,
    "vars": {
        baseUrl: { label: "URL локального сервера", hint: "http://127.0.0.1:5000/tts" }
    },
    "onLoadData": function () {},
    "onLoadUI": function (ctx, linearLayout) {},
    "onVoiceChanged": function (locale, voiceCode) {},
    "getLocales": function () {
        return ["ru-RU"];
    },
    "getVoices": function (locale) {
        return { "vampirum": "Vampirum (Local Piper)" };
    },
    "getAudioSampleRate": function (locale, voice) {
        return 22050;
    },
    "isNeedDecode": function (locale, voice) {
        return true;
    },
    "getAudio": function (text, locale, voice, rate, volume, pitch) {
        var host = (typeof ttsrv !== "undefined" && ttsrv.userVars && ttsrv.userVars["baseUrl"])
            ? ttsrv.userVars["baseUrl"]
            : "http://127.0.0.1:5000/tts";

        var speed = Number(rate);
        if (!speed || isNaN(speed)) speed = 1.0;
        else if (speed > 5.0) speed = speed / 50.0;
        if (speed < 0.4) speed = 0.4;
        if (speed > 2.5) speed = 2.5;

        var payload = JSON.stringify({
            text: String(text || ""),
            speed: speed
        });
        var resp = ttsrv.httpPost(host, payload, {
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "audio/wav"
        });
        if (resp.isSuccessful()) {
            return resp.body().byteStream();
        }
        throw "Local Termux TTS error: HTTP " + resp.code();
    }
};

var EditorJS = {
    "onLoadData": function () {},
    "onLoadUI": function (ctx, linearLayout) {},
    "onVoiceChanged": function (locale, voiceCode) {},
    "getLocales": function () {
        return ["ru-RU"];
    },
    "getVoices": function (locale) {
        return { "vampirum": "Vampirum (Local Piper)" };
    },
    "getAudioSampleRate": function (locale, voice) {
        return 22050;
    },
    "isNeedDecode": function (locale, voice) {
        return true;
    }
};
