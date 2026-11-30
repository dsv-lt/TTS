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
