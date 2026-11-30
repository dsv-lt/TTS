let PluginJS = {
    "name": "Arknights Local Piper TTS (Termux)",
    "id": "arknights.local.piper.termux",
    "author": "dsv-lt",
    "description": "Локальный TTS-сервер в Termux (словарь Arknights + RUAccent + Piper ONNX)",
    "version": 1,

    "vars": {
        baseUrl: {
            label: "URL локального сервера",
            hint: "http://127.0.0.1:5000/tts"
        }
    },

    "getAudio": function (text, locale, voice, rate, volume, pitch) {
        let host = (typeof ttsrv !== "undefined" && ttsrv.userVars && ttsrv.userVars["baseUrl"])
            ? ttsrv.userVars["baseUrl"]
            : "http://127.0.0.1:5000/tts";

        // В разных версиях tts-server rate может приходить как 1.0 или как 100 (проценты)
        let speed = Number(rate) || 1.0;
        if (speed > 5.0) {
            speed = speed / 100.0;
        }
        if (speed < 0.4) speed = 0.4;
        if (speed > 2.5) speed = 2.5;

        let payload = JSON.stringify({
            text: String(text || ""),
            speed: speed
        });

        let headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "audio/wav"
        };

        let resp = ttsrv.httpPost(host, payload, headers);
        if (resp.isSuccessful()) {
            return resp.body().byteStream();
        }
        throw "Local Termux TTS error: HTTP " + resp.code();
    }
};
