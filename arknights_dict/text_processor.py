"""Общий предобработчик текста: очистка OCR, словарь Arknights, транслитерация и нормализация."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Iterable


WORD_RE = re.compile(r"[А-Яа-яЁё+]+")
PLAIN_CYR_WORD_RE = re.compile(r"(?<![А-Яа-яЁё+])[А-Яа-яЁё]+(?![А-Яа-яЁё+])")
LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")
OCR_HYPHEN_WRAP_RE = re.compile(r"([А-Яа-яЁёA-Za-z])-\s*[\r\n]+\s*([А-Яа-яЁёA-Za-z])")
OCR_GLYPH_RE = re.compile(r"[|¦▪■□►▶◀◄•●○★☆◆◇▼▲\u200b\ufeff]+")
SENTENCE_END_PUNCT = {".", "!", "?", "…"}

_LATIN_MULTI_RULES: list[tuple[str, str]] = [
    ("shch", "щ"),
    ("sch", "щ"),
    ("tch", "тч"),
    ("tion", "шн"),
    ("sion", "жн"),
    ("igh", "ай"),
    ("ch", "ч"),
    ("sh", "ш"),
    ("th", "т"),
    ("ph", "ф"),
    ("zh", "ж"),
    ("kh", "х"),
    ("ts", "ц"),
    ("qu", "кв"),
    ("ck", "к"),
    ("ee", "и"),
    ("oo", "у"),
    ("ea", "и"),
    ("ou", "ау"),
    ("ow", "оу"),
    ("ai", "ай"),
    ("ay", "эй"),
    ("ey", "эй"),
    ("oi", "ой"),
    ("oy", "ой"),
    ("au", "ау"),
    ("ya", "я"),
    ("yu", "ю"),
    ("yo", "ё"),
    ("ye", "е"),
]

_LATIN_SINGLE_MAP: dict[str, str] = {
    "a": "а",
    "b": "б",
    "c": "к",
    "d": "д",
    "e": "е",
    "f": "ф",
    "g": "г",
    "h": "х",
    "i": "и",
    "j": "дж",
    "k": "к",
    "l": "л",
    "m": "м",
    "n": "н",
    "o": "о",
    "p": "п",
    "q": "к",
    "r": "р",
    "s": "с",
    "t": "т",
    "u": "у",
    "v": "в",
    "w": "в",
    "x": "кс",
    "y": "и",
    "z": "з",
}


def clean_ocr_text(text: str) -> str:
    """Убирает артефакты OCR-распознавания экрана: переносы со знаком '-', спецсимволы UI и лишние пробелы."""
    cleaned = OCR_HYPHEN_WRAP_RE.sub(r"\1\2", text)
    cleaned = cleaned.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    cleaned = OCR_GLYPH_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def transliterate_latin_word(word: str) -> str:
    """Фонетическая транслитерация неизвестного латинского слова в кириллицу."""
    lower = word.lower()
    out: list[str] = []
    idx = 0
    length = len(lower)
    while idx < length:
        matched = False
        for token, cyr in _LATIN_MULTI_RULES:
            if lower.startswith(token, idx):
                out.append(cyr)
                idx += len(token)
                matched = True
                break
        if matched:
            continue

        ch = lower[idx]
        if ch == "c":
            next_ch = lower[idx + 1] if idx + 1 < length else ""
            out.append("с" if next_ch in {"e", "i", "y"} else "к")
        else:
            out.append(_LATIN_SINGLE_MAP.get(ch, ch))
        idx += 1

    res = "".join(out)
    if word and word[0].isupper() and res:
        res = res[0].upper() + res[1:]
    return res


def normalize_for_tts(text: str, allowed_chars: Iterable[str] | None = None) -> str:
    """Приводит текст к алфавиту модели (нижний регистр, очистка лишних символов)."""
    normalized = (
        text.replace("«", '"')
        .replace("»", '"')
        .replace("“", '"')
        .replace("”", '"')
        .replace("„", '"')
        .replace("–", "—")
        .replace("...", "…")
    )
    normalized = normalized.lower()
    # Убираем дублирующиеся плюсы и пробелы.
    normalized = re.sub(r"\++", "+", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    if allowed_chars is not None:
        allowed = set(allowed_chars)
        normalized = "".join(ch for ch in normalized if ch in allowed)
        normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


class ArknightsTextProcessor:
    """Конвейер подготовки русского текста: OCR-очистка, замены, транслитерация, словарь ударений."""

    def __init__(
        self,
        dict_dir: str | Path,
        use_ruaccent: bool = False,
        ruaccent_model: str = "tiny2.1",
        device: str = "CPU",
        unknown_words_log: str | Path | None = None,
        accentizer: object | None = None,
        transliterate_latin: bool = True,
    ) -> None:
        self.dict_dir = Path(dict_dir)
        self.use_ruaccent = use_ruaccent
        self.ruaccent_model = ruaccent_model
        self.device = device
        self.unknown_words_log = Path(unknown_words_log) if unknown_words_log else None
        self._accentizer = accentizer
        self.transliterate_latin = transliterate_latin

        self.replacements: list[tuple[re.Pattern[str], str]] = []
        self.regex_rules: list[tuple[re.Pattern[str], str]] = []
        self.stress_dict: dict[str, str] = {}
        self._logged_unknown: set[str] = set()

        self.reload()

    def reload(self) -> None:
        """Перезагружает JSON-файлы словаря без перезапуска процесса."""
        repl_path = self.dict_dir / "replacements.json"
        regex_path = self.dict_dir / "regex_rules.json"
        stress_path = self.dict_dir / "arknights_stress_dict.json"

        raw_replacements: dict[str, str] = {}
        if repl_path.exists():
            with repl_path.open("r", encoding="utf-8") as f:
                raw_replacements = json.load(f)

        # Более длинные ключи заменяются первыми, чтобы составные термины не разбивались.
        self.replacements = []
        for key in sorted(raw_replacements.keys(), key=len, reverse=True):
            flags = 0 if len(key) == 1 else re.IGNORECASE
            pattern = re.compile(rf"(?<!\w){re.escape(key)}(?!\w)", flags)
            self.replacements.append((pattern, raw_replacements[key]))

        self.regex_rules = []
        if regex_path.exists():
            with regex_path.open("r", encoding="utf-8") as f:
                raw_rules = json.load(f)
            for item in raw_rules:
                self.regex_rules.append((re.compile(item["pattern"]), item["replacement"]))

        self.stress_dict = {}
        if stress_path.exists():
            with stress_path.open("r", encoding="utf-8") as f:
                raw_stress = json.load(f)
            self.stress_dict = {k.lower(): v.lower() for k, v in raw_stress.items()}

        if self._accentizer is None and self.use_ruaccent:
            self._init_ruaccent()

    def _init_ruaccent(self) -> None:
        from ruaccent import RUAccent  # type: ignore

        local_workdir = Path(__file__).resolve().parent.parent / "cache" / f"ruaccent_{self.ruaccent_model}"
        accentizer = RUAccent()
        accentizer.load(
            omograph_model_size=self.ruaccent_model,
            use_dictionary=True,
            custom_dict=self.stress_dict,
            device=self.device,
            workdir=str(local_workdir) if local_workdir.exists() else None,
        )
        self._accentizer = accentizer

    def _log_unknown_capitalized(self, text: str) -> None:
        if self.unknown_words_log is None:
            return

        if not self._logged_unknown and self.unknown_words_log.exists():
            self._logged_unknown.update(
                line.strip().lower()
                for line in self.unknown_words_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )

        new_words: list[str] = []
        for match in re.finditer(r"(?<![А-Яа-яЁё+])[А-ЯЁ][а-яё]{2,}(?![А-Яа-яЁё+])", text):
            start = match.start()
            # Пропускаем первое слово в начале строки или сразу после конца предложения.
            prefix = text[:start].rstrip()
            if not prefix or prefix[-1] in SENTENCE_END_PUNCT:
                continue
            word = match.group(0)
            lower = word.lower()
            if lower not in self.stress_dict and lower not in self._logged_unknown:
                self._logged_unknown.add(lower)
                new_words.append(word)

        for match in LATIN_WORD_RE.finditer(text):
            word = match.group(0)
            lower = word.lower()
            if lower not in self._logged_unknown:
                self._logged_unknown.add(lower)
                new_words.append(word)

        if new_words:
            self.unknown_words_log.parent.mkdir(parents=True, exist_ok=True)
            with self.unknown_words_log.open("a", encoding="utf-8") as f:
                for word in new_words:
                    f.write(f"{word}\n")

    def _apply_replacements(self, text: str) -> str:
        for pattern, replacement in self.replacements:
            text = pattern.sub(replacement, text)
        return text

    @staticmethod
    def _transliterate_unknown_latin(text: str) -> str:
        return LATIN_WORD_RE.sub(lambda m: transliterate_latin_word(m.group(0)), text)

    def _apply_regex_rules(self, text: str) -> str:
        for pattern, replacement in self.regex_rules:
            def _sub(match: re.Match[str]) -> str:
                span_text = match.group(0)
                if "+" in span_text:
                    return span_text
                return match.expand(replacement)

            text = pattern.sub(_sub, text)
        return text

    def _apply_stress_dict(self, text: str) -> str:
        def _replace_word(match: re.Match[str]) -> str:
            word = match.group(0)
            stressed = self.stress_dict.get(word.lower())
            if not stressed:
                return word
            if word[0].isupper():
                # Сохраняем заглавную первую букву (или первую букву после '+').
                if stressed.startswith("+") and len(stressed) > 1:
                    return "+" + stressed[1].upper() + stressed[2:]
                return stressed[0].upper() + stressed[1:]
            return stressed

        return PLAIN_CYR_WORD_RE.sub(_replace_word, text)

    def _run_ruaccent_with_protection(self, text: str) -> str:
        if self._accentizer is None:
            return text

        orig_matches = list(WORD_RE.finditer(text))
        orig_words = [m.group(0) for m in orig_matches]
        orig_plain = [w.replace("+", "").lower() for w in orig_words]

        # Передаём RUAccent текст без '+' для сохранения контекста омографов.
        cleaned_for_accent = text.replace("+", "")
        accented = self._accentizer.process_all(cleaned_for_accent)

        acc_matches = list(WORD_RE.finditer(accented))
        acc_words = [m.group(0) for m in acc_matches]
        acc_plain = [w.replace("+", "").lower() for w in acc_words]

        matcher = difflib.SequenceMatcher(a=orig_plain, b=acc_plain, autojunk=False)
        protected_overrides: dict[int, str] = {}
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for offset in range(i2 - i1):
                    orig_w = orig_words[i1 + offset]
                    if "+" in orig_w:
                        protected_overrides[j1 + offset] = orig_w

        if not protected_overrides:
            return accented

        pieces: list[str] = []
        cursor = 0
        for idx, match in enumerate(acc_matches):
            pieces.append(accented[cursor : match.start()])
            pieces.append(protected_overrides.get(idx, match.group(0)))
            cursor = match.end()
        pieces.append(accented[cursor:])
        return "".join(pieces)

    def process(self, text: str, allowed_chars: Iterable[str] | None = None) -> str:
        """Применяет OCR-очистку, замены, транслитерацию, словарь Arknights и при необходимости нормализацию."""
        if not text or not text.strip():
            return ""

        cleaned = clean_ocr_text(text)
        if not cleaned:
            return ""

        result = self._apply_replacements(cleaned)
        self._log_unknown_capitalized(result)
        if self.transliterate_latin:
            result = self._transliterate_unknown_latin(result)
        result = self._apply_regex_rules(result)
        result = self._apply_stress_dict(result)
        if self.use_ruaccent or self._accentizer is not None:
            result = self._run_ruaccent_with_protection(result)
        if allowed_chars is not None:
            result = normalize_for_tts(result, allowed_chars=allowed_chars)
        return result
