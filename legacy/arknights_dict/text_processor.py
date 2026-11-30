"""Общий предобработчик текста: словарь Arknights + RUAccent + нормализация под Piper."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Iterable


WORD_RE = re.compile(r"[А-Яа-яЁё+]+")
PLAIN_CYR_WORD_RE = re.compile(r"(?<![А-Яа-яЁё+])[А-Яа-яЁё]+(?![А-Яа-яЁё+])")
SENTENCE_END_PUNCT = {".", "!", "?", "…"}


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
    """Конвейер подготовки русского текста: замены, словарь ударений, RUAccent."""

    def __init__(
        self,
        dict_dir: str | Path,
        use_ruaccent: bool = True,
        ruaccent_model: str = "tiny2.1",
        device: str = "CPU",
        unknown_words_log: str | Path | None = None,
        accentizer: object | None = None,
    ) -> None:
        self.dict_dir = Path(dict_dir)
        self.use_ruaccent = use_ruaccent
        self.ruaccent_model = ruaccent_model
        self.device = device
        self.unknown_words_log = Path(unknown_words_log) if unknown_words_log else None
        self._accentizer = accentizer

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
        for match in re.finditer(r"\b[А-ЯЁ][а-яё]{2,}\b", text):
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

        if new_words:
            self.unknown_words_log.parent.mkdir(parents=True, exist_ok=True)
            with self.unknown_words_log.open("a", encoding="utf-8") as f:
                for word in new_words:
                    f.write(f"{word}\n")

    def _apply_replacements(self, text: str) -> str:
        for pattern, replacement in self.replacements:
            text = pattern.sub(replacement, text)
        return text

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
        """Применяет словарь Arknights, RUAccent и при необходимости нормализацию."""
        if not text or not text.strip():
            return ""

        self._log_unknown_capitalized(text)
        result = self._apply_replacements(text)
        result = self._apply_regex_rules(result)
        result = self._apply_stress_dict(result)
        if self.use_ruaccent or self._accentizer is not None:
            result = self._run_ruaccent_with_protection(result)
        if allowed_chars is not None:
            result = normalize_for_tts(result, allowed_chars=allowed_chars)
        return result
