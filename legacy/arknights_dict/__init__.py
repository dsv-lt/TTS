"""Словарь произношения Arknights и предобработка текста с ударениями."""

from .text_processor import ArknightsTextProcessor, normalize_for_tts

__all__ = ["ArknightsTextProcessor", "normalize_for_tts"]
