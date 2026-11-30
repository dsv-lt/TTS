"""Обёртка над piper.train, отключающая callback val_mos при mos_metric=none."""

from __future__ import annotations

import sys

from piper.train import __main__ as piper_main  # type: ignore


def _mos_disabled(argv: list[str]) -> bool:
    for i, arg in enumerate(argv):
        if arg == "--model.mos_metric" and i + 1 < len(argv) and argv[i + 1].lower() == "none":
            return True
        if arg.lower() == "--model.mos_metric=none":
            return True
    return False


def main() -> None:
    if _mos_disabled(sys.argv):
        piper_main._DEFAULT_CALLBACKS = [
            cb for cb in piper_main._DEFAULT_CALLBACKS if getattr(cb, "monitor", None) != "val_mos"
        ]
    piper_main.main()


if __name__ == "__main__":
    main()
