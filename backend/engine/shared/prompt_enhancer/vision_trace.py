# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Always-on stage logger for the Qwen-VL prompt-enhancer path.

A hard GPU/driver freeze leaves no traceback, and on Windows the console usually
dies with the desktop, so every line is written to a FILE (flushed + fsynced) as
well as stdout. It is ALWAYS ON: the previous env-var gate meant the trace was
never captured, and a freeze we cannot see costs more than a few extra lines.

Every GPU-touching line passes ``sync=True``, which syncs the device first so the
last line written is the stage that actually completed before the hang.

Destination defaults to ``<repo root>/vision_trace.log`` (absolute, derived from
this file, so it does not depend on the working directory). Override with
``ZETHUS_VISION_TRACE_FILE``; silence with ``ZETHUS_VISION_TRACE=0``."""

from __future__ import annotations

import os
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_PATH = os.path.abspath(os.path.join(_HERE, "..", "..", "vision_trace.log"))
_PATH = os.environ.get("ZETHUS_VISION_TRACE_FILE") or _DEFAULT_PATH
_ENABLED = os.environ.get("ZETHUS_VISION_TRACE", "1") != "0"


def enabled() -> bool:
    return _ENABLED


def trace_path() -> str:
    return _PATH


def vision_trace(message: str, sync: bool = False, vram: bool = False) -> None:
    if not _ENABLED:
        return
    if sync:
        try:
            import torch

            torch.cuda.synchronize()
        except Exception:
            pass
    if vram:
        try:
            import torch

            if torch.cuda.is_available():
                message = (
                    f"{message} [vram alloc={torch.cuda.memory_allocated() / 2 ** 30:.2f}GB"
                    f" reserved={torch.cuda.memory_reserved() / 2 ** 30:.2f}GB]"
                )
        except Exception:
            pass
    line = f"[VISION TRACE {datetime.now().strftime('%H:%M:%S')}] {message}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        with open(_PATH, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        pass
