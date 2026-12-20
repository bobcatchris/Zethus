"""Opt-in phase timing for headless benchmarks.

Enable with ``ZETHUS_PHASE_TIMING=1``. Each call emits one machine-parsable line::

    [ZETHUS-PHASE] <name> <seconds>
    [ZETHUS-NOTE] <free text>

so a harness running ``wgp.py --process`` can attribute wall-clock across the
pipeline stages (T5 encode, denoise, VAE decode, file write) instead of
guessing from progress-bar text. Disabled by default: a normal run prints
nothing and pays only a ``perf_counter()`` call per instrumented site.
"""

import os
import time

ENABLED = os.environ.get("ZETHUS_PHASE_TIMING", "") == "1"

PREFIX = "[ZETHUS-PHASE]"
NOTE_PREFIX = "[ZETHUS-NOTE]"


def now():
    return time.perf_counter()


def mark(name, seconds):
    if ENABLED:
        print(f"{PREFIX} {name} {seconds:.3f}", flush=True)


def note(text):
    if ENABLED:
        print(f"{NOTE_PREFIX} {text}", flush=True)


class phase:
    """Context manager form; ``mark``/``now`` are used where re-indenting a
    large existing block would be an unreasonable diff."""

    def __init__(self, name):
        self.name = name
        self.t0 = None

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        mark(self.name, time.perf_counter() - self.t0)
        return False