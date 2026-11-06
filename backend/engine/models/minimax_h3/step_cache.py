"""M458 Z-642: the Skip Steps first-block cache the H3 transformer reads. Pure Python (the probe loads it by path, no torch).

The pipeline reads ``transformer.cache`` (pipeline.py) and builds its per-run wrapper only when that object's
``cache_type`` is ``first_block``. Nothing built the object before this slice, so the Studio's choice never reached the
denoising loop. The threshold is the strength the user picks (the handler's FIRST_BLOCK_CACHE_THRESHOLDS, default 0.08,
"upstream default"), and the cache computes every step before ``start_step`` (25 % of the steps, the reference's
``skip_steps_start_step_perc``) and skips only after it.
"""
from __future__ import annotations

from dataclasses import dataclass

STEP_CACHES = ("none", "first_block")
FIRST_BLOCK_STRENGTHS = (0.06, 0.08, 0.10, 0.12, 0.14)   # minimax_h3_handler.FIRST_BLOCK_CACHE_THRESHOLDS
DEFAULT_FIRST_BLOCK_STRENGTH = 0.08                       # "Balanced (0.08, upstream default)"
START_STEP_PERCENT = 25                                   # skip_steps_start_step_perc in the family's saved profiles


@dataclass
class FirstBlockStepCache:
    """The fields ``first_block_cache.MiniMaxH3FirstBlockCache`` reads from ``transformer.cache``."""

    cache_type: str
    threshold: float
    start_step: int
    skipped_steps: int = 0


def first_block_start_step(steps: int) -> int:
    """The first step the cache may skip: 25 % of the run, at least step 1 (step 0 always computes)."""
    return max(1, int(round(max(1, int(steps)) * START_STEP_PERCENT / 100)))


def build_step_cache(step_cache: str | None, steps: int, strength: float | None = None) -> FirstBlockStepCache | None:
    """The object to set as ``transformer.cache`` for this job, or None when the job asks for no step cache.

    Refuses (ValueError) any kind this path does not build, and any strength off the handler's list, so a value the
    engine would ignore never runs as if it were applied."""
    kind = step_cache or "none"
    if kind == "none":
        if strength is not None:
            raise ValueError("a step cache strength needs step_cache first_block")
        return None
    if kind != "first_block":
        raise ValueError(f"step_cache {kind!r} is not built by the legacy H3 path")
    threshold = DEFAULT_FIRST_BLOCK_STRENGTH if strength is None else round(float(strength), 2)
    if threshold not in FIRST_BLOCK_STRENGTHS:
        raise ValueError(f"first_block strength {strength!r} is not one of {FIRST_BLOCK_STRENGTHS}")
    return FirstBlockStepCache(cache_type="first_block", threshold=threshold, start_step=first_block_start_step(steps))


__all__ = ["STEP_CACHES", "FIRST_BLOCK_STRENGTHS", "DEFAULT_FIRST_BLOCK_STRENGTH", "START_STEP_PERCENT",
           "FirstBlockStepCache", "first_block_start_step", "build_step_cache"]
