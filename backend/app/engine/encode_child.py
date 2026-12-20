"""The spill accounting of the encode child (Z-343): what the worker folds into a job's vram event.

This module ran an encode in a child process whose exit returned the commit - first the cold text encode, then an LTX job's start and end
picture through the family's video VAE encoder. Both are the core's own now (the text since f975d091b; the picture since handoff 2026-12-20:
a core that carries the picture stage takes prepared pixels and makes the latents itself, and one that does not refuses the picture by
name). Nothing starts a child any more, so ``pop_child_spill`` answers None for every job and ``fold_into_vram`` returns the event as it
came. The functions below stay because the worker's vram path calls them and the shared-memory arithmetic (``shared_accounting.py``, rule
4) is pinned through them; the parent's side (``run_child``) and the child's (``child_main``) went with the children.

Torch-free.
"""
from __future__ import annotations

DEFAULT_WHAT = "encode"           # what a child was doing, in the sentence that names a child that sampled no figure

_CHILD_SPILL: dict[str, dict] = {}
_CHILD_SPILL_KEEP = 8
_PEAK_KEYS = ("peak_shared_process_mb", "peak_judged_mb", "peak_single_judged_mb", "peak_dedicated_mb")


def merge_spills(earlier: dict, later: dict) -> dict:
    """Two children's spill blocks of one job as one: the highest of each peak, every sample counted, and a breach kept.

    A job with a text encode AND a first-frame encode runs two children before the core takes the card, and the guard judges one block at the job's
    next vram event: the second child's must not replace the first's, or a spill in the first would never be judged."""
    merged = {**earlier, **later}       # a breach block's own keys (breach, streak, the pinned figures, the floor) are in whichever block carries them
    for key in _PEAK_KEYS:
        if key in earlier or key in later:
            merged[key] = max(float(earlier.get(key) or 0.0), float(later.get(key) or 0.0))
    merged["samples"] = int(earlier.get("samples") or 0) + int(later.get("samples") or 0)
    if earlier.get("source") and later.get("source") and earlier["source"] != later["source"]:
        merged["source"] = f"{earlier['source']} + {later['source']}"
    return merged


def record_child_spill(job_id: str, spill: dict) -> None:
    """Remember a finished child's spill for the job's next vram event (Z-343 condition 5). A second child of the same job adds to the first's."""
    if not job_id:
        return
    new = dict(spill or {})
    earlier = _CHILD_SPILL.get(job_id)
    _CHILD_SPILL[job_id] = merge_spills(earlier, new) if earlier else new
    while len(_CHILD_SPILL) > _CHILD_SPILL_KEEP:
        _CHILD_SPILL.pop(next(iter(_CHILD_SPILL)))


def merge_child_spill(job_id: str, spill: dict) -> None:
    """Combine multiple child spills for the same job (e.g. H3 conditioning + prompt children)."""
    if not job_id:
        return
    existing = _CHILD_SPILL.get(job_id)
    if not existing:
        record_child_spill(job_id, spill)
        return
    spill = dict(spill or {})
    merged = {
        "peak_shared_process_mb": max(float(existing.get("peak_shared_process_mb") or 0.0),
                                      float(spill.get("peak_shared_process_mb") or 0.0)),
        "peak_judged_mb": max(judged_peak_of(existing), judged_peak_of(spill)),
        "peak_single_judged_mb": max(float(existing.get("peak_single_judged_mb") or 0.0),
                                     float(spill.get("peak_single_judged_mb") or 0.0)),
        "peak_dedicated_mb": max(float(existing.get("peak_dedicated_mb") or 0.0),
                                 float(spill.get("peak_dedicated_mb") or 0.0)),
        "samples": int(existing.get("samples") or 0) + int(spill.get("samples") or 0),
        "source": spill.get("source") or existing.get("source") or "text-encode child",
    }
    if spill.get("breach") or existing.get("breach"):
        merged["breach"] = True
        for key in ("pinned_registered_mb", "pinned_allocator_mb", "floor_mb", "previous_judged_mb", "streak"):
            if spill.get(key) is not None:
                merged[key] = spill[key]
            elif existing.get(key) is not None:
                merged[key] = existing[key]
    record_child_spill(job_id, merged)


def pop_child_spill(job_id: str) -> dict | None:
    """Take the child's spill for this job, once: the fold must not count it twice."""
    return _CHILD_SPILL.pop(job_id, None) if job_id else None


def fold_into_vram(event: dict, spill: dict | None) -> dict:
    """Fold a child's spill into a vram event, so the guard judges the encode as part of the job.

    Rule 4 judges the spill, and the child's own figure is the only reading of an encode that now
    happens in another process. ``samples 0`` is carried as a NAMED warning field: a silent zero is
    the exact failure the guard spent six days in (Z-333).
    """
    if not spill:
        return event
    raw = float(spill.get("peak_shared_process_mb") or 0.0)
    # Z-363: the judged figure is what the guard's rule judges, so it is what the judged key gets.
    # A spill block with no judged figure falls back to the raw one, which can only OVER-report.
    judged = spill.get("peak_judged_mb")
    judged = float(judged) if isinstance(judged, (int, float)) else raw
    dedicated = float(spill.get("peak_dedicated_mb") or 0.0)
    samples = int(spill.get("samples") or 0)
    folded = dict(event)
    folded["vram_shared_mb"] = round(max(float(event.get("vram_shared_mb") or 0.0), judged), 3)
    folded["child_spill_judged_mb"] = round(judged, 1)
    # Z-409 (msg-224 2a): the single highest reading beside the sustained one. A spill block from an older child has none: the key is then
    # absent and says so (child_peak_single_judged_mb is not invented from the sustained figure).
    single = spill.get("peak_single_judged_mb")
    if isinstance(single, (int, float)):
        folded["child_peak_single_judged_mb"] = round(float(single), 1)
    peak = raw
    folded["vram_dedicated_mb"] = round(max(float(event.get("vram_dedicated_mb") or 0.0), dedicated), 1)
    # Z-547 (e): only when the spill CARRIES a dedicated number. A spill block with none would otherwise pin 0.0,
    # which reads as a measured child peak of zero; `child_peak_single_judged_mb` beside it is absent in that case
    # and says so, and this key follows the same rule.
    if isinstance(spill.get("peak_dedicated_mb"), (int, float)):
        folded["child_peak_dedicated_mb"] = round(float(spill["peak_dedicated_mb"]), 1)
    folded["child_spill_mb"] = round(peak, 1)
    folded["child_spill_samples"] = samples
    folded["child_spill_source"] = spill.get("source") or "text-encode child"
    if spill.get("breach"):
        # Z-409: the figures the breach error names, beside it: raw counter, the two pinned figures, the floor
        folded["child_spill_breach"] = True
        for key, field in (("pinned_registered_mb", "child_spill_pinned_registered_mb"),
                           ("pinned_allocator_mb", "child_spill_pinned_allocator_mb"),
                           ("floor_mb", "child_spill_floor_mb"),
                           ("previous_judged_mb", "child_spill_previous_judged_mb")):
            if spill.get(key) is not None:
                folded[field] = spill[key]
    if samples <= 0:
        folded["child_spill_warning"] = (f"the {spill.get('what') or DEFAULT_WHAT} child sampled no spill figure; the "
                                         "guard cannot see this encode (Z-343 condition 5)")
    return folded


def judged_peak_of(spill: dict | None) -> float:
    """The judged peak in a child's spill block, with the same raw fallback the fold uses."""
    if not spill:
        return 0.0
    judged = spill.get("peak_judged_mb")
    if isinstance(judged, (int, float)):
        return float(judged)
    return float(spill.get("peak_shared_process_mb") or 0.0)
