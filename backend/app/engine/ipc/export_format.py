"""The export format a native job asks the core for (card M1-051).

The native core writes H.264 (mp4) and refuses any other format. The gateway makes the other formats itself, from the clip the
core wrote (``engine_bridge.convert_export``), so a request for one of them is the same job to the core and to the route table: the
format is the gateway's business, not the engine's, and a ProRes request no longer sends the job to the old worker (which cannot
read the 4-bit files at all).

A format the gateway cannot make - a name it does not know, or no ffmpeg on this machine - goes to the core as it was asked, so the
core's refusal and the route's reason name it exactly as before.

Torch-free, and importable with no ffmpeg: the converter is looked up on use.
"""
from __future__ import annotations

# The formats the gateway makes by itself from an H.264 clip. The old worker's own list is ("h264", "prores"); this is the second one.
GATEWAY_FORMATS: tuple[str, ...] = ("prores",)


def wanted(job: dict | None) -> str:
    """The format the request names (``h264`` when it names none)."""
    return str((job or {}).get("format") or "h264").strip().lower()


def gateway_can_make(fmt: str) -> bool:
    """True when this gateway converts a finished H.264 clip into ``fmt`` here: a known format and an ffmpeg to do it."""
    if fmt not in GATEWAY_FORMATS:
        return False
    try:
        from .. import exporter
        exporter.find_ffmpeg()
    except Exception:
        return False
    return True


def core_format(job: dict | None) -> str:
    """What the core is asked for, and what the route decision is made on: ``h264`` when the gateway makes the wanted format
    itself, otherwise the request's own word."""
    fmt = wanted(job)
    return "h264" if gateway_can_make(fmt) else fmt
