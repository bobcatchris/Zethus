"""Z-811: Wan worker attention mode management and reset hooks."""
from __future__ import annotations

_installed_attention_mode_stamp: str | None = None


def reset_installed_attention_mode_stamp() -> None:
    """Reset the installed attention mode stamp when H3 cell load of vsa or veda fails (Z-811)."""
    global _installed_attention_mode_stamp
    _installed_attention_mode_stamp = None
