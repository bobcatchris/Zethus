# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""User-facing prompt-enhancer style presets: camera POV, character motion, free-form directions.

The generation panel exposes two dropdowns (POV, motion) and a free-text box. The selected values are
appended to whatever enhancer instructions the model family already uses, so they compose with the
cinematic / image / text base prompts instead of replacing them."""
from __future__ import annotations


POV_PRESETS = {
    "default": "",
    "first_person": "Camera: first-person POV shot, the viewer sees through the main character's eyes, natural eye-line height, subtle handheld sway.",
    "high_angle": "Camera: high-angle shot looking down on the subject from above, elevated dramatic perspective.",
    "low_angle": "Camera: low-angle shot looking up at the subject, heroic imposing perspective with the sky or ceiling behind them.",
    "eye_level": "Camera: neutral eye-level framing, balanced and naturalistic.",
    "drone": "Camera: sweeping aerial drone perspective, slowly descending toward the subject.",
    "over_shoulder": "Camera: over-the-shoulder framing tracking just behind the subject.",
    "wide_establishing": "Camera: wide establishing shot, the subject small within a vast detailed environment.",
}

MOTION_PRESETS = {
    "default": "",
    "slow_motion": "Movement: slow motion, languid deliberate gestures, hair and fabric drifting softly with every motion.",
    "dynamic_action": "Movement: energetic purposeful action, the characters move briskly with clear intent, fast confident strides and decisive gestures.",
    "handheld_energy": "Movement: handheld documentary energy, characters react naturally and spontaneously to what happens around them.",
    "minimal": "Movement: minimal motion, the characters hold composed poses with only subtle breathing, small glances and micro-expressions.",
    "graceful": "Movement: graceful fluid movement, the characters glide and turn with elegant balletic control.",
    "choreographed": "Movement: choreographed sequence, each character performs a distinct rehearsed action one after another, clear cause and effect between their movements.",
}

POV_CHOICES = [("Default (no camera directive)", "default")] + [
    (label.title().replace("_", " "), key) for key, label in POV_PRESETS.items() if key != "default"
]
MOTION_CHOICES = [("Default (no movement directive)", "default")] + [
    (label.title().replace("_", " "), key) for key, label in MOTION_PRESETS.items() if key != "default"
]


def build_style_directives(pov: str | None, motion: str | None, extra: str | None) -> str:
    """One directives block for the enhancer instructions, or "" when everything is at defaults."""
    parts = []
    if block := POV_PRESETS.get(str(pov or "default").strip(), ""):
        parts.append(block)
    if block := MOTION_PRESETS.get(str(motion or "default").strip(), ""):
        parts.append(block)
    extra = str(extra or "").strip()
    if extra:
        parts.append(f"Additional directions from the user, follow them closely: {extra}")
    return "\n".join(parts)
