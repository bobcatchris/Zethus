"""CPU-only probe: the memory-profile gate of ci_check passes the real tree and catches violations.

The gate enforces owner msg-010 (Profiles 1, 2 and 4 may run) and msg-011 (still-image pipelines default to
Profile 1, video pipelines to Profile 4; pinnedMemory=False the only override). Because it is a static
scan, this probe feeds it small synthetic trees and checks that each kind of violation is reported and
that the compliant shape is accepted. No GPU, no torch, no gateway:

    python tools/ops/probe_profile_lock.py
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import ci_check  # noqa: E402

COMPLIANT_BRIDGE = '''\
from .. import config

def _profile_pipe(pipe):
    """The profile is the one config chose for this job; pinnedMemory=False is the only override."""
    offload = prepare_environment()["offload"]
    return offload.profile(pipe, profile_no=config.MEMORY_PROFILE, pinnedMemory=False,
                           quantizeTransformer=False, compile=False, loras=None)

def load(kind):
    config.set_profile_for_kind(kind)
    return _profile_pipe({})
'''
COMPLIANT_CONFIG = '''\
MEMORY_PROFILES = (1, 2, 4)
MEMORY_PROFILE_DEFAULT = 4
MEMORY_PROFILE_IMAGE_DEFAULT = 1
MEMORY_PROFILE_VIDEO_DEFAULT = 4
MEMORY_PROFILE = MEMORY_PROFILE_DEFAULT
_USER_MEMORY_PROFILE = None


def set_profile_for_kind(kind: str) -> int:
    global MEMORY_PROFILE
    if _USER_MEMORY_PROFILE is not None:
        MEMORY_PROFILE = _USER_MEMORY_PROFILE
    elif kind == "image":
        MEMORY_PROFILE = MEMORY_PROFILE_IMAGE_DEFAULT
    else:
        MEMORY_PROFILE = MEMORY_PROFILE_VIDEO_DEFAULT
    return MEMORY_PROFILE


def set_vram_cap_from_total(total_mb):
    global MEMORY_PROFILE_IMAGE_DEFAULT
    if total_mb and total_mb < 20000:
        MEMORY_PROFILE_IMAGE_DEFAULT = 4
    return 0
'''

CASES = {
    "compliant tree": (COMPLIANT_BRIDGE, COMPLIANT_CONFIG, True),
    "custom budgets": (COMPLIANT_BRIDGE.replace("pinnedMemory=False,", 'pinnedMemory=False, budgets={"transformer": 9000},'),
                       COMPLIANT_CONFIG, False),
    "async transfers switched off": (COMPLIANT_BRIDGE.replace("loras=None", "loras=None, asyncTransfers=False"),
                                     COMPLIANT_CONFIG, False),
    "pinned memory on": (COMPLIANT_BRIDGE.replace("pinnedMemory=False", "pinnedMemory=True"), COMPLIANT_CONFIG, False),
    "other profile number": (COMPLIANT_BRIDGE.replace("profile_no=config.MEMORY_PROFILE", "profile_no=5"),
                             COMPLIANT_CONFIG, False),
    "profile constant changed": (COMPLIANT_BRIDGE, COMPLIANT_CONFIG.replace("MEMORY_PROFILE = MEMORY_PROFILE_DEFAULT", "MEMORY_PROFILE = 5"), False),
    "second profile call": (COMPLIANT_BRIDGE + "\ndef other(pipe):\n    return offload.profile(pipe, profile_no=config.MEMORY_PROFILE)\n",
                            COMPLIANT_CONFIG, False),
    "low level entry point": (COMPLIANT_BRIDGE + "\ndef raw(pipe):\n    return offload.all(pipe)\n", COMPLIANT_CONFIG, False),
    "image default not Profile 1": (COMPLIANT_BRIDGE, COMPLIANT_CONFIG.replace("MEMORY_PROFILE_IMAGE_DEFAULT = 1", "MEMORY_PROFILE_IMAGE_DEFAULT = 2"), False),
    "video default not Profile 4": (COMPLIANT_BRIDGE, COMPLIANT_CONFIG.replace("MEMORY_PROFILE_VIDEO_DEFAULT = 4", "MEMORY_PROFILE_VIDEO_DEFAULT = 1"), False),
    "split selector removed": (COMPLIANT_BRIDGE, COMPLIANT_CONFIG.replace("def set_profile_for_kind(kind: str)", "def kind_profile(kind: str)"), False),
    "loader does not apply the split": (COMPLIANT_BRIDGE.replace("    config.set_profile_for_kind(kind)\n", ""), COMPLIANT_CONFIG, False),
    # Z-101: behaviour checks - the selector must honour the override, video must never scale down,
    # and nothing outside config.py may assign the active profile.
    "selector ignores the override": (COMPLIANT_BRIDGE, COMPLIANT_CONFIG.replace(
        "    if _USER_MEMORY_PROFILE is not None:\n        MEMORY_PROFILE = _USER_MEMORY_PROFILE\n    elif kind == \"image\":",
        "    if kind == \"image\":"), False),
    "cap function moves the video default": (COMPLIANT_BRIDGE, COMPLIANT_CONFIG.replace(
        "def set_vram_cap_from_total(total_mb):\n    global MEMORY_PROFILE_IMAGE_DEFAULT",
        "def set_vram_cap_from_total(total_mb):\n    global MEMORY_PROFILE_IMAGE_DEFAULT, MEMORY_PROFILE_VIDEO_DEFAULT\n    MEMORY_PROFILE_VIDEO_DEFAULT = 4"), False),
    "assigns the active profile from outside config": (
        COMPLIANT_BRIDGE + "\nconfig.MEMORY_PROFILE = 5\n", COMPLIANT_CONFIG, False),
}


def run_gate(root: Path) -> bool:
    saved = (ci_check.ROOT, ci_check.BACKEND)
    ci_check.ROOT, ci_check.BACKEND = root, root / "backend"
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return ci_check.check_memory_profile()
    finally:
        ci_check.ROOT, ci_check.BACKEND = saved


def main() -> int:
    failures = 0
    scratch = ROOT / "Temp"
    scratch.mkdir(exist_ok=True)
    real = run_gate(ROOT)
    failures += 0 if real else 1
    print(f"[{'PASS' if real else 'FAIL'}] real tree is accepted")
    for label, (bridge, cfg, expected) in CASES.items():
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            app = Path(tmp) / "backend" / "app"
            (app / "engine").mkdir(parents=True)
            (app / "engine" / "engine_bridge.py").write_text(bridge, encoding="utf-8")
            (app / "config.py").write_text(cfg, encoding="utf-8")
            got = run_gate(Path(tmp))
        ok = got == expected
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: gate {'accepts' if got else 'rejects'}"
              f" (expected {'accept' if expected else 'reject'})")
    print(f"[VERDICT: {'GREEN' if failures == 0 else 'RED'}]")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
