"""RED-LIGHT: the six DiT families' Python worker route must be retired — no loader entries, no
_load_qwen21/_load_krea functions — while the catalogue still reports them runnable on their native
routes. Owner approved 2026-11-21 after real gateway PNGs for Qwen21 and Krea.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ["qwen21_turbo", "qwen21_base", "qwen21_noctq", "krea_noct", "krea2_turbo", "krea2_raw"]
MODEL_IDS = {
    "qwen21_turbo": "qwen-image-2.1-turbo-int8-convrot",
    "qwen21_base": "qwen_image_21_7B_int8_convrot",
    "qwen21_noctq": "NoctQ_V4_int8_convrot",
    "krea_noct": "KreaNoct_V4_int8_convrot",
    "krea2_turbo": "Krea2Turbo_quanto_bf16_int8",
    "krea2_raw": "Krea2Raw_quanto_bf16_int8",
}
failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(("PASS" if ok else "FAIL"), name, ("" if ok else f"-- {detail}"))
    if not ok:
        failures += 1


def main() -> int:
    bridge = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    check("A  no _load_qwen21 / _load_krea worker loader functions remain",
          "def _load_qwen21(" not in bridge and "def _load_krea(" not in bridge)
    stray = [f for f in FAMILIES if f'"{f}": lambda note' in bridge]
    check("B  no worker loader entries for the six DiT families", not stray, f"stray: {stray}")
    check("C  runnable comes from the route table, not from a Python loader table",
          'runnable = key in _LOADERS' not in bridge
          and 'r.get("mode") in ("native", "hybrid")' in bridge and 'load_manifest()' in bridge)

    routes = json.loads((ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json").read_text(encoding="utf-8"))
    by_family = {r["family"]: r for r in routes.get("routes", [])}
    for f in FAMILIES:
        r = by_family.get(f, {})
        check(f"D  {f} still has an e2e_verified native route",
              r.get("mode") == "native" and r.get("qualification") == "e2e_verified",
              json.dumps(r)[:160])

    # Runtime: the catalogue must still list each family as runnable (no worker loader needed).
    sys.path.insert(0, str(ROOT / "backend"))
    from app.engine import engine_bridge as eb
    for f in FAMILIES:
        d = eb.describe_model(MODEL_IDS[f], "checkpoint")
        check(f"E  {f} is still runnable in the catalogue", bool(d.get("runnable")), json.dumps(d)[:200])
    print("ALL PASSED" if failures == 0 else f"{failures} FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
