"""RED-LIGHT: the catalogue must not lie about what a model is (Z-844, NW-2).

Two lies the 2026-11-22 browser QA sweep caught:
  1. Wan 2.2's low-noise expert was listed RAW + disabled although the family's own files load it on
     every job (both experts load whichever is picked) - a checkpoint of a runnable family, hidden
     behind "Show all" for no reason.
  2. A fetcher's failure placeholder - 15 bytes of the text "Entry not found" saved as
     p-h3-image_bf16.safetensors - was listed as a selectable model with size 0.0 GB.

No GPU, no worker, no torch: describe_model reads the family table, _discover_models reads a
scratch directory the probe builds.

  python tools/ops/probe_nw2_roster.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(("PASS" if ok else "FAIL"), name, ("" if ok else f"-- {detail}"))
    if not ok:
        failures += 1


def main() -> int:
    from app.engine import engine_bridge

    # ---- the Wan 2.2 low expert is a checkpoint of its family ----
    low = engine_bridge.describe_model("wan2.2_image2video_14B_low_quanto_mbf16_int8", "wan_2_2")
    high = engine_bridge.describe_model("wan2.2_image2video_14B_high_quanto_mbf16_int8", "wan_2_2")
    check("A  the Wan low expert is runnable", low["runnable"] is True, str(low))
    check("A  the Wan low expert is a checkpoint, not a raw file",
          low["role"] == engine_bridge.ROLE_CHECKPOINT, f"role={low['role']!r}")
    check("A  the Wan high expert stays a checkpoint",
          high["role"] == engine_bridge.ROLE_CHECKPOINT, f"role={high['role']!r}")

    # a variant the family's files do not name stays raw - honest, because no loader reads it
    pruna = engine_bridge.describe_model("p-h3-image_bf16_pruna", "ph3_image")
    check("A  a ph3 variant no loader reads stays raw",
          pruna["runnable"] is True and pruna["role"] == engine_bridge.ROLE_RAW, f"role={pruna['role']!r}")

    # ---- a placeholder is not a model ----
    from app import config as app_config
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as scratch:
        root = Path(scratch)
        (root / "ph3_image").mkdir()
        placeholder = root / "ph3_image" / "p-h3-image_bf16.safetensors"
        placeholder.write_bytes(b"Entry not found")           # 15 bytes, the sweep's phantom
        real = root / "ph3_image" / "p-h3-image_w4a16.safetensors"
        real.write_bytes(b"\x00" * (50 * 1024 * 1024))            # a size only a real file has
        (root / "ph3_image" / "p-h3-image_text_encoder_int8_convrot.safetensors").write_bytes(b"\x00" * (50 * 1024 * 1024))
        old_root, app_config.CKPTS_DIR = app_config.CKPTS_DIR, root
        try:
            import importlib
            import app.main as main_mod
            importlib.reload(main_mod)
            listed = {m["model_id"]: m for m in main_mod._discover_models()}
        finally:
            app_config.CKPTS_DIR = old_root
        check("B  the 15-byte placeholder is not listed", "p-h3-image_bf16" not in listed, str(sorted(listed)))
        check("B  the real transformer file is listed", "p-h3-image_w4a16" in listed, str(sorted(listed)))
        check("B  every listed model has a size above zero",
              all(m["size_gb"] > 0 for m in listed.values()) if listed else True,
              str({k: v["size_gb"] for k, v in listed.items()}))

    print("ALL PASSED" if failures == 0 else f"{failures} FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
