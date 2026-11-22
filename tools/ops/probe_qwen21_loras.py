"""Pin the Qwen 2.1 native LoRA wiring: verified adapter files in the catalogue, native routes that
accept adapters, and the IPC reachable-layer list that matches the DiT blocks.

The red light was a real gateway job: a Qwen21 LoRA was refused with "which this build does not
apply adapters to" because ipc_adapters.cpp used the LTX-25 layer list for every family.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
failures = 0

EXPECTED = {
    "chatrlabs-omni-lora-v0.1-bf16.safetensors": "5991a9845bc5251240febf944f653505a00966515b77073f2c639c4dfcba672a",
    "chatrlabs-omni-turbo-8step-fp32.safetensors": "77e8863bed85e7baebd31e242810a708e11071674e42b7c21b0ff9c88cd94b43",
}


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(("PASS" if ok else "FAIL"), name, ("" if ok else f"-- {detail}"))
    if not ok:
        failures += 1


def main() -> int:
    for name, digest in EXPECTED.items():
        p = ROOT / "ckpts" / "loras" / "qwen21" / name
        if not p.is_file():
            check(f"A  {name} installed", False, "missing")
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        check(f"A  {name} hash matches the published SHA256", h == digest, h)

    routes = json.loads((ROOT / "backend/app/engine/ipc/native_routes.json").read_text(encoding="utf-8"))
    for r in routes.get("routes", []):
        if r.get("family", "").startswith("qwen21_"):
            check(f"B  {r['family']} native route accepts adapters",
                  r.get("mode") == "native" and bool(r.get("accepts", {}).get("adapters")))

    src = (ROOT / "native/core/src/ipc_adapters.cpp").read_text(encoding="utf-8")
    check("C  DiT families use the DiT adapter layer list, not LTX-25's",
          "dit2d_adapter_layers(canon)" in src and "canon.starts_with(\"qwen21_\")" in src and
          "transformer_blocks." in src and "img_mlp.gate_layer" in src)
    print("ALL PASSED" if failures == 0 else f"{failures} FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
