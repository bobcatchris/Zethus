"""RED-LIGHT: a native-mode DiT job must resolve a real VAE checkpoint even though the six
DiT manifests carry no 'vae' component. Without the fallback the core refuses a real job with
'dit2d: no VAE checkpoint configured; refusing to fabricate an image'.

Before the fix ipc_engine.cpp left PipelineFiles::vae empty for DiT jobs, so no PNG could ever
be produced through the gateway. This probe pins both the source contract and the real file.
No GPU, no worker, no torch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(("PASS" if ok else "FAIL"), name, ("" if ok else f"-- {detail}"))
    if not ok:
        failures += 1


def main() -> int:
    src = (ROOT / "native" / "core" / "src" / "ipc_engine.cpp").read_text(encoding="utf-8")
    # The DiT dispatch must fall back to the shared Qwen-Image 2.1 VAE when the manifest has no vae.
    check("A  DiT VAE fallback is wired in ipc_engine.cpp",
          "if (files.vae.empty()) files.vae = config_.checkpoint_root / \"qwen_2_1\" / \"qwen_vae.safetensors\";" in src)
    # The fallback path must be a real, non-trivial safetensors file.
    vae = ROOT / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors"
    check("B  the shared VAE checkpoint exists and is non-trivial",
          vae.is_file() and vae.stat().st_size > 1_000_000, f"{vae} size={vae.stat().st_size if vae.is_file() else 'missing'}")
    # Each DiT manifest must genuinely have no vae component, otherwise the fallback is dead code.
    for name in ["qwen21_base", "qwen21_turbo", "qwen21_noctq", "krea_noct", "krea2_turbo", "krea2_raw"]:
        m = ROOT / "native" / "manifests" / (name + ".json")
        d = json.loads(m.read_text(encoding="utf-8"))
        check(f"C  {name} has no vae component (fallback is exercised)",
              not any(c.get("id") == "vae" for c in d.get("components", [])))
    print("ALL PASSED" if failures == 0 else f"{failures} FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
