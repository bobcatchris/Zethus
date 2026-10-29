"""Z-114 probe: the LoRA backend half.

CPU only, no torch, no GPU, no model. The store is simulated by a temporary
ckpts/loras directory (monkeypatched), and `offload.profile` is captured so the
probe can prove the adapters reach it instead of `loras=None`.

  A. the rule - up to 3 adapters, strength -1.0..2.0, each a plain filename that
     exists in ckpts/loras; a traversal, an absolute path, a missing file, a 4th
     adapter and an out-of-range strength are all refused by name
  B. the wire - the Studio's {id, weight} and the IPC v1.1 {name, strength} both
     normalise to the same resolved set
  C. the load - `_profile_pipe` hands the profile the adapter paths and scales
     (the hardcoded `loras=None` is gone), and the cache keys on the set so a job
     without LoRAs reloads instead of reusing a LoRA-bearing pipeline
  D. the receipt - `feature_outcome` reports `loras_applied`, and a family that
     did not attach them says so in a note instead of pretending

Run:  python tools/ops/probe_lora_backend.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine import engine_bridge                                # noqa: E402

RECEIPTS = ROOT / "outputs" / "receipts"
results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def refusal(entries) -> str | None:
    try:
        engine_bridge.resolve_loras(entries)
        return None
    except engine_bridge.LoraRefused as exc:
        return str(exc)


def main() -> int:
    started = time.time()
    print("== Z-114 LoRA backend probe ==")
    store = Path(tempfile.mkdtemp(prefix="lora_store_", dir=str(ROOT / "Temp")))
    (store / "style.safetensors").write_bytes(b"stub")
    (store / "detail.safetensors").write_bytes(b"stub")
    original_dir = engine_bridge.lora_dir
    engine_bridge.lora_dir = lambda: store
    try:
        # ---- A. the rule -------------------------------------------------------------------
        good = engine_bridge.resolve_loras([{"name": "style.safetensors", "strength": 0.8},
                                            {"name": "detail.safetensors", "strength": -0.5}])
        check("two valid adapters resolve to absolute paths inside the store",
              len(good) == 2 and all(Path(entry["path"]).parent == store for entry in good)
              and [entry["strength"] for entry in good] == [0.8, -0.5],
              json.dumps(good)[:120])
        for label, entries, expected in (
                ("a fourth adapter", [{"name": "style.safetensors", "strength": 0.0}] * 4, "at most 3"),
                ("a strength above 2.0", [{"name": "style.safetensors", "strength": 2.5}], "outside"),
                ("a strength below -1.0", [{"name": "style.safetensors", "strength": -1.5}], "outside"),
                ("a traversal", [{"name": "../secret.safetensors", "strength": 0.5}], "plain filename"),
                ("an absolute path", [{"name": "C:/Windows/evil.safetensors", "strength": 0.5}], "plain filename"),
                ("a file that is not in the store", [{"name": "missing.safetensors", "strength": 0.5}], "no such adapter")):
            message = refusal(entries)
            check(f"{label} is refused", message is not None and expected in message, str(message)[:90])

        # ---- B. the wire -------------------------------------------------------------------
        studio_shape = engine_bridge.resolve_loras([{"id": "style.safetensors", "weight": 0.75}])
        ipc_shape = engine_bridge.resolve_loras([{"name": "style.safetensors", "strength": 0.75}])
        check("the Studio's {id, weight} and the IPC's {name, strength} normalise identically",
              studio_shape == ipc_shape and studio_shape[0]["name"] == "style.safetensors",
              json.dumps(studio_shape)[:110])
        from app.engine.ipc.native_client import ZethusCoreClient
        spec = ZethusCoreClient._generate_spec(ZethusCoreClient.__new__(ZethusCoreClient),
                                               {"job_id": "j", "model_id": "x",
                                                "loras": [{"id": "style.safetensors", "weight": 0.75}]})
        check("the IPC spec carries the normalised {name, strength}",
              spec.get("loras") == [{"name": "style.safetensors", "strength": 0.75}],
              json.dumps(spec.get("loras")))

        # ---- C. the load -------------------------------------------------------------------
        captured: dict = {}

        class FakeOffload:
            def profile(self, pipe, **kwargs):
                captured.update(kwargs)
                return type("O", (), {"release": lambda self: None,
                                      "unload_all": lambda self: None})()

        original_prepare = engine_bridge.prepare_environment
        original_torch = sys.modules.get("torch")
        sys.modules.setdefault("torch", type("T", (), {"bfloat16": "bf16"}))
        engine_bridge.prepare_environment = lambda: {"offload": FakeOffload()}
        try:
            engine_bridge._profile_pipe({"transformer": object()}, good)
            check("_profile_pipe hands the profile the adapter paths and scales",
                  captured.get("loras") == [{"path": good[0]["path"], "scale": 0.8},
                                            {"path": good[1]["path"], "scale": -0.5}],
                  json.dumps(captured.get("loras"))[:140])
            check("the hardcoded loras=None is gone (no adapters still means None)",
                  captured.get("loras") is not None)
            captured.clear()
            engine_bridge._profile_pipe({"transformer": object()}, [])
            check("a job with no adapters still profiles with loras=None",
                  captured.get("loras") is None, str(captured.get("loras")))
        finally:
            engine_bridge.prepare_environment = original_prepare
            if original_torch is None:
                sys.modules.pop("torch", None)

        # the cache keys on the adapter set
        cache = engine_bridge.PipelineCache()
        calls: list = []
        # ensure() prepares the environment (triton/torch in the real worker): stub both, the
        # CPU interpreter has neither and this probe is about the adapter plumbing
        original_prepare = engine_bridge.prepare_environment
        original_torch_mod = sys.modules.get("torch")
        class _FakeTorch:
            bfloat16 = "bf16"

            class cuda:                       # release() asks; nothing to empty on the CPU
                @staticmethod
                def is_available():
                    return False

            @staticmethod
            def get_default_device():
                return None

            @staticmethod
            def set_default_device(_device):
                return None
        sys.modules["torch"] = _FakeTorch
        engine_bridge.prepare_environment = lambda: {"offload": FakeOffload()}
        original_loaders = dict(engine_bridge._LOADERS)
        engine_bridge._LOADERS["__probe__"] = lambda note, loras=None: (
            calls.append(list(loras or [])) or {"offloadobj": type("O", (), {"release": lambda s: None})()})
        try:
            engine_bridge.set_pending_loras([{"name": "style.safetensors", "strength": 0.8}])
            cache.ensure("__probe__")
            first_key = cache.key
            engine_bridge.set_pending_loras([{"name": "style.safetensors", "strength": 0.8}])
            cache.ensure("__probe__")
            check("the same adapter set reuses the resident pipeline",
                  cache.key == first_key and len(calls) == 1, f"key {cache.key}, loads {len(calls)}")
            engine_bridge.set_pending_loras([])
            cache.ensure("__probe__")
            check("a job without adapters reloads instead of reusing a LoRA-bearing pipeline",
                  len(calls) == 2 and calls[1] == [], f"loads {len(calls)}, last {calls[-1]}")
            check("the loader received the resolved absolute path",
                  calls[0] and Path(calls[0][0]["path"]).parent == store,
                  json.dumps(calls[0])[:110])
        finally:
            engine_bridge._LOADERS.clear()
            engine_bridge._LOADERS.update(original_loaders)
            engine_bridge.prepare_environment = original_prepare
            if original_torch_mod is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = original_torch_mod
            engine_bridge.set_pending_loras([])
            engine_bridge.PipelineCache._instances.discard(cache)

        # ---- D. the receipt ----------------------------------------------------------------
        applied = engine_bridge.feature_outcome("ltx25_distilled",
                                                {"loras": [{"name": "style.safetensors"}]},
                                                {"loras_applied": [{"name": "style.safetensors",
                                                                    "strength": 0.8}]})
        check("the receipt reports what was actually attached",
              applied.get("loras_applied") == [{"name": "style.safetensors", "strength": 0.8}],
              json.dumps(applied)[:120])
        ignored = engine_bridge.feature_outcome("ltx25_distilled",
                                               {"loras": [{"name": "style.safetensors"}]},
                                               {"loras_applied": []})
        check("a family that did not attach them says so instead of pretending",
              ignored.get("loras_applied") == [] and any("LoRA" in n for n in ignored.get("notes", [])),
              json.dumps(ignored.get("notes"))[:130])
    finally:
        engine_bridge.lora_dir = original_dir
        engine_bridge.set_pending_loras([])
        for leftover in store.glob("*"):
            leftover.unlink()
        store.rmdir()

    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_lora_backend.json"
    receipt.write_text(json.dumps({
        "task": "Z-114", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
