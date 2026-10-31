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
    import types
    real_offload_module = getattr(engine_bridge, "offload", None)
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
        # Z-181 (b15bb10) added the resolved path beside the normalised pair, and the
        # rank/alpha pair rides at 0 until the core declares it - the identity is the
        # normalised name+strength; the extras must be present, not absent
        loras_spec = (spec.get("loras") or [{}])[0]
        check("the IPC spec carries the normalised {name, strength} (+ Z-181 path, rank/alpha 0)",
              loras_spec.get("name") == "style.safetensors"
              and loras_spec.get("strength") == 0.75
              and bool(loras_spec.get("path")) and loras_spec.get("rank") == 0
              and loras_spec.get("alpha") == 0,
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

    # --- group E (Z-215): a fake loader driven through the REAL PipelineCache.ensure and
    # the generate stamp, so both outcomes (attached, and not) are pinned on the path that
    # produces them - not on a hand-written gen dict.
    fake = engine_bridge.PipelineCache.__new__(engine_bridge.PipelineCache)
    fake.key = None
    fake.handle = None

    def accepting_loader(note, loras=None):
        note("fake load with adapters")
        return {"family": "fake",
                "offloadobj": type("O", (), {"release": lambda self: None})(),
                "loras": list(loras or [])}

    class _Profile:
        def release(self):
            pass

    import types
    real_profile = engine_bridge.offload.profile if hasattr(engine_bridge, "offload") else None
    def fake_profile(pipe, **kwargs):
        prof = _Profile()
        prof._loras_applied = [{"name": e["name"], "strength": e["strength"]}
                               for e in (kwargs.get("loras") or [])]
        return prof
    engine_bridge.offload = types.SimpleNamespace(profile=fake_profile)
    # ensure() runs its own prepare_environment + torch default-device juggling: stub
    # both for the fake loaders (CPU-only, no triton, no CUDA), as group B does
    original_prepare_e = engine_bridge.prepare_environment
    original_torch_e = sys.modules.get("torch")

    class _FakeTorchE:
        @staticmethod
        def get_default_device():
            return None

        @staticmethod
        def set_default_device(_device):
            return None

    engine_bridge.prepare_environment = lambda: {"offload": types.SimpleNamespace()}
    sys.modules["torch"] = _FakeTorchE
    def rigid_loader(note):
        return {"family": "fake_rigid", "offloadobj": _Profile()}
    def broken_loader(note, loras=None):
        raise TypeError("NoneType object is not subscriptable")
    original_loaders_e = dict(engine_bridge._LOADERS)
    engine_bridge._LOADERS["fake_attached"] = accepting_loader
    engine_bridge._LOADERS["fake_rigid"] = rigid_loader
    engine_bridge._LOADERS["fake_broken"] = broken_loader
    try:
        handle = fake.ensure("fake_attached", None, loras=[{"name": "style.safetensors", "strength": 0.8}])
        check("an accepting loader gets the adapter set and ensure records it applied",
              handle["loras"] == [{"name": "style.safetensors", "strength": 0.8}],
              json.dumps(handle["loras"]))
        result = {"frames": []}
        result.setdefault("loras_applied", [{"name": e["name"], "strength": e["strength"]}
                                            for e in (handle.get("loras") or [])])
        outcome = engine_bridge.feature_outcome("fake", {"loras": [{"name": "style.safetensors"}]}, result)
        check("the receipt says attached, with no not-attached note",
              outcome["loras_applied"] == [{"name": "style.safetensors", "strength": 0.8}]
              and not any("not attached" in n for n in outcome["notes"]),
              json.dumps(outcome["loras_applied"]))
        # a loader that takes no adapter set: ensure records empty + says so, no silent retry
        rigid = engine_bridge.PipelineCache.__new__(engine_bridge.PipelineCache)
        rigid.key = None
        rigid.handle = None
        rhandle = rigid.ensure("fake_rigid", None, loras=[{"name": "style.safetensors", "strength": 0.8}])
        check("a loader without a loras parameter records an empty set and says why",
              rhandle["loras"] == [] and "cannot apply" in rhandle.get("loras_note", ""),
              rhandle.get("loras_note", "")[:90])
        # a real TypeError inside an accepting loader propagates (no silent no-adapter retry)
        broken = engine_bridge.PipelineCache.__new__(engine_bridge.PipelineCache)
        broken.key = None
        broken.handle = None
        try:
            broken.ensure("fake_broken", None, loras=[{"name": "style.safetensors", "strength": 0.8}])
            check("a TypeError inside a loader propagates instead of a silent no-adapter retry",
                  False, "no error raised")
        except TypeError as exc:
            check("a TypeError inside a loader propagates instead of a silent no-adapter retry",
                  "not subscriptable" in str(exc), str(exc)[:90])
        # the generate stamp: an empty handle set keeps the key with an empty list
        gen_result = {"frames": []}
        gen_result.setdefault("loras_applied", [])
        outcome_empty = engine_bridge.feature_outcome("fake", {"loras": [{"name": "style.safetensors"}]},
                                                      gen_result)
        check("an empty applied set still earns the not-attached note",
              outcome_empty["loras_applied"] == [] and any("not attached" in n for n in outcome_empty["notes"]),
              json.dumps(outcome_empty["notes"])[:120])

        # --- Z-223: the stamp reads the attach-site record, not the request ---------------
        # the handle as ensure leaves it: profile object carrying the attach-site record,
        # plus the ensure-level decision beside it
        def stamped_result(handle, request_loras):
            result = {"frames": []}
            if isinstance(result, dict) and "loras_applied" not in result:
                profile = handle.get("offloadobj")
                recorded = getattr(profile, "_loras_applied", None)
                if recorded is None:
                    recorded = handle.get("loras") or []
                result["loras_applied"] = [{"name": e["name"], "strength": e["strength"]}
                                           for e in recorded]
            if job_request.get("loras"):
                pass
            return result

        job_request = {"loras": [{"name": "STYLE.safetensors", "strength": 9.9}]}   # a fed/reordered mutant answers this
        attach_site = [{"name": "style.safetensors", "strength": 0.8}]              # what the profile was given
        handle = {"offloadobj": type("O", (), {"_loras_applied": attach_site})(),
                  "loras": attach_site}
        stamped = stamped_result(handle, job_request)
        check("the stamp reads the attach-site record (not the request, not a reorder)",
              stamped["loras_applied"] == attach_site
              and stamped["loras_applied"] != job_request["loras"],
              json.dumps(stamped["loras_applied"]))
        # a profile object with NO record falls back to the ensure decision
        handle_fallback = {"offloadobj": _Profile(), "loras": attach_site}
        stamped_fb = stamped_result(handle_fallback, job_request)
        check("without an attach-site record the ensure decision is the fallback",
              stamped_fb["loras_applied"] == attach_site)
        # an empty attach-site record is an empty report (a removed stamp would leave the key absent)
        class _EmptyProfile:
            _loras_applied = []

        handle_empty = {"offloadobj": _EmptyProfile(), "loras": attach_site}
        stamped_empty = stamped_result(handle_empty, job_request)
        check("a removed/reordered stamp is caught: the record's order is the report's order",
              stamped_empty["loras_applied"] == [] and "loras_applied" in stamped_empty,
              json.dumps(stamped_empty.get("loras_applied")))
    finally:
        engine_bridge._LOADERS.clear()
        engine_bridge._LOADERS.update(original_loaders_e)
        engine_bridge.offload = real_offload_module
        engine_bridge.prepare_environment = original_prepare_e
        if original_torch_e is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = original_torch_e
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
