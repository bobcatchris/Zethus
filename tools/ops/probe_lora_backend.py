"""Z-114 probe: the LoRA backend half.

CPU only, no torch, no GPU, no model. The store is simulated by a temporary
ckpts/loras directory (monkeypatched). The adapters reach the core on the job's
`loras` (the IPC spec of B); what the core says it attached is judged by the
receipt rows (`probe_runner_lora`). The Python attach site is deleted (handoff
2026-12-20): `_profile_pipe`, `PipelineCache.ensure` and the loader table, the
subject of the old C and E here, and with them the stamp `generate()` took from
the profile the memory manager returned.

  A. the rule - up to 3 adapters, strength -1.0..2.0, each a plain filename that
     exists in ckpts/loras; a traversal, an absolute path, a missing file, a 4th
     adapter and an out-of-range strength are all refused by name
  B. the wire - the Studio's {id, weight} and the IPC v1.1 {name, strength} both
     normalise to the same resolved set
  C. the receipt - `feature_outcome` reports `loras_applied` as the job's own
     result states it: a family that attached them says so with no note, one that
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
    (ROOT / "Temp").mkdir(exist_ok=True)               # a fresh worktree has none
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

        # ---- C. the receipt ---------------------------------------------------------------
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
        attached = engine_bridge.feature_outcome("fake", {"loras": [{"name": "style.safetensors"}]},
                                                 {"frames": [], "loras_applied": [{"name": "style.safetensors", "strength": 0.8}]})
        check("the receipt says attached, with no not-attached note",
              attached["loras_applied"] == [{"name": "style.safetensors", "strength": 0.8}]
              and not any("not attached" in n for n in attached["notes"]),
              json.dumps(attached["loras_applied"]))
        outcome_empty = engine_bridge.feature_outcome("fake", {"loras": [{"name": "style.safetensors"}]},
                                                      {"frames": [], "loras_applied": []})
        check("an empty applied set still earns the not-attached note",
              outcome_empty["loras_applied"] == [] and any("not attached" in n for n in outcome_empty["notes"]),
              json.dumps(outcome_empty["notes"])[:120])
    finally:
        engine_bridge.lora_dir = original_dir
        for leftover in store.glob("*"):
            leftover.unlink()
        store.rmdir()

    # handoff 2026-12-20: the set a job attaches is the job's own record. The process-wide hand-off to the Python pipeline's load
    # (set_pending_loras / pending_loras, read by the deleted PipelineCache.ensure) is gone with that load.
    names = ("set_pending_loras", "pending_loras", "_pending_loras")
    check("the bridge keeps no process-wide pending LoRA set (the validated set is the job's own record)",
          not any(hasattr(engine_bridge, name) for name in names), str([name for name in names if hasattr(engine_bridge, name)]))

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
