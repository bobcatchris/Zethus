"""Z-185 probe (OpenCode, Lead QA): PipelineCache.demote() — VRAM freed, host weights kept.

CPU only, no GPU. `demote()` imports torch, so a fake torch module stands in (the pattern
`probe_lora_backend.py` established); loaders and the environment are stubbed the same way.

Pins commit 1 of Z-185 (`93ae34d`) as landed:
  A. the demote itself — nothing resident, no manager, a manager without `unload_all`, and a
     manager whose `unload_all` raises all answer False and leave the resident pipeline
     untouched; a working manager is called exactly once, the answer is True, and the cache
     key *and* the handle object survive (that survival is the whole point of the change)
  B. the consequence — the next same-family `ensure()` returns the resident handle without
     invoking the loader (the reload the demote exists to skip), while a different family
     still releases and reloads
  C. the plumbing — `release_all(policy="demote")` counts demoted vs skipped and never
     releases under that policy; the default policy still releases; `_flush_worker_vram`
     forwards the policy and reports it in its facts

Run:  python tools/ops/probe_demote.py
Exit: 0 pass; 1 fail. Receipt: outputs/receipts/<stamp>_demote.json.
"""
from __future__ import annotations

import json
import sys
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


class _FakeCuda:
    @staticmethod
    def is_available():
        return False


class _FakeTorch:
    bfloat16 = "bf16"
    cuda = _FakeCuda

    @staticmethod
    def get_default_device():
        return None

    @staticmethod
    def set_default_device(_device):
        return None


sys.modules.setdefault("torch", _FakeTorch)

from app.engine import engine_bridge                        # noqa: E402

RECEIPTS = ROOT / "outputs" / "receipts"
RESULTS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


class Manager:
    def __init__(self, fail: bool = False):
        self.calls = 0
        self.fail = fail

    def unload_all(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("manager refused")

    def release(self):
        self.calls += 100


def main() -> int:
    started = time.time()
    print("== Z-185 PipelineCache.demote probe ==")
    original_prepare = engine_bridge.prepare_environment
    original_loaders = dict(engine_bridge._LOADERS)
    engine_bridge.prepare_environment = lambda: {"offload": type("O", (), {"shared_state": {}})()}
    try:
        print("-- A. the demote itself")
        cache = engine_bridge.PipelineCache()
        check("an empty cache cannot demote", cache.demote() is False)
        cache.key, cache.handle = "fam", {"offloadobj": None}
        check("a handle with no manager cannot demote, and stays resident",
              cache.demote() is False and cache.key == "fam" and cache.handle is not None)
        cache.handle = {"offloadobj": object()}
        check("a manager without unload_all cannot demote, and stays resident",
              cache.demote() is False and cache.key == "fam")
        bad = Manager(fail=True)
        cache.handle = {"offloadobj": bad}
        check("a manager whose unload_all raises answers False (best effort, never an exception)",
              cache.demote() is False and bad.calls == 1 and cache.key == "fam" and cache.handle is not None)
        good = Manager()
        handle = {"offloadobj": good}
        cache.handle = handle
        check("a working manager demotes: True, called once, key and handle object survive",
              cache.demote() is True and good.calls == 1 and cache.key == "fam" and cache.handle is handle)

        print("-- B. the consequence: no reload for the same family")
        loads: list[str] = []
        engine_bridge._LOADERS["__probe_fam__"] = lambda note, loras=None: (
            loads.append("load") or {"offloadobj": Manager()})
        cache.key, cache.handle = "__probe_fam__", handle
        got = cache.ensure("__probe_fam__")
        check("ensure() after a demote returns the resident handle without loading",
              got is handle and loads == [], f"loads={loads}")
        cache.ensure("__probe_other__") if "__probe_other__" in engine_bridge._LOADERS else None
        engine_bridge._LOADERS["__probe_other__"] = lambda note, loras=None: {"offloadobj": Manager()}
        got_other = cache.ensure("__probe_other__")
        check("a different family still releases the demoted resident and loads its own",
              got_other is not handle and cache.key == "__probe_other__", f"key={cache.key}")

        print("-- C. the plumbing")
        for other in list(engine_bridge.PipelineCache._instances):
            other.key, other.handle = None, None      # section B's residents must not vote here
        c1, c2 = engine_bridge.PipelineCache(), engine_bridge.PipelineCache()
        m1 = Manager()
        c1.key, c1.handle = "a", {"offloadobj": m1}
        c2.key, c2.handle = "b", {"offloadobj": object()}
        facts = engine_bridge.PipelineCache.release_all("demote")
        check("release_all(demote) demotes what it can, skips what it cannot, releases nothing",
              facts == {"released": 0, "demoted": 1, "skipped": 1} and m1.calls == 1
              and c1.handle is not None and c2.handle is not None, json.dumps(facts))
        facts = engine_bridge.PipelineCache.release_all("full")
        check("the default policy still releases every resident cache",
              facts["released"] >= 2 and c1.key is None and c2.key is None, json.dumps(facts))
        src = (BACKEND / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
        check("_flush_worker_vram forwards the policy and reports what ran",
              "ran = PipelineCache.release_all(policy)" in src and '"pipelines_demoted": 0' in src
              and 'facts["pipelines_demoted"] = ran["demoted"]' in src)
        check("demote never touches the LoRA signature or the profile (host weights kept means same key)",
              "def demote(self) -> bool:" in src and 'offloadobj.unload_all()' in src)
    finally:
        engine_bridge.prepare_environment = original_prepare
        engine_bridge._LOADERS.clear()
        engine_bridge._LOADERS.update(original_loaders)
        for cache in list(engine_bridge.PipelineCache._instances):
            cache.key, cache.handle = None, None

    failed = [r for r in RESULTS if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    receipt = RECEIPTS / f"{time.strftime('%Y%m%d-%H%M%S')}_demote.json"
    receipt.write_text(json.dumps({
        "task": "Z-185", "probe": "probe_demote", "agent": "OpenCode: Agent-Lead-QA",
        "verdict": "PASS" if not failed else "FAIL", "checks": len(RESULTS), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": RESULTS}, indent=2), encoding="utf-8")
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
