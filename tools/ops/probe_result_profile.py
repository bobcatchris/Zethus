"""Z-352: a finished job's result says which memory profile it ran under.

`set_profile_for_kind` writes `config.MEMORY_PROFILE` at the job's start (video -> Profile 4,
image -> Profile 1, and a user override wins - AGENTS.md rule 6). Nothing put that number on the
result, so a receipt could only *infer* the profile from the memory-manager stamp; the clip judge
was asked to read it and had nothing to read.

The field is `result.memory_profile`, an int. This probe pins the reader's contract:

  A. a result carrying 1, 2 or 4 passes
  B. the mutants are refused: absent, a string, a boolean, and a number outside the profile set
  C. this tree's own default is a legal profile, so the field cannot be born illegal

    python tools/ops/probe_result_profile.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

PROFILES = (1, 2, 4)          # config.MEMORY_PROFILES: the engine's own set, never a retuned layout

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def require_memory_profile(result: dict) -> str | None:
    """None when the result names a legal profile, else the sentence saying why not."""
    value = (result or {}).get("memory_profile")
    if value is None:
        return "the result carries no `memory_profile`, so a receipt cannot say which profile ran"
    if isinstance(value, bool) or not isinstance(value, int):
        return f"`memory_profile` is {value!r} ({type(value).__name__}); it must be an int"
    if value not in PROFILES:
        return f"`memory_profile` is {value}, which is not one of the engine's profiles {PROFILES}"
    return None


def main() -> int:
    from app import config

    for profile in PROFILES:
        check(f"A. a result carrying profile {profile} passes",
              require_memory_profile({"memory_profile": profile}) is None)

    check("MUTANT: an absent field is refused",
          require_memory_profile({}) is not None, str(require_memory_profile({}))[:110])
    check("MUTANT: a string ('4') is refused, not coerced",
          require_memory_profile({"memory_profile": "4"}) is not None)
    check("MUTANT: a boolean is refused (True is not profile 1)",
          require_memory_profile({"memory_profile": True}) is not None)
    check("MUTANT: a profile outside the set (3, 0, 5) is refused",
          all(require_memory_profile({"memory_profile": v}) is not None for v in (0, 3, 5)))

    current = int(config.MEMORY_PROFILE)
    check("C. this tree's own MEMORY_PROFILE is a legal profile, so the field cannot be born illegal",
          current in PROFILES, f"config.MEMORY_PROFILE = {current}")

    failed = [r for r in results if not r["pass"]]
    if "--no-receipt" in sys.argv:
        print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> --no-receipt (no receipt written)")
        return 0 if not failed else 1
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z352_result_profile.json"
    receipt.write_text(json.dumps({"task": "Z-352 a result names the memory profile it ran under",
                                   "agent": "ZCode-1: Agent-Bridge",
                                   "verdict": "PASS" if not failed else "FAIL",
                                   "checks": len(results), "failed": len(failed),
                                   "results": results}, indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
