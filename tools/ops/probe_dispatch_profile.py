"""Z-355: the memory profile is the JOB's own value, set at its dispatch.

`set_profile_for_kind` picks the profile a job runs under (image -> 1, video -> 4, a user override
wins - AGENTS.md rule 6). Until this slice the only callers were `PipelineCache.ensure` - which
returns early when the cache key matches, so it **skips the call** - and the cold text encode. A
native core job and a text-cache hit therefore reported whatever the last load or encode left in the
module global, and `result.memory_profile` (Z-352) was right for the clips by luck rather than by
construction.

The fix is one call at the job's dispatch; this probe pins the policy it applies, so the four cases
the row names are checked against the config's own rules rather than asserted from reading:

  A. an image family gets the image default
  B. a video family gets the video default
  C. a user override wins over both
  D. an unknown kind falls to the video default (the dispatch's own `"video"` fallback)

    python tools/ops/probe_dispatch_profile.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def main() -> int:
    from app import config

    original = config.MEMORY_PROFILE
    user = config._USER_MEMORY_PROFILE
    try:
        config._USER_MEMORY_PROFILE = None

        # A. image
        got = config.set_profile_for_kind("image")
        check("A. an image family gets the image default",
              got == config.MEMORY_PROFILE_IMAGE_DEFAULT and config.MEMORY_PROFILE == got,
              f"{got} vs {config.MEMORY_PROFILE_IMAGE_DEFAULT}")

        # B. video
        got = config.set_profile_for_kind("video")
        check("B. a video family gets the video default",
              got == config.MEMORY_PROFILE_VIDEO_DEFAULT and config.MEMORY_PROFILE == got,
              f"{got} vs {config.MEMORY_PROFILE_VIDEO_DEFAULT}")

        # C. a user override wins over both, which is what makes the field the job's own value
        config._USER_MEMORY_PROFILE = 2
        image_with_override = config.set_profile_for_kind("image")
        video_with_override = config.set_profile_for_kind("video")
        check("C. a user override wins over both defaults",
              image_with_override == 2 and video_with_override == 2,
              f"image {image_with_override}, video {video_with_override}")
        config._USER_MEMORY_PROFILE = None

        # D. the dispatch's own fallback for an unknown kind
        got = config.set_profile_for_kind("something-else")
        check("D. an unknown kind falls to the video default, as the dispatch's fallback does",
              got == config.MEMORY_PROFILE_VIDEO_DEFAULT, str(got))

        check("E. every value the policy can return is one of the engine's profiles",
              all(v in (1, 2, 4) for v in (config.MEMORY_PROFILE_IMAGE_DEFAULT,
                                           config.MEMORY_PROFILE_VIDEO_DEFAULT)),
              f"image {config.MEMORY_PROFILE_IMAGE_DEFAULT}, video {config.MEMORY_PROFILE_VIDEO_DEFAULT}")
    finally:
        config._USER_MEMORY_PROFILE = user
        config.MEMORY_PROFILE = original

    failed = [r for r in results if not r["pass"]]
    if "--no-receipt" in sys.argv:
        print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> --no-receipt (no receipt written)")
        return 0 if not failed else 1
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z355_dispatch_profile.json"
    receipt.write_text(json.dumps({"task": "Z-355 the profile policy a job's dispatch applies",
                                   "agent": "ZCode-1: Agent-Bridge",
                                   "verdict": "PASS" if not failed else "FAIL",
                                   "checks": len(results), "failed": len(failed),
                                   "results": results}, indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
