"""CPU probe for the engine settings and the conditioning rack (owner msg-010, Z-050 / Z-051 / Z-052).

  A  config policy: the allowed memory profiles, the dynamic VRAM cap, the attention choice per family.
  B  the gateway contract: GET/PUT /api/v1/settings, what it refuses, and that a change is handed to the
     worker as a `settings` command instead of being applied in the gateway process.
  C  the rack's refusals in `check_conditioning`: a family that cannot take a last frame or a control clip
     says so (422) before a job exists, and a guide mode without a clip is refused.
  D  the studio side, frontend/src/lib/engineSettings.ts and lib/conditioning.ts, bundled with the
     frontend's own esbuild and run under node (probe_engine_settings.mjs).

    python tools/ops/probe_engine_settings.py
"""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app import config                       # noqa: E402
from app import main as gateway              # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


# -- A. the policy ------------------------------------------------------------------------------------
check(config.MEMORY_PROFILES == (1, 2, 4), "Profiles 1, 2 and 4 may run", str(config.MEMORY_PROFILES))
check(config.MEMORY_PROFILE == 4, "Profile 4 is the default", str(config.MEMORY_PROFILE))
check(sorted(config.MEMORY_PROFILE_LABELS) == [1, 2, 4], "every profile has a label for the panel")
for total, want in ((24560, 20876), (16384, 13926), (12000, 9952), (49152, 41779)):
    check(config.vram_cap_for(total) == want, f"a {total // 1024} GB card is capped at {want} MB",
          str(config.vram_cap_for(total)))
check(config.vram_cap_for(0) == config.VRAM_DEDICATED_CAP_MB, "no reading keeps the configured cap")
try:
    config.set_memory_profile(3)
    check(False, "profile 3 is refused")
except ValueError:
    check(True, "profile 3 is refused")
check(config.set_memory_profile(2) == 2 and config.MEMORY_PROFILE == 2, "profile 2 is accepted")
config.set_memory_profile(4)
check(config.attention_for("h3_fl2va") == "veda" and config.attention_for("h3_eros") == "veda",
      "MiniMax H3 runs Veda under auto (owner msg-010)")
check(config.attention_for("ltx25_distilled") == "flash" and config.attention_for("qwen21_turbo") == "flash",
      "the other families keep flash under auto")
config.set_attention_mode("flash")
check(config.attention_for("h3_fl2va") == "flash", "an explicit flash override reaches H3 too")
try:
    config.set_attention_mode("nope")
    check(False, "an unknown attention backend is refused")
except ValueError:
    check(True, "an unknown attention backend is refused")
config.set_attention_mode("auto")
config.set_platform_attention("sdpa")
check(config.attention_for("wan22") == "sdpa", "a platform without the fused kernel falls back to SDPA")
config.set_platform_attention("flash")

# -- B. the gateway contract --------------------------------------------------------------------------
class FakeQueue:
    def __init__(self):
        self.items: list[dict] = []

    def put(self, item):
        self.items.append(item)


async def worker_up() -> bool:
    return True


state = gateway.state
saved = (state.cmd_q, state.ensure_worker, state.pending_settings)
fake = FakeQueue()
state.cmd_q, state.ensure_worker = fake, worker_up
try:
    node_side = asyncio.run(gateway.get_settings())
    check(node_side["memory_profile"] == 4 and node_side["attention"] == "auto",
          "GET /api/v1/settings reports the engine's own choice", str(node_side)[:160])
    check([p["id"] for p in node_side["memory_profiles"]] == [1, 2, 4], "it offers the three profiles")
    reply = asyncio.run(gateway.put_settings(gateway.SettingsRequest(memory_profile=2)))
    check(reply.get("status") == "queued" and fake.items[-1]["cmd"] == "settings"
          and fake.items[-1]["memory_profile"] == 2, "PUT hands profile 2 to the worker as a settings command",
          str(fake.items[-1:]))
    asyncio.run(gateway.put_settings(gateway.SettingsRequest(attention="veda")))
    check(fake.items[-1]["attention"] == "veda", "PUT hands the attention backend to the worker too")
    for bad, label in ((gateway.SettingsRequest(memory_profile=3), "profile 3"),
                       (gateway.SettingsRequest(attention="turbo"), "an unknown attention mode"),
                       (gateway.SettingsRequest(), "an empty change")):
        try:
            asyncio.run(gateway.put_settings(bad))
            check(False, f"PUT refuses {label}")
        except gateway.HTTPException as exc:
            check(exc.status_code == 422, f"PUT refuses {label} with 422", str(exc.status_code))
finally:
    state.cmd_q, state.ensure_worker, state.pending_settings = saved

# -- C. the rack's refusals ---------------------------------------------------------------------------
def req(**kw):
    body = {"model_id": "x", "prompt": "p"}
    body.update(kw)
    return gateway.GenerateRequest(**body)


wan = {"engine_family": "wan22"}
h3 = {"engine_family": "h3_fl2va"}
ltx = {"engine_family": "ltx25_distilled"}
qwen = {"engine_family": "qwen21_turbo"}
frames = ["data:image/jpeg;base64,AAAA"] * 3
frames5 = ["data:image/jpeg;base64,AAAA"] * 5      # a V clip on H3 must be 5 + 17n pictures (Argon msg-602; 631afb4a)
frames6 = ["data:image/jpeg;base64,AAAA"] * 6      # Z-375: >= 5 but NOT 5 + 17n - the count rule must refuse it too

gateway.check_conditioning(req(), wan)
gateway.check_conditioning(req(image_end_b64="data:image/png;base64,AA"), wan)
check(True, "a last frame on Wan 2.2 is accepted")
gateway.check_conditioning(req(guide_frames=frames5, guide_mode="V"), h3)
check(True, "a control clip on MiniMax H3 is accepted")
gateway.check_conditioning(req(image_end_b64="data:image/png;base64,AA"), ltx)
check(True, "a last frame on LTX is accepted (its pipeline takes image_end)")
gateway.check_conditioning(req(guide_frames=frames, guide_mode="VG"), h3)
check(True, "control with masked denoising is accepted on H3 (it draws its own masks)")
# owner msg-35: the uncensored LTX checkpoints run the same worker pipeline and take a last frame; a control clip stays refused on them
for family in ("ltx25_uncensored", "ltx23_uncensored"):
    gateway.check_conditioning(req(image_end_b64="data:image/png;base64,AA"), {"engine_family": family})
    check(True, f"a last frame on {family} is accepted (the worker's LTX pipeline takes image_end)")
# owner msg-38: FastH3 Omni was off the list by omission; every H3 model takes a last frame (pipeline.generate, the core's H3 validator, the H3 hybrid pre-stage)
for family in ("h3_eros", "h3_fl2va"):
    gateway.check_conditioning(req(image_end_b64="data:image/png;base64,AA"), {"engine_family": family})
    check(True, f"a last frame on {family} is accepted")
# OWNER-DECISION-1 (backend/app/main.py, the CONDITIONING_IMAGE_END comment; Argon ruling 5): h3_fasth3_omni stays OFF that set until
# the owner decides, so a last frame on it is a named 422. This check asserts the refusal and flips together with the set.
# The gateway's 422 names req.model_id, so the request carries the family as its model_id.
from fastapi import HTTPException  # noqa: E402
try:
    gateway.check_conditioning(req(image_end_b64="data:image/png;base64,AA", model_id="h3_fasth3_omni"),
                               {"engine_family": "h3_fasth3_omni"})
    check(False, "a last frame on h3_fasth3_omni is refused (OWNER-DECISION-1): the gateway accepted it")
except HTTPException as exc:
    check(exc.status_code == 422 and "h3_fasth3_omni" in str(exc.detail),
          "a last frame on h3_fasth3_omni is refused: 422 naming the family (OWNER-DECISION-1)", str(exc.detail)[:160])
for entry, what, label in ((qwen, {"image_end_b64": "data:image/png;base64,AA"}, "a last frame on a still model"),
                           (qwen, {"guide_frames": frames, "guide_mode": "V"}, "a control clip on a still model"),
                           (wan, {"guide_frames": ["data:image/jpeg;base64,AA"] * 65, "guide_mode": "V"},
                            "65 control frames"),
                           (h3, {"guide_frames": frames, "guide_mode": "V"},
                            "a 3-picture control clip on H3 (the count is 5 + 17n)"),
                           (h3, {"guide_frames": frames6, "guide_mode": "V"},
                            "a 6-picture control clip on H3 (not 5 + 17n)"),
                           (wan, {"guide_mode": "V"}, "a guide mode with no clip"),
                           (ltx, {"guide_frames": frames, "guide_mode": "VG"}, "masked denoising on LTX")):
    try:
        gateway.check_conditioning(req(**what), entry)
        check(False, f"{label} is refused")
    except gateway.HTTPException as exc:
        check(exc.status_code == 422, f"{label} is refused with 422", str(exc.status_code))
# Z-375: the 422 a person reads must name the rule, not just refuse. A count that is over the floor but off the
# 5 + 17n ladder (6) is refused exactly like one under it (3); both say which counts would run.
for bad_frames, label in ((frames, "3 pictures"), (frames6, "6 pictures")):
    try:
        gateway.check_conditioning(req(guide_frames=bad_frames, guide_mode="V"), h3)
        check(False, f"an H3 control video of {label} is refused by the 5 + 17n rule")
    except gateway.HTTPException as exc:
        check(exc.status_code == 422 and "5 + 17n" in str(exc.detail),
              f"an H3 control video of {label} is refused with 422 naming 5 + 17n", str(exc.detail)[:120])

check(gateway.MAX_GUIDE_FRAMES == 64, "the rack's picture cap is 64")

# -- D. the studio side -------------------------------------------------------------------------------
node = shutil.which("node")
if node is None:
    check(False, "node is on PATH to run the studio's engineSettings.ts and conditioning.ts")
else:
    run = subprocess.run([node, str(ROOT / "tools" / "ops" / "probe_engine_settings.mjs")],
                         cwd=str(ROOT), capture_output=True, text=True)
    sys.stdout.write(run.stdout)
    if run.stderr.strip():
        sys.stdout.write(run.stderr)
    check(run.returncode == 0, "the studio side agrees with the gateway (node probe exit code)", str(run.returncode))

print()
print("[ALL PASS]" if failures == 0 else f"[{failures} FAILED]")
sys.exit(1 if failures else 0)
