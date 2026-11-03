"""CPU probe for Z-401: a user's memory-profile choice can be cleared, end to end (hygiene only).

The behaviour proof is a receipt from the card: a job after the clear whose `memory_profile` is the split
default for its kind (still image 1, video 4). This probe pins the seams that receipt depends on:

  A  config: set, clear (0, -1, None), and the per-kind default that follows a clear
  B  the gateway: PUT accepts 0, refuses 3, hands 0 to the worker, and GET reports the override
  C  the worker: `_apply_pending_settings` sets, clears and re-clears, releases the resident pipeline
     only when the user's choice really changed, and reports the effective profile on settings_applied
  D  the old defects stay fixed: a choice equal to the figure the last job ran under is recorded
  M  mutants: a clear that does nothing, and a worker that never forwards 0, go RED by name

    python tools/ops/probe_profile_clear.py
"""
from __future__ import annotations

import asyncio
import queue
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app import config                       # noqa: E402
from app import main as gateway              # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"
from app.engine import worker as worker_mod  # noqa: E402

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def reset() -> None:
    config.set_memory_profile(0)


# -- A. config ----------------------------------------------------------------------------------------
reset()
check(config.memory_profile_override() is None and config.MEMORY_PROFILE == 4, "boot state: no override, active 4")
check(config.memory_profile_automatic() == {"image": 1, "video": 4}, "automatic means image 1, video 4",
      str(config.memory_profile_automatic()))
config.set_memory_profile(2)
check(config.memory_profile_override() == 2 and config.set_profile_for_kind("image") == 2
      and config.set_profile_for_kind("video") == 2, "a choice of 2 wins for an image and a video job")
check(config.set_memory_profile(0) == 4 and config.memory_profile_override() is None,
      "0 clears the choice and reports the video default at once", str(config.MEMORY_PROFILE))
check(config.set_profile_for_kind("image") == 1 and config.set_profile_for_kind("video") == 4,
      "after the clear an image job runs 1 and a video job 4")
for clearing in (None, -1):
    config.set_memory_profile(1)
    config.set_memory_profile(clearing)
    check(config.memory_profile_override() is None and config.set_profile_for_kind("image") == 1,
          f"{clearing!r} clears too")
try:
    config.set_memory_profile(3)
    check(False, "profile 3 is still refused")
except ValueError:
    check(True, "profile 3 is still refused")
reset()

# -- B. the gateway -----------------------------------------------------------------------------------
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
    reply = asyncio.run(gateway.put_settings(gateway.SettingsRequest(memory_profile=0)))
    check(reply.get("status") == "queued" and reply.get("memory_profile") == 0
          and reply.get("memory_profile_mode") == "automatic", "PUT 0 is accepted and answers 'automatic'", str(reply))
    check(fake.items[-1].get("cmd") == "settings" and fake.items[-1].get("memory_profile") == 0,
          "PUT 0 reaches the worker as memory_profile 0, not as 'not provided'", str(fake.items[-1]))
    reply = asyncio.run(gateway.put_settings(gateway.SettingsRequest(memory_profile=4)))
    check(reply.get("memory_profile_mode") == "chosen", "PUT 4 answers 'chosen'")
    for bad, label in ((gateway.SettingsRequest(memory_profile=3), "profile 3"),
                       (gateway.SettingsRequest(memory_profile=-1), "profile -1"),
                       (gateway.SettingsRequest(), "an empty change")):
        try:
            asyncio.run(gateway.put_settings(bad))
            check(False, f"PUT refuses {label}")
        except gateway.HTTPException as exc:
            check(exc.status_code == 422, f"PUT refuses {label} with 422", str(exc.detail)[:90])
    try:
        asyncio.run(gateway.put_settings(gateway.SettingsRequest(memory_profile=3)))
    except gateway.HTTPException as exc:
        check("0 (automatic)" in str(exc.detail), "the refusal names 0 as the automatic value", str(exc.detail))
    check("clears" in (gateway.SettingsRequest.model_fields["memory_profile"].description or ""),
          "SettingsRequest documents 0 as the clearing value")
    state.hub.state["worker"] = {"settings": {"memory_profile": 4, "memory_profile_override": 2,
                                              "memory_profile_automatic": {"image": 1, "video": 4},
                                              "attention": "auto"}}
    got = asyncio.run(gateway.get_settings())
    check(got["memory_profile_override"] == 2 and got["memory_profile_automatic"] == {"image": 1, "video": 4},
          "GET reports the override and what automatic means", str({k: got[k] for k in
                                                                    ("memory_profile", "memory_profile_override")}))
    state.hub.state["worker"] = {}
    got = asyncio.run(gateway.get_settings())
    check(got["memory_profile_override"] is None and got["memory_profile_automatic"] == {"image": 1, "video": 4},
          "before the worker has reported, GET says no override and the policy")
finally:
    state.cmd_q, state.ensure_worker, state.pending_settings = saved
    state.hub.state["worker"] = {}


# -- C. the worker ------------------------------------------------------------------------------------
class Cache:
    def __init__(self):
        self.released = 0

    def release(self):
        self.released += 1


def make_worker():
    w = worker_mod.EngineWorker(queue.Queue(), queue.Queue())
    w.events = []
    w.emit = lambda event: w.events.append(dict(event))
    w._pipeline_cache = Cache()
    return w


def send(w, **settings):
    w._pending_settings.update(settings)
    before = len(w.events)
    changed = w._apply_pending_settings()
    return changed, [e for e in w.events[before:] if e.get("event") == "settings_applied"]


reset()
w = make_worker()
changed, ev = send(w, memory_profile=2)
check(changed == {"memory_profile": 2} and config.memory_profile_override() == 2 and w._pipeline_cache.released == 1,
      "set 2: applied, resident pipeline released once", str(changed))
check(ev and ev[-1]["settings"]["memory_profile"] == 2 and ev[-1]["settings"]["memory_profile_override"] == 2,
      "settings_applied reports 2 and the override", str(ev[-1]["settings"] if ev else None))
changed, ev = send(w, memory_profile=0)
check(config.memory_profile_override() is None and changed == {"memory_profile": 4}
      and w._pipeline_cache.released == 2, "clear (0): the override is gone and the pipeline is released",
      str(changed))
check(ev and ev[-1]["settings"]["memory_profile"] == 4 and ev[-1]["settings"]["memory_profile_override"] is None
      and ev[-1]["settings"]["memory_profile_automatic"] == {"image": 1, "video": 4},
      "settings_applied reports the split default afterwards", str(ev[-1]["settings"] if ev else None))
check(config.set_profile_for_kind("image") == 1 and config.set_profile_for_kind("video") == 4,
      "the next image job runs 1 and the next video job 4")
changed, ev = send(w, memory_profile=0)
check(changed == {} and w._pipeline_cache.released == 2 and len(ev) == 1,
      "clearing when nothing is set changes nothing, releases nothing and still confirms", str(changed))
# D. the figure the last job ran under is not the user's choice
config.set_profile_for_kind("video")                 # the last job ran under 4
changed, ev = send(w, memory_profile=4)
check(config.memory_profile_override() == 4 and changed == {"memory_profile": 4},
      "a choice of 4 after a video job (active 4) is recorded as the user's choice", str(changed))
check(config.set_profile_for_kind("image") == 4, "and an image job then runs 4, as chosen")
changed, ev = send(w, memory_profile=4)
check(changed == {} and ev, "choosing the same thing again changes nothing but is confirmed")
changed, ev = send(w, memory_profile=0)
check(config.memory_profile_override() is None and config.set_profile_for_kind("image") == 1,
      "and a clear after that returns image to 1")
mark = len(w.events)
changed, ev = send(w, memory_profile=3)
check(changed == {} and any(e.get("event") == "worker_error" for e in w.events[mark:])
      and config.memory_profile_override() is None, "an unknown profile is reported and applies nothing")
config.set_attention_mode("flash")
changed, ev = send(w, attention="auto")
check(changed.get("attention") == "auto", "the attention path is unchanged", str(changed))
reset()

# -- M. mutants: a clear that does nothing goes RED by name ------------------------------------------------
real = config.set_memory_profile


def no_op_clear(profile):
    if profile is None or int(profile) in (0, -1):
        return config.MEMORY_PROFILE            # the pre-Z-401 behaviour: a clear that returns and does nothing
    return real(profile)


def cleared_reads_default() -> bool:
    config.set_memory_profile = real
    config.set_memory_profile(2)
    config.set_memory_profile = no_op_clear
    mw = make_worker()
    send(mw, memory_profile=0)
    ok = config.memory_profile_override() is None and config.set_profile_for_kind("image") == 1
    config.set_memory_profile = real
    config.set_memory_profile(0)
    return ok


check(cleared_reads_default() is False, "MUTANT: a clear that does nothing is caught by name (override stays set)")
worker_mod_apply = worker_mod.EngineWorker._apply_pending_settings


def forgetful(self):                       # a worker that is never handed 0 (the pre-Z-401 forwarding)
    self._pending_settings.pop("memory_profile", None) if self._pending_settings.get("memory_profile") == 0 else None
    return worker_mod_apply(self)


worker_mod.EngineWorker._apply_pending_settings = forgetful
config.set_memory_profile(2)
mw = make_worker()
send(mw, memory_profile=0)
caught = config.memory_profile_override() == 2
worker_mod.EngineWorker._apply_pending_settings = worker_mod_apply
reset()
check(caught, "MUTANT: a worker that drops the 0 leaves the override standing, and the probe sees it")

print()
print("[ALL PASS]" if failures == 0 else f"[{failures} FAILED]")
sys.exit(1 if failures else 0)
