#!/usr/bin/env python
"""CPU-only probe for tools/ops/soak.py (Z-249): the eight-hour soak harness, driven with fakes for its clock, lease, stack, runner and host.

Nothing here starts a core, a gateway or a job, takes the real lease or reads the real queue: every adapter the harness is given is a fake the probe controls, so a
case can say "the card spilled 0.01 MB in job 7" or "the core died for 63 seconds" and read what the harness did about it. Scratch lives under Temp/qa_scratch/soak_probe.

Groups
  A  the plan: its shape (the 0.0 spill limit cannot be edited into a number; a dropped row names its ticket), its hash, the mix by state, the schedule as a pure
     function of (seed, mix, index): every round a permutation of the bag, the weights honoured, a restart at job N reproducing the rest
  B  refusals before the first job: a plan still holding proposed rows, a native workload below the route table's minimum, a baseline that is no longer the frozen
     file, a stray ZETHUS_* variable, production defaults that differ, a core that is not fresh, a stack that cannot start, a lease that is not free, a pending daemon
     job, RAM or disk under the floors, a runner without a flag the mix uses
  C  the run and its receipts: duration reached, jobs.jsonl, a checkpoint at every boundary with the plan hash, the mix and a prev_sha256 chain that verify_chain
     checks (and breaks when a file is touched), the partial last window, the SHAKEDOWN stamp, resume at the next job, the lease taken with the harness's pid and
     released on every exit path and never taken from, or released for, someone else
  D  the abort conditions, each on its own fixture and each at its edge: spill (strict greater-than, on a PASS receipt too), a non-finite latent (the flag and the
     file, float32/float16/bfloat16), consecutive failures, the failure window, the core gone or the gateway unhealthy for the grace, RAM on consecutive samples,
     disk, the lease lost, the plan changed, a defect in the harness itself
  E  the findings that do not abort: denoise drift against the first window, a repeat whose latents differ, idle VRAM growth, staging not released or left behind,
     a failed job under the abort thresholds, and what each does to the verdict
  F  the live pieces that can be read without running them: the runner's command line per workload, config.py's literals, the route table, and the real plan file
  G  the msg-126 process facts and Z-301's fields: a real run without --agent is refused, the state and final name the pids a discarder must stop (the real stack_pids, not the fake's constants), every job row carries free disk beside free RAM, and a checkpoint carries free_disk_mb_min and one adapter key

    python tools/ops/probe_soak.py [--only ABCDEFG] [--keep] [--no-receipt]   # no --only runs every group
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
# the mutation check of the harness points these two at a mutant and a private scratch directory so several mutants can run side by side
SOAK_PY = Path(os.environ["SOAK_PROBE_TARGET"]) if os.environ.get("SOAK_PROBE_TARGET") else ROOT / "tools" / "ops" / "soak.py"
SCRATCH = Path(os.environ["SOAK_PROBE_SCRATCH"]) if os.environ.get("SOAK_PROBE_SCRATCH") else ROOT / "Temp" / "qa_scratch" / "soak_probe"

spec = importlib.util.spec_from_file_location("zethus_soak_under_test", SOAK_PY)
soak = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = soak
spec.loader.exec_module(soak)

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"name": name, "ok": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail and not ok else ""))
    return bool(ok)


# =============================================================================================================== fakes

class FakeClock:
    def __init__(self, start: float = 1_000_000.0):
        self.t = start
        self.sleeps = 0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.t += seconds

    def iso(self) -> str:
        return datetime.fromtimestamp(self.t, tz=timezone.utc).isoformat(timespec="seconds")


class FakeHost:
    def __init__(self):
        self.ram = 20000.0
        self.disk = 500000.0
        self.staging = 0
        self.pending = 0
        self.ram_script = None          # callable(sample number) -> MB, or None
        self.samples = 0

    def free_ram_mb(self) -> float:
        self.samples += 1
        return self.ram_script(self.samples) if self.ram_script else self.ram

    def free_disk_mb(self) -> float:
        return self.disk

    def staging_dirs(self) -> int:
        return self.staging

    def pending_jobs(self) -> int:
        return self.pending


class FakeLease:
    agent = "OpenCode"
    pid = 4242

    def __init__(self):
        self.owner: dict | None = None
        self.free = True
        self.acquired = 0
        self.released = 0
        self.refuse = False
        self.steal_at_gate = None       # gate number at which another agent takes the lease
        self.steal_pid_at_gate = None   # gate number at which another process of the same agent name holds it
        self.steal_agent_at_gate = None # gate number at which another agent holds it under this process's pid number
        self.vanish_at_gate = None      # gate number at which the lock file is gone
        self.gates = 0

    def status_free(self):
        return self.free, "free" if self.free else "held by someone else"

    def acquire(self):
        if self.refuse:
            return False, "refused"
        self.acquired += 1
        self.owner = {"agent": self.agent, "pid": self.pid}
        return True, "acquired"

    def holder(self):
        self.gates += 1
        if self.steal_at_gate is not None and self.gates >= self.steal_at_gate and self.owner and self.owner.get("agent") == self.agent:
            self.owner = {"agent": "cursor", "pid": 999}
        if self.steal_pid_at_gate is not None and self.gates >= self.steal_pid_at_gate and self.owner and self.owner.get("pid") == self.pid:
            self.owner = {"agent": self.agent, "pid": 31337}
        if self.steal_agent_at_gate is not None and self.gates >= self.steal_agent_at_gate and self.owner and self.owner.get("agent") == self.agent:
            self.owner = {"agent": "cursor", "pid": self.pid}
        if self.vanish_at_gate is not None and self.gates >= self.vanish_at_gate:
            self.owner = None
        return self.owner

    def release(self):
        self.released += 1
        self.owner = None
        return True, "released"


class FakeStack:
    def __init__(self, clock: FakeClock):
        self.clock = clock
        self.outages: list[tuple[float, float, str]] = []     # (from, until, "core" | "gateway")
        self.start_ok = True
        self.connected_ok = True        # Z-292: a healthy gateway whose core never connected
        self.stopped = 0
        self.core = {"built_from": "abcdef1234567890", "fresh": True, "reason": ""}
        self.preflight_ok = (True, "port free")
        self.idle_mb = 3000.0
        self.idle_script = None
        self.busy_script = None         # callable() -> a job id the gateway still holds, or None
        self.cancels = 0

    def _down(self, which: str) -> bool:
        return any(a <= self.clock.now() < b and w == which for a, b, w in self.outages)

    def health(self):
        if self._down("gateway"):
            return None
        mb = self.idle_script() if self.idle_script else self.idle_mb
        body = {"status": "degraded" if self._down("degraded") else "ok", "vram_dedicated_used_mb": mb,
                # the producer's shape (engine_bridge: {"connected": capabilities is not None, ...}), never a bool
                "native_core": {"connected": bool(self.connected_ok and not self._down("core")),
                                "families": ["h3_fasth3_omni"] if self.connected_ok and not self._down("core") else []}}
        job = self.busy_script() if self.busy_script else None
        if job:
            body["active_job_id"] = job
        return body

    def handshake_ok(self) -> bool:
        body = self.health() or {}
        core = body.get("native_core")
        return isinstance(core, dict) and core.get("connected") is True

    def cancel_active(self) -> None:
        self.cancels += 1

    def job_detail(self, job_id):
        fn = getattr(self, "job_detail_script", None)
        if fn is not None:
            return fn(job_id)
        return {"job_id": job_id, "status": "completed", "cancel_latency_ms": 87.5}

    def core_alive(self) -> bool:
        return not self._down("core")

    def core_info(self) -> dict:
        return self.core

    def preflight_stack(self):
        return self.preflight_ok

    def start(self):
        return (True, "started") if self.start_ok else (False, "the core did not become ready")

    def stack_pids(self) -> dict:
        # msg-126: the state file names the pids a discarder must stop (R1), so the probe pins that they are written
        return {"core": 4242, "gateway": 1234}

    def wait_connected(self, timeout_s: float = 20.0):
        return (True, "the gateway reports its core connected") if self.connected_ok else (False, f"the gateway reported no connected core within {timeout_s:.0f} s")

    def stop(self):
        self.stopped += 1


def make_receipt(wid: str, n: int, **kw) -> dict:
    sig = kw.get("sig", f"{wid}-latent")
    latents = kw.get("latents")
    if latents is None:
        latents = {"video": {"sha256": hashlib.sha256(sig.encode()).hexdigest(), "shape": [1, 2, 3], "dtype": "F32", "finite": kw.get("finite", True)}}
    return {"receipt": "zethus.generation-proof/v1", "verdict": kw.get("verdict", "PASS"), "outcome": kw.get("outcome", "job_completed"), "job_id": kw.get("job_id", f"job-{n}"), "execution_mode": "hybrid",
            "core_vram": kw.get("core_vram", {"pid": 4242, "samples": 7, "peak_shared_mb": 60.0, "peak_dedicated_mb": 15000.0}),
            "vram": {"peak_dedicated_mb": kw.get("peak", 4000.0), "peak_shared_spill_mb": kw.get("spill", 0.0),
                     "adapter_before": {"dedicated_mb": kw.get("desktop", 4000.0)}},
            "timing": {"end_to_end_s": kw.get("e2e", 30.0), "denoise_span_s": 20.0},
            "result": {"timing": {"denoise_ms": kw.get("denoise", 10000.0)}, "staging_released": {"removed": kw.get("staging_removed", True)}},
            "latents": latents}


class FakeRunner:
    """Each workload takes `seconds[wid]`; `script(n, wid)` returns keyword overrides for make_receipt, or a RunResult to return as is."""

    def __init__(self, clock: FakeClock, seconds: dict[str, float], script=None, supports=True):
        self.clock, self.seconds, self.script, self.flags = clock, seconds, script, supports
        self.calls: list[tuple[int, str, str]] = []
        self.n = 0

    def supports(self, flag: str) -> bool:
        return bool(self.flags)

    def run(self, workload, tag, timeout_s):
        n = self.n
        self.n += 1
        wid = workload["id"]
        self.calls.append((n, wid, tag))
        self.clock.sleep(self.seconds.get(wid, 20.0))
        out = self.script(n, wid) if self.script else {}
        if isinstance(out, soak.RunResult):
            return out
        verdict = out.get("verdict", "PASS")
        return soak.RunResult(0 if verdict == "PASS" else 1, f"receipt_{n}.json", make_receipt(wid, n, **out), [])


class PlanSource:
    def __init__(self, plan: dict):
        self.plan = plan

    def load(self) -> dict:
        return copy.deepcopy(self.plan)


def base_plan() -> dict:
    prompt = "a red bicycle"

    def workload(wid, weight, state, kind="video", identical=True, expect="hybrid"):
        return {"id": wid, "weight": weight, "state": state, "family": f"fam_{wid}", "kind": kind, "timeout_s": 600, "expect_identical_latents": identical,
                "request": {"model_id": f"model_{wid}", "prompt": prompt, "negative": "", "resolution": "640x384", "frames": 17, "steps": 8, "seed": 7,
                            "expect_engine": expect}}

    return {
        "schema": "zethus.soak-plan/v1", "task": "Z-249", "duration_s": 600, "checkpoint_s": 120, "seed": 20261031,
        "workloads": [workload("alpha", 2, "frozen"), workload("beta", 1, "frozen", kind="image", identical=False, expect=""),
                      workload("gamma", 1, "proposed"), dict(workload("delta", 1, "dropped"), dropped_by="Z-999")],
        "abort": {"max_spill_mb": 0.0, "consecutive_failures": 2, "failure_window": {"jobs": 20, "max_failures": 2}, "unhealthy_grace_s": 60, "ram_floor_mb": 4096,
                  "ram_samples": 3, "disk_floor_mb": 20480},
        "drift": {"flag_pct": 10.0, "min_samples": 3, "idle_growth_mb": 512},
        "pass": {"min_runs_per_workload": 5}, "shakedown": {"duration_s": 300, "checkpoint_s": 60, "min_jobs_total": 3},
        "environment": {"allowed": ["ZETHUS_PYTHON", "ZETHUS_CKPTS_DIR", "ZETHUS_GPU_LEASE_HELD"]},
        "production_defaults": {"image_profile": 1, "video_profile": 4, "vram_shared_limit_mb": 0.0},
        "lease": {"agent": "OpenCode", "app": "soak", "task": "Z-249 probe"},
    }


def frozen_plan() -> dict:
    """The base plan with the proposed row frozen: nothing left to refuse on that account."""
    plan = base_plan()
    for w in plan["workloads"]:
        if w["state"] == "proposed":
            w["state"] = "frozen"
    return plan


GOOD_ROUTES = {"minimum_qualification": "e2e_verified", "routes": [
    {"family": "fam_alpha", "capability_cell": "windows+gfx1100", "qualification": "e2e_verified"},
    {"family": "fam_gamma", "capability_cell": "windows+gfx1100", "qualification": "e2e_verified"}]}
GOOD_CONFIG = {"MEMORY_PROFILE_IMAGE_DEFAULT": 1, "MEMORY_PROFILE_VIDEO_DEFAULT": 4, "VRAM_SHARED_LIMIT_MB": 0.0}


class Run:
    def __init__(self, soak_obj, final, env, out_dir):
        self.soak, self.final, self.env, self.dir = soak_obj, final, env, out_dir

    def jobs(self) -> list[dict]:
        path = self.dir / "jobs.jsonl"
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.is_file() else []

    def checkpoints(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.dir.glob("checkpoint_*.json"))]

    def kinds(self) -> list[str]:
        return [f["kind"] for f in self.final["findings"]]


def fresh_dir(name: str) -> Path:
    path = SCRATCH / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path


def drive(name: str, plan=None, *, script=None, seconds=None, shakedown=False, allow_proposed=False, resume=None, setup=None, plan_source=None,
          routes=None, config=None, allow_stale=False, runner_supports=True, out_dir=None) -> Run:
    plan = plan if plan is not None else frozen_plan()
    clock = FakeClock()
    host, lease, stack = FakeHost(), FakeLease(), FakeStack(clock)
    runner = FakeRunner(clock, seconds or {"alpha": 30.0, "beta": 10.0, "gamma": 25.0}, script, runner_supports)
    env = soak.Env(clock, host, lease, stack, runner, plan_source or PlanSource(plan), SCRATCH / name)
    if setup:
        setup(clock, host, lease, stack, runner)
    out_dir = out_dir or fresh_dir(name)
    s = soak.Soak(plan, env, out_dir, shakedown=shakedown, allow_proposed=allow_proposed, allow_stale_core=allow_stale, resume=resume is not None, poll_s=5.0)
    final = s.run(native_routes=routes or GOOD_ROUTES, config_values=config or GOOD_CONFIG)
    return Run(s, final, env, out_dir)


def failing(*ns: int):
    """A script that fails exactly the given job numbers (verdict FAIL, exit 1)."""
    wanted = set(ns)
    return lambda n, wid: {"verdict": "FAIL"} if n in wanted else {}


def write_safetensors(path: Path, tensors: dict[str, tuple[str, bytes]]) -> None:
    header, blob, offset = {}, b"", 0
    for name, (dtype, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": [len(raw) // {"F32": 4, "F16": 2, "BF16": 2, "I32": 4, "F64": 8}[dtype]], "data_offsets": [offset, offset + len(raw)]}
        blob += raw
        offset += len(raw)
    head = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(head)) + head + blob)


# =============================================================================================================== A: the plan

def group_a() -> None:
    print("\n== A  the plan")
    plan = base_plan()
    check("A1 a well-formed plan has no problems", soak.validate_plan(plan) == [], str(soak.validate_plan(plan)))
    bad = copy.deepcopy(plan)
    bad["abort"]["max_spill_mb"] = 0.5
    check("A2 a spill limit above 0.0 is refused (rule 4: not a tuning knob)", any("0.0" in p for p in soak.validate_plan(bad)))
    bad = copy.deepcopy(plan)
    bad["abort"]["max_spill_mb"] = -0.0
    check("A3 negative zero is the same 0.0 (the only value that passes)", soak.validate_plan(bad) == [])
    bad = copy.deepcopy(plan)
    del bad["workloads"][3]["dropped_by"]
    check("A4 a dropped workload must name the ticket that dropped it", any("dropped_by" in p for p in soak.validate_plan(bad)))
    bad = copy.deepcopy(plan)
    bad["workloads"][0]["weight"] = 0
    check("A5 a weight below 1 is refused", any("weight" in p for p in soak.validate_plan(bad)))
    bad = copy.deepcopy(plan)
    bad["workloads"][1]["id"] = "alpha"
    check("A6 a duplicate workload id is refused", any("twice" in p for p in soak.validate_plan(bad)))
    bad = copy.deepcopy(plan)
    bad["workloads"][0]["state"] = "maybe"
    check("A7 a state outside frozen/proposed/dropped is refused", any("state" in p for p in soak.validate_plan(bad)))
    bad = copy.deepcopy(plan)
    del bad["workloads"][0]["request"]["model_id"]
    check("A8 a request without a model is refused", any("model_id" in p for p in soak.validate_plan(bad)))
    bad = copy.deepcopy(plan)
    bad["abort"]["consecutive_failures"] = 0
    check("A9 an abort threshold of zero is refused", any("consecutive_failures" in p for p in soak.validate_plan(bad)))

    h = soak.plan_hash(plan)
    reordered = json.loads(json.dumps(plan, sort_keys=True))
    check("A10 the plan hash does not depend on key order", soak.plan_hash(reordered) == h)
    changed = copy.deepcopy(plan)
    changed["workloads"][0]["request"]["seed"] = 8
    check("A11 any edit to a request moves the plan hash", soak.plan_hash(changed) != h)
    changed = copy.deepcopy(plan)
    changed["workloads"][2]["state"] = "frozen"
    check("A12 flipping a state moves the plan hash (the freeze is visible)", soak.plan_hash(changed) != h)

    check("A13 the mix is the frozen rows (proposed and dropped stay out)", soak.active_mix(plan) == {"alpha": 2, "beta": 1})
    check("A14 allow_proposed adds the proposed rows and still never the dropped", soak.active_mix(plan, True) == {"alpha": 2, "beta": 1, "gamma": 1})

    mix = soak.active_mix(plan, True)
    bag = sorted(soak.schedule_bag(mix))
    rounds_ok = all(sorted(soak.workload_at(7, mix, r * 4 + i) for i in range(4)) == bag for r in range(40))
    check("A15 every round of the schedule is a permutation of the bag", rounds_ok)
    counts = {wid: 0 for wid in mix}
    for i in range(4 * 100):
        counts[soak.workload_at(7, mix, i)] += 1
    check("A16 the weights are honoured over many rounds", counts == {"alpha": 200, "beta": 100, "gamma": 100}, str(counts))
    again = [soak.workload_at(7, mix, i) for i in range(60)]
    check("A17 the schedule is a pure function of (seed, mix, index)", again == [soak.workload_at(7, mix, i) for i in range(60)])
    other = [soak.workload_at(8, mix, i) for i in range(60)]
    check("A18 another seed gives another order", other != again)
    check("A19 a restart at job N reproduces the rest (the tail does not depend on the head)",
          [soak.workload_at(7, mix, i) for i in range(23, 60)] == again[23:])
    check("A20 the order inside a round actually varies (not the bag in id order)", len({tuple(soak.workload_at(7, mix, r * 4 + i) for i in range(4)) for r in range(30)}) > 3)
    check("A21 the mix hash follows the mix", soak.mix_hash({"a": 1}) != soak.mix_hash({"a": 2}) and soak.mix_hash({"a": 1}) == soak.mix_hash({"a": 1}))
    short = soak.active_mix(plan)
    check("A22 a one-workload mix schedules that workload forever", {soak.workload_at(1, {"alpha": 1}, i) for i in range(10)} == {"alpha"})
    check("A23 the real schedule never repeats the same position of the bag in one round",
          all(len({soak.workload_at(7, short, r * 3 + i) for i in range(3)}) == 2 for r in range(5)))


# =============================================================================================================== B: refusals

def preflight_of(name: str, plan=None, *, setup=None, routes=None, config=None, allow_proposed=False, shakedown=False, allow_stale=False, runner_supports=True,
                 env_vars=None) -> list:
    plan = plan if plan is not None else frozen_plan()
    clock = FakeClock()
    host, lease, stack = FakeHost(), FakeLease(), FakeStack(clock)
    runner = FakeRunner(clock, {}, None, runner_supports)
    env = soak.Env(clock, host, lease, stack, runner, PlanSource(plan), SCRATCH / name)
    if setup:
        setup(clock, host, lease, stack, runner)
    s = soak.Soak(plan, env, fresh_dir(name), shakedown=shakedown, allow_proposed=allow_proposed, allow_stale_core=allow_stale)
    saved = {k: os.environ.get(k) for k in (env_vars or {})}
    try:
        for k, v in (env_vars or {}).items():
            os.environ[k] = v
        return s.preflight(native_routes=routes or GOOD_ROUTES, config_values=config or GOOD_CONFIG)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def failed(checks) -> list[str]:
    return [c.name for c in checks if not c.ok]


def group_b() -> None:
    print("\n== B  refusals before the first job")
    check("B1 a sound plan on a sound machine passes every check", failed(preflight_of("b1")) == [], str(failed(preflight_of("b1"))))
    bad = failed(preflight_of("b2", base_plan()))
    check("B2 a plan still holding a proposed row is refused", any("frozen" in n for n in bad), str(bad))
    check("B3 --allow-proposed lets it rehearse", failed(preflight_of("b3", base_plan(), allow_proposed=True)) == [])
    check("B4 a shakedown may rehearse proposed rows too", failed(preflight_of("b4", base_plan(), shakedown=True)) == [])
    routes = copy.deepcopy(GOOD_ROUTES)
    routes["routes"][0]["qualification"] = "build_verified"
    bad = failed(preflight_of("b5", routes=routes))
    check("B5 a native workload whose route sits below the table's minimum is refused", any("route" in n for n in bad), str(bad))
    routes = {"minimum_qualification": "e2e_verified", "routes": []}
    check("B6 a native workload with no route at all is refused", any("route" in n for n in failed(preflight_of("b6", routes=routes))))
    routes = copy.deepcopy(GOOD_ROUTES)
    routes["routes"][0]["qualification"] = "memory_verified"
    check("B7 a route above the minimum is accepted", failed(preflight_of("b7", routes=routes)) == [])
    routes = copy.deepcopy(GOOD_ROUTES)
    routes["routes"][0]["capability_cell"] = "linux+gfx1100"
    check("B8 a route for another capability cell does not count", any("route" in n for n in failed(preflight_of("b8", routes=routes))))

    pin_plan = frozen_plan()
    scratch = fresh_dir("b9_tree")
    (scratch / "tools" / "baselines").mkdir(parents=True)
    base_file = scratch / "tools" / "baselines" / "alpha.json"
    base_file.write_bytes(b'{"a": 1}\r\n')
    pin_plan["workloads"][0]["baseline"] = "tools/baselines/alpha.json"
    pin_plan["workloads"][0]["baseline_sha256"] = soak.sha256_file(base_file)

    def at_tree(clock, host, lease, stack, runner):
        pass

    def pre(name, plan):
        clock = FakeClock()
        env = soak.Env(clock, FakeHost(), FakeLease(), FakeStack(clock), FakeRunner(clock, {}), PlanSource(plan), scratch)
        return soak.Soak(plan, env, fresh_dir(name)).preflight(native_routes=GOOD_ROUTES, config_values=GOOD_CONFIG)

    check("B9 a baseline that is the frozen file passes (pinned on LF-normalised bytes)", failed(pre("b9", pin_plan)) == [])
    base_file.write_bytes(b'{"a": 2}\r\n')
    check("B10 a baseline edited after the freeze is refused", any("baseline" in n for n in failed(pre("b10", pin_plan))))
    base_file.unlink()
    check("B11 a missing baseline is refused", any("baseline" in n for n in failed(pre("b11", pin_plan))))
    base_file.write_bytes(b'{"a": 1}\n')
    check("B12 CRLF and LF checkouts of the same text pin the same digest", failed(pre("b12", pin_plan)) == [])
    pin_plan["workloads"][3]["baseline"] = "tools/baselines/not_there.json"          # the dropped row: out of the mix, so its baseline is not read
    pin_plan["workloads"][3]["baseline_sha256"] = "0" * 64
    check("B13 a baseline of a workload that is not in the mix is not checked (the dropped one)", failed(pre("b13", pin_plan)) == [])
    pin_plan["workloads"][2]["baseline"] = "tools/baselines/not_there.json"          # the third row is frozen in this plan, so it is in the mix and its pin is judged
    pin_plan["workloads"][2]["baseline_sha256"] = "0" * 64
    check("B13b a workload that is in the mix is checked: a missing baseline file is refused", any("baseline" in n for n in failed(pre("b13b", pin_plan))))

    check("B14 a stray ZETHUS_* variable is refused", any("ZETHUS" in n for n in failed(preflight_of("b14", env_vars={"ZETHUS_FORCE_ROUTE": "mock"}))))
    check("B15 the three allowed variables are accepted", failed(preflight_of("b15", env_vars={"ZETHUS_PYTHON": "x", "ZETHUS_CKPTS_DIR": "y", "ZETHUS_GPU_LEASE_HELD": "1"})) == [])
    # a plain dict stands in for the environment here, so the key's case is exactly what is written (os.environ on Windows upper-cases its keys)
    clock16 = FakeClock()
    s16 = soak.Soak(frozen_plan(), soak.Env(clock16, FakeHost(), FakeLease(), FakeStack(clock16), FakeRunner(clock16, {}), PlanSource(frozen_plan()), SCRATCH / "b16"), fresh_dir("b16"))
    real_environ = os.environ
    os.environ = {**real_environ, "zethus_text_cache": "off"}
    try:
        checks16 = s16.preflight(native_routes=GOOD_ROUTES, config_values=GOOD_CONFIG)
    finally:
        os.environ = real_environ
    check("B16 a lower-case spelling of a stray variable is the same variable", any("ZETHUS" in n for n in failed(checks16)), str(failed(checks16)))

    check("B17 an image default of Profile 4 is refused", any("production defaults" in n for n in failed(preflight_of("b17", config=dict(GOOD_CONFIG, MEMORY_PROFILE_IMAGE_DEFAULT=4)))))
    check("B18 a video default of Profile 1 is refused", any("production defaults" in n for n in failed(preflight_of("b18", config=dict(GOOD_CONFIG, MEMORY_PROFILE_VIDEO_DEFAULT=1)))))
    check("B19 a nonzero shared limit is refused", any("production defaults" in n for n in failed(preflight_of("b19", config=dict(GOOD_CONFIG, VRAM_SHARED_LIMIT_MB=64.0)))))
    check("B20 unreadable config literals are refused, not assumed", any("production defaults" in n for n in failed(preflight_of("b20", config={"unrelated": 1}))))

    def stale(clock, host, lease, stack, runner):
        stack.core = {"built_from": "abcdef1234567890", "fresh": False, "reason": "uncommitted edits"}

    check("B21 a core that is not fresh is refused", any("fresh" in n for n in failed(preflight_of("b21", setup=stale))))
    check("B22 --allow-stale-core accepts it (the harness only grants it to a shakedown or a preflight)", failed(preflight_of("b22", setup=stale, allow_stale=True)) == [])

    def unknown(clock, host, lease, stack, runner):
        stack.core = {"built_from": "", "fresh": None, "reason": "unknown"}

    check("B23 a core whose freshness is unknown is not fresh", any("fresh" in n for n in failed(preflight_of("b23", setup=unknown))))

    def stack_bad(clock, host, lease, stack, runner):
        stack.preflight_ok = (False, "something already listens on port 31100")

    check("B24 a stack that cannot be started is refused", any("stack" in n for n in failed(preflight_of("b24", setup=stack_bad))))

    def lease_busy(clock, host, lease, stack, runner):
        lease.free = False

    check("B25 a lease that is not free is refused", any("lease" in n for n in failed(preflight_of("b25", setup=lease_busy))))

    def pending(clock, host, lease, stack, runner):
        host.pending = 1

    check("B26 a pending daemon job is refused", any("pending" in n for n in failed(preflight_of("b26", setup=pending))))

    def ram_low(clock, host, lease, stack, runner):
        host.ram = 4095.0

    def ram_edge(clock, host, lease, stack, runner):
        host.ram = 4096.0

    def disk_low(clock, host, lease, stack, runner):
        host.disk = 20479.0

    def disk_edge(clock, host, lease, stack, runner):
        host.disk = 20480.0

    check("B27 RAM one MB under the floor is refused", any("RAM" in n for n in failed(preflight_of("b27", setup=ram_low))))
    check("B28 RAM exactly at the floor is accepted", failed(preflight_of("b28", setup=ram_edge)) == [])
    check("B29 disk one MB under the floor is refused", any("RAM and disk" in n for n in failed(preflight_of("b29", setup=disk_low))))
    check("B30 disk exactly at the floor is accepted", failed(preflight_of("b30", setup=disk_edge)) == [])

    uses_preset = frozen_plan()
    uses_preset["workloads"][0]["request"]["preset"] = "fast"
    check("B31 a runner without --preset is refused when the mix uses a preset", any("runner" in n for n in failed(preflight_of("b31", uses_preset, runner_supports=False))))
    check("B32 a runner that has it is accepted", failed(preflight_of("b32", uses_preset, runner_supports=True)) == [])
    check("B33 a runner without --preset is fine when no workload in the mix uses one", failed(preflight_of("b33", runner_supports=False)) == [])

    empty = frozen_plan()
    for w in empty["workloads"]:
        w["state"] = "dropped"
        w["dropped_by"] = "Z-1"
    check("B34 a mix with nothing in it is refused", any("at least one" in n for n in failed(preflight_of("b34", empty))))

    r = drive("b35", base_plan())
    check("B35 a refused preflight starts nothing: no job, no lease, final verdict PREFLIGHT_FAILED",
          r.final["verdict"] == "PREFLIGHT_FAILED" and r.env.runner.calls == [] and r.env.lease.acquired == 0 and r.env.stack.stopped == 0, str(r.final["verdict"]))
    check("B35b and its final receipt does not claim to count as the soak (the plan was never frozen)", r.final["counts_as_soak"] is False)

    misshapen = frozen_plan()
    misshapen["abort"]["max_spill_mb"] = 0.5
    check("B38 the preflight itself refuses a plan that is not well formed (a spill limit edited above 0.0)",
          any("well formed" in n for n in failed(preflight_of("b38", misshapen))))
    check("B36 and it leaves a final receipt that says why", any(not c["ok"] for c in r.final["preflight"]) and (r.dir / "final.json").is_file())
    r = drive("b37", setup=lambda c, h, l, s, rn: setattr(l, "refuse", True))
    check("B37 a lease that the acquire refuses ends in PREFLIGHT_FAILED with no job run", r.final["verdict"] == "PREFLIGHT_FAILED" and r.env.runner.calls == [])


# =============================================================================================================== C: the run and its receipts

def group_c() -> None:
    print("\n== C  the run and its receipts")
    r = drive("c1")
    f = r.final
    check("C1 a clean run to the duration is PASS", f["verdict"] == "PASS" and f["abort"] is None, f"{f['verdict']} {f['abort']}")
    check("C2 it ran for at least the duration and not a whole job more", 600 <= f["active_s"] < 600 + 31, str(f["active_s"]))
    jobs = r.jobs()
    check("C3 jobs.jsonl has one line per job, numbered from 0 without a gap", [j["n"] for j in jobs] == list(range(len(jobs))) and len(jobs) == f["jobs"]["total"])
    mix = soak.active_mix(frozen_plan())
    check("C4 the jobs ran in the scheduled order", [j["workload"] for j in jobs] == [soak.workload_at(20261031, mix, i) for i in range(len(jobs))])
    cps = r.checkpoints()
    check("C5 a checkpoint lands at every boundary: 120, 240, 360, 480, 600 s", [c["window"]["end_s"] for c in cps][:5] == [120, 240, 360, 480, 600], str([c["window"]["end_s"] for c in cps]))
    check("C6 every checkpoint carries the plan hash, the mix and its hash", all(c.get("plan_sha256") == soak.plan_hash(frozen_plan()) and c.get("mix") == mix and c.get("mix_sha256") == soak.mix_hash(mix) for c in cps))
    check("C7 the checkpoints form a chain: the first names the plan hash, each the one before", soak.verify_chain(r.dir) == [], str(soak.verify_chain(r.dir)))
    check("C8 the first checkpoint's prev_sha256 is the plan hash", bool(cps) and cps[0].get("prev_sha256") == soak.plan_hash(frozen_plan()))
    check("C9 the final receipt names the chain head and lists every checkpoint with its digest",
          bool(f["checkpoints"]) and f["chain_head_sha256"] == f["checkpoints"][-1]["sha256"] and [c["file"] for c in f["checkpoints"]] == [p.name for p in sorted(r.dir.glob("checkpoint_*.json"))])
    fin_path = r.dir / "final.json"
    fin_original = fin_path.read_bytes()
    fin_tampered = json.loads(fin_original)
    fin_tampered["chain_head_sha256"] = "0" * 64
    fin_path.write_text(json.dumps(fin_tampered), encoding="utf-8")
    check("C9b a final receipt whose chain head is not the last checkpoint's hash breaks verification", len(soak.verify_chain(r.dir)) >= 1)
    fin_path.write_bytes(fin_original)
    check("C9c and restoring it mends verification", soak.verify_chain(r.dir) == [])
    total_in_windows = sum(c["jobs"]["window"] for c in cps)
    check("C10 every job lands in exactly one checkpoint window", total_in_windows == len(jobs), f"{total_in_windows} of {len(jobs)}")
    check("C11 the receipts are LF-only UTF-8", all(b"\r" not in p.read_bytes() for p in r.dir.glob("*.json*")))
    check("C12 no half-written file is left behind", not list(r.dir.glob("*.tmp")))
    check("C13 the plan is copied into the run directory unchanged", soak.plan_hash(json.loads((r.dir / "plan.json").read_text(encoding="utf-8"))) == soak.plan_hash(frozen_plan()))
    check("C14 the final receipt says it counts as the soak (frozen plan, real run)", f["counts_as_soak"] is True and f["shakedown"] is False)

    first, second = r.dir / "checkpoint_001.json", r.dir / "checkpoint_002.json"
    if first.is_file() and second.is_file():
        original = first.read_bytes()
        first.write_bytes(original.replace(b'"index": 1', b'"index": 9'))
        check("C15 touching a checkpoint breaks the chain at the next one", len(soak.verify_chain(r.dir)) >= 1)
        first.write_bytes(original)
        check("C16 and restoring it mends the chain", soak.verify_chain(r.dir) == [])
        second.unlink()
        check("C17 a missing checkpoint breaks the chain", len(soak.verify_chain(r.dir)) >= 1)
    else:                                   # a run that ended before two checkpoints (a mutant) fails these instead of crashing the probe
        check("C15 touching a checkpoint breaks the chain at the next one", False, "checkpoint_001.json missing")
        check("C16 and restoring it mends the chain", False, "checkpoint_001.json missing")
        check("C17 a missing checkpoint breaks the chain", False, "checkpoint_002.json missing")

    check("C18 the lease was acquired once, with the harness's pid, and released once", r.env.lease.acquired == 1 and r.env.lease.released == 1 and r.env.lease.owner is None)
    check("C19 the stack was started and stopped", r.env.stack.stopped == 1)

    r = drive("c20", shakedown=True)
    f = r.final
    check("C20 a shakedown runs the plan's shakedown terms (300 s, 60 s checkpoints)", f["duration_target_s"] == 300 and [c["window"]["end_s"] for c in r.checkpoints()][:5] == [60, 120, 180, 240, 300])
    check("C21 its verdict and every receipt say SHAKEDOWN, and none of it counts", f["verdict"] == "SHAKEDOWN_PASS" and f["counts_as_soak"] is False and all(c["shakedown"] and not c["counts_as_soak"] for c in r.checkpoints()))
    check("C22 a shakedown needs jobs overall, not a sample of every workload", f["per_workload"]["alpha"]["min_required"] == 0 and f["verdict"] == "SHAKEDOWN_PASS")
    r = drive("c23", shakedown=True, seconds={"alpha": 150.0, "beta": 150.0})
    check("C23 a shakedown that finishes fewer jobs than the plan asks is INCOMPLETE, not green", r.final["verdict"] == "SHAKEDOWN_INCOMPLETE", r.final["verdict"])

    r = drive("c24", base_plan(), allow_proposed=True)
    check("C24 --allow-proposed runs the proposed rows but does not count as the soak", r.final["counts_as_soak"] is False and "gamma" in {j["workload"] for j in r.jobs()})
    r = drive("c24b", frozen_plan(), allow_proposed=True)
    check("C24b --allow-proposed on a fully frozen plan still does not count as the soak (the flag is what the receipt judges)",
          r.final["counts_as_soak"] is False and r.final["verdict"] == "PASS", f"{r.final['verdict']} counts={r.final['counts_as_soak']}")

    seen_at_job4 = []

    def watch_checkpoints(k, wid):
        if k == 4:
            seen_at_job4.append((SCRATCH / "c38" / "checkpoint_000.json").is_file())
        return {}

    r = drive("c38", script=watch_checkpoints, seconds={"alpha": 30.0, "beta": 30.0, "gamma": 30.0})
    check("C38 a job that ends exactly on a checkpoint boundary (120 s) has its checkpoint written before the next job starts",
          seen_at_job4 == [True], str(seen_at_job4))

    # resume: stop after some jobs by raising KeyboardInterrupt in the runner, then continue in the same directory
    class Interrupt(Exception):
        pass

    def interrupt_at(n):
        def script(k, wid):
            if k == n:
                raise KeyboardInterrupt()
            return {}
        return script

    r1 = drive("c25", script=interrupt_at(6))
    check("C25 an interrupt ends the run INCOMPLETE and writes its receipts", r1.final["verdict"] == "INCOMPLETE" and (r1.dir / "state.json").is_file(), r1.final["verdict"])
    check("C26 and the lease is released and the stack stopped on that path", r1.env.lease.released == 1 and r1.env.stack.stopped == 1)
    done = len(r1.jobs())
    r2 = drive("c25", resume=r1.dir, out_dir=r1.dir)
    jobs2 = r2.jobs()
    mix = soak.active_mix(frozen_plan())
    check("C27 a resume continues at the next job and finishes the duration", r2.final["verdict"] == "PASS" and jobs2[done]["n"] == done, f"{r2.final['verdict']} {done}")
    check("C28 the resumed run follows the same schedule from where it stopped", [j["workload"] for j in jobs2] == [soak.workload_at(20261031, mix, i) for i in range(len(jobs2))])
    check("C29 the resumed run's chain still verifies end to end", soak.verify_chain(r2.dir) == [], str(soak.verify_chain(r2.dir)))
    check("C30 active time carries over: the resumed run does not start its clock again", 600 <= r2.final["active_s"] < 700, str(r2.final["active_s"]))
    check("C30b the resumed run's active time is the sum of both runs' jobs, not a fresh 600 s run on top of them",
          abs(sum(j["wall_s"] for j in jobs2) - r2.final["active_s"]) < 40, f"walls {sum(j['wall_s'] for j in jobs2):.0f} vs active {r2.final['active_s']}")

    def finding_then_interrupt(k, wid):
        if k == 6:
            raise KeyboardInterrupt()
        return {"staging_removed": False} if k == 1 else {}

    r5 = drive("c39", script=finding_then_interrupt)
    r6 = drive("c39", resume=r5.dir, out_dir=r5.dir)
    check("C39 a finding from before an interruption is still on the resumed run's final receipt (findings carry over)",
          any(f["kind"] == "staging_not_released" for f in r6.final["findings"]), str([f["kind"] for f in r6.final["findings"]]))

    other = frozen_plan()
    other["workloads"][0]["request"]["seed"] = 99
    r3 = drive("c25", other, resume=r1.dir, out_dir=r1.dir)
    check("C31 a resume on a changed plan is refused and runs no job", r3.final["verdict"] == "PREFLIGHT_FAILED" and r3.env.runner.calls == [] and any("plan_changed" in c["detail"] for c in r3.final["preflight"]))
    r4 = drive("c32", resume=fresh_dir("c32_empty"), out_dir=fresh_dir("c32_empty"))
    check("C32 a resume without a state file is refused", r4.final["verdict"] == "PREFLIGHT_FAILED" and r4.env.runner.calls == [])

    def raises(k, wid):
        if k == 3:
            raise RuntimeError("boom")
        return {}

    r = drive("c33", script=raises)
    check("C33 a defect in the harness's own call ends on harness_error, with receipts, and the lease is released",
          r.final["verdict"] == "ABORTED" and cond(r) == "harness_error" and r.env.lease.released == 1 and r.env.stack.stopped == 1, str(r.final["abort"]))

    r = drive("c34", setup=lambda c, h, l, s, rn: setattr(s, "start_ok", False))
    check("C34 a stack that fails to start ends on stack_start_failed with the lease released and no job run",
          cond(r) == "stack_start_failed" and r.env.runner.calls == [] and r.env.lease.released == 1)

    # Z-292: a stack that starts but whose gateway never connects its core must abort before job 1 - the state
    # DeepSeek's 13:04 finding was in (core_ready advertising four families, native_core.connected false).
    r = drive("c34b", setup=lambda c, h, l, s, rn: setattr(s, "connected_ok", False))
    check("C34b a stack that starts but never connects its core ends on core_not_connected with no job run",
          cond(r) == "core_not_connected" and r.env.runner.calls == [] and r.env.lease.released == 1, str(r.final["abort"]))
    check("C34b the pre-job gate names the connected core check in the record",
          any("connected" in str(c.get("name", "")) and c.get("ok") is False for c in (r.final.get("preflight") or [])),
          str([(c.get("name"), c.get("ok")) for c in (r.final.get("preflight") or [])])[-200:])

    # R4 (msg-122): the door's probe must exercise the REAL method over the payload its producer writes, not a
    # hand-typed fake. engine_bridge builds native_core as {"connected": capabilities is not None, ...}; the cases
    # below are that shape (plus the wrong shapes that must read as not connected), run through LiveStack.handshake_ok
    # itself - the ruler that would have caught "bool(native_core) is true whenever the worker reports".
    class _PayloadStack(soak.LiveStack):
        payload = None

        def health(self):
            return self.payload

    ruler = _PayloadStack(ROOT, sys.executable, "http://127.0.0.1:31100", None, None, False, SCRATCH / "r4")
    cases = [({"native_core": {"connected": True}}, True, "connected true -> true"),
             ({"native_core": {"connected": False}}, False, "connected false -> false"),
             ({"native_core": {}}, False, "the pre-Z-100 dict with no connected key -> false"),
             ({"native_core": True}, False, "a bare truthy value is not the field -> false"),
             ({"status": "ok"}, False, "missing native_core -> false")]
    results, r4_ok = [], True
    for payload, want, why in cases:
        ruler.payload = payload
        got = ruler.handshake_ok()
        r4_ok = r4_ok and got is want
        results.append(f"{why}: {got}")
    check("R4 the real handshake_ok reads native_core.connected over the producer's payload shape", r4_ok, "; ".join(results))
    producer_src = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8", errors="replace")
    soak_src = (ROOT / "tools" / "ops" / "soak.py").read_text(encoding="utf-8", errors="replace")
    has_producer = '"native_core": {"connected":' in producer_src
    has_reader = 'core.get("connected") is True' in soak_src
    check("R4 the field soak reads is the field engine_bridge writes, so the names cannot drift silently",
          has_producer and has_reader, f"producer shape {has_producer}, soak field read {has_reader}")

    r = drive("c35", script=lambda k, w: {"spill": 0.5} if k == 2 else {})
    check("C35 an abort leaves its checkpoint (partial) and a final receipt naming the condition",
          cond(r) == "spill" and r.checkpoints() and r.checkpoints()[-1]["partial"] is True and soak.verify_chain(r.dir) == [])
    check("C36 an aborted run is verdict ABORTED, never PASS", r.final["verdict"] == "ABORTED")

    # the lease: never release someone else's
    r = drive("c37", setup=lambda c, h, l, s, rn: setattr(l, "steal_at_gate", 3))
    check("C37 a lease taken by another agent ends the run on lease_lost and is NOT released by the harness",
          cond(r) == "lease_lost" and r.env.lease.released == 0 and r.env.lease.owner and r.env.lease.owner["agent"] == "cursor", str(r.final["abort"]))


# =============================================================================================================== D: the abort conditions

def cond(run: Run) -> str | None:
    return (run.final["abort"] or {}).get("condition")


def group_d() -> None:
    print("\n== D  the abort conditions, each at its edge")
    r = drive("d1", script=lambda k, w: {"spill": 0.0})
    check("D1 a spill of exactly 0.0 does not abort", cond(r) is None, str(r.final["abort"]))
    r = drive("d2", script=lambda k, w: {"spill": 0.01} if k == 4 else {})
    check("D2 a spill of 0.01 MB aborts on the job that read it", cond(r) == "spill" and len(r.jobs()) == 5, f"{cond(r)} {len(r.jobs())}")
    r = drive("d3", script=lambda k, w: {"spill": 3.0, "verdict": "PASS"} if k == 1 else {})
    check("D3 a PASS receipt that carries a spill still aborts (the harness judges the number, not the verdict)", cond(r) == "spill")
    r = drive("d4", script=lambda k, w: {"spill": 1.0, "verdict": "FAIL"} if k == 1 else {})
    check("D4 a failed job that carries a spill aborts on spill, not on the failure", cond(r) == "spill")
    r = drive("d5", script=lambda k, w: {"spill": None} if k == 2 else {})
    check("D5 a receipt with no spill reading is not a spill: no abort on spill (it is a failed job, see D49)", cond(r) is None)

    r = drive("d6", script=lambda k, w: {"finite": False} if k == 3 else {})
    check("D6 a latent whose receipt says finite=false aborts", cond(r) == "nonfinite_latent")
    d7 = fresh_dir("d7_files")
    cases = {"d7a": ("F32", struct.pack("<2f", 1.0, float("nan")), True), "d7b": ("F32", struct.pack("<2f", float("inf"), 1.0), True),
             "d7c": ("F32", struct.pack("<2f", 1.0, -2.0), False), "d7d": ("BF16", struct.pack("<2H", 0x3F80, 0x7F80), True), "d7e": ("BF16", struct.pack("<2H", 0x7FC0, 0x3F80), True),
             "d7f": ("BF16", struct.pack("<2H", 0x3F80, 0xFF80), True), "d7g": ("BF16", struct.pack("<2H", 0x3F80, 0x4000), False), "d7h": ("F16", struct.pack("<2H", 0x3C00, 0x7C00), True),
             "d7i": ("F16", struct.pack("<2H", 0x3C00, 0x7E00), True), "d7j": ("F16", struct.pack("<2H", 0x3C00, 0x4000), False)}
    verdicts = {}
    for name, (dtype, raw, want) in cases.items():
        path = d7 / f"{name}.safetensors"
        write_safetensors(path, {"x": (dtype, raw)})
        verdicts[name] = (soak.scan_safetensors_nonfinite(path), want)
    check("D7 the file scan finds Inf and NaN in float32, bfloat16 and float16 and passes finite data", all(got is want for got, want in verdicts.values()),
          str({k: v for k, v in verdicts.items() if v[0] is not v[1]}))
    bad_file = d7 / "garbage.safetensors"
    bad_file.write_bytes(b"not a safetensors file at all")
    check("D8 a file that cannot be read is 'unverified', never 'finite'", soak.scan_safetensors_nonfinite(bad_file) is None and soak.scan_safetensors_nonfinite(d7 / "missing.safetensors") is None)
    write_safetensors(d7 / "ints.safetensors", {"i": ("I32", struct.pack("<2i", 1, 2)), "x": ("F32", struct.pack("<f", 1.0))})
    check("D9 integer tensors are skipped, not misread as floats", soak.scan_safetensors_nonfinite(d7 / "ints.safetensors") is False)
    write_safetensors(d7 / "second.safetensors", {"a": ("F32", struct.pack("<f", 1.0)), "b": ("F32", struct.pack("<f", float("nan")))})
    check("D10 every tensor in the file is scanned, not just the first", soak.scan_safetensors_nonfinite(d7 / "second.safetensors") is True)

    def by_file(k, w):
        return {"latents": {"stage1": {"file": str(d7 / "d7a.safetensors"), "sha256": "ab"}}} if k == 2 else {}

    r = drive("d11", script=by_file)
    check("D11 a latent with no flag is scanned from its file and aborts on a NaN", cond(r) == "nonfinite_latent", str(r.final["abort"]))

    def clean_file(k, w):
        return {"latents": {"stage1": {"file": str(d7 / "d7c.safetensors"), "sha256": "ab"}}}

    r = drive("d12", script=clean_file)
    check("D12 a finite file does not abort, and the verified count is recorded", cond(r) is None and r.jobs()[0]["latents_verified"] == 1)

    def by_source(k, w):
        return {"latents": {"video": {"source": str(d7 / "d7a.safetensors"), "sha256": "ab"}}} if k == 2 else {}

    r = drive("d11s", script=by_source)
    check("D11s a latent named by 'source' instead of 'file' is scanned the same way (the H3 receipts use that key)", cond(r) == "nonfinite_latent", str(r.final["abort"]))

    def rel_file(k, w):
        if k == 2:
            write_safetensors(SCRATCH / "d11r" / "lat_nan.safetensors", {"x": ("F32", struct.pack("<2f", 1.0, float("nan")))})
            return {"latents": {"stage1": {"file": "lat_nan.safetensors", "sha256": "ab"}}}
        return {}

    r = drive("d11r", script=rel_file)
    check("D11r a latent path relative to the repository root is resolved against it, not against the process cwd", cond(r) == "nonfinite_latent", str(r.final["abort"]))

    def missing_file(k, w):
        return {"latents": {"stage1": {"file": str(d7 / "gone.safetensors"), "sha256": "ab"}}}

    r = drive("d13", script=missing_file)
    check("D13 a latent whose file is gone is counted unverified and does not abort", cond(r) is None and r.jobs()[0]["latents_unverified"] == 1 and r.jobs()[0]["latents_verified"] == 0)

    r = drive("d14", script=failing(2))
    check("D14 one failed job does not abort", cond(r) is None and r.final["jobs"]["failed"] == 1, str(r.final["abort"]))
    r = drive("d15", script=failing(2, 3))
    check("D15 two consecutive failed jobs abort on the second", cond(r) == "consecutive_failures" and len(r.jobs()) == 4, f"{cond(r)} {len(r.jobs())}")
    r = drive("d16", script=failing(2, 4))
    check("D16 two failures with a success between them do not abort", cond(r) is None, str(r.final["abort"]))
    r = drive("d17", script=failing(2, 4, 6), seconds={"alpha": 5.0, "beta": 5.0})
    check("D17 a third failure inside the last twenty jobs aborts (failure_window)", cond(r) == "failure_window", str(r.final["abort"]))
    r = drive("d18", script=failing(0, 2, 22), seconds={"alpha": 5.0, "beta": 5.0})
    check("D18 failures more than twenty jobs apart do not add up", cond(r) is None and r.final["jobs"]["failed"] == 3, f"{cond(r)} failed {r.final['jobs']['failed']}")
    r = drive("d19", script=failing(0, 2, 21), seconds={"alpha": 5.0, "beta": 5.0})
    check("D19 the window is exactly twenty jobs: a third failure at distance 21 is outside it", cond(r) is None, str(r.final["abort"]))
    r = drive("d20", script=failing(0, 2, 19), seconds={"alpha": 5.0, "beta": 5.0})
    check("D20 and at distance 19 it is inside", cond(r) == "failure_window", str(r.final["abort"]))
    r = drive("d20b", script=failing(0, 2, 20), seconds={"alpha": 5.0, "beta": 5.0})
    check("D20b at distance 20 the first failure has just left the twenty-job window: no abort", cond(r) is None and r.final["jobs"]["failed"] == 3, f"{cond(r)} failed {r.final['jobs']['failed']}")
    r = drive("d21", script=lambda k, w: soak.RunResult(-1, None, None, [], timed_out=True) if k == 1 else {})
    check("D21 a runner timeout is a failed job (failure runner_timeout), not an abort by itself", cond(r) is None and r.jobs()[1]["failure"] == "runner_timeout")
    r = drive("d22", script=lambda k, w: soak.RunResult(0, None, None, []) if k == 1 else {})
    check("D22 a job with no receipt is a failed job (no_receipt) even when the runner exited 0", r.jobs()[1]["failure"] == "no_receipt" and r.jobs()[1]["ok"] is False)
    r = drive("d23", script=lambda k, w: {"outcome": "job_failed"} if k == 1 else {})
    check("D23 a PASS verdict on an outcome other than job_completed is a failed job", r.jobs()[1]["ok"] is False and r.jobs()[1]["failure"] == "outcome_job_failed")
    r = drive("d23b", script=lambda k, w: soak.RunResult(0, "receipt_x.json", make_receipt(w, k, verdict="FAIL"), []) if k == 1 else {})
    check("D23b a FAIL verdict is a failed job even when the runner exited 0 (the verdict is judged, not only the exit code)", r.jobs()[1]["ok"] is False and r.jobs()[1]["failure"] == "verdict_FAIL")
    r = drive("d23c", script=lambda k, w: soak.RunResult(1, "receipt_x.json", make_receipt(w, k), []) if k == 1 else {})
    check("D23c a non-zero runner exit is a failed job even when its receipt says PASS", r.jobs()[1]["ok"] is False and r.jobs()[1]["failure"] == "runner_exit_1")

    def boundary(after_job: int) -> float:
        """Seconds after the start at which job number `after_job` ends: the next gate looks at the stack at exactly that moment (alpha 30 s, beta 10 s, gamma 25 s)."""
        per = {"alpha": 30.0, "beta": 10.0, "gamma": 25.0}
        plan = frozen_plan()
        mix = soak.active_mix(plan)
        return sum(per[soak.workload_at(plan["seed"], mix, i)] for i in range(after_job + 1))

    def outage(kind, seconds_out, after_job=3):
        """An outage that begins the moment a job ends, so the gate sees it from its first second and the grace is measured against the real length."""
        def setup(clock, host, lease, stack, runner):
            begin = clock.now() + boundary(after_job)
            stack.outages.append((begin, begin + seconds_out, kind))
        return setup

    r = drive("d24", setup=outage("core", 57))
    check("D24 a core that is gone for 57 s and comes back does not abort", cond(r) is None, str(r.final["abort"]))
    r = drive("d25", setup=outage("core", 63))
    check("D25 a core gone for 63 s aborts on core_gone", cond(r) == "core_gone", str(r.final["abort"]))
    r = drive("d26", setup=outage("gateway", 63))
    check("D26 a gateway unhealthy for 63 s aborts on gateway_unhealthy", cond(r) == "gateway_unhealthy", str(r.final["abort"]))
    r = drive("d27", setup=outage("gateway", 50))
    check("D27 a gateway outage under the grace does not abort", cond(r) is None, str(r.final["abort"]))
    r = drive("d28", setup=outage("core", 60))
    check("D28 an outage that ends exactly at the grace (60 s) has recovered by the poll: no abort", cond(r) is None, str(r.final["abort"]))
    r = drive("d29", setup=outage("core", 61))
    check("D29 one second more and it aborts", cond(r) == "core_gone", str(r.final["abort"]))

    def two_outages(clock, host, lease, stack, runner):
        for after_job, kind in ((3, "core"), (9, "core")):
            begin = clock.now() + boundary(after_job)
            stack.outages.append((begin, begin + 50.0, kind))

    r = drive("d30", setup=two_outages)
    check("D30 two separate 50 s outages do not add up (the grace restarts when health returns)", cond(r) is None, str(r.final["abort"]))

    def low_ram(*samples):
        want = list(samples)

        def setup(clock, host, lease, stack, runner):
            host.ram_script = lambda i: 3000.0 if (i in want) else 20000.0
        return setup

    # every sample after the preflight's (number 1) counts: one before each job and one after it
    r = drive("d31", setup=low_ram(2, 3))
    check("D31 two low RAM samples then recovery do not abort", cond(r) is None, str(r.final["abort"]))
    r = drive("d32", setup=low_ram(2, 3, 4))
    check("D32 three consecutive low samples abort on ram_low", cond(r) == "ram_low", str(r.final["abort"]))
    r = drive("d33", setup=low_ram(2, 3, 5, 6))
    check("D33 low, low, ok, low, low is not three consecutive: the count restarts", cond(r) is None, str(r.final["abort"]))

    def disk_to(mb):
        def setup(clock, host, lease, stack, runner):
            host.disk = mb
        return setup

    r = drive("d34", setup=disk_to(20479.0))
    check("D34 disk one MB under the floor at the start is refused by the preflight (no job runs)", r.final["verdict"] == "PREFLIGHT_FAILED" and not r.jobs())
    r = drive("d35", setup=lambda c, h, l, s, rn: setattr(rn, "script", lambda k, w: (setattr(h, "disk", 100.0), {})[1] if k == 2 else {}))
    check("D35 disk that falls under the floor mid-run aborts on disk_low", cond(r) == "disk_low", str(r.final["abort"]))
    r = drive("d36", setup=lambda c, h, l, s, rn: setattr(rn, "script", lambda k, w: (setattr(h, "disk", 20480.0), {})[1] if k == 2 else {}))
    check("D36 disk exactly at the floor mid-run does not abort", cond(r) is None, str(r.final["abort"]))

    r = drive("d37", setup=lambda c, h, l, s, rn: setattr(l, "steal_at_gate", 4))
    check("D37 the lease lost mid-run aborts on lease_lost", cond(r) == "lease_lost")

    changed = frozen_plan()
    source = PlanSource(changed)

    def mutate_plan(k, w):
        if k == 2:
            source.plan = copy.deepcopy(changed)
            source.plan["workloads"][0]["request"]["seed"] = 11
        return {}

    r = drive("d38", changed, script=mutate_plan, plan_source=source)
    check("D38 the plan file changing under the run aborts on plan_changed", cond(r) == "plan_changed", str(r.final["abort"]))

    class Unreadable:
        def __init__(self):
            self.n = 0

        def load(self):
            self.n += 1
            if self.n > 3:
                raise OSError("the plan file is gone")
            return frozen_plan()

    r = drive("d39", plan_source=Unreadable())
    check("D39 a plan file that cannot be read aborts on plan_changed rather than running on", cond(r) == "plan_changed")

    # precedence: spill outranks a failure on the same job
    r = drive("d40", script=lambda k, w: {"verdict": "FAIL", "spill": 0.3} if k == 3 else {})
    check("D40 when one job trips two conditions the abort names spill", cond(r) == "spill")

    # which job stops the run: the one that tripped it is the last one
    r = drive("d41", script=lambda k, w: {"finite": False} if k == 5 else {})
    check("D41 an abort is immediate: no job runs after the one that tripped it", len(r.jobs()) == 6 and r.env.runner.n == 6)
    check("D42 every abort path writes the abort's name and detail on the final receipt", all(
        isinstance(x.final["abort"], dict) and x.final["abort"].get("detail") for x in (drive("d42a", script=lambda k, w: {"spill": 1.0}), drive("d42b", script=failing(0, 1)))))

    # a job the gateway still holds when the next one is due: the gate waits the grace, then names it
    def busy_window(seconds_busy, after_job=3):
        def setup(clock, host, lease, stack, runner):
            begin = clock.now() + boundary(after_job)
            stack.busy_script = lambda: "job-left-running" if begin <= clock.now() < begin + seconds_busy else None
        return setup

    r = drive("d43", setup=busy_window(63))
    check("D43 a job still active 63 s after the previous one ended aborts on job_stuck", cond(r) == "job_stuck", str(r.final["abort"]))
    r = drive("d44", setup=busy_window(57))
    check("D44 one that clears inside the grace does not abort", cond(r) is None, str(r.final["abort"]))
    r = drive("d45", setup=busy_window(60))
    check("D45 one that clears exactly at the grace has cleared by the poll: no abort", cond(r) is None, str(r.final["abort"]))
    r = drive("d46", setup=busy_window(61))
    check("D46 one second more and it aborts", cond(r) == "job_stuck", str(r.final["abort"]))
    check("D46b the abort names the job that was left running", "job-left-running" in (r.final["abort"] or {}).get("detail", ""))

    # a runner timeout kills the client, not the job: the gateway is asked to unwind it
    r = drive("d47", script=lambda k, w: soak.RunResult(-1, None, None, [], timed_out=True) if k == 1 else {})
    check("D47 a runner timeout asks the gateway to cancel what the killed client left running, once", r.env.stack.cancels == 1, str(r.env.stack.cancels))
    r = drive("d48", script=failing(2))
    check("D48 a failure that is not a timeout cancels nothing", r.env.stack.cancels == 0)

    # a pass that does not say what the card spilled proves nothing about the 0.0 MB rule
    r = drive("d49", script=lambda k, w: {"spill": None} if k == 2 else {})
    check("D49 a PASS receipt without a numeric spill is a failed job (spill_unmeasured), not a pass", r.jobs()[2]["ok"] is False and r.jobs()[2]["failure"] == "spill_unmeasured" and r.jobs()[2]["spill_mb"] is None)
    r = drive("d50", script=lambda k, w: {"spill": None})
    check("D50 and two of them in a row abort on consecutive_failures like any other failure", cond(r) == "consecutive_failures", str(r.final["abort"]))
    r = drive("d50b", script=lambda k, w: {"spill": "0.0"} if k == 1 else {})
    check("D50b a spill written as text is not a number either", r.jobs()[1]["failure"] == "spill_unmeasured")
    r = drive("d50c", script=lambda k, w: {"spill": 0} if k == 1 else {})
    check("D50c an integer 0 is a spill reading like 0.0", r.jobs()[1]["ok"] is True and cond(r) is None)

    # the lease is the process's, not the agent name's
    r = drive("d51", setup=lambda c, h, l, s, rn: setattr(l, "steal_pid_at_gate", 4))
    check("D51 the same agent name under another pid is not this run's lease: lease_lost, and not released", cond(r) == "lease_lost" and r.env.lease.released == 0, str(r.final["abort"]))
    r = drive("d51c", setup=lambda c, h, l, s, rn: setattr(l, "steal_agent_at_gate", 4))
    check("D51c another agent holding the lease under this pid's number is still not this run's lease: lease_lost, and not released on the pid alone",
          cond(r) == "lease_lost" and r.env.lease.released == 0 and r.env.lease.owner and r.env.lease.owner["agent"] == "cursor", str(r.final["abort"]))

    r = drive("d51b", setup=lambda c, h, l, s, rn: setattr(l, "vanish_at_gate", 4))
    check("D51b a lock file that vanishes mid-run is lease_lost too, and nothing is released that is gone", cond(r) == "lease_lost" and r.env.lease.released == 0, str(r.final["abort"]))

    # the sample right after a job counts toward the run of low RAM readings
    r = drive("d52", setup=low_ram(3, 4, 5))
    check("D52 low samples after a job, before the next, and after that one abort right there (two jobs, no third)", cond(r) == "ram_low" and len(r.jobs()) == 2, f"{cond(r)} {len(r.jobs())}")

    r = drive("d55", setup=outage("degraded", 63))
    check("D55 a gateway that reports degraded for 63 s aborts on gateway_unhealthy", cond(r) == "gateway_unhealthy", str(r.final["abort"]))
    r = drive("d56", setup=outage("degraded", 57))
    check("D56 and one that recovers inside the grace does not", cond(r) is None, str(r.final["abort"]))
    r = drive("d57", setup=lambda c, h, l, s, rn: setattr(h, "ram", 4096.0))
    check("D57 free RAM exactly at the floor (4096 MB) on every sample is not low, at the preflight or in the run", cond(r) is None and r.final["verdict"] == "PASS", f"{r.final['verdict']} {cond(r)}")
    r = drive("d57b", setup=disk_to(20480.0))
    check("D57b free disk exactly at the floor (20480 MB) is enough, at the preflight and in the run", cond(r) is None and r.final["verdict"] == "PASS", f"{r.final['verdict']} {cond(r)}")

    # a finite extreme is not a non-finite value: the scan must not abort an eight-hour run on a large legitimate latent
    d53 = fresh_dir("d53_files")
    extremes = {"f32": ("F32", struct.pack("<4f", 3.4028234663852886e38, -3.4028234663852886e38, 0.0, -0.0)), "f16": ("F16", struct.pack("<4H", 0x7BFF, 0xFBFF, 0x0001, 0x8000)),
                "bf16": ("BF16", struct.pack("<4H", 0x7F7F, 0xFF7F, 0x0001, 0x8000))}
    got = {}
    for name, (dtype, raw) in extremes.items():
        write_safetensors(d53 / f"{name}.safetensors", {"x": (dtype, raw)})
        got[name] = soak.scan_safetensors_nonfinite(d53 / f"{name}.safetensors")
    check("D53 the largest finite values, zeros and the smallest subnormals of float32, float16 and bfloat16 are finite", all(v is False for v in got.values()), str(got))
    write_safetensors(d53 / "f64.safetensors", {"x": ("F64", struct.pack("<2d", 1.0, float("inf")))})
    check("D54 float64 is scanned too", soak.scan_safetensors_nonfinite(d53 / "f64.safetensors") is True)


# =============================================================================================================== E: findings that do not abort

def group_e() -> None:
    print("\n== E  findings that do not abort, and what they do to the verdict")
    def drift_script(pct):
        def script(k, wid):
            return {"denoise": 10000.0 * (1.0 + pct / 100.0) if k >= 12 else 10000.0}
        return script

    # alpha runs 30 s, beta 10 s; a 120 s window holds about 5 alpha jobs: min_samples 3 is met in each window
    r = drive("e1", script=drift_script(25.0), seconds={"alpha": 15.0, "beta": 5.0})
    check("E1 a 25 % denoise slowdown after the first window is flagged as step_time_drift", "step_time_drift" in r.kinds(), str(r.kinds()))
    check("E2 a drift is a finding, not an abort: the run completes as PASS_WITH_FINDINGS", r.final["verdict"] == "PASS_WITH_FINDINGS" and r.final["abort"] is None, r.final["verdict"])
    r = drive("e3", script=drift_script(8.0), seconds={"alpha": 15.0, "beta": 5.0})
    check("E3 an 8 % slowdown is inside the 10 % band: no finding, verdict PASS", "step_time_drift" not in r.kinds() and r.final["verdict"] == "PASS", str(r.kinds()))
    r = drive("e4", script=drift_script(-25.0), seconds={"alpha": 15.0, "beta": 5.0})
    check("E4 a 25 % speed-up is flagged too (a different path ran)", "step_time_drift" in r.kinds())
    r = drive("e5", script=drift_script(10.0), seconds={"alpha": 15.0, "beta": 5.0})
    check("E5 exactly 10 % is not above the band", "step_time_drift" not in r.kinds(), str(r.kinds()))
    r = drive("e6", script=drift_script(25.0), seconds={"alpha": 60.0, "beta": 30.0})
    check("E6 a window with fewer than min_samples jobs of a workload is not judged", "step_time_drift" not in r.kinds(), str(r.kinds()))
    r = drive("e7", script=drift_script(25.0), seconds={"alpha": 15.0, "beta": 5.0})
    check("E7 a drift finding names its workload and window", all(("workload" in f and "window" in f) for f in r.final["findings"] if f["kind"] == "step_time_drift"))
    check("E8 the checkpoint of the window carries the drift percentage it judged", any(w.get("drift_pct_vs_first") for c in r.checkpoints() for w in c["per_workload"].values()))

    def digest_script(k, wid):
        return {"sig": "other" if (wid == "alpha" and k == 9) else f"{wid}-latent"}

    r = drive("e9", script=digest_script)
    check("E9 a repeat whose latent digests differ from the first run is a finding (latent_digest_changed)", "latent_digest_changed" in r.kinds() and r.final["abort"] is None, str(r.kinds()))
    r = drive("e10", script=lambda k, w: {"sig": f"{w}-{k}"})
    check("E10 a workload that does not claim identical repeats is never flagged for it", all(f["workload"] != "beta" for f in r.final["findings"] if f["kind"] == "latent_digest_changed"))
    r = drive("e11")
    check("E11 identical repeats give no finding and a PASS", "latent_digest_changed" not in r.kinds() and r.final["verdict"] == "PASS")
    pinned = frozen_plan()
    pinned["workloads"][0]["latent_reference"] = [["video", hashlib.sha256(b"something-else").hexdigest()]]
    r = drive("e12", pinned)
    check("E12 a latent_reference pinned in the plan is held to from the first job", "latent_digest_changed" in r.kinds())

    r = drive("e13", script=lambda k, w: {"staging_removed": False} if k == 1 else {})
    check("E13 a job whose staging was not released is a finding (staging_not_released)", "staging_not_released" in r.kinds())
    r = drive("e14", setup=lambda c, h, l, s, rn: setattr(h, "staging", 2))
    check("E14 staging directories left between jobs at a checkpoint are a finding (staging_left)", "staging_left" in r.kinds())

    def idle_growth(clock, host, lease, stack, runner):
        start = clock.now()
        stack.idle_script = lambda: 3000.0 + (0.0 if clock.now() < start + 150.0 else 900.0)         # the card holds 900 MB more once the run is 150 s old

    r = drive("e15", setup=idle_growth, seconds={"alpha": 15.0, "beta": 5.0})
    check("E15 idle dedicated VRAM that grew past the allowance after a workload is a finding (idle_vram_growth)", "idle_vram_growth" in r.kinds(), str(r.kinds()))
    r = drive("e16", setup=lambda c, h, l, s, rn: setattr(s, "idle_mb", 3000.0))
    check("E16 flat idle VRAM is no finding", "idle_vram_growth" not in r.kinds())

    def idle_growth_by(delta):
        def setup(clock, host, lease, stack, runner):
            start = clock.now()
            stack.idle_script = lambda: 3000.0 + (0.0 if clock.now() < start + 150.0 else delta)
        return setup

    r = drive("e16b", setup=idle_growth_by(512.0), seconds={"alpha": 15.0, "beta": 5.0})
    check("E16b growth of exactly the allowance (512 MB) is not above it", "idle_vram_growth" not in r.kinds(), str(r.kinds()))
    r = drive("e16c", setup=idle_growth_by(513.0), seconds={"alpha": 15.0, "beta": 5.0})
    check("E16c one MB more is a finding", "idle_vram_growth" in r.kinds(), str(r.kinds()))

    # latents the harness could not check are said so, and a verified or absent latent is not
    r = drive("e20", script=lambda k, w: {"latents": {"stage1": {"file": "no/such/file.safetensors", "sha256": "ab"}}} if k == 3 else {})
    check("E20 a latent that could not be checked for Inf/NaN is a finding (latent_unverified) and the run is not a plain PASS",
          "latent_unverified" in r.kinds() and r.final["verdict"] == "PASS_WITH_FINDINGS", str(r.kinds()))
    r = drive("e21")
    check("E21 latents carrying their own finite flag are verified: no finding", "latent_unverified" not in r.kinds() and r.jobs()[0]["latents_verified"] == 1)
    r = drive("e22", script=lambda k, w: {"latents": {}})
    check("E22 a receipt with no latents at all (an image job) has nothing to verify and no finding", "latent_unverified" not in r.kinds() and r.final["verdict"] == "PASS", str(r.kinds()))
    r = drive("e23", script=lambda k, w: {"latents": {"stage1": {"file": "no/such/file.safetensors", "sha256": "ab"}}, "verdict": "FAIL"} if k == 3 else {})
    check("E23 a failed job's unverifiable latents are not reported as one more finding (the failure is the finding)", "latent_unverified" not in r.kinds(), str(r.kinds()))

    # the pass threshold is a count of passes per workload: exactly that many is enough, one fewer is not
    base_run = drive("e24")
    least = min(v["ok"] for v in base_run.final["per_workload"].values())
    at = frozen_plan()
    at["pass"]["min_runs_per_workload"] = least
    r = drive("e24b", at)
    check("E24 a workload with exactly the required number of passes is enough", r.final["verdict"] == "PASS", f"{r.final['verdict']} least={least}")
    over = frozen_plan()
    over["pass"]["min_runs_per_workload"] = least + 1
    r = drive("e24c", over)
    check("E24b one pass short of the requirement is INCOMPLETE", r.final["verdict"] == "INCOMPLETE", r.final["verdict"])

    # first window [0,120) holds the jobs finishing at 40 and 80 (the one at exactly 120 opens the next window): 2 < min_samples there, 3 in the next
    solo = frozen_plan()
    for w in solo["workloads"]:
        if w["id"] != "alpha":
            w["state"] = "dropped"
            w["dropped_by"] = "Z-1"
    r = drive("e25", solo, script=lambda k, w: {"denoise": 10000.0 if k < 3 else 12500.0}, seconds={"alpha": 40.0})
    check("E25 a later window with enough samples is not judged against a first window that has too few (both windows need min_samples)",
          "step_time_drift" not in r.kinds(), str(r.kinds()))

    # the denoise figure names what it measures (Z-247's lesson: on a worker route step_progress is also
    # the text encoder's layers and the VAE's tiles, and the span runs from the first of those to the last)
    tl = [{"event": "step_progress", "status": "loading", "phase": "Encoding Text Prompt", "first_s": 1.0, "last_s": 3.0, "n": 7},
          {"event": "step_progress", "status": "denoising", "phase": "Denoising", "first_s": 10.0, "last_s": 26.0, "n": 4},
          {"event": "step_progress", "status": "decoding_vae", "phase": "VAE Decoding", "first_s": 30.0, "last_s": 33.0, "n": 3}]
    raw14 = list(range(100, 114))
    rec_tl = {"timeline": tl, "timing": {"raw_step_times_ms": raw14, "denoise_span_s": 32.0, "end_to_end_s": 40.0}}
    val, src = soak.denoise_measurement(rec_tl)
    check("E26a a worker receipt's denoise figure is the denoising steps only, summed from the raw times",
          val == float(sum(raw14[7:11])) and src == "timeline_denoising_steps", f"{val} {src}")
    two_pass = {"timeline": [dict(tl[1], n=2, first_s=10.0), dict(tl[1], n=2, first_s=20.0, phase="Denoising 2/2")],
                "timing": {"raw_step_times_ms": [10, 20, 30, 40], "denoise_span_s": 9.0}}
    val, src = soak.denoise_measurement(two_pass)
    check("E26b two denoising groups (a two-pass model) are summed, not just the first", val == 100.0 and src == "timeline_denoising_steps", f"{val} {src}")
    val, src = soak.denoise_measurement({"result": {"timing": {"denoise_ms": 4200.0}}, **rec_tl})
    check("E26c the result's own denoise_ms wins over the timeline", val == 4200.0 and src == "result_denoise_ms", f"{val} {src}")
    short_raw = {"timeline": tl, "timing": {"raw_step_times_ms": [1, 2, 3], "denoise_span_s": 32.0, "end_to_end_s": 40.0}}
    val, src = soak.denoise_measurement(short_raw)
    check("E26d raw times that do not cover every event fall back to the span, named as the span",
          val == 32000.0 and src == "span_first_event_to_last", f"{val} {src}")
    val, src = soak.denoise_measurement({"timing": {"end_to_end_s": 40.0}})
    check("E26e a receipt with neither result timing nor timeline reads end to end, named",
          val == 40000.0 and src == "end_to_end", f"{val} {src}")
    val, src = soak.denoise_measurement({})
    check("E26f a receipt with no timing at all is unmeasured, not zero", val is None and src == "unmeasured", f"{val} {src}")
    secs = {"timeline": tl, "timing": {"step_times_s": [0.1] * 14, "denoise_span_s": 32.0}}
    val, src = soak.denoise_measurement(secs)
    check("E26g without raw times the smoothed series is sliced the same way (seconds to milliseconds)",
          val == 400.0 and src == "timeline_denoising_steps", f"{val} {src}")
    mixed = (drive("e26h").soak, None)
    jobs = [{"workload": "alpha", "ok": True, "finish_s": 1.0, "denoise_ms": 100.0, "denoise_source": "timeline_denoising_steps", "idle_dedicated_mb": None},
            {"workload": "alpha", "ok": True, "finish_s": 2.0, "denoise_ms": 99999.0, "denoise_source": "end_to_end", "idle_dedicated_mb": None},
            {"workload": "alpha", "ok": True, "finish_s": 3.0, "denoise_ms": 110.0, "denoise_source": "timeline_denoising_steps", "idle_dedicated_mb": None}]
    per = mixed[0]._per_workload(jobs)["alpha"]
    check("E26h a window's series is one measurement: the first source sets it and other-source jobs wait outside",
          per["median_denoise_ms"] == 105.0 and per["denoise_samples"] == 2 and per["denoise_source"] == "timeline_denoising_steps", str(per))
    s = mixed[0]
    win = {"alpha": {"median_denoise_ms": 200.0, "denoise_samples": 1, "median_idle_dedicated_mb": None}}
    fst = {"alpha": {"median_denoise_ms": 100.0, "denoise_samples": 3, "median_idle_dedicated_mb": None}}
    found = s._drift(win, fst, 1, {"alpha": 9}, {"alpha": 9})
    check("E26i drift's min_samples counts measured jobs of the series, not ok jobs (1 sample never judges)",
          found == [] and "drift_pct_vs_first" not in win["alpha"], str(found))
    win2 = {"alpha": {"median_denoise_ms": 200.0, "denoise_samples": 3, "median_idle_dedicated_mb": None}}
    found = s._drift(win2, fst, 1, {"alpha": 9}, {"alpha": 9})
    check("E26j with enough measured samples the same doubling is flagged",
          [f["kind"] for f in found] == ["step_time_drift"], str(found))
    both = {"result": {"timing": {"denoise_ms": 4200.0}}, **rec_tl}
    val, src = soak.denoise_measurement(both)
    check("E26k where both exist the record's figure is the phase total and the window is kept beside it",
          (val, src) == (4200.0, "result_denoise_ms") and soak.timeline_denoise_ms(both) == float(sum(raw14[7:11])),
          f"{val} {src} window={soak.timeline_denoise_ms(both)}")

    # the gateway's own job record (the worker-stamped cancel clock's home, Z-267's instrument) rides
    # every job record; a gateway that cannot answer it leaves a named gap, never an invented record
    r = drive("e27a")
    j0 = r.jobs()[0]
    gj = j0.get("gateway_job") or {}
    check("E27a every job record carries the gateway's own job record (the worker-stamped cancel clock's home)",
          j0.get("gateway_job_source") == "get_jobs_detail" and gj.get("status") == "completed" and gj.get("cancel_latency_ms") == 87.5,
          f"{j0.get('gateway_job_source')} {gj}")
    def detail_down(job_id):
        raise RuntimeError("connection refused")
    r = drive("e27b", setup=lambda c, h, l, s, rn: setattr(s, "job_detail_script", detail_down))
    j0 = r.jobs()[0]
    check("E27b a gateway that cannot answer the job record does not fail the job; the gap is named",
          j0["ok"] is True and j0.get("gateway_job") is None and j0.get("gateway_job_source") == "detail_unavailable",
          f"{j0.get('gateway_job_source')} ok={j0['ok']}")
    r = drive("e27c", setup=lambda c, h, l, s, rn: setattr(s, "job_detail_script", lambda job_id: None))
    check("E27c a detail read that answers nothing is named the same way, never invented",
          r.jobs()[0].get("gateway_job") is None and r.jobs()[0].get("gateway_job_source") == "detail_unavailable",
          f"{r.jobs()[0].get('gateway_job_source')}")
    r = drive("e27d", script=lambda k, w: {"job_id": None} if k == 0 else {})
    check("E27d a receipt that never got a job id carries no_job_id, not a fetched record",
          r.jobs()[0].get("gateway_job") is None and r.jobs()[0].get("gateway_job_source") == "no_job_id",
          f"{r.jobs()[0].get('gateway_job_source')}")

    # msg-092 section 2: a hybrid job has two GPU processes and the record judges both (the stat suite's shape)
    r = drive("e28a", script=lambda k, w: {"core_vram": {"pid": 4242, "samples": 7, "peak_shared_mb": 1252.4, "peak_dedicated_mb": 17500.0}} if w != "beta" else {})
    ja = [j for j in r.jobs() if j["workload"] == "alpha"][0]
    check("E28a a core peak over its contract allowance fails the job with the excess named (1252.4 - 80 - 256 = 916.4)",
          ja["ok"] is False and ja["failure"] == "core_spill" and ja["core_judged_excess_mb"] == 916.4,
          f"{ja['failure']} excess={ja.get('core_judged_excess_mb')}")
    r = drive("e28b", script=lambda k, w: {"core_vram": None})
    check("E28b a hybrid job with no core_vram is refused (an unmeasured process is not zero)",
          r.jobs()[0]["ok"] is False and r.jobs()[0]["failure"] == "core_unmeasured", f"{r.jobs()[0]['failure']}")
    beta_plan = frozen_plan()
    beta_plan["workloads"] = [w for w in beta_plan["workloads"] if w["id"] == "beta"]
    r = drive("e28c", beta_plan, script=lambda k, w: {"core_vram": None})
    check("E28c a worker-served job expects no core and is not refused for its absence",
          r.jobs()[0]["ok"] is True and r.jobs()[0].get("core_judged_excess_mb") is None,
          f"ok={r.jobs()[0]['ok']} failure={r.jobs()[0]['failure']}")
    f28 = drive("e28d").final
    check("E28d the final record names its memory scope: both figures, what they do not cover, the open row",
          "80 MB" in f28["memory_scope"]["judged_core_figure"] and f28["memory_scope"]["open_row"].startswith("Z-268")
          and f28["core_judged_excess_mb_max"] == 0.0 and f28["core_shared_peak_mb_max"] == 60.0,
          f"{f28.get('memory_scope')} max={f28.get('core_judged_excess_mb_max')}")
    r = drive("e28e", script=lambda k, w: {"core_vram": {"pid": 4242, "samples": 7, "peak_shared_mb": 300.0, "peak_dedicated_mb": 15000.0}} if w != "beta" else {})
    ja = [j for j in r.jobs() if j["workload"] == "alpha"][0]
    check("E28e a core peak inside allowance plus floor (300 < 336) records an excess of 0.0 and passes",
          ja["ok"] is True and ja["core_judged_excess_mb"] == 0.0, f"{ja.get('core_judged_excess_mb')}")

    r = drive("e17", script=failing(3))
    check("E17 a failed job under the abort thresholds ends PASS_WITH_FINDINGS, never PASS", r.final["verdict"] == "PASS_WITH_FINDINGS" and r.final["jobs"]["failed"] == 1)
    r = drive("e18", seconds={"alpha": 400.0, "beta": 400.0})
    check("E18 a run that reaches its duration without min_runs of each workload is INCOMPLETE", r.final["verdict"] == "INCOMPLETE", r.final["verdict"])
    check("E19 every finding is also kept in the state file for a resume", json.loads((r.dir / "state.json").read_text(encoding="utf-8"))["findings"] == r.final["findings"])


# =============================================================================================================== F: the live pieces, read not run

def group_f() -> None:
    print("\n== F  the live pieces that can be read without running them")
    plan = json.loads((ROOT / "tools" / "baselines" / "soak_plan.json").read_text(encoding="utf-8"))
    check("F1 the real plan file is well formed", soak.validate_plan(plan) == [], str(soak.validate_plan(plan)))
    check("F2 the real plan carries the approved mix (3, 1, 1, 1, 2, 1)", {w["id"]: w["weight"] for w in plan["workloads"]} ==
          {"ltx25-short": 3, "h3-short": 1, "ltx25-uncensored-short": 1, "h3-fasth3-omni-short": 1, "qwen21-turbo-1024": 2, "wan22": 1})
    check("F3 the real plan asks for eight hours in hour-long checkpoints and the shakedown's 600 s / 120 s",
          plan["duration_s"] == 28800 and plan["checkpoint_s"] == 3600 and plan["shakedown"]["duration_s"] == 600 and plan["shakedown"]["checkpoint_s"] == 120)
    check("F4 the real plan's spill limit is the 0.0 of rule 4", plan["abort"]["max_spill_mb"] == 0.0)
    drift = []
    for w in plan["workloads"]:
        if w.get("baseline") and w["state"] == "frozen":
            path = ROOT / w["baseline"]
            if not path.is_file() or soak.sha256_file(path) != w["baseline_sha256"]:
                drift.append(w["id"])
    check("F5 every frozen workload's baseline is still the file the plan froze against (a baseline update re-pins the plan in the same commit)", not drift, ", ".join(drift))
    cfg = soak.read_config_values(ROOT / "backend" / "app" / "config.py")
    check("F6 config.py's literals are read without importing it: image 1, video 4, shared 0.0", cfg == {"MEMORY_PROFILE_IMAGE_DEFAULT": 1, "MEMORY_PROFILE_VIDEO_DEFAULT": 4, "VRAM_SHARED_LIMIT_MB": 0.0}, str(cfg))
    check("F7 the real plan's production defaults equal config.py's", {"image_profile": cfg.get("MEMORY_PROFILE_IMAGE_DEFAULT"), "video_profile": cfg.get("MEMORY_PROFILE_VIDEO_DEFAULT"),
                                                                    "vram_shared_limit_mb": cfg.get("VRAM_SHARED_LIMIT_MB")} == plan["production_defaults"])
    routes = soak.read_native_routes(ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json")
    check("F8 the route table is read and has a minimum qualification and routes", routes.get("minimum_qualification") in soak.QUALIFICATION_ORDER and len(routes.get("routes", [])) >= 4)
    check("F9 an unreadable route table reads as empty, which refuses every native workload", soak.read_native_routes(ROOT / "Temp" / "nope.json") == {})
    runner = soak.LiveRunner(ROOT, sys.executable, "http://127.0.0.1:31100", {}, SCRATCH)
    argv = runner.argv(plan["workloads"][0], "soak-probe-0000-ltx25-short")
    flat = " ".join(argv)
    check("F10 the runner's command line carries the model, prompt, size, steps, seed, engine and audio expectations of the workload",
          all(x in argv for x in ("--model", "--prompt", "--resolution", "--steps", "--seed", "--expect-engine", "--expect-audio", "--tag")) and "640x384" in flat and "--frames" in argv)
    preset = runner.argv(plan["workloads"][5], "t")
    check("F11 a workload with a preset passes --preset", "--preset" in preset and preset[preset.index("--preset") + 1] == "fast")
    check("F12 a workload without one does not", "--preset" not in argv)
    image = runner.argv(plan["workloads"][4], "t")
    check("F13 the image workload asks for one frame and no engine expectation", image[image.index("--frames") + 1] == "1" and "--expect-engine" not in image and "--expect-audio" not in image)
    check("F14 the runner knows whether run_generation_test.py has a flag (today --preset is not there, so wan22 cannot enter the mix by accident)",
          runner.supports("--expect-audio") is True and isinstance(runner.supports("--preset"), bool))
    env = soak.LiveStack(ROOT, sys.executable, "http://127.0.0.1:31100", None, "ckpts", False, SCRATCH).child_env()
    check("F15 the children get a clean environment: only the allowed ZETHUS_* variables, the lease marker set, scratch on the repository drive",
          set(k for k in env if k.upper().startswith("ZETHUS_")) <= {"ZETHUS_PYTHON", "ZETHUS_CKPTS_DIR", "ZETHUS_GPU_LEASE_HELD"} and env["ZETHUS_GPU_LEASE_HELD"] == "1"
          and env["TEMP"] == str(ROOT / "Temp") and env["ZETHUS_CKPTS_DIR"] == "ckpts")
    os.environ["ZETHUS_FORCE_ROUTE"] = "mock"
    try:
        leaked = "ZETHUS_FORCE_ROUTE" in soak.LiveStack(ROOT, sys.executable, "http://127.0.0.1:31100", None, None, False, SCRATCH).child_env()
    finally:
        os.environ.pop("ZETHUS_FORCE_ROUTE", None)
    check("F16 a stray ZETHUS_* variable in the harness's own environment is never handed to a child", not leaked)
    os.environ["HIP_VISIBLE_DEVICES"] = "0"
    try:
        env16 = soak.LiveStack(ROOT, sys.executable, "http://127.0.0.1:31100", None, None, False, SCRATCH).child_env()
    finally:
        os.environ.pop("HIP_VISIBLE_DEVICES", None)
    check("F16b a device-mask variable is not handed to a child either (release_session.ps1 removes both)", "HIP_VISIBLE_DEVICES" not in env16 and "CUDA_VISIBLE_DEVICES" not in env16)
    import subprocess
    proc = subprocess.run([sys.executable, str(SOAK_PY), "--dry-run"], capture_output=True, text=True, cwd=ROOT)
    check("F17 --dry-run prints the plan hash, the mix and 24 scheduled jobs and exits 0", proc.returncode == 0 and "sha256" in proc.stdout and proc.stdout.count("  job ") == 24, proc.stdout[-200:])
    proc = subprocess.run([sys.executable, str(SOAK_PY), "--plan", str(ROOT / "Temp" / "no_such_plan.json"), "--dry-run"], capture_output=True, text=True, cwd=ROOT)
    check("F18 a plan that cannot be read exits 5 and runs nothing", proc.returncode == soak.EXIT_USAGE)
    proc = subprocess.run([sys.executable, str(SOAK_PY), "--dry-run", "--allow-proposed"], capture_output=True, text=True, cwd=ROOT)
    check("F19 --dry-run --allow-proposed lists the frozen five-workload mix (nothing left proposed for it to admit)",
          proc.returncode == 0 and "wan22 x1" in proc.stdout and "h3-fasth3-omni-short x1" in proc.stdout)
    states = {w["id"]: w["state"] for w in plan["workloads"]}
    dropped = next(w for w in plan["workloads"] if w["id"] == "ltx25-uncensored-short")
    wan22 = next(w for w in plan["workloads"] if w["id"] == "wan22")
    check("F20 the plan is frozen as ratified (msg-118): no proposed rows, the dropped cell names Z-251, wan22 carries Z-247's request",
          states == {"ltx25-short": "frozen", "h3-short": "frozen", "ltx25-uncensored-short": "dropped",
                     "h3-fasth3-omni-short": "frozen", "qwen21-turbo-1024": "frozen", "wan22": "frozen"}
          and "Z-251" in (dropped.get("dropped_by") or []) and wan22["request"]["steps"] == 0 and wan22["request"]["preset"] == "fast",
          f"states {states}")


# =============================================================================================================== main

def group_g() -> None:
    """msg-126 section 0: the two process facts - an explicit --agent, and the pids a discarder must stop (R1)."""
    import subprocess
    plan_path = ROOT / "tools" / "baselines" / "soak_plan.json"
    proc = subprocess.run([sys.executable, str(SOAK_PY), "--plan", str(plan_path), "--agent", ""],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    check("G1 a real run without an explicit --agent is refused before anything starts",
          proc.returncode == soak.EXIT_USAGE and "--agent is required" in (proc.stdout + proc.stderr),
          f"exit {proc.returncode} (want {soak.EXIT_USAGE}): {(proc.stdout + proc.stderr).strip()[-160:]}")
    r = drive("g2")
    state = json.loads((r.dir / "state.json").read_text(encoding="utf-8"))
    check("G2 the state file names the pids a discarder must stop (R1)",
          state.get("stack") == {"core": 4242, "gateway": 1234}, str(state.get("stack")))
    check("G3 the final receipt names the same pids", r.final.get("stack") == {"core": 4242, "gateway": 1234}, str(r.final.get("stack")))
    check("G4 the final names the adapter counter its verdict rides on (Z-249 judgment)",
          (r.final.get("adapter_dedicated_before_mb") or {}).get("max") == 4000.0, str(r.final.get("adapter_dedicated_before_mb")))
    # G6: the real method, not the fake's constants (Cursor's review item 6): attach names nothing (a discarder must
    # never stop another lane's stack), and the listener lookup works or degrades to the core only.
    import types
    attached = soak.LiveStack(ROOT, sys.executable, "http://127.0.0.1:31100", None, None, True, SCRATCH / "g6")
    got_attach = attached.stack_pids()
    check("G6 the real stack_pids names nothing in --attach mode (another lane's stack is not ours to stop)",
          got_attach.get("attached") is True and got_attach.get("core") is None and got_attach.get("gateway") is None, str(got_attach))
    managed = soak.LiveStack(ROOT, sys.executable, "http://127.0.0.1:31100", None, None, False, SCRATCH / "g6b")
    import psutil
    real_net = psutil.net_connections
    try:
        psutil.net_connections = lambda *a, **k: [types.SimpleNamespace(laddr=types.SimpleNamespace(port=31100), status=psutil.CONN_LISTEN, pid=1234)]
        got_lookup = managed.stack_pids()
        check("G6 the real stack_pids finds the gateway by its port", got_lookup.get("gateway") == 1234, str(got_lookup))
        managed._gateway_pid = None
        psutil.net_connections = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no counters"))
        got_none = managed.stack_pids()
        check("G6 and degrades to no gateway pid when the counters cannot be read, never to a guess", got_none.get("gateway") is None, str(got_none))
    finally:
        psutil.net_connections = real_net

    check("G5 every job row carries free disk on the soak disk beside free RAM (Z-301 c / msg-130)",
          bool(r.jobs()) and all(isinstance(j.get("free_disk_mb"), (int, float)) and isinstance(j.get("free_ram_mb"), (int, float)) for j in r.jobs()),
          str([(j.get("free_ram_mb"), j.get("free_disk_mb")) for j in r.jobs()[:3]]))

    # G7: the probe's own plan checkpoints every 120 s, so its first run writes checkpoint_000; the fields below are
    # what the checkpoint has to carry (Cursor's read of the G7 premise: `long` named the real plan's ids and did nothing)
    r7 = drive("g7")
    ck = r7.dir / "checkpoint_000.json"
    check("G7 the first checkpoint exists (the probe's plan checkpoints every 120 s)", ck.is_file(), str(sorted(p.name for p in r7.dir.glob("checkpoint_*.json"))))
    if ck.is_file():
        body = json.loads(ck.read_text(encoding="utf-8"))
        check("G7 the checkpoint reports free_disk_mb_min beside free_ram_mb_min",
              isinstance(body.get("free_disk_mb_min"), (int, float)) and isinstance(body.get("free_ram_mb_min"), (int, float)), str(body.get("free_disk_mb_min")))
        check("G8 the checkpoint carries the adapter counter under one key (no dead duplicate)",
              isinstance((body.get("adapter_dedicated_before_mb") or {}).get("max"), (int, float)) and "desktop_dedicated_mb" not in body,
              str((body.get("adapter_dedicated_before_mb"), "desktop" in str(body))))

    # G9-G13 (Z-309): the final carries the maxima the checkpoints carry, names the window the free-RAM minimum fell in,
    # reads each window back, and a final with a figure dropped must read red. Two checkpoints, so the maxima are maxima.
    plan9 = copy.deepcopy(frozen_plan())
    r9 = r7   # G7's run already has the checkpoints (the probe's plan runs 600 s at 120 s windows); no second clean run
    ck_files = sorted(r9.dir.glob("checkpoint_*.json"))
    check("G9 the maxima run has at least two checkpoints to take a maximum over", len(ck_files) >= 2, str([c.name for c in ck_files]))
    bodies9 = [json.loads(c.read_text(encoding="utf-8")) for c in ck_files]
    final9 = json.loads((r9.dir / "final.json").read_text(encoding="utf-8"))

    def _figure_max(bodies, key):
        figures = [b[key] for b in bodies if isinstance(b.get(key), (int, float))]
        return max(figures) if figures else None

    def _figure_min(bodies, key):
        figures = [b[key] for b in bodies if isinstance(b.get(key), (int, float))]
        return min(figures) if figures else None

    def _maxima_problems(final_body, bodies, files):
        problems = []
        if final_body.get("judged_spill_mb_max") != _figure_max(bodies, "judged_spill_mb_max"):
            problems.append("judged_spill_mb_max")
        if final_body.get("peak_dedicated_mb_max") != _figure_max(bodies, "peak_dedicated_mb_max"):
            problems.append("peak_dedicated_mb_max")
        ram = _figure_min(bodies, "free_ram_mb_min")
        if final_body.get("free_ram_mb_min") != ram:
            problems.append("free_ram_mb_min")
        at = next((name for name, b in zip(files, bodies) if ram is not None and b.get("free_ram_mb_min") == ram), None)
        if final_body.get("free_ram_mb_min_window") != at:
            problems.append("free_ram_mb_min_window")
        windows = final_body.get("per_window") or []
        if len(windows) != len(bodies):
            problems.append("per_window length")
        elif any(w.get("file") != name or w.get("judged_spill_mb_max") != b.get("judged_spill_mb_max")
                 or w.get("free_ram_mb_min") != b.get("free_ram_mb_min") for w, name, b in zip(windows, files, bodies)):
            problems.append("per_window figures")
        return problems

    check("G10 the final's maxima match the checkpoints it hashes",
          not _maxima_problems(final9, bodies9, [c.name for c in ck_files]),
          str(_maxima_problems(final9, bodies9, [c.name for c in ck_files])))

    real_final = soak.Soak._final

    def _final_dropped(self, interrupted=False, preflight_failed=False):
        dropped = real_final(self, interrupted, preflight_failed)
        dropped.pop("free_ram_mb_min", None)
        dropped.pop("free_ram_mb_min_window", None)
        soak.write_atomic(self.out_dir / "final.json", json.dumps(dropped, indent=2) + "\n")
        return dropped

    soak.Soak._final = _final_dropped
    try:
        r9m = drive("g9m", plan=plan9)
        mut_bodies = [json.loads(c.read_text(encoding="utf-8")) for c in sorted(r9m.dir.glob("checkpoint_*.json"))]
        mut_final = json.loads((r9m.dir / "final.json").read_text(encoding="utf-8"))
        problems = _maxima_problems(mut_final, mut_bodies, [c.name for c in sorted(r9m.dir.glob("checkpoint_*.json"))])
        check("G11 a final whose free-RAM minimum is dropped reads red (the mutant)", "free_ram_mb_min" in problems, str(problems))
    finally:
        soak.Soak._final = real_final
    check("G12 a final whose per-window figures are invented reads red",
          bool(_maxima_problems({**final9, "per_window": [dict(w, judged_spill_mb_max=999.0) for w in (final9.get("per_window") or [])]},
                                bodies9, [c.name for c in ck_files])),
          "the invented figure is caught")
    check("G13 the finished run's own final.json is not edited by this probe", (r9.dir / "final.json").is_file() and len(json.loads((r9.dir / "final.json").read_text(encoding="utf-8")).get("per_window") or []) >= 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="groups to run; no value runs every group (a bare run must not pass vacuously)")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--no-receipt", action="store_true")
    args = ap.parse_args()
    shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True)
    t0 = time.time()
    groups = {"A": group_a, "B": group_b, "C": group_c, "D": group_d, "E": group_e, "F": group_f, "G": group_g}
    # No --only means every group: a probe that runs nothing when called bare is a vacuous pass, and the landing
    # gates call it bare (Cursor's review of Z-301: the new group "never runs by default"). --only still selects.
    for letter in (args.only.upper() or "".join(groups)):
        groups[letter]()
    passed = len([r for r in results if r["ok"]])
    failed_n = len(results) - passed
    print(f"\n[{passed} PASS / {failed_n} FAIL]  ({time.time() - t0:.1f} s)")
    if not args.no_receipt:
        out = ROOT / "outputs" / "receipts" / f"{datetime.now():%Y%m%d-%H%M%S}_soak_probe.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"receipt": "zethus.soak-probe/v1", "pass": passed, "fail": failed_n, "results": results}, indent=2), encoding="utf-8")
        print(f"receipt: {out}")
    if not args.keep:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    return 0 if failed_n == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
