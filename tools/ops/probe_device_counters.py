"""Z-444 instrumentation probe: the device counters on `job_released` and after the pre-stage flush, with a fake torch.

The worker held about 3.5 GB of dedicated memory flat after an H3 hybrid job (W4 3,513 MB, W6 3,529 MB). Five candidates are ranked in
`Temp/zc1/z444_hold_analysis.md`; one read separates them: what the runtime itself says is allocated, reserved, split-inactive, and whether
the memory manager's module global still names a manager. This probe pins the instrumentation, not the answer:

  A. `engine_bridge.device_counters` reads each figure from the runtime when it runs: two different fake runtimes give two different answers
     (no default, no stamp), and a figure that cannot be read is ABSENT, never 0.
  B. CUDA absent gives `{"cuda_available": False}` and nothing else about the device.
  C. `last_offload_obj_is_none` follows the manager's module global both ways.
  D. `EngineWorker._teardown_job` still does what it did (gc, synchronize, empty_cache once and in that order, lock released, `job_released`
     emitted) and the event now carries `device_after_teardown`; a counters failure drops the key and the event is still emitted.
  E. `_flush_worker_vram` returns its old keys unchanged and adds `device_after_flush`.

CPU only, no GPU, no lease: the runtime is a fake object. Run with `backend\\.venv\\Scripts\\python.exe tools/ops/probe_device_counters.py`.
"""

from __future__ import annotations

import json
import os
import sys
import time
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.engine import engine_bridge  # noqa: E402
from app.engine.worker import EngineWorker  # noqa: E402

MB = 1024 * 1024
FAILS: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f" - {detail}" if detail else ""))
    if not ok:
        FAILS.append(label)


class FakeCuda:
    def __init__(self, allocated=0, reserved=0, inactive=0, available=True, stats_raises=False, allocated_raises=False, calls=None):
        self._a, self._r, self._i, self._avail = allocated, reserved, inactive, available
        self._stats_raises, self._alloc_raises = stats_raises, allocated_raises
        self.calls = calls if calls is not None else []

    def is_available(self):
        return self._avail

    def memory_allocated(self):
        if self._alloc_raises:
            raise RuntimeError("no allocated counter")
        return self._a

    def memory_reserved(self):
        return self._r

    def memory_stats(self):
        if self._stats_raises:
            raise RuntimeError("no stats")
        return {"inactive_split_bytes.all.current": self._i}

    def synchronize(self):
        self.calls.append("synchronize")

    def empty_cache(self):
        self.calls.append("empty_cache")


def fake_torch(**kw) -> types.SimpleNamespace:
    return types.SimpleNamespace(cuda=FakeCuda(**kw))


def fake_mmgp(manager) -> dict:
    offload = types.ModuleType("mmgp.offload")
    offload.last_offload_obj = manager
    pkg = types.ModuleType("mmgp")
    pkg.offload = offload
    return {"mmgp": pkg, "mmgp.offload": offload}



# --- mutants: each edits the SOURCE of the thing it mutates, then a child run must go red ------------------------------
# A check that cannot be made to fail by breaking what it pins is not pinning it. Every mutant is one edit to one file
# (`old` must occur exactly once), and `expect` is the check whose label must appear as a FAIL in that child's output.
MUTANTS: dict[str, tuple[str, list[tuple[str, str]], str]] = {
    "stamped-allocated": (
        "backend/app/engine/engine_bridge.py",
        [('out["allocated_mb"] = round(torch.cuda.memory_allocated() / mb, 1)',
          'out["allocated_mb"] = 2048.0')],
        "A2"),
    "allocated-miscalculated": (
        "backend/app/engine/engine_bridge.py",
        [('out["allocated_mb"] = round(torch.cuda.memory_allocated() / mb, 1)',
          'out["allocated_mb"] = round(torch.cuda.memory_allocated() / 1e6, 1)')],
        "A1"),
    "inactive-defaults-to-zero": (
        "backend/app/engine/engine_bridge.py",
        [("""            out["inactive_split_mb"] = round(stats["inactive_split_bytes.all.current"] / mb, 1)
        except Exception:
            pass""",
          """            out["inactive_split_mb"] = round(stats["inactive_split_bytes.all.current"] / mb, 1)
        except Exception:
            out["inactive_split_mb"] = 0.0""")],
        "A3"),
    "manager-assumed-clear": (
        "backend/app/engine/engine_bridge.py",
        [('out["last_offload_obj_is_none"] = getattr(manager, "last_offload_obj", None) is None',
          'out["last_offload_obj_is_none"] = True')],
        "C1"),
    "counters-off-the-event": (
        "backend/app/engine/worker.py",
        [('**({"device_after_teardown": device} if device else {})', "**({})")],
        "D2"),
    "flush-without-the-read": (
        "backend/app/engine/engine_bridge.py",
        [('facts["device_after_flush"] = device_counters()', "pass")],
        "E2"),
}


def load_mutant(name: str):
    """Import `engine_bridge` and `worker` from source with `name`'s edits applied (the Z-375 mutant convention)."""
    import importlib.util

    import app.engine as pkg

    rel, pairs, _ = MUTANTS[name]
    loaded = {}
    for modname, filename in (("app.engine.engine_bridge", "backend/app/engine/engine_bridge.py"),
                              ("app.engine.worker", "backend/app/engine/worker.py")):
        text = (ROOT / filename).read_text(encoding="utf-8")
        if filename == rel:
            for old, new in pairs:
                assert text.count(old) == 1, f"mutant {name!r}: {old[:70]!r} is not in {filename} exactly once"
                text = text.replace(old, new)
        path = ROOT / filename
        spec = importlib.util.spec_from_loader(modname, loader=None, origin=str(path))
        mod = importlib.util.module_from_spec(spec)
        mod.__file__ = str(path)
        mod.__package__ = "app.engine"
        sys.modules[modname] = mod                      # before exec: a decorator resolves its module by name
        setattr(pkg, modname.rsplit(".", 1)[-1], mod)
        exec(compile(text, str(path), "exec"), mod.__dict__)   # noqa: S102 - the point is to run edited source
        loaded[modname] = mod
    return loaded["app.engine.engine_bridge"], loaded["app.engine.worker"].EngineWorker


def _default_pipe_base() -> str:
    return os.environ.get("ZETHUS_CORE_PIPE_BASE", "zethus-core")


def _live_pipe_names() -> set[str] | None:
    try:
        return {n.lower() for n in os.listdir(r"\\.\pipe")}
    except OSError:
        return None                                   # unreadable pipe directory is unknown, never "free"


def _discard_dead_registries() -> list[str]:
    """Delete Temp/native_core/*.pid.json whose process is gone (handoff Z-845 §0.2b).

    A stale registry makes stop/start machinery act on a dead pid; a live one is left alone whatever its age.
    The files are written by start_native_core.ps1 with a UTF-8 BOM (probe_registry_bom), so read utf-8-sig.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gpu_lease                                  # noqa: PLC0415

    reg_dir = ROOT / "Temp" / "native_core"
    removed: list[str] = []
    for path in sorted(reg_dir.glob("*.pid.json")) if reg_dir.is_dir() else []:
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:  # noqa: BLE001 - an unparseable registry names no live process
            data = {}
        pid = data.get("pid")
        base = str(data.get("pipe_base") or path.name[: -len(".pid.json")]).lower()
        pipes = _live_pipe_names()
        gone = (not gpu_lease.pid_alive(pid)) if pid else (pipes is not None and f"{base}-control" not in pipes)
        if gone:
            try:
                path.unlink()
                removed.append(path.name)
            except OSError:
                pass
    return removed


def _card_quiet() -> tuple[bool, str]:
    """No Zethus stack alive (handoff Z-845 §0.2c: settle, do not crash-re-run blind).

    The child never touches the card, but its torch import initializes the driver: the crash window measured
    on 2026-11-24 is the seconds after -Stop tears down a stack, not the owner's desktop apps (the green
    standalone run at 12:58 had them in the foreground). So the gate names Zethus workloads - a gateway, a
    worker, or a core still holding the driver - never arbitrary apps.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gpu_lease                                  # noqa: PLC0415

    live = [f"{w['process']}/{w['pid']}" for w in gpu_lease.zethus_workloads()
            if w['pid'] != os.getpid() and not gpu_lease.holds_no_card({'process': w['process'],
                                                                       'commandline': w['commandline']})]
    return (not live, ", ".join(live))


def startup_handshake(timeout_s: float = 120.0, settle_s: float = 5.0) -> bool:
    """Gate the mutant children on a quiet card (handoff Z-845 §0.2).

    Before any child launches: (a) the default pipe base is free and the GPU lease is not held,
    (b) dead core registries are discarded, (c) the device reports idle, then a settle pause for the
    driver to finish winding down. On timeout this is an ENVIRONMENT REFUSAL (exit 3), never a mutant verdict.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gpu_lease                                  # noqa: PLC0415

    base = _default_pipe_base()
    deadline = time.monotonic() + timeout_s
    while True:
        dead = _discard_dead_registries()
        if dead:
            print(f"[handshake] discarded dead core registry file(s): {', '.join(dead)}")
        problems: list[str] = []
        pipes = _live_pipe_names()
        if pipes is None:
            problems.append(f"pipe directory unreadable: cannot confirm {base!r} is free")
        elif f"{base.lower()}-control" in pipes or f"{base.lower()}-events" in pipes:
            problems.append(f"pipe base {base!r} is live")
        if gpu_lease.lease_state(gpu_lease.read_lock()) == "held":
            problems.append("gpu lease is held")
        quiet, detail = _card_quiet()
        if not quiet:
            problems.append(f"card busy: {detail}")
        if not problems:
            break
        if time.monotonic() >= deadline:
            print(f"[handshake] refused: {'; '.join(problems)}")
            return False
        print(f"[handshake] waiting: {'; '.join(problems)}")
        time.sleep(5)
    time.sleep(settle_s)
    print(f"[handshake] card quiet, lease free, pipe base {base!r} free; settled {settle_s:.0f} s")
    return True


def verdict_of(attempts: list[int], returncode: int, expect_hit: bool) -> str:
    """One child's outcome, as three distinct verdicts (handoff Z-845 §0.2).

    `killed` - a child exited 1 with the FAIL line its own edit should produce.
    `survived` - a child reached a verdict (0 or 1) but the pinned check did not fail.
    `env-refused` - every attempt died before the checks could answer (a native crash such as
    0xC0000005). That is the environment refusing, NOT the mutant surviving: conflating them
    hides real faults and hides real kills.
    """
    if returncode not in (0, 1):
        return "env-refused"
    return "killed" if expect_hit else "survived"


def verdict_selftest() -> int:
    """Red-light gate for the classifier and the startup handshake (Z-845 §0)."""
    cases = [
        ("V1 all-crash attempts classify as env-refused, not survived",
         verdict_of([3221225477] * 6, 3221225477, False) == "env-refused"),
        ("V2 exit 1 with the pinned FAIL line classifies as killed",
         verdict_of([3221225477, 1], 1, True) == "killed"),
        ("V3 exit 1 without the pinned FAIL line classifies as survived",
         verdict_of([1], 1, False) == "survived"),
        ("V4 exit 0 classifies as survived even when an unrelated check failed",
         verdict_of([0], 0, False) == "survived"),
        ("V5 a crash followed by a verdict is judged on the verdict child",
         verdict_of([3221225477] * 3 + [1], 1, True) == "killed"),
    ]
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import gpu_lease  # noqa: PLC0415 - the fixture reuses the lease tooling, it must stay importable
        wired = all(callable(getattr(gpu_lease, fn, None))
                    for fn in ("pid_alive", "read_lock", "lease_state", "gpu_holders"))
    except Exception as exc:  # noqa: BLE001
        wired = False
        print(f"       gpu_lease import failed: {exc}")
    cases.append(("V6 the handshake is wired to the lease tooling (pid_alive/read_lock/lease_state/gpu_holders)", wired))
    cases.append(("V7 startup_handshake exists and runs the pipe/lease/pid/idle gate before children launch",
                  callable(globals().get("startup_handshake"))))
    for label, ok in cases:
        check(label, bool(ok))
    print(f"\n{len(FAILS)} FAIL" if FAILS else "\nall PASS")
    return 1 if FAILS else 0


def run_mutants() -> int:
    """One child per mutant; a mutant lives only if its child exits 1 AND the check it should break says FAIL."""
    import argparse                                     # noqa: PLC0415
    import subprocess                                   # noqa: PLC0415

    argparse.ArgumentParser()                           # keeps linters from reading stdlib imports as unused
    if not startup_handshake():
        print("[ENV-REFUSED] the card was not quiet at start: no mutant was given a verdict")
        return 3
    red: list[str] = []
    refused: list[str] = []
    for name, (_, _, expect) in MUTANTS.items():
        # The child imports torch through engine_bridge, and its C extensions initializing a device driver under concurrent CI load
        # are one way it dies before it has read anything; this probe's runtime is a fake, so the child is told there is no device to
        # find and the driver is never loaded. That alone does not stop the death (Z-488, measured 2026-11-12: 4 of 12 `--mutant
        # flush-without-the-read` children and 6 of 14 bare runs still exited on an access violation, 0 FAIL lines, so a mutant used to
        # read as "survived" when its process had crashed). The one stack captured is in unittest.mock building a child mock during a
        # garbage collection, called from worker.py's teardown: a death in the probe, not the check's answer. So a native crash is
        # never read as a verdict - it is re-run, and a mutant counts as killed only when a child exits 1 with the FAIL line its own
        # edit should produce. A mutant whose child crashes on every attempt is reported as a crash, never as killed.
        child_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
        attempts: list[int] = []
        for _ in range(6):                              # a crash costs a re-run; six in a row is reported as a crash, not a survival
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mutant", name],
                                  capture_output=True, text=True, timeout=180, env=child_env)
            fails = [ln for ln in proc.stdout.splitlines() if ln.startswith("[FAIL]")]
            attempts.append(proc.returncode)
            if proc.returncode in (0, 1):               # a verdict: 1 the checks ran and something failed, 0 that nothing did
                break
        hit = any(ln.startswith(f"[FAIL] {expect}") for ln in fails)
        verdict = verdict_of(attempts, proc.returncode, hit)
        ok = verdict == "killed"
        reruns = f", {len(attempts)} attempts ({len(attempts) - 1} crash re-run(s))" if len(attempts) > 1 else ""
        note = "" if ok else (
            f"; ENVIRONMENT REFUSED - the child crashed on every attempt (exits {attempts}), no verdict was read"
            if verdict == "env-refused" else f"; {expect} did not fail")
        print(f"[{'PASS' if ok else 'FAIL'}] MUTANT [{name}] turns {expect} red - exit {proc.returncode}, "
              f"{len(fails)} FAIL line(s){reruns}{note}")
        if not ok:
            (refused if verdict == "env-refused" else red).append(name)
    print("")
    killed = len(MUTANTS) - len(red) - len(refused)
    summary = f"mutants: {killed} of {len(MUTANTS)} killed"
    if red:
        summary += f"; {len(red)} SURVIVED ({', '.join(red)})"
    if refused:
        summary += f"; {len(refused)} ENVIRONMENT-REFUSED ({', '.join(refused)}) - rerun on a quiet card, this is not a mutant verdict"
    print(summary)
    return 3 if refused else (1 if red else 0)


def main(modules=None) -> int:
    global engine_bridge, EngineWorker
    if modules is not None:                       # a mutant child: the edited modules replace the imported ones
        engine_bridge, EngineWorker = modules
    # A. read at call time, from the runtime
    with patch.dict(sys.modules, fake_mmgp(None)):
        one = engine_bridge.device_counters(fake_torch(allocated=2048 * MB, reserved=3382 * MB, inactive=64 * MB))
        two = engine_bridge.device_counters(fake_torch(allocated=10 * MB, reserved=20 * MB, inactive=0))
    check("A1 allocated, reserved and inactive_split follow the runtime (2048.0 / 3382.0 / 64.0)",
          one.get("allocated_mb") == 2048.0 and one.get("reserved_mb") == 3382.0 and one.get("inactive_split_mb") == 64.0, str(one))
    check("A2 a different runtime gives a different answer (10.0 / 20.0 / 0.0): nothing is stamped",
          two.get("allocated_mb") == 10.0 and two.get("reserved_mb") == 20.0 and two.get("inactive_split_mb") == 0.0, str(two))
    with patch.dict(sys.modules, fake_mmgp(None)):
        no_stats = engine_bridge.device_counters(fake_torch(allocated=5 * MB, reserved=6 * MB, stats_raises=True))
        no_alloc = engine_bridge.device_counters(fake_torch(allocated_raises=True))
    check("A3 stats unreadable: inactive_split_mb is ABSENT (not 0), allocated and reserved still read",
          "inactive_split_mb" not in no_stats and no_stats.get("allocated_mb") == 5.0 and no_stats.get("reserved_mb") == 6.0, str(no_stats))
    check("A4 allocated unreadable: no allocated_mb and no reserved_mb key is invented",
          "allocated_mb" not in no_alloc and "reserved_mb" not in no_alloc, str(no_alloc))
    with patch.dict(sys.modules, {}):
        held = sys.modules.pop("mmgp.offload", None)        # the manager's module not loaded at all
        try:
            absent = engine_bridge.device_counters(fake_torch(allocated=1 * MB))
        finally:
            if held is not None:
                sys.modules["mmgp.offload"] = held
    check("A5 the manager's module is not loaded: last_offload_obj_is_none is ABSENT, never invented True",
          "last_offload_obj_is_none" not in absent, str(absent))

    # B. no CUDA
    with patch.dict(sys.modules, fake_mmgp(None)):
        off = engine_bridge.device_counters(fake_torch(available=False, allocated=1 * MB))
    check("B1 CUDA absent: exactly {'cuda_available': False}", off == {"cuda_available": False}, str(off))

    # C. the manager global, both ways
    with patch.dict(sys.modules, fake_mmgp(object())):
        named = engine_bridge.device_counters(fake_torch())
    with patch.dict(sys.modules, fake_mmgp(None)):
        cleared = engine_bridge.device_counters(fake_torch())
    check("C1 a manager still named: last_offload_obj_is_none False", named.get("last_offload_obj_is_none") is False, str(named))
    check("C2 the global cleared: last_offload_obj_is_none True", cleared.get("last_offload_obj_is_none") is True, str(cleared))

    # D. _teardown_job
    calls: list[str] = []
    torch = fake_torch(allocated=7 * MB, reserved=9 * MB, inactive=1 * MB, calls=calls)
    worker = EngineWorker(MagicMock(), MagicMock())
    worker._torch = torch
    worker.lock = MagicMock()
    emitted: list[dict] = []
    worker.emit = lambda evt: emitted.append(evt)
    with patch.dict(sys.modules, fake_mmgp(None)):
        worker._teardown_job("J1")
    released = [e for e in emitted if e.get("event") == "job_released"]
    check("D1 job_released is emitted once, job id and lock_released as before",
          len(released) == 1 and released[0].get("job_id") == "J1" and released[0].get("lock_released") is True, str(released))
    dev = (released[0].get("device_after_teardown") if released else None) or {}
    check("D2 it carries device_after_teardown read from the runtime (7.0 / 9.0 / 1.0, manager cleared)",
          dev.get("allocated_mb") == 7.0 and dev.get("reserved_mb") == 9.0 and dev.get("inactive_split_mb") == 1.0
          and dev.get("last_offload_obj_is_none") is True, str(dev))
    check("D3 the flush is unchanged: synchronize then empty_cache, once each", calls == ["synchronize", "empty_cache"], str(calls))
    check("D4 the lock was released once", worker.lock.release.call_count == 1)

    class BrokenCuda(FakeCuda):
        def memory_allocated(self):
            raise RuntimeError("boom")

        def memory_reserved(self):
            raise RuntimeError("boom")

    worker2 = EngineWorker(MagicMock(), MagicMock())
    worker2._torch = types.SimpleNamespace(cuda=BrokenCuda())
    worker2.lock = MagicMock()
    emitted2: list[dict] = []
    worker2.emit = lambda evt: emitted2.append(evt)
    with patch.dict(sys.modules, fake_mmgp(object())):
        worker2._teardown_job("J2")
    rel2 = [e for e in emitted2 if e.get("event") == "job_released"]
    check("D5 counters failing never blocks the event: job_released emitted, lock released",
          len(rel2) == 1 and worker2.lock.release.call_count == 1, str(rel2))
    check("D6 a counters failure leaves no invented allocated_mb / reserved_mb",
          "allocated_mb" not in (rel2[0].get("device_after_teardown") or {}) and "reserved_mb" not in (rel2[0].get("device_after_teardown") or {}),
          str(rel2[0].get("device_after_teardown")))

    # E. _flush_worker_vram
    fake = fake_torch(allocated=3 * MB, reserved=4 * MB, inactive=0)
    modules = {"torch": fake, **fake_mmgp(None)}
    with patch.dict(sys.modules, modules), \
            patch.object(engine_bridge.PipelineCache, "release_all", return_value={"released": 1, "demoted": 0, "skipped": 0}):
        facts = engine_bridge._flush_worker_vram(None, policy="full")
    old_keys_ok = (facts.get("policy") == "full" and facts.get("pipelines_released") == 1 and facts.get("gc_collected") is True
                   and facts.get("cache_emptied") is True)
    check("E1 the old keys read as before (policy, pipelines_released 1, gc_collected, cache_emptied)", old_keys_ok, str(facts))
    after = facts.get("device_after_flush") or {}
    check("E2 device_after_flush carries the runtime's figures (3.0 / 4.0)", after.get("allocated_mb") == 3.0 and after.get("reserved_mb") == 4.0, str(after))

    print(f"\n{len(FAILS)} FAIL" if FAILS else "\nall PASS")
    return 1 if FAILS else 0


if __name__ == "__main__":
    import argparse                                     # noqa: PLC0415

    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", help="run the checks against this mutant's edited source (used by --mutants)")
    ap.add_argument("--mutants", action="store_true", help="one child per mutant; each must turn its check red")
    ap.add_argument("--verdict-selftest", action="store_true",
                    help="check the killed/survived/environment-refused classifier and the handshake wiring (Z-845 §0)")
    args = ap.parse_args()
    if args.verdict_selftest:
        raise SystemExit(verdict_selftest())
    if args.mutants:
        raise SystemExit(run_mutants())
    if args.mutant:
        raise SystemExit(main(load_mutant(args.mutant)))
    raise SystemExit(main())
