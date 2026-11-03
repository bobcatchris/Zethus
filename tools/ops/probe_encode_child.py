"""Z-343: the cold text encode's child contract - every ending is a named sentence, none leaks.

The encode moved out of the worker because the HIP runtime keeps an encoder's committed segments
until the process exits. That only helps if the child's **whole lifetime** is commanded: it must not
outlive a cancel, must not run past its timeout, must not die silently, and there must be **no
in-process fallback** - a fallback would put the encoder back in the worker and make the acceptance
(G4) unmeasurable.

The probe drives the real `run_child` loop with **real child processes** through its `popen` seam:
tiny fake children that succeed, die, hang, or must be killed on a cancel.

    python tools/ops/probe_encode_child.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import encode_child  # noqa: E402

results: list[dict] = []
TMP = Path(tempfile.mkdtemp(prefix="z343_probe_", dir=str(ROOT / "Temp")))


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def fake(name: str, body: str) -> Path:
    path = TMP / f"{name}.py"
    path.write_text("import json, sys, time\nfrom pathlib import Path\n"
                    "request = json.loads(Path(sys.argv[1]).read_text())\n"
                    "result_path = Path(request['result_path'])\n" + body, encoding="utf-8")
    return path


def launcher(script: Path):
    """A popen that runs the fake script instead of `-m app.engine.encode_child`."""
    def popen(cmd, **kwargs):
        return subprocess.Popen([sys.executable, str(script), cmd[-1]], **kwargs)
    return popen


def run(script: Path, *, timeout_s=5.0, cancel_flag=None):
    return encode_child.run_child(
        {"family": "ltx25_uncensored_v1.1-Q6_K"}, python=sys.executable, cwd=ROOT,
        env=None or {}, request_path=TMP / "req.json", result_path=TMP / "result.json",
        log_path=TMP / f"{script.stem}.log", timeout_s=timeout_s, cancel_flag=cancel_flag,
        popen=launcher(script), sleep=time.sleep)


def main() -> int:
    # A. the good child's result comes back
    ok = fake("ok", "result_path.write_text(json.dumps({'staged': {'positive': {'sha256': 'abc'}},"
                    "'spill': {'samples': 3, 'peak_shared_process_mb': 41.5, 'source': 'text-encode child'}}))\n"
                    "sys.exit(0)\n")
    try:
        out = run(ok)
        check("A. a child that writes its result returns it", out["staged"]["positive"]["sha256"] == "abc", str(out)[:120])
        check("A2. the child's spill samples ride back with their source",
              out["spill"]["samples"] == 3 and out["spill"]["source"] == "text-encode child", str(out.get("spill")))
    except encode_child.EncodeChildFailed as exc:
        check("A. a child that writes its result returns it", False, str(exc))

    # B. a dying child becomes a named sentence carrying its exit code
    die = fake("die", "print('boom', flush=True)\nsys.exit(3)\n")
    try:
        run(die)
        check("B. a failing child raises a named failure", False, "no exception")
    except encode_child.EncodeChildFailed as exc:
        message = str(exc)
        check("B. a failing child names its exit code and its log",
              "exited 3" in message and "boom" in message, message[:160])

    # C. a hanging child is killed at the timeout, not waited on
    hang = fake("hang", "time.sleep(30)\n")
    t0 = time.monotonic()
    try:
        run(hang, timeout_s=1.0)
        check("C. a hanging child raises a named failure", False, "no exception")
    except encode_child.EncodeChildFailed as exc:
        elapsed = time.monotonic() - t0
        check("C. a hanging child is killed at the timeout, not waited on",
              "exceeded" in str(exc) and elapsed < 15.0, f"{elapsed:.1f} s: {str(exc)[:110]}")

    # D. a cancel stops the child by PID and says so
    cancel_flag = threading.Event()
    slow = fake("slow", "time.sleep(30)\n")
    timer = threading.Timer(0.6, cancel_flag.set)
    timer.start()
    try:
        run(slow, timeout_s=30.0, cancel_flag=cancel_flag)
        check("D. a cancelled encode raises a named failure", False, "no exception")
    except encode_child.EncodeChildFailed as exc:
        check("D. a cancel names itself as a cancel", "cancelled" in str(exc), str(exc)[:110])
    finally:
        timer.cancel()

    # E. exit 0 with no result is a failure, not an empty success
    mute = fake("mute", "sys.exit(0)\n")
    try:
        run(mute)
        check("E. exit 0 without a result is a failure", False, "no exception")
    except encode_child.EncodeChildFailed as exc:
        check("E. exit 0 without a result is a failure, not an empty success",
              "without writing its result" in str(exc), str(exc)[:130])

    # G-H-I. condition 5: the child's spill reaches the guard's line, once, and a zero says so
    folded = encode_child.fold_into_vram({"vram_shared_mb": 0.0, "vram_dedicated_mb": 900.0},
                                         {"peak_shared_process_mb": 41.5, "peak_dedicated_mb": 1200.0,
                                          "samples": 3, "source": "text-encode child"})
    check("G. the child's peak is folded into the vram line the guard judges",
          folded["vram_shared_mb"] == 41.5 and folded["child_spill_samples"] == 3
          and folded["child_spill_source"] == "text-encode child", str(folded)[:150])
    check("G2. a lower child figure never lowers the worker's own reading",
          encode_child.fold_into_vram({"vram_shared_mb": 99.0}, {"peak_shared_process_mb": 41.5,
                                                                 "samples": 1})["vram_shared_mb"] == 99.0)
    zero = encode_child.fold_into_vram({"vram_shared_mb": 0.0}, {"peak_shared_process_mb": 0.0, "samples": 0})
    check("H. samples 0 is a NAMED warning, not a silent zero",
          "child_spill_warning" in zero and "cannot see this encode" in zero["child_spill_warning"],
          str(zero.get("child_spill_warning"))[:110])
    encode_child.record_child_spill("job_x", {"peak_shared_process_mb": 5.0, "samples": 1})
    once = encode_child.pop_child_spill("job_x")
    twice = encode_child.pop_child_spill("job_x")
    check("I. the spill is taken ONCE, so a fold cannot count it on every tick",
          once is not None and twice is None, f"once={bool(once)} twice={twice}")

    # J. condition 4a: a child that breaches the bar itself exits by name, and the parent says so
    breaching = fake("breach", "import os\n"
                    "(result_path.parent / 'breach.json').write_text(json.dumps("
                    "{'breach': True, 'sentence': 'the cold text encode breached the shared GPU memory bar: "
                    "judged spill 1234.5 MB over 0.0 MB on 3 successive readings', 'judged_mb': 1234.5}))\n"
                    f"os._exit({encode_child.BREACH_EXIT})\n")
    try:
        run(breaching)
        check("J. a child that breaches the bar ends the job", False, "no exception")
    except encode_child.EncodeChildFailed as exc:
        message = str(exc)
        check("J. a child that breaches the bar ends the job with the child's own named sentence",
              "breached the shared GPU memory bar" in message and "1234.5" in message, message[:150])

    # K. the sampler's rule is the guard's: the JUDGED figure and the streak, not one reading
    check("K. the breach shape is the WORKER's own rule: ONE judged reading over the bar "
          "(worker.py:458), not a streak",
          encode_child.BREACH_STREAK == 1, f"streak {encode_child.BREACH_STREAK}")

    # L-M-O-N. the child's sampler, which no probe ever ran to its end: every other check here drives a fake child. The first cold prompt on the hybrid route since
    # the sampler landed (2026-11-02 20:17, clip 1 of the owner's four) found two defects in it: run() imported `config` from the wrong package, so the thread died on
    # its first line and sampled nothing, and the stop flag was called `_stop`, which shadows threading.Thread._stop - Python 3.12's join() calls it for a finished
    # thread and an Event there raises "TypeError: 'Event' object is not callable" - so the child exited 1 before it wrote its result. A lifecycle is probed from
    # start to stop to join, with a mutant that breaks the end (Z-357).
    import types
    import app.engine as engine_pkg
    fake_pacing = types.SimpleNamespace(last_process_shared_mb=0.0, last_process_dedicated_mb=123.0, _gpu_memory_counters=lambda: None,
                                        pinned_registered_mb=lambda: 0.0, pinned_allocator_mb=lambda: 0.0)
    fake_accounting = types.SimpleNamespace(spill_mb=lambda shared, registered, allocator: 0.0)
    saved = {name: (sys.modules.get(f"app.engine.{name}"), getattr(engine_pkg, name, None)) for name in ("rocm_pacing", "shared_accounting")}

    def lifecycle(make):
        """start -> run -> stop() -> join, the sampler's whole life: what it raised ('' if nothing), whether its thread is still alive, and the sampler."""
        sampler = make()
        sampler.start()
        time.sleep(0.4)                                   # the thread samples every 10 ms: a few dozen readings
        raised, alive = "", False
        try:
            sampler.stop()
            sampler.join(timeout=30)
            alive = sampler.is_alive()                    # is_alive() reaches Thread._stop() too, so it belongs inside the try
        except Exception as exc:  # noqa: BLE001
            raised = f"{type(exc).__name__}: {exc}"
        return raised, alive, sampler

    class _OldFlag(encode_child._SpillSampler):
        """The sampler with its old flag name put back: an Event where threading.Thread keeps a method."""
        def __init__(self) -> None:
            super().__init__(interval=0.01)
            self._stop = threading.Event()

    try:
        for name, stand_in in (("rocm_pacing", fake_pacing), ("shared_accounting", fake_accounting)):
            sys.modules[f"app.engine.{name}"] = stand_in  # the sampler reads the GPU counters through these; the stand-ins keep the probe torch-free and fast
            setattr(engine_pkg, name, stand_in)
        flag = getattr(encode_child._SpillSampler(interval=0.01), "_stop", None)
        check("L. the sampler's stop flag does not shadow threading.Thread's own _stop", not isinstance(flag, threading.Event), f"_stop is {type(flag).__name__}")
        raised, alive, sampler = lifecycle(lambda: encode_child._SpillSampler(interval=0.01))
        check("M. the real sampler starts, stops and joins without raising, and the thread is gone", not raised and not alive,
              raised or ("thread still alive" if alive else "started, stopped and joined"))
        check("O. the sampler reached its loop: its own imports resolve, it took samples and kept the dedicated peak",
              sampler.samples >= 1 and sampler.peak_dedicated_mb == 123.0, f"samples {sampler.samples}, peak dedicated {sampler.peak_dedicated_mb}")
        mutant_raised, _, _ = lifecycle(_OldFlag)
        if sys.version_info[:2] == (3, 12):
            check("N. (seeded) the sampler with its old flag name put back FAILS the same lifecycle check, so the check can red",
                  "not callable" in mutant_raised, mutant_raised or f"no error on Python {sys.version.split()[0]}")
        else:
            check("N. the old-flag mutant is only exercised on Python 3.12, where join() calls Thread._stop() for a finished thread (3.13 joins through a handle)",
                  True, f"Python {sys.version.split()[0]}")
    finally:
        for name, (module, attribute) in saved.items():
            if module is None:
                sys.modules.pop(f"app.engine.{name}", None)
            else:
                sys.modules[f"app.engine.{name}"] = module
            if attribute is None:
                if hasattr(engine_pkg, name):
                    delattr(engine_pkg, name)
            else:
                setattr(engine_pkg, name, attribute)

    # F. stop_child actually ends a live process
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    encode_child.stop_child(sleeper)
    check("F. stop_child ends a live child and reaps it", sleeper.poll() is not None,
          f"returncode {sleeper.returncode}")

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z343_encode_child.json"
    receipt.write_text(json.dumps({"task": "Z-343 the cold text encode child contract",
                                   "agent": "ZCode-1: Agent-Bridge",
                                   "verdict": "PASS" if not failed else "FAIL",
                                   "checks": len(results), "failed": len(failed), "results": results},
                                  indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
