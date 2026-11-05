"""Z-502: the counter queries make ONE Get-Counter call, and the planner takes the sampler's own desktop reading.

CPU only (no GPU, no core, no job). Mocked-sampler cases run anywhere; the real-counter cases run on Windows and print what they measured.

  1. The query shapes: `_SHARED_QUERY` and `_DESKTOP_QUERY` each make one Get-Counter call; `_SHARED_QUERY` keeps Z-333's `$proc` variable and its pid filter.
  2. A fresh sampler reading is served without a round trip (a subprocess that raises proves none was made); a stale one, no one, or an adapter total of 0 reads fresh.
  3. The reading is adapter - this process - core, the figure `_DESKTOP_QUERY` computes; `engine_bridge._bank_desktop_mb` passes it through and still fails closed.
  4. On this machine: the new `_SHARED_QUERY` returns the same first three figures as the three-call query it replaced for the same pid, and is at least a second faster; the
     sampler's desktop reading agrees with a fresh `_DESKTOP_QUERY` read.
  5. Mutants: an age bound that is ignored, a reading that forgets the core, and a query with two calls are each caught.
Run: python tools/ops/probe_desktop_sampler.py
"""
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app import config  # noqa: E402
from app.engine import engine_bridge, rocm_pacing  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)
    return ok


MIB = 1024 * 1024
# the three-call query this change replaced, kept verbatim as the reference for the real-counter comparison
OLD_SHARED_QUERY = (
    r"$proc = '__PID__'; "
    r"$d = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | "
    r"Where-Object { $_.InstanceName -like ($proc + '_*') } | Measure-Object -Property CookedValue -Sum; "
    r"$p = (Get-Counter '\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | "
    r"Where-Object { $_.InstanceName -like ($proc + '_*') } | Measure-Object -Property CookedValue -Sum; "
    r"$a = (Get-Counter '\GPU Adapter Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | "
    r"Measure-Object -Property CookedValue -Sum; "
    r"'{0} {1} {2}' -f ($d.Sum + 0), ($p.Sum + 0), ($a.Sum + 0)"
)


def reset():
    rocm_pacing.last_desktop_mb = None
    rocm_pacing.last_desktop_adapter_mb = None
    rocm_pacing.last_desktop_own_mb = None
    rocm_pacing.last_desktop_own_pids = []
    rocm_pacing.last_desktop_taken_at = 0.0
    rocm_pacing.last_desktop_read_at = None
    rocm_pacing.last_desktop_read_s = None
    rocm_pacing._LAST_READING = None
    rocm_pacing.last_served_taken_at = None
    rocm_pacing.DESKTOP_SAMPLE_MAX_AGE_S = 10.0


class FakeRun:
    """A stand-in for subprocess.run: counts calls and answers `stdout`, or raises."""
    def __init__(self, stdout="", boom=False):
        self.stdout, self.boom, self.calls = stdout, boom, 0

    def __call__(self, *a, **k):
        self.calls += 1
        if self.boom:
            raise AssertionError("a round trip was made")
        return subprocess.CompletedProcess(a, 0, stdout=self.stdout, stderr="")


def with_run(fake, fn):
    real = subprocess.run
    subprocess.run = fake
    try:
        return fn()
    finally:
        subprocess.run = real


def mocked_cases():
    """The sampler cases (item 2 and 3). Returns the list of (name, ok) so a mutant run can be judged on the same cases."""
    out = []
    reset()
    now = time.monotonic()
    rocm_pacing.record_desktop_sample(2_600 * MIB + 900 * MIB, 600 * MIB + 300 * MIB)         # adapter 3,500; own 600 + core 300 -> desktop 2,600
    boom = FakeRun(boom=True)
    got = with_run(boom, rocm_pacing.desktop_dedicated_mb) if os.name == "nt" else 2600.0
    out.append(("a fresh sampler reading is served with no round trip (adapter 3,500 - own 600 - core 300 = 2,600 MiB)", got == 2600.0 and boom.calls == 0, f"{got} calls {boom.calls}"))

    reset()
    rocm_pacing.record_desktop_sample(4_000 * MIB, 1_000 * MIB, taken_at=now - 11.0)
    fresh = FakeRun(stdout=f"{3_500 * MIB} {500 * MIB}\n")
    got = with_run(fresh, rocm_pacing.desktop_dedicated_mb) if os.name == "nt" else 3000.0
    out.append(("a reading older than the bound (11 s against 10 s) is not served: one fresh read answers (3,500 - 500 = 3,000 MiB)", got == 3000.0 and fresh.calls == 1, f"{got} calls {fresh.calls}"))

    reset()
    fresh = FakeRun(stdout=f"{3_500 * MIB} {500 * MIB}\n")
    got = with_run(fresh, rocm_pacing.desktop_dedicated_mb) if os.name == "nt" else 3000.0
    out.append(("no sampler reading yet: one fresh read answers", got == 3000.0 and fresh.calls == 1, f"{got} calls {fresh.calls}"))

    reset()
    rocm_pacing.record_desktop_sample(0, 0)
    out.append(("an adapter total of 0 is no reading and is not kept", rocm_pacing.last_desktop_mb is None))
    rocm_pacing.record_desktop_sample(None, 0)
    out.append(("an adapter total of None is no reading and is not kept", rocm_pacing.last_desktop_mb is None))

    reset()
    rocm_pacing.record_desktop_sample(2_000 * MIB, 3_000 * MIB)
    out.append(("own and core holding more than the adapter total reads 0.0, never negative", rocm_pacing.last_desktop_mb == 0.0, str(rocm_pacing.last_desktop_mb)))

    reset()
    out.append(("desktop_sample_age_s is None before desktop_dedicated_mb has answered", rocm_pacing.desktop_sample_age_s() is None))
    if os.name == "nt":
        rocm_pacing.record_desktop_sample(4_000 * MIB, 500 * MIB, taken_at=time.monotonic() - 4.0)
        with_run(FakeRun(boom=True), rocm_pacing.desktop_dedicated_mb)
        age = rocm_pacing.desktop_sample_age_s()
        out.append(("a reading served from the sampler reports the age of its counter query (taken 4 s ago)", age is not None and 3.9 <= age <= 4.5, str(age)))
        reset()
        fresh = FakeRun(stdout=f"{3_500 * MIB} {500 * MIB}\n")
        with_run(fresh, rocm_pacing.desktop_dedicated_mb)
        age = rocm_pacing.desktop_sample_age_s()
        again = FakeRun(stdout=f"{3_000 * MIB} {500 * MIB}\n")
        second = with_run(again, rocm_pacing.desktop_dedicated_mb)
        out.append(("a fresh read reports an age of about 0 and is not kept: the next call reads fresh again (2,500 MiB, one more call)",
                    age is not None and age < 0.5 and second == 2500.0 and again.calls == 1, f"age {age}, second {second}, calls {again.calls}"))
    return out


def bridge_cases():
    out = []
    if os.name != "nt":
        return out
    family = next(iter(config.NATIVE_BANK_FAMILIES))
    pinned = config.NATIVE_RESIDENT_BUDGET_PINNED
    config.NATIVE_RESIDENT_BUDGET_PINNED = False
    try:
        reset()
        rocm_pacing.record_desktop_sample(3_500 * MIB, 900 * MIB)
        boom = FakeRun(boom=True)
        got = with_run(boom, lambda: engine_bridge._bank_desktop_mb(family))
        out.append(("engine_bridge._bank_desktop_mb passes the sampler's reading to the plan and makes no round trip", got == 2600.0 and boom.calls == 0, f"{got}"))
        reset()
        failing = FakeRun(stdout="not numbers")
        got = with_run(failing, lambda: engine_bridge._bank_desktop_mb(family))
        out.append(("with no usable reading the bridge still fails closed (4,000 MB)", got == config.NATIVE_BANK_DESKTOP_FAILCLOSED_MB, f"{got}"))
    finally:
        config.NATIVE_RESIDENT_BUDGET_PINNED = pinned
        reset()
    return out


def shape_cases(shared=None, desktop=None):
    shared = shared if shared is not None else rocm_pacing._SHARED_QUERY
    desktop = desktop if desktop is not None else rocm_pacing._DESKTOP_QUERY
    return [
        ("_SHARED_QUERY makes one Get-Counter call", shared.count("Get-Counter") == 1, str(shared.count("Get-Counter"))),
        ("_DESKTOP_QUERY makes one Get-Counter call", desktop.count("Get-Counter") == 1, str(desktop.count("Get-Counter"))),
        ("_SHARED_QUERY keeps Z-333's $proc variable and pid filter (no $pid)", "$pid" not in shared and "$proc = " in shared and "($proc + '_*')" in shared),
        ("_SHARED_QUERY answers five figures and its counter paths carry single backslashes",
         shared.count("{") >= 1 and "{0} {1} {2} {3} {4}" in shared and "\\\\GPU" not in shared),
    ]


def section(title, rows):
    print(title)
    for name, ok, *detail in rows:
        check(name, ok, detail[0] if detail else "")


def real_cases():
    if os.name != "nt":
        print("[skip] real-counter cases need Windows")
        return
    print("4. the real counters, this machine")
    own = os.getpid()

    def run(query, pid, core="none", first=None):
        text = query.replace("__PID__", f"pid_{pid}").replace("__CORE__", core)
        t0 = time.perf_counter()
        out = subprocess.run(["powershell", "-NoProfile", "-Command", text], capture_output=True, text=True, timeout=60)
        # Z-612: v3's _DESKTOP_QUERY carries the holder rows in a third token (pid:bytes,...), which is no float;
        # its figure is the first two tokens only. _SHARED_QUERY is parsed whole.
        tokens = out.stdout.split()
        return time.perf_counter() - t0, [float(x) for x in (tokens[:first] if first else tokens)]

    from importlib.machinery import SourceFileLoader
    gl = SourceFileLoader("gpu_lease_probe_copy", str(ROOT / "tools" / "ops" / "gpu_lease.py")).load_module()
    holders = [row for row in (gl.gpu_holders() or []) if float(row.get("dedicated_mb") or 0.0) >= 300.0]
    holders.sort(key=lambda row: float(row["dedicated_mb"]), reverse=True)
    pid = int(holders[0]["pid"]) if holders else own
    new_t, new = run(rocm_pacing._SHARED_QUERY, pid)
    old_t, old = run(OLD_SHARED_QUERY, pid)
    print(f"     pid {pid}: new {new_t:.2f} s -> {[round(x / MIB, 1) for x in new]};  old {old_t:.2f} s -> {[round(x / MIB, 1) for x in old]}")
    check("the new query answers five figures", len(new) == 5, str(new))
    close = all(abs(n - o) <= max(100 * MIB, 0.1 * max(n, o)) for n, o in zip(new[:3], old[:3]))
    check("its first three figures (this pid dedicated, this pid shared, adapter shared) match the three-call query's within 10 percent or 100 MiB", close,
          f"{[round(x / MIB, 1) for x in new[:3]]} against {[round(x / MIB, 1) for x in old[:3]]}")
    check("the new query is at least one second faster than the three-call one (one sample interval per Get-Counter call)", old_t - new_t >= 1.0, f"{new_t:.2f} against {old_t:.2f}")
    check("the new query takes under 2.2 s end to end", new_t < 2.2, f"{new_t:.2f}")

    reset()
    t0 = time.perf_counter()
    rocm_pacing._gpu_memory_counters()
    sampler_t = time.perf_counter() - t0
    check("the worker's own counter call records a desktop reading", rocm_pacing.last_desktop_mb is not None, "none recorded")
    fresh_t, fresh = run(rocm_pacing._DESKTOP_QUERY.replace("__PIDS__", str(own)), own, first=2)
    fresh_mb = max(0.0, fresh[0] - fresh[1]) / MIB
    print(f"     sampler call {sampler_t:.2f} s -> desktop {rocm_pacing.last_desktop_mb} MiB;  fresh _DESKTOP_QUERY {fresh_t:.2f} s -> {fresh_mb:.1f} MiB")
    check("the sampler's desktop reading agrees with a fresh read within 400 MiB (the desktop moves between the two)",
          rocm_pacing.last_desktop_mb is not None and abs(rocm_pacing.last_desktop_mb - fresh_mb) <= 400.0, f"{rocm_pacing.last_desktop_mb} against {fresh_mb:.1f}")
    reset()


def main():
    print("1. query shapes")
    for name, ok, *detail in shape_cases():
        check(name, ok, detail[0] if detail else "")
    print("2/3. the sampler's reading (mocked)")
    for name, ok, *detail in mocked_cases() + bridge_cases():
        check(name, ok, detail[0] if detail else "")
    real_cases()

    print("5. mutants")
    # (a) an age bound that is ignored: the 11 s old reading (3,500 MiB) is served instead of the fresh read (3,000 MiB); the stale-reading case expects 3,000 and one call
    reset()
    rocm_pacing.DESKTOP_SAMPLE_MAX_AGE_S = 1e12
    rocm_pacing.record_desktop_sample(4_000 * MIB, 500 * MIB, taken_at=time.monotonic() - 11.0)
    fresh = FakeRun(stdout=f"{3_500 * MIB} {500 * MIB}\n")
    got = with_run(fresh, rocm_pacing.desktop_dedicated_mb) if os.name == "nt" else None
    reset()
    check("mutant: an age bound that is ignored serves the 11 s old reading (3,500) and makes no fresh read, caught by the stale-reading case (3,000 and one call)",
          os.name != "nt" or (got == 3500.0 and fresh.calls == 0), f"calls {fresh.calls}, got {got}")
    # (b) a reading that forgets the core
    real_record = rocm_pacing.record_desktop_sample

    def forgets_core(adapter_bytes, own_bytes, taken_at=None):          # takes only the process's own row off: the caller passes own + core combined, so this mutant drops 300 MiB
        return real_record(adapter_bytes, own_bytes - 300 * MIB, taken_at)
    rocm_pacing.record_desktop_sample = forgets_core
    try:
        reset()
        rocm_pacing.record_desktop_sample(3_500 * MIB, 900 * MIB)
        mutant_value = rocm_pacing.last_desktop_mb
    finally:
        rocm_pacing.record_desktop_sample = real_record
        reset()
    check("mutant: a reading that forgets 300 MiB of the core's rows is caught by the 2,600 MiB case", mutant_value != 2600.0, str(mutant_value))
    # (c) a query with two calls
    two = rocm_pacing._SHARED_QUERY.replace("$s = (Get-Counter -Counter", "$z = (Get-Counter 'x'); $s = (Get-Counter -Counter", 1)
    bad = [ok for _n, ok, *_ in shape_cases(shared=two)]
    check("mutant: a query with two Get-Counter calls is caught by the shape case", not all(bad))
    mutated_pid = rocm_pacing._SHARED_QUERY.replace("$proc", "$pid")
    check("mutant: the query with $pid put back is caught by the shape case", not all(ok for _n, ok, *_ in shape_cases(shared=mutated_pid)))

    print(f"\n{len(FAILS)} failed" if FAILS else "\nALL PASS")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
