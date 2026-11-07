"""Z-662 probe: the gateway's VRAM readings after a release or a crash (`backend/app/main.py`).

The hub stores each VRAM figure once, labelled `live` with age 0.0 when its event arrived, and nothing re-aged it. After a
manual release (Z-649) the worker that measured the figure was gone, but health still served the figure as `live`, and the
Studio pill reads it. This probe drives the real `system_health()` and `manual_unload()` (the release path, with
`core_process.release_engine` stood in) against a stand-in worker whose liveness it sets, and reads what the gateway said.

    1  a dead worker (a release or a crash) reads its stored figure as released: every VRAM number null, source `released`,
       the age from the stored timestamp; `status` stays `degraded` and `worker_pid` is untouched (the W6 leg's pid chain
       depends on it)
    2  a live worker re-judges a 60 s old `live` figure as `last_sample`, with the age recomputed at read time
    3  a live worker keeps `live` for a figure 5 s old
    4  no stored figure: the VRAM fields stay empty (a cold gateway is unchanged)
    5  a live worker keeps a `last_sample` label as stored
    6  a release that leaves the worker up (a pending unload) keeps the stored figure
    7  a release that ends the worker clears the stored figure, so the next health reads no VRAM number
    8  the gateway stays torch-free

Mutants (main.py edited in a child run each, and each must turn the named cases red):
    release clears always -> 6;  release keeps the figure -> 7;  live never re-aged -> 2;
    dead worker keeps numbers -> 1;  dead worker reads live -> 1

Hygiene only: the gateway's readings against a stand-in worker; no engine, no card, no GPU process.
Run with the project interpreter (backend\\.venv\\Scripts\\python.exe when present).
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import subprocess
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

PID = 34096
OS_MB = 3689.1
results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


# ---------------------------------------------------------------------------------------- the gateway
MUTANTS: dict[str, tuple[list[tuple[str, str]], list[str], str]] = {
    "release clears always": (
        [("        if not state.worker_alive():\n            # Z-662: the figure belongs to the process",
          "        if True:\n            # Z-662: the figure belongs to the process")],
        ["6"], "a pending unload that leaves the worker up loses its figure"),
    "release keeps the figure": (
        [("        if not state.worker_alive():\n            # Z-662: the figure belongs to the process",
          "        if False:\n            # Z-662: the figure belongs to the process")],
        ["7"], "a release that ends the worker keeps the released process's figure"),
    "live never re-aged": (
        [('    if source == "live" and (age is None or age > VRAM_OS_LIVE_WINDOW_S):',
          "    if False:")],
        ["2"], "a stored live label kept forever, the hub's ingest-time reading"),
    "dead worker keeps numbers": (
        [('        return {"vram_dedicated_mb": None, "vram_dedicated_effective_mb": None, "vram_dedicated_os_mb": None,',
          '        return {"vram_dedicated_mb": stored.get("vram_dedicated_mb"), '
          '"vram_dedicated_effective_mb": stored.get("vram_dedicated_effective_mb"), '
          '"vram_dedicated_os_mb": stored.get("vram_dedicated_os_mb"),')],
        ["1"], "the dead process's numbers served as numbers"),
    "dead worker reads live": (
        [('    if not state.worker_alive():\n        return {"vram_dedicated_mb": None',
          '    if False:\n        return {"vram_dedicated_mb": None')],
        ["1"], "a dead worker judged by the stored label, not by its liveness"),
}


def load_gateway(mutant: str | None):
    import app  # noqa: F401  (the package)
    path = BACKEND / "app" / "main.py"
    src = path.read_text(encoding="utf-8")
    if mutant:
        for old, new in MUTANTS[mutant][0]:
            assert src.count(old) == 1, f"mutant {mutant!r}: the text it edits is not in main.py once: {old[:60]!r}"
            src = src.replace(old, new)
    spec = importlib.util.spec_from_loader("app.main", loader=None, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules["app.main"] = module
    exec(compile(src, str(path), "exec"), module.__dict__)
    return module


# ---------------------------------------------------------------------------------------- stand-in worker
class FakeProc:
    def __init__(self, pid: int, alive: bool):
        self.pid = pid
        self._alive = alive

    def is_alive(self) -> bool:
        return self._alive

    def join(self, timeout=None):
        return None


def stored(age_s: float, source: str = "live", os_mb: float = OS_MB) -> dict:
    return {"vram_dedicated_mb": 3000.0, "vram_dedicated_os_mb": os_mb, "vram_dedicated_os_source": source,
            "vram_dedicated_os_age_s": 0.0, "vram_dedicated_effective_mb": max(3000.0, os_mb),
            "vram_shared_mb": 0.0, "ts": time.time() - age_s}


def set_state(gw, worker_alive: bool, figure: dict | None) -> None:
    st = gw.state
    st.proc = FakeProc(PID, worker_alive)
    st.hub.state["last_vram"] = figure
    st.hub.state["worker"] = {"gpu": "AMD Radeon RX 7900 XTX", "hip": "stand-in"}
    st.active_job_id = None
    st.unloading = False


def health(gw) -> dict:
    return asyncio.run(gw.system_health())


def run_cases(mutant: str | None) -> None:
    gw = load_gateway(mutant)
    check("8 the gateway stays torch-free", "torch" not in sys.modules)

    # 1: a dead worker reads its figure as released
    set_state(gw, False, stored(120.0))
    h = health(gw)
    age = h.get("vram_dedicated_os_age_s")
    check("1 a dead worker: every VRAM number null, source released, age from the stored ts, status degraded, worker_pid untouched",
          h.get("status") == "degraded" and h.get("worker_pid") == PID
          and h.get("vram_dedicated_os_mb") is None and h.get("vram_dedicated_used_mb") is None
          and h.get("vram_dedicated_runtime_mb") is None and h.get("vram_shared_mb") is None
          and h.get("vram_dedicated_os_source") == "released" and age is not None and 118.0 <= age <= 125.0,
          f"status={h.get('status')} pid={h.get('worker_pid')} os={h.get('vram_dedicated_os_mb')} "
          f"used={h.get('vram_dedicated_used_mb')} source={h.get('vram_dedicated_os_source')} age={age}")

    # 2: a live worker re-judges an old live figure
    set_state(gw, True, stored(60.0))
    h = health(gw)
    age = h.get("vram_dedicated_os_age_s")
    check("2 a live worker: a 60 s old live figure reads last_sample, age recomputed, number kept",
          h.get("vram_dedicated_os_source") == "last_sample" and h.get("vram_dedicated_os_mb") == OS_MB
          and age is not None and 58.0 <= age <= 65.0 and h.get("vram_dedicated_used_mb") == OS_MB,
          f"source={h.get('vram_dedicated_os_source')} age={age} os={h.get('vram_dedicated_os_mb')}")

    # 3: a fresh figure stays live
    set_state(gw, True, stored(5.0))
    h = health(gw)
    age = h.get("vram_dedicated_os_age_s")
    check("3 a live worker: a 5 s old live figure reads live",
          h.get("vram_dedicated_os_source") == "live" and age is not None and 3.0 <= age <= 10.0,
          f"source={h.get('vram_dedicated_os_source')} age={age}")

    # 4: no stored figure
    set_state(gw, True, None)
    h = health(gw)
    check("4 no stored figure: the VRAM fields stay empty",
          h.get("vram_dedicated_os_source") is None and h.get("vram_dedicated_os_mb") is None
          and h.get("vram_dedicated_used_mb") is None and h.get("vram_dedicated_os_age_s") is None,
          f"source={h.get('vram_dedicated_os_source')} os={h.get('vram_dedicated_os_mb')}")

    # 5: a last_sample label stays as stored
    set_state(gw, True, stored(5.0, source="last_sample"))
    h = health(gw)
    check("5 a live worker keeps a stored last_sample label",
          h.get("vram_dedicated_os_source") == "last_sample", f"source={h.get('vram_dedicated_os_source')}")

    # 6 and 7: the release path
    async def fake_release_leaves_up(worker_unload, worker_alive):
        gw.state.proc._alive = True                     # a pending unload: the worker is still up
        return {"status": "unload_pending", "unloaded": None}

    async def fake_release_ends(worker_unload, worker_alive):
        gw.state.proc._alive = False                    # the release ends the worker
        return {"status": "unloaded", "unloaded": True}

    original = gw.core_process.release_engine
    try:
        set_state(gw, True, stored(2.0))
        gw.core_process.release_engine = fake_release_leaves_up
        asyncio.run(gw.manual_unload())
        kept = gw.state.hub.state.get("last_vram")
        check("6 a release that leaves the worker up keeps the stored figure",
              kept is not None and kept.get("vram_dedicated_os_mb") == OS_MB,
              f"last_vram={'kept' if kept else 'cleared'}")

        set_state(gw, True, stored(2.0))
        gw.core_process.release_engine = fake_release_ends
        asyncio.run(gw.manual_unload())
        cleared = gw.state.hub.state.get("last_vram")
        h = health(gw)
        check("7 a release that ends the worker clears the figure: the next health reads no VRAM number",
              cleared is None and h.get("vram_dedicated_os_mb") is None and h.get("vram_dedicated_used_mb") is None
              and h.get("vram_dedicated_os_source") is None,
              f"last_vram={'cleared' if cleared is None else 'kept'} source={h.get('vram_dedicated_os_source')}")
    finally:
        gw.core_process.release_engine = original

    red = [n for n, ok in results if not ok]
    if mutant is not None:
        print("MUTANT_RESULT " + json.dumps({"mutant": mutant, "red": red}), flush=True)


def main() -> int:
    if "--mutant" in sys.argv:
        run_cases(sys.argv[sys.argv.index("--mutant") + 1])
        return 0

    run_cases(None)
    print("\n-- mutants: each child runs the gateway with one edit and must go red on the named cases --")
    env_ok = True
    for name, (_edits, expected, what) in MUTANTS.items():
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mutant", name],
                              capture_output=True, text=True, timeout=300)
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("MUTANT_RESULT ")), None)
        if line is None:
            env_ok = False
            print(f"[FAIL] mutant {name!r}: the child printed no result ({proc.stderr.strip()[-300:]})", flush=True)
            continue
        red = json.loads(line[len("MUTANT_RESULT "):])["red"]
        caught = all(any(r.startswith(f"{case} ") for r in red) for case in expected)
        results.append((f"mutant {name!r} turns {expected} red", caught))
        print(f"[{'PASS' if caught else 'FAIL'}] mutant {name!r} turns {expected} red - {what}"
              f" (red: {len(red)})", flush=True)
        env_ok = env_ok and caught

    passed = sum(1 for _, ok in results if ok)
    print(f"\n{passed} of {len(results)} hold")
    return 0 if env_ok and all(ok for _, ok in results) else 1


if __name__ == "__main__":
    sys.exit(main())
