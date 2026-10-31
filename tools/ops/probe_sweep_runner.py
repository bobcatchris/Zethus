r"""QA probe for tools/ops/run_probes.py: what the CPU sweep runs, what it skips, and what its receipt says about each (Z-240).

The first full sweep (2026-10-31 09:14, 84 probes) went red on ten. Three of the ten were files the sweep should never have run:
`probe_manual_unload.py` and `probe_prompt_plus_coldstart.py` await `state.ensure_worker()`, which starts the engine's real worker and
asserts that it is ready (a host with no card cannot make it so), and `probe_lora_route_truth_ui.mjs` is the helper of a python probe
and answers `usage:` when run bare. A sweep that is red for reasons like those teaches the swarm to read a red sweep as noise.

    A. the tree as it is: the named files are classed skip, every name the skip lists carry is a file that exists, and no probe that
       awaits the real worker is classed as a CPU probe (the call is found, not only the names)
    B. a synthetic tree through main(): plain and red python probes run and are counted, a torch importer and a real-worker probe are
       skipped with their reasons and never run, a fake worker is not a real one, a helper `.mjs` is skipped as "helper" and never run,
       a plain `.mjs` runs
    C. --only narrows the studio probes as it narrows the python ones
    D. the GPU queue guard (Z-228), against a queue of the probe's own: a probe is held while a lease or a job exists and runs on when
       both are gone; --timeout counts the seconds a probe ran (a probe past its running budget is still killed); a probe that FAILED
       while it was held is run once more and the second run is the verdict, a failure that was never held is not run again, a real
       failure stays red; a queue that never clears aborts the sweep (exit 3, the probes after it not run); --no-yield, --yield-temp;
       no psutil is a refusal, not an unguarded sweep

    python tools/ops/probe_sweep_runner.py
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"

spec = importlib.util.spec_from_file_location("run_probes_under_test", OPS / "run_probes.py")
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)

PASSED = FAILED = 0


def check(ok: bool, name: str, detail: str = "") -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print(f"PASS  {name}")
    else:
        FAILED += 1
        print(f"FAIL  {name}   {detail}")


def sweep(argv: list[str]) -> tuple[int, str, dict | None]:
    """main() of the runner against the synthetic tree: its exit code, what it printed, and the receipt it wrote (None if none)."""
    saved = sys.argv
    sys.argv = ["run_probes.py", *argv]
    out = io.StringIO()
    code = -1
    try:
        with redirect_stdout(out):
            code = rp.main()
    except Exception as exc:                                    # noqa: BLE001  a runner that crashes fails the checks that read its code, by name
        out.write(f"\n[sweep() crashed] {type(exc).__name__}: {exc}\n")
        traceback.print_exc(file=sys.stderr)
    finally:
        sys.argv = saved
    receipts = sorted(rp.RECEIPTS.glob("*_probe_sweep.json")) if rp.RECEIPTS.is_dir() else []
    payload = json.loads(receipts[-1].read_text(encoding="utf-8")) if receipts else None
    for path in receipts:
        path.unlink()
    return code, out.getvalue(), payload


# -- A. the tree as it is -------------------------------------------------------------------------------------------
print("[A] the real tools/ops tree")
for name in ("probe_manual_unload.py", "probe_prompt_plus_coldstart.py", "probe_int8_kernels.py", "probe_prompt_plus.py", "probe_core_live.py"):
    check((OPS / name).is_file() and rp.classify(OPS / name) == "gpu", f"{name} is classed gpu, so the sweep skips it")

listed = sorted(rp.ALWAYS_SKIP | rp.HELPERS)
missing = [name for name in listed if not (OPS / name).is_file()]
check(not missing, "every name the skip lists carry is a file in tools/ops (a renamed probe must not leave a dead name behind)",
      f"missing: {missing}")
check(all(name.endswith(".mjs") for name in rp.HELPERS),
      "the helper list holds node files only (classify() does not read it: a python helper would be run as a probe)",
      str(sorted(rp.HELPERS)))
check({"probe_model_list.mjs", "probe_lora_route_truth_ui.mjs"} <= rp.HELPERS,
      "the two helpers the first sweep ran bare are on the list (probe_model_list.mjs, probe_lora_route_truth_ui.mjs)")

check(rp.classify(Path(__file__)) == "cpu", "this probe is itself a CPU probe the sweep runs (its fixtures do not read as a real-worker call)",
      rp.classify(Path(__file__)))
own_call = re.compile(r"await\s+state\.ensure_worker\(")
worker = [path for path in sorted(OPS.glob("probe_*.py")) if own_call.search(path.read_text(encoding="utf-8", errors="ignore"))]
check(len(worker) >= 2 and all(rp.classify(path) == "gpu" for path in worker),
      "every probe in tools/ops that awaits state.ensure_worker() is classed gpu (found by its call, not only by name)",
      ", ".join(f"{path.name}={rp.classify(path)}" for path in worker))
check(all(rp.classify(path) != "gpu" for path in (OPS / "probe_nullable_contract.py", OPS / "probe_land.py") if path.is_file()),
      "a probe that only defines or mentions a worker is still a CPU probe (probe_nullable_contract, probe_land)")

# -- B. a synthetic tree through main() --------------------------------------------------------------------------------
print("[B] a synthetic tree through the runner")
BASE = ROOT / "Temp" / f"probe_sweep_runner_{os.getpid()}"
shutil.rmtree(BASE, ignore_errors=True)
SYN = BASE / "tools" / "ops"
SYN.mkdir(parents=True)
# The sweep holds its probes while a GPU lease or job exists (Z-228). Every sweep below looks at a queue of this probe's own, so none of
# it depends on, or waits for, the real one (a real lease is held while this runs whenever Cursor measures something).
QUEUE = BASE / "Temp"
QUEUE.mkdir()
SAVED_QUEUE_ENV = os.environ.get("ZETHUS_GPU_TEMP")
os.environ["ZETHUS_GPU_TEMP"] = str(QUEUE)
try:
    (SYN / "probe_a_plain.py").write_text('print("3 PASS / 0 FAIL")\n', encoding="utf-8")
    (SYN / "probe_b_red.py").write_text('print("1 PASS / 2 FAIL")\nraise SystemExit(1)\n', encoding="utf-8")
    (SYN / "probe_c_torch.py").write_text('import torch\nraise SystemExit("the sweep must never run this")\n', encoding="utf-8")
    # the call is built from two pieces so that this file does not contain it: the sweep would class THIS probe as a real-worker probe
    (SYN / "probe_d_worker.py").write_text(
        "async def run(state):\n    ready = await state." + "ensure_worker(timeout=1.0)\n    assert ready\n\n"
        'raise SystemExit("the sweep must never run this")\n', encoding="utf-8")
    (SYN / "probe_e_fake.py").write_text(
        'class Fake:\n    async def ensure_worker(self):\n        return True\n\nprint("2 PASS / 0 FAIL")\n', encoding="utf-8")
    (SYN / "probe_model_list.mjs").write_text('console.log("usage: node probe_model_list.mjs <handoff.json>");\nprocess.exit(2);\n', encoding="utf-8")
    (SYN / "probe_desktop_window.mjs").write_text("process.exit(3);\n", encoding="utf-8")
    (SYN / "probe_f_node.mjs").write_text('console.log("[PASS] a studio probe");\nprocess.exit(0);\n', encoding="utf-8")

    rp.ROOT, rp.PROBE_DIR, rp.RECEIPTS = BASE, SYN, BASE / "outputs" / "receipts"
    has_node = shutil.which("node") is not None

    code, out, receipt = sweep(["--wip", "--node", "--timeout", "60"] if has_node else ["--wip", "--timeout", "60"])
    check(receipt is not None and code == 1 and receipt["verdict"] == "FAIL", "the red probe makes the sweep red (exit 1, verdict FAIL)",
          f"exit {code}: {out[-300:]}")
    ran = sorted(entry["probe"] for entry in (receipt or {}).get("results", []))
    expected_ran = ["probe_a_plain.py", "probe_b_red.py", "probe_e_fake.py"] + (["probe_f_node.mjs"] if has_node else [])
    check(ran == sorted(expected_ran), "it ran the plain, the red and the fake-worker python probes (and the plain studio probe)",
          f"ran {ran}")
    check(receipt is not None and receipt["ran"] == len(expected_ran) and receipt["failed"] == 1,
          "the receipt counts what ran and what failed", str({k: (receipt or {}).get(k) for k in ("ran", "failed")}))
    reasons = {entry["probe"]: entry["reason"] for entry in (receipt or {}).get("skipped", [])}
    check(reasons.get("probe_c_torch.py") == "torch", "a probe that imports torch is skipped as 'torch'", str(reasons))
    check(reasons.get("probe_d_worker.py") == "gpu", "a probe that awaits the real worker is skipped as 'gpu' though no list names it", str(reasons))
    check("probe_e_fake.py" not in reasons and "probe_e_fake.py" in ran,
          "a probe that only defines an ensure_worker of its own is not a real-worker probe: it ran", str(reasons))
    if has_node:
        check(reasons.get("probe_model_list.mjs") == "helper", "a helper .mjs is skipped as 'helper' (the first sweep called it gpu or ran it bare)", str(reasons))
        check(reasons.get("probe_desktop_window.mjs") == "gpu", "the studio probe that needs a live window is skipped as 'gpu'", str(reasons))
        check("probe_model_list.mjs" not in ran and "probe_desktop_window.mjs" not in ran, "neither of them was run", f"ran {ran}")
        counted = {entry["probe"]: entry["counts"] for entry in (receipt or {}).get("results", [])}
        check(counted.get("probe_a_plain.py") == "3 pass / 0 fail" and counted.get("probe_b_red.py") == "1 pass / 2 fail",
              "the receipt keeps each probe's own counts", str(counted))
    else:
        print("[SKIP] node is not on PATH: the studio-probe checks are not run")
    check(not any(entry["probe"] in ("probe_c_torch.py", "probe_d_worker.py") for entry in (receipt or {}).get("results", [])),
          "neither the torch importer nor the real-worker probe was run")

    # -- C. --only narrows the studio probes too ------------------------------------------------------------------------
    print("[C] --only")
    if has_node:
        code, out, receipt = sweep(["--wip", "--node", "--only", "probe_f", "--timeout", "60"])
        got = [entry["probe"] for entry in (receipt or {}).get("results", [])]
        check(code == 0 and got == ["probe_f_node.mjs"], "--only probe_f --node runs the one studio probe and no other (it used to run every .mjs)",
              f"exit {code}, ran {got}")
        check(receipt is not None and receipt["skipped"] == [], "...and lists no skip for the files it filtered out",
              str((receipt or {}).get("skipped")))
        code, out, receipt = sweep(["--wip", "--node", "--only", "model_list", "--timeout", "60"])
        check(code == 2 and "[no probes selected]" in out and receipt is None,
              "--only on a helper selects nothing: the helper is not run (exit 2, no receipt)", f"exit {code}: {out[-200:]}")
    code, out, receipt = sweep(["--wip", "--only", "probe_a_plain,probe_b_red", "--timeout", "60"])
    check(code == 1 and sorted(e["probe"] for e in (receipt or {}).get("results", [])) == ["probe_a_plain.py", "probe_b_red.py"],
          "--only still narrows the python probes by substring", f"exit {code}")

    # -- D. the GPU queue guard (Z-228) ---------------------------------------------------------------------------------------
    print("[D] the GPU queue guard")
    SYN_D = BASE / "tree_d" / "tools" / "ops"
    SYN_D.mkdir(parents=True)
    STATE = BASE / "d_state"
    probe_prelude = ("import os, pathlib, time\nd = pathlib.Path(os.environ['SWEEP_D_DIR'])\n"
                     "def count(name):\n    f = d / name\n    n = int(f.read_text()) + 1 if f.exists() else 1\n    f.write_text(str(n))\n    return n\n")
    (SYN_D / "probe_h_stamp.py").write_text(
        probe_prelude + "(d / 'h_started.txt').write_text(f'{time.time():.3f}')\ntime.sleep(float(os.environ.get('SWEEP_D_SLEEP', '0.3')))\n"
        "(d / 'h_ended.txt').write_text(f'{time.time():.3f}')\nprint('1 PASS / 0 FAIL')\n", encoding="utf-8")
    # a timing probe: it fails when its own 1 s sleep took 2 s or more of wall time, which is what a hold in the middle does to it
    (SYN_D / "probe_i_clock.py").write_text(
        probe_prelude + "n = count('i_runs.txt')\n(d / f'i_run{n}_started.txt').write_text('x')\nt0 = time.monotonic()\ntime.sleep(1.0)\n"
        "took = time.monotonic() - t0\nok = took < 2.0\nprint(('1 PASS / 0 FAIL' if ok else '0 PASS / 1 FAIL') + f' (slept 1.0 s, took {took:.1f} s)')\n"
        "raise SystemExit(0 if ok else 1)\n", encoding="utf-8")
    (SYN_D / "probe_j_red.py").write_text(
        probe_prelude + "count('j_runs.txt')\nprint('0 PASS / 1 FAIL')\nraise SystemExit(1)\n", encoding="utf-8")
    (SYN_D / "probe_k_second.py").write_text(
        probe_prelude + "(d / 'k_started.txt').write_text('x')\nprint('1 PASS / 0 FAIL')\n", encoding="utf-8")
    rp.ROOT, rp.PROBE_DIR, rp.RECEIPTS = BASE / "tree_d", SYN_D, BASE / "tree_d" / "outputs" / "receipts"
    os.environ["SWEEP_D_DIR"] = str(STATE)

    def fresh(sleep: str = "0.3") -> None:
        shutil.rmtree(STATE, ignore_errors=True)
        STATE.mkdir(parents=True)
        os.environ["SWEEP_D_SLEEP"] = sleep
        (QUEUE / "gpu.lock").unlink(missing_ok=True)

    def put_lease(pid: int | None = None) -> None:
        data = {"agent": "gpu-daemon", "task": "a probe job", "ttl_minutes": 15,
                "start": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if pid is not None:
            data["pid"] = pid
        (QUEUE / "gpu.lock").write_text(json.dumps(data), encoding="utf-8")

    def drop_lease() -> None:
        (QUEUE / "gpu.lock").unlink(missing_ok=True)

    def start_sweep(argv: list[str]):
        """The sweep on a thread, so the queue can be moved while it works. Nothing prints on this thread until it is joined:
        sweep() redirects stdout for the whole process."""
        box: dict = {}
        thread = threading.Thread(target=lambda: box.update(r=sweep(argv)), daemon=True)
        thread.start()
        return thread, box

    def finished(thread, box) -> tuple[int | None, str, dict | None]:
        thread.join(90)
        return box.get("r", (None, "", None))

    def wait_for(path: Path, timeout: float = 60.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end and not path.exists():
            time.sleep(0.05)
        return path.exists()

    def entry_of(receipt: dict | None, name: str) -> dict:
        return next((e for e in (receipt or {}).get("results", []) if e["probe"] == name), {})

    def runs(name: str) -> int:
        f = STATE / name
        return int(f.read_text()) if f.exists() else 0

    # every sweep here ends within --yield-max-wait even when the guard under test is broken (a hold that never ends is an ABORTED sweep and a red check,
    # not a hung probe with a sweep thread left behind); the probes sleep 0.3 to 2 s, so a 20 s running budget is generous, and a probe a broken guard
    # leaves frozen costs 20 s, not a minute
    base_argv = ["--wip", "--timeout", "20", "--yield-poll", "0.2", "--yield-max-wait", "25"]

    # D1: a lease at the start holds the probe; it runs when the lease is gone
    fresh()
    put_lease(os.getpid())
    thread, box = start_sweep([*base_argv, "--only", "probe_h_stamp"])
    time.sleep(3.0)
    ran_early = (STATE / "h_started.txt").exists()
    t_off = time.time()
    drop_lease()
    code, out, receipt = finished(thread, box)
    entry = entry_of(receipt, "probe_h_stamp.py")
    check(not ran_early, "a live lease at the start: the probe executes nothing for 3 s")
    check(code == 0 and entry.get("verdict") == "PASS" and (STATE / "h_started.txt").exists()
          and float((STATE / "h_started.txt").read_text()) >= t_off - 0.3,
          "...then it runs to a PASS as soon as the lease is gone", f"exit {code}: {out[-300:]}")
    check(entry.get("pauses") == 1 and entry.get("paused_s", 0) >= 2.0 and any("lease held by gpu-daemon" in r for r in entry.get("pause_reasons", [])),
          "the entry says it was held: one pause of at least 2 s, the lease named", str(entry))
    check(entry.get("seconds", 99) < 1.5, "`seconds` is the running time: the 3 s wait is not in it", str(entry.get("seconds")))
    yblock = (receipt or {}).get("yield", {})
    check(yblock.get("enabled") is True and yblock.get("pauses") == 1 and yblock.get("probes_held") == ["probe_h_stamp.py"]
          and yblock.get("reruns") == [] and Path(yblock.get("temp", "")) == QUEUE and "[yield]" in out and "(held " in out,
          "the receipt's yield block names the guard, the queue, the totals and the probe that was held; the run printed it", str(yblock))

    # D2: a hold in the middle of a run does not use up the timeout
    fresh("2.0")
    thread, box = start_sweep(["--wip", "--timeout", "4", "--yield-poll", "0.2", "--yield-max-wait", "25", "--only", "probe_h_stamp"])
    started = wait_for(STATE / "h_started.txt")
    time.sleep(0.4)
    put_lease(os.getpid())
    time.sleep(6.0)                                                 # longer than the whole 4 s budget, all of it spent held
    drop_lease()
    code, out, receipt = finished(thread, box)
    entry = entry_of(receipt, "probe_h_stamp.py")
    check(started and code == 0 and entry.get("verdict") == "PASS" and (STATE / "h_ended.txt").exists(),
          "held 6 s in the middle of a run against --timeout 4: the probe finishes and passes (the hold is not running time)", f"exit {code}: {entry}")
    check(entry.get("paused_s", 0) >= 5.0 and entry.get("seconds", 99) < 4.0, "held at least 5 s, ran under 4 s", str(entry))

    # D3: a probe past its running budget is still killed, and what it was going to write never appears
    fresh("30")
    t0 = time.monotonic()
    code, out, receipt = sweep(["--wip", "--timeout", "2", "--yield-poll", "0.2", "--only", "probe_h_stamp"])
    took = time.monotonic() - t0
    entry = entry_of(receipt, "probe_h_stamp.py")
    time.sleep(1.0)
    check(code == 1 and entry.get("verdict") == "FAIL" and "TIMEOUT after 2s" in str(entry.get("tail"))
          and took < 15 and not (STATE / "h_ended.txt").exists(),
          "no hold, a probe that outlives --timeout 2: FAIL as TIMEOUT within seconds, its tree killed (it never wrote its end marker)",
          f"exit {code}, {took:.1f} s: {entry}")

    # D4: a probe that failed while held is run once more, and the second run is the verdict
    fresh()
    thread, box = start_sweep([*base_argv, "--only", "probe_i_clock"])
    started = wait_for(STATE / "i_run1_started.txt")
    time.sleep(0.3)
    put_lease(os.getpid())
    time.sleep(3.0)
    drop_lease()
    code, out, receipt = finished(thread, box)
    entry = entry_of(receipt, "probe_i_clock.py")
    first = entry.get("rerun", {}).get("first", {})
    check(started and code == 0 and entry.get("verdict") == "PASS" and runs("i_runs.txt") == 2 and receipt["failed"] == 0,
          "a timing probe frozen in the middle of its window fails; it is run again, and the second run, not held, is the verdict (PASS, run twice)",
          f"exit {code}, runs {runs('i_runs.txt')}: {entry}")
    check(first.get("verdict") == "FAIL" and first.get("pauses") == 1 and first.get("paused_s", 0) >= 2.0 and entry.get("pauses") == 0
          and "first run failed while the GPU queue was holding it" in entry.get("rerun", {}).get("reason", ""),
          "the entry keeps the first outcome (FAIL, held once, 2+ s) beside the second (not held) and says why it ran twice", str(entry.get("rerun")))
    check((receipt or {}).get("yield", {}).get("reruns") == ["probe_i_clock.py"] and "re-run" in out,
          "the receipt's yield block lists the probe that was re-run, and the run printed it", str((receipt or {}).get("yield")))

    # D5: a failure that was never held is not run again
    fresh()
    code, out, receipt = sweep([*base_argv, "--only", "probe_j_red"])
    entry = entry_of(receipt, "probe_j_red.py")
    check(code == 1 and entry.get("verdict") == "FAIL" and "rerun" not in entry and runs("j_runs.txt") == 1 and entry.get("pauses") == 0,
          "a red probe the guard never held: run once, red, no re-run, no pauses", f"exit {code}, runs {runs('j_runs.txt')}: {entry}")

    # D6: a real failure stays red after its one re-run, and it is only one
    fresh()
    put_lease(os.getpid())
    thread, box = start_sweep([*base_argv, "--only", "probe_j_red"])
    time.sleep(2.0)
    drop_lease()
    code, out, receipt = finished(thread, box)
    entry = entry_of(receipt, "probe_j_red.py")
    check(code == 1 and entry.get("verdict") == "FAIL" and runs("j_runs.txt") == 2 and entry.get("rerun", {}).get("first", {}).get("verdict") == "FAIL"
          and receipt["failed"] == 1,
          "a probe that is red held and red again is red: exactly two runs, the verdict is FAIL, the sweep is red",
          f"exit {code}, runs {runs('j_runs.txt')}: {entry}")

    # D7: --no-yield runs beside a live lease, and the receipt says so
    fresh()
    put_lease(os.getpid())
    t0 = time.monotonic()
    code, out, receipt = sweep([*base_argv, "--only", "probe_h_stamp", "--no-yield"])
    took = time.monotonic() - t0
    drop_lease()
    entry = entry_of(receipt, "probe_h_stamp.py")
    check(code == 0 and took < 30 and (receipt or {}).get("yield") == {"enabled": False} and "pauses" not in entry and "paused_s" not in entry,
          "--no-yield beside a live lease: the probe runs at once, the receipt says enabled False, the entry has no pause keys",
          f"exit {code}, {took:.1f} s: {(receipt or {}).get('yield')}")

    # D8: a queue that never clears aborts the sweep
    fresh()
    put_lease(os.getpid())
    t0 = time.monotonic()
    code, out, receipt = sweep([*base_argv, "--only", "probe_h_stamp,probe_k_second", "--yield-max-wait", "1.5"])
    took = time.monotonic() - t0
    drop_lease()
    entry = entry_of(receipt, "probe_h_stamp.py")
    check(code == 3 and (receipt or {}).get("verdict") == "ABORTED" and (receipt or {}).get("aborted", {}).get("probe") == "probe_h_stamp.py"
          and "[ABORTED]" in out and took < 60,
          "--yield-max-wait 1.5 against a lease nobody releases: the sweep ends ABORTED (exit 3) at the first probe, and says which",
          f"exit {code}, {took:.1f} s: {str((receipt or {}).get('aborted'))}")
    check(len((receipt or {}).get("results", [])) == 1 and entry.get("expired") is True and entry.get("verdict") == "FAIL" and entry.get("exit") == 124
          and not (STATE / "h_started.txt").exists() and not (STATE / "k_started.txt").exists(),
          "the held probe is stopped (FAIL, expired, exit 124), the probe after it never ran, and neither executed one instruction", str(entry))

    # D9: --yield-temp names the queue to watch
    fresh()
    put_lease(os.getpid())
    elsewhere = BASE / "other_queue"
    elsewhere.mkdir()
    code, out, receipt = sweep([*base_argv, "--only", "probe_h_stamp", "--yield-temp", str(elsewhere)])
    drop_lease()
    check(code == 0 and Path((receipt or {}).get("yield", {}).get("temp", "")) == elsewhere and entry_of(receipt, "probe_h_stamp.py").get("pauses") == 0,
          "--yield-temp: the lease in the default queue is not looked at, the probe is not held, the receipt names the queue it watched",
          f"exit {code}: {(receipt or {}).get('yield')}")

    # D10: without psutil the sweep refuses and runs nothing
    fresh()
    real_loader = rp.load_gpu_yield
    rp.load_gpu_yield = lambda: (None, "psutil is not installed in this interpreter")
    try:
        code, out, receipt = sweep([*base_argv, "--only", "probe_h_stamp"])
        refused = (code, "--no-yield" in out and "psutil" in out, receipt is None, (STATE / "h_started.txt").exists())
        code, out, receipt = sweep([*base_argv, "--only", "probe_h_stamp", "--no-yield"])
        unguarded = (code, (receipt or {}).get("yield"))
    finally:
        rp.load_gpu_yield = real_loader
    check(refused == (2, True, True, False),
          "without psutil the sweep exits 2 naming psutil and --no-yield, writes no receipt and runs nothing (never silently unguarded)", str(refused))
    check(unguarded == (0, {"enabled": False}), "...and with --no-yield the same sweep runs, the receipt saying enabled False", str(unguarded))
    gy, why = rp.load_gpu_yield()
    check(gy is not None and why is None and hasattr(gy, "run_held"),
          "in this interpreter (psutil installed) the loader returns the module that has run_held", str(why))
finally:
    if SAVED_QUEUE_ENV is None:
        os.environ.pop("ZETHUS_GPU_TEMP", None)
    else:
        os.environ["ZETHUS_GPU_TEMP"] = SAVED_QUEUE_ENV
    shutil.rmtree(BASE, ignore_errors=True)

print(f"\n[{PASSED} PASS / {FAILED} FAIL]")
sys.exit(1 if FAILED else 0)
