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
from contextlib import redirect_stdout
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
    try:
        with redirect_stdout(out):
            code = rp.main()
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
finally:
    shutil.rmtree(BASE, ignore_errors=True)

print(f"\n[{PASSED} PASS / {FAILED} FAIL]")
sys.exit(1 if FAILED else 0)
