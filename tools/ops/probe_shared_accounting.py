"""CPU-only probe: how the shared-GPU-memory law reads the engine process (Z-026, owner msg-007).

    spill = raw process shared memory - (pinned host memory held + 256 MiB floor)

Feeds `backend/app/engine/shared_accounting.py` the readings measured in Z-020 (Eros, LTX 2.5 and FL2VA
held 576 to 1,232 MB of pinned memory under a raw 699 to 1,356 MB) plus the cases that must still fail,
and checks the wiring around it. No GPU, no torch, no gateway:

    python tools/ops/probe_shared_accounting.py

With --live it also reads the real Windows counter and the real pinned allocator through
`rocm_pacing.vram_probe()`: 1 GiB of pinned staging memory must read 0.0 spill, and 700 MiB mapped
for the GPU behind the allocator's back must read as spill. That one needs the card and no engine
running (Rule 1), and the interpreter of the engine's environment:

    powershell -File tools\\ops\\stop_backend.ps1
    backend\\.venv\\Scripts\\python.exe tools\\ops\\probe_shared_accounting.py --live
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app import config  # noqa: E402
from app.engine import shared_accounting as acct  # noqa: E402

failures = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def spill(raw, before, after=None, **kw):
    return acct.spill_mb(raw, before, before if after is None else after, **kw)


def near(a: float, b: float) -> bool:
    return abs(a - b) < 1e-6


# ---- the numbers measured in Z-020 must read as 0.0 spill
check("H3 FL2VA int8 (raw 1,356.1, held 1,232.0) reads 0.0", spill(1356.1, 1232.0) == 0.0, f"{spill(1356.1, 1232.0)}")
check("H3 FL2VA cancelled-job carry-over (raw 1,356.1, held 1,232.0) on any later job reads 0.0", spill(1356.1, 1232.0) == 0.0)
check("H3 Eros (raw 712.4, held 608.0) reads 0.0", spill(712.4, 608.0) == 0.0)
check("LTX 2.5 (raw 698.8, held 576.0) reads 0.0", spill(698.8, 576.0) == 0.0)
check("the allowance is the pinned figure plus the floor", near(acct.allowance_mb(1232.0, 1232.0), 1232.0 + 256.0),
      f"{acct.allowance_mb(1232.0, 1232.0)}")
check("the approved floor is 256 MiB", config.VRAM_SHARED_FLOOR_MB == 256.0, f"{config.VRAM_SHARED_FLOOR_MB}")
check("the law itself is still 0.0 MB", config.VRAM_SHARED_LIMIT_MB == 0.0)

# ---- what must still fail
check("real paging counts in full (raw 3,356.1, held 1,232.0 -> 1,868.1)", near(spill(3356.1, 1232.0), 1868.1), f"{spill(3356.1, 1232.0)}")
check("unpinned shared memory above the floor fails (raw 700, held 0 -> 444)", near(spill(700.0, 0.0), 444.0), f"{spill(700.0, 0.0)}")
check("exactly the floor over the pinned figure still reads 0.0", spill(1488.0, 1232.0) == 0.0)
check("one MiB over the floor reads 1.0", near(spill(1489.0, 1232.0), 1.0), f"{spill(1489.0, 1232.0)}")
check("pinned memory does not excuse a second, unpinned allocation (raw 1,356 + 1,500 paged, held 1,232)",
      near(spill(2856.0, 1232.0), 1368.0), f"{spill(2856.0, 1232.0)}")
check("the spill is never negative (counter lag, held above raw)", spill(100.0, 1232.0) == 0.0)

# ---- the counter lags the allocator in both directions
check("blocks freed during the counter query: the larger pinned figure is used (before 1,232, after 976, raw 1,356)",
      spill(1356.0, 1232.0, 976.0) == 0.0)
check("a block added during the query only lowers the spill (before 976, after 1,232, raw 1,100)", spill(1100.0, 976.0, 1232.0) == 0.0)

# ---- the fallbacks
check("no pinned figure at all: the fixed 1,024 MiB allowance applies (raw 1,356.1 -> 332.1)",
      near(acct.spill_mb(1356.1, None, None), 332.1), f"{acct.spill_mb(1356.1, None, None)}")
check("one pinned reading missing: the other one is used", spill(1356.0, None, 1232.0) == 0.0)
check("operator override: fixed 1,536 MiB, pinned figure ignored (raw 1,356.1 -> 0.0)",
      acct.spill_mb(1356.1, 0.0, 0.0, fixed_mb=1536.0, fixed_only=True) == 0.0)
check("operator override really ignores the pinned figure (raw 3,000, held 1,232, fixed 1,536 -> 1,464)",
      near(acct.spill_mb(3000.0, 1232.0, 1232.0, fixed_mb=1536.0, fixed_only=True), 1464.0))
check("operator override 0 judges the literal reading (raw 83.1 -> 83.1)",
      near(acct.spill_mb(83.1, 0.0, 0.0, fixed_mb=0.0, fixed_only=True), 83.1))

# ---- wiring
pacing = (BACKEND / "app" / "engine" / "rocm_pacing.py").read_text(encoding="utf-8")
probe_body = pacing[pacing.index("def vram_probe"):]
probe_body = probe_body[:probe_body.index("\n\n\n") if "\n\n\n" in probe_body else len(probe_body)]
check("vram_probe reads the pinned figure on both sides of the counter query",
      len(re.findall(r"pinned_held_mb\(\)", probe_body)) == 2 and probe_body.index("pinned_held_mb()") < probe_body.index("_shared_gpu_memory_mb()")
      < probe_body.rindex("pinned_held_mb()"))
check("vram_probe takes its spill from shared_accounting", "shared_accounting.spill_mb(" in probe_body)
check("vram_probe no longer subtracts a fixed allowance itself", "VRAM_SHARED_RUNTIME_ALLOWANCE_MB" not in probe_body)
worker = (BACKEND / "app" / "engine" / "worker.py").read_text(encoding="utf-8")
# the encode child is deleted (handoff 2026-12-20): nothing reports a child's spill, so the guard's words are shared_mb's alone
check("the guard still cancels on any spill above config.VRAM_SHARED_LIMIT_MB", "shared_over = shared_mb > config.VRAM_SHARED_LIMIT_MB" in worker)
check("the worker's vram path folds no child spill: no encode_child, no child_judged, and the child module is gone",
      "encode_child" not in worker and "child_judged" not in worker and "child_spill" not in worker
      and not (BACKEND / "app" / "engine" / "encode_child.py").exists())
check("the vram event carries the pinned figures and the allowance used",
      all(key in worker for key in ("vram_pinned_registered_mb", "vram_pinned_allocator_mb", "vram_shared_allowance_mb")))
main_py = (BACKEND / "app" / "main.py").read_text(encoding="utf-8")
check("health reports the accounting mode and the floor", "vram_shared_accounting" in main_py and "vram_shared_floor_mb" in main_py)
# The Linux AMD rule (docs/AMD_LINUX_CELL.md section 4): the spill there is the evicted VRAM, with no allowance and no floor, and health says so. Every other host's report is
# the old expression, word for word.
import ast  # noqa: E402
import types  # noqa: E402
rule_node = next((n for n in ast.parse(main_py).body if isinstance(n, ast.FunctionDef) and n.name == "_evicted_vram_rule"), None)


def evicted_rule(platform, hip):
    scope = {"sys": types.SimpleNamespace(platform=platform)}
    exec(compile(ast.Module(body=[rule_node], type_ignores=[]), "<_evicted_vram_rule>", "exec"), scope)
    return scope["_evicted_vram_rule"]({"hip": hip})


check("health: the evicted-VRAM rule is a Linux host whose worker reports a HIP torch, and nothing else (Windows with HIP, Linux with CUDA stay on the shared accounting)",
      rule_node is not None and evicted_rule("linux", "7.2.4") is True and evicted_rule("linux", None) is False and evicted_rule("win32", "6.2.0") is False
      and evicted_rule("win32", None) is False)
check("health reports that rule where it applies (accounting `evicted`, no floor, no allowance) and the old expression, word for word, everywhere else",
      '"vram_shared_accounting": ("evicted" if _evicted_vram_rule(worker_info)' in main_py
      and 'else "fixed" if config.VRAM_SHARED_ALLOWANCE_OVERRIDDEN else "pinned"' in main_py
      and '"vram_shared_floor_mb": 0.0 if _evicted_vram_rule(worker_info) else config.VRAM_SHARED_FLOOR_MB' in main_py
      and "else config.VRAM_SHARED_RUNTIME_ALLOWANCE_MB" in main_py)
check("the gateway side stays torch-free: the rule is read from what the worker reported, not from torch", "import torch" not in main_py.split("def _evicted_vram_rule")[1].split("@app.get")[0])
check("shared_accounting does not import torch", not re.search(r"^\s*(import|from)\s+torch", (BACKEND / "app" / "engine" / "shared_accounting.py").read_text(encoding="utf-8"), re.M))


def mode_with(env_value):
    env = {k: v for k, v in os.environ.items() if k != "ZETHUS_SHARED_ALLOWANCE_MB"}
    if env_value is not None:
        env["ZETHUS_SHARED_ALLOWANCE_MB"] = env_value
    code = ("import sys; sys.path.insert(0, r'%s'); from app.engine import shared_accounting as a; "
            "print(a.mode(), 'torch' in sys.modules)" % BACKEND)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
    return out.stdout.split() if out.returncode == 0 else [out.stderr.strip()[-200:]]


default_mode = mode_with(None)
check("default mode is pinned accounting, and importing it pulls in no torch", default_mode == ["pinned", "False"], str(default_mode))
override_mode = mode_with("1536")
check("ZETHUS_SHARED_ALLOWANCE_MB switches to the fixed allowance", override_mode == ["fixed", "False"], str(override_mode))

def live_checks() -> None:
    """--live: the same law read through the real Windows counter and the real pinned allocator. Needs the card and no engine
    running (Rule 1: one GPU process at a time), so it refuses while the gateway answers."""
    import ctypes
    import urllib.request

    try:
        urllib.request.urlopen("http://127.0.0.1:31100/api/v1/system/health", timeout=3)
        check("no engine is running (stop it first: tools\\ops\\stop_backend.ps1)", False)
        return
    except Exception:
        check("no engine is running", True)
    from app.engine import engine_bridge
    engine_bridge.set_environment_defaults()
    import numpy as np
    import torch
    from app.engine import rocm_pacing
    torch.zeros(1, device="cuda")                               # opens the GPU context

    def read(label):
        _used, _total, spill_mb = rocm_pacing.vram_probe()
        raw, held, allowed = rocm_pacing.last_process_shared_mb, rocm_pacing.pinned_held_mb(), rocm_pacing.last_shared_allowance_mb
        print(f"        {label}: raw {raw:.1f} MB | pinned held {held} MB | allowed {allowed:.1f} MB | spill {spill_mb:.1f} MB")
        return raw, held, spill_mb

    raw0, held0, spill0 = read("idle context")
    check("idle context reads 0.0 spill", spill0 == 0.0, f"raw {raw0:.1f} MB")

    pinned = torch.empty(1 << 30, dtype=torch.uint8, pin_memory=True)       # 1 GiB from the pinned allocator
    raw1, held1, spill1 = read("1 GiB from the pinned allocator")
    check("the pinned allocator's 1 GiB shows up as shared memory", raw1 - raw0 > 800, f"+{raw1 - raw0:.1f} MB")
    check("the allocator figure follows it", held1 is not None and held1 - (held0 or 0.0) >= 1000, f"held {held1} MB")
    check("pinned staging memory reads 0.0 spill", spill1 == 0.0, f"{spill1:.1f} MB")

    size = 700 << 20                                            # 700 MiB mapped for the GPU behind the allocator's back
    block = np.zeros(size + 4096, dtype=np.uint8)
    block[::4096] = 1                                           # touch every page so the pages are resident
    err = int(torch.cuda.cudart().cudaHostRegister(ctypes.c_void_p(block.ctypes.data).value, size, 0))
    check("an unpinned-by-the-allocator mapping was created", err == 0, f"cudaHostRegister returned {err}")
    raw2, held2, spill2 = read("700 MiB mapped outside the allocator")
    check("that mapping shows up as shared memory", raw2 - raw1 > 500, f"+{raw2 - raw1:.1f} MB")
    check("nothing pinned accounts for it", held2 == held1, f"held {held2} MB")
    check("the guard reads it as spill", spill2 > 200.0, f"{spill2:.1f} MB")
    torch.cuda.cudart().cudaHostUnregister(ctypes.c_void_p(block.ctypes.data).value)
    del block
    del pinned
    torch.cuda.synchronize()
    raw3, held3, spill3 = read("after the mapping is gone (allocator still caches its block)")
    check("back to 0.0 spill once the mapping is released", spill3 == 0.0, f"{spill3:.1f} MB")


if "--live" in sys.argv:
    live_checks()

print()
print("ALL PASS" if failures == 0 else f"{failures} FAILED")
sys.exit(1 if failures else 0)
