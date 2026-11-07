"""CPU probe (hygiene only, no GPU, no torch): the worker's start-up environment switches off the 3D-convolution
tuning-model lookup that fails on every find (Z-395).

  A  ``_ROCM_ENV_DEFAULTS`` carries the variable, set to "0".
  B  the name is spelled the way the bundled MIOpen library spells it (a misspelt variable is silently ignored, so
     the library file is read for the exact string; skipped, and said so, when the library is not installed here).
  C  ``set_environment_defaults`` applies it to a clean environment and leaves a value the operator already set
     alone, so ``=1`` in the worker's environment restores the old behaviour for the before/after run.
  D  the gateway side stays torch-free.
  E  the solver the W4 console lines name (read from the newest listed stack log, skipped when none is here) is one
     whose switch is in the defaults: the first landing set the 2D group variable while the lines name the 3D group
     solver, so the lines stayed (1,456 of them in 22 of 44 logs).

The behaviour proof (no ``MIOpen(HIP): Error`` line after a 3D decode, and what the lookup cost) is a card receipt.

    python tools/ops/probe_miopen_env.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import engine_bridge as eb              # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

VAR_3D = "MIOPEN_DEBUG_3D_CONV_IMPLICIT_GEMM_HIP_FWD_XDLOPS_AI_HEUR"     # ConvHipImplicitGemm3DGroupFwdXdlops
VAR_2D = "MIOPEN_DEBUG_GROUP_CONV_IMPLICIT_GEMM_HIP_FWD_XDLOPS_AI_HEUR"   # ConvHipImplicitGemmGroupFwdXdlops
VARS = (VAR_3D, VAR_2D)
WORKER_LIB = "_rocm_sdk_libraries_gfx110X_all"      # torch 2.12 + rocm 7.13; the worker maps this MIOpen.dll
SOLVER_SWITCH = {"ConvHipImplicitGemm3DGroupFwdXdlops": VAR_3D, "ConvHipImplicitGemmGroupFwdXdlops": VAR_2D}
failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def skip(label: str, detail: str = "") -> None:
    print(f"[SKIP] {label}" + (f"  -- {detail}" if detail else ""))


# -- A ----------------------------------------------------------------------------------------------------
for _v in VARS:
    check(eb._ROCM_ENV_DEFAULTS.get(_v) == "0", f"A: the start-up defaults switch {_v} off", repr(eb._ROCM_ENV_DEFAULTS.get(_v)))

# -- B ----------------------------------------------------------------------------------------------------
libs = sorted((Path(sys.prefix) / "Lib" / "site-packages").glob("_rocm_sdk_libraries_*/bin/MIOpen.dll"))
if not libs:
    skip("B: bundled MIOpen library not installed here")
else:
    for lib in libs:
        data = lib.read_bytes()
        if lib.parent.parent.name != WORKER_LIB:
            skip(f"B: {lib.parent.parent.name} is not the library the worker loads (a 7.10 build with no 3D switch; "
                 f"the worker process maps {WORKER_LIB}, read from its module list at 10:21)")
        else:
            for _v in VARS:
                check(_v.encode("ascii") in data, f"B: {_v} is a name {lib.parent.parent.name} knows")
        del data

# -- C ----------------------------------------------------------------------------------------------------
CHILD = (
    "import json, os, sys\n"
    f"sys.path.insert(0, {str(ROOT / 'backend')!r})\n"
    "from app.engine import engine_bridge as eb\n"
    "eb.set_environment_defaults()\n"
    f"print(json.dumps({{'value': {{v: os.environ.get(v) for v in {VARS!r}}}, 'torch': 'torch' in sys.modules}}))\n"
)


def child(env_value: str | None) -> dict:
    env = dict(os.environ)
    for v in VARS:
        env.pop(v, None)
        if env_value is not None:
            env[v] = env_value
    out = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 and out.stdout.strip() else {"error": out.stderr[-300:]}


clean = child(None)
check(clean.get("value") == {v: "0" for v in VARS}, "C: a clean environment gets both lookups switched off", str(clean))
kept = child("1")
check(kept.get("value") == {v: "1" for v in VARS}, "C: a value the operator set (=1, the old behaviour) is left alone", str(kept))

# -- D ----------------------------------------------------------------------------------------------------
check(not clean.get("torch", True), "D: applying the defaults does not import torch", str(clean))

# -- E ----------------------------------------------------------------------------------------------------
import re                                                # noqa: E402

listing = next((d / "Temp" / "proof" / "w4_console_path.txt" for d in (ROOT, *ROOT.parents)
                if (d / "Temp" / "proof" / "w4_console_path.txt").is_file()), ROOT / "Temp" / "proof" / "w4_console_path.txt")
newest = None
if listing.is_file():
    rows = [ln.split("\t")[-1].strip() for ln in listing.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    for row in reversed(rows):
        if Path(row).is_file() and b"MIOpen(HIP): Error" in Path(row).read_bytes():
            newest = Path(row)
            break
if newest is None:
    skip("E: no W4 console log with an MIOpen line is on this disk")
else:
    text = newest.read_text(encoding="utf-8", errors="replace")
    solvers = sorted(set(re.findall(r"solver:\s*(\w+)", text)))
    check(bool(solvers), f"E: {newest.name} names the solver of its error lines", ", ".join(solvers))
    for name in solvers:
        want = SOLVER_SWITCH.get(name)
        check(want is not None and eb._ROCM_ENV_DEFAULTS.get(want) == "0", f"E: the switch for {name} is in the start-up defaults", str(want))

print(f"\n{'ALL PASS' if not failures else str(failures) + ' FAILED'}")
sys.exit(1 if failures else 0)
