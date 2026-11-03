"""CPU probe (hygiene only, no GPU, no torch): the worker's start-up environment switches off the 3D-convolution
tuning-model lookup that fails on every find (Z-395).

  A  ``_ROCM_ENV_DEFAULTS`` carries the variable, set to "0".
  B  the name is spelled the way the bundled MIOpen library spells it (a misspelt variable is silently ignored, so
     the library file is read for the exact string; skipped, and said so, when the library is not installed here).
  C  ``set_environment_defaults`` applies it to a clean environment and leaves a value the operator already set
     alone, so ``=1`` in the worker's environment restores the old behaviour for the before/after run.
  D  the gateway side stays torch-free.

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

VAR = "MIOPEN_DEBUG_GROUP_CONV_IMPLICIT_GEMM_HIP_FWD_XDLOPS_AI_HEUR"
failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def skip(label: str, detail: str = "") -> None:
    print(f"[SKIP] {label}" + (f"  -- {detail}" if detail else ""))


# -- A ----------------------------------------------------------------------------------------------------
check(eb._ROCM_ENV_DEFAULTS.get(VAR) == "0", "A: the start-up defaults switch the lookup off", repr(eb._ROCM_ENV_DEFAULTS.get(VAR)))

# -- B ----------------------------------------------------------------------------------------------------
libs = sorted((Path(sys.prefix) / "Lib" / "site-packages").glob("_rocm_sdk_libraries_*/bin/MIOpen.dll"))
if not libs:
    skip("B: bundled MIOpen library not installed here")
else:
    needle = VAR.encode("ascii")
    for lib in libs:
        data = lib.read_bytes()
        check(needle in data, f"B: {VAR} is a name {lib.parent.parent.name} knows")
        del data

# -- C ----------------------------------------------------------------------------------------------------
CHILD = (
    "import json, os, sys\n"
    f"sys.path.insert(0, {str(ROOT / 'backend')!r})\n"
    "from app.engine import engine_bridge as eb\n"
    "eb.set_environment_defaults()\n"
    f"print(json.dumps({{'value': os.environ.get({VAR!r}), 'torch': 'torch' in sys.modules}}))\n"
)


def child(env_value: str | None) -> dict:
    env = dict(os.environ)
    env.pop(VAR, None)
    if env_value is not None:
        env[VAR] = env_value
    out = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 and out.stdout.strip() else {"error": out.stderr[-300:]}


clean = child(None)
check(clean.get("value") == "0", "C: a clean environment gets the lookup switched off", str(clean))
kept = child("1")
check(kept.get("value") == "1", "C: a value the operator set (=1, the old behaviour) is left alone", str(kept))

# -- D ----------------------------------------------------------------------------------------------------
check(not clean.get("torch", True), "D: applying the defaults does not import torch", str(clean))

print(f"\n{'ALL PASS' if not failures else str(failures) + ' FAILED'}")
sys.exit(1 if failures else 0)
