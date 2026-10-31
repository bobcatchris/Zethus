"""CPU probe for tools/ops/start_backend.ps1 - the launcher must not claim "ready" over a dead engine.

Two failures this pins, both observed on 2026-10-28 while restarting the gateway by hand:

  A  A gateway started on an interpreter whose torch has no ROCm starts cleanly and then loses its worker
     inside ``describe_gpu`` with ``AssertionError: Torch not compiled with CUDA enabled``. The script used
     to print a warning and start anyway. It now refuses, and the refusal has to name the cause so the next
     agent does not read it as a port clash.
  B  Health serves ``gpu`` and ``torch`` from the worker's *cached* report, so a gateway whose worker has
     died still answers ``status: ok`` with the card's name filled in. The old readiness gate accepted
     ``status == ok and gpu != unknown`` and therefore printed ``[ready]`` over a dead engine. Readiness is
     now a live worker pid.

Part A runs the real script with a known-not-ROCm interpreter and asserts it exits non-zero for the ROCm
reason while leaving the port free: no gateway, no worker, no GPU. If the machine's fallback interpreter does
carry ROCm torch there is nothing to refuse, and that case is reported as SKIP rather than quietly passing.
Part B is static, because proving a live-pid gate needs a gateway on the card, and this probe must stay safe
to run beside a job: it pins that the gate consults the pid and its liveness at all, so a future edit cannot
delete the check without the sweep noticing.

    python tools/ops/probe_backend_launcher.py
"""
from __future__ import annotations

import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "ops" / "start_backend.ps1"
PASS = 0
FAIL = 0
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


def check(label: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"PASS  {label}")
    else:
        FAIL += 1
        print(f"FAIL  {label}" + (f"  [{detail}]" if detail else ""))


def port_listening(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def python_on_path() -> str | None:
    return shutil.which("python")


def torch_hip(python: str) -> str:
    try:
        out = subprocess.run(
            [python, "-c", "import torch,sys; sys.stdout.write(getattr(torch.version,'hip','') or '')"],
            capture_output=True, text=True, timeout=180,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def main() -> int:
    check("the launcher script exists", SCRIPT.is_file(), str(SCRIPT))
    if not SCRIPT.is_file():
        print(f"\n[{FAIL} FAILED]")
        return 1

    text = SCRIPT.read_text(encoding="utf-8", errors="ignore")

    # -- B. readiness is a live worker ---------------------------------------------------------------
    gate_start = text.find("$deadline = (Get-Date)")
    gate = text[gate_start:] if gate_start >= 0 else ""
    check("the readiness loop still reads health", "api/v1/system/health" in gate)

    # The decisive line, not fragments anywhere in the block: the first version of this probe searched the
    # whole loop for "$wpid" and "Get-Process -Id $wpid", so weakening the condition back to status/gpu alone
    # still passed (the assignment lines above it kept the strings present). Assert the gate itself.
    condition = ""
    for line in gate.splitlines():
        if "$h.status -eq" in line and "$h.gpu" in line:
            condition = line.strip()
            break
    check("the readiness gate line was found", bool(condition), "no line reads both status and gpu")
    check("the gate line itself requires the worker pid", "$wpid" in condition, condition[:140])
    check("the gate line itself requires the worker to be ALIVE", "$alive" in condition, condition[:140])
    check("readiness still requires a card to be named", 'gpu -ne "unknown"' in gate)

    # the only "ready" announcement is the one behind that gate
    lines = gate.splitlines()
    ready_idx = [i for i, line in enumerate(lines) if 'Write-Host "[ready]' in line]
    check("exactly one line announces [ready]", len(ready_idx) == 1, f"{len(ready_idx)} found")
    if len(ready_idx) == 1:
        idx = ready_idx[0]
        # The branch the announcement opens runs to the end of the try block. Since fe4e594c the port-ownership audit sits between the
        # announcement and the success exit, so "exit 0" is no longer on the next line: what has to hold is the ORDER inside the
        # branch - announce, audit the port's owner, refuse (exit 1) an owner that is not verifiably the started interpreter chain,
        # and only then succeed - and that nothing is left to run after the success exit.
        rest = lines[idx + 1:]
        end = next((i for i, line in enumerate(rest) if line.strip().startswith("} catch")), len(rest))
        branch = [line.strip() for line in rest[:end]]
        exits = [(i, line) for i, line in enumerate(branch) if re.fullmatch(r"exit \d+", line)]
        success = [i for i, line in exits if line == "exit 0"]
        check("the [ready] announcement is followed by the success exit, and it is the last thing the branch does",
              len(success) == 1 and exits[-1][1] == "exit 0", f"exits in the branch: {[line for _, line in exits]}")
        audit = next((i for i, line in enumerate(branch) if "Get-NetTCPConnection" in line), None)
        check("the port's owner is audited after the announcement and before the success exit",
              audit is not None and bool(success) and audit < success[0],
              f"audit at {audit}, success exit at {success[0] if success else None}")
        foreign = next((i for i, line in enumerate(branch) if line.startswith("if (-not $known)")), None)
        check("an owner that is not verifiably the started interpreter chain fails the start before the success exit",
              foreign is not None and bool(success) and any(line == "exit 1" for line in branch[foreign:foreign + 6])
              and foreign < success[0],
              f"'if (-not $known)' at {foreign}: {branch[foreign:foreign + 6] if foreign is not None else 'not found'}")
        gate_at = next((i for i, line in enumerate(lines) if condition and line.strip() == condition), None)
        before = [line.strip() for line in lines[gate_at + 1:idx]] if gate_at is not None and gate_at < idx else None
        check("nothing between the gate and the announcement can end the script (an early success exit would skip the audit)",
              before is not None and not any(re.match(r"exit\b", line) for line in before),
              f"between the gate and the announcement: {before}")
        preceding = "\n".join(lines[max(0, idx - 3):idx])
        check("the [ready] announcement is guarded by the live-worker condition",
              condition and condition.rstrip(" {") in preceding,
              f"gate={condition[:90]} | preceding={preceding.strip()[:90]}")

    # -- A. a non-ROCm interpreter is refused --------------------------------------------------------
    python = python_on_path()
    check("a fallback interpreter is on PATH to test the guard", python is not None)
    if python is None or POWERSHELL is None:
        print("[SKIP] part A: no interpreter or no PowerShell on PATH")
        print(f"\n[{FAIL} FAILED]" if FAIL else "\n[ALL PASS]")
        return 1 if FAIL else 0

    hip = torch_hip(python)
    if hip:
        print(f"[SKIP] part A: {python} carries ROCm torch (hip {hip}); there is no CPU-only build to refuse")
    else:
        before = port_listening(31100)
        run = subprocess.run(
            [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT)],
            capture_output=True, text=True, timeout=600,
            env={**__import__("os").environ, "ZETHUS_PYTHON": python},
        )
        out = (run.stdout or "") + (run.stderr or "")
        check("a CPU-only interpreter is refused (non-zero exit)", run.returncode != 0, f"exit {run.returncode}")
        check("the refusal names the ROCm cause rather than a port clash",
              "ROCm" in out and "torch" in out, out.strip().splitlines()[-1][:120] if out.strip() else "no output")
        check("the refusal happens BEFORE anything is started",
              port_listening(31100) == before,
              "the launcher started something despite refusing")

    # -- the resolve path stays pure -----------------------------------------------------------------
    if POWERSHELL:
        res = subprocess.run(
            [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT), "-ResolveOnly"],
            capture_output=True, text=True, timeout=300,
        )
        check("-ResolveOnly still prints the interpreter it would use",
              res.returncode == 0 and "[resolve]" in (res.stdout or ""), (res.stdout or "").strip()[:120])
    else:
        print("[SKIP] -ResolveOnly: no PowerShell on PATH")

    print(f"\n[ALL PASS]" if FAIL == 0 else f"\n[{FAIL} FAILED]")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
