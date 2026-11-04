"""Z-406: a full ci_check.py run with the stage 8 command held for 600 s, beside one with no hold.

probe_stage8_yield_timeout.py already on main sets ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S to a constant. The
deadline in gpu_yield.run_command_excluding_yield reads the pause once at the start (p0) and subtracts the
GROWTH after it, so a constant gives growth 0: that case passes with or without the exclusion and cannot tell
a working split from a broken one. This probe makes the pause grow DURING stage 8, the way a real hold does.

The stand-in (installed around check_runner_live_drive only, removed on the way out):
  * yield_paused_seconds: call 1 is the p0 read and returns 0; from the first look after it, it returns HELD_S,
    which is the command held for HELD_S seconds as soon as it started. Every call is recorded.
  * gpu_yield.time.monotonic: the same moment adds HELD_S to the clock, because a command that sat held for
    HELD_S seconds also let HELD_S seconds go by on the wall clock. (The probe does not sleep 600 s: the
    clock is moved, and the record says so.)
With the split the running time is (real + HELD_S) - HELD_S = real, so stage 8 reads as it does with no hold.
With the held seconds counted again, running = real + HELD_S, which is past the stage 8 timeout.

The timeout: stage 8's real limit is 900 s and a 600 s hold plus a ~60 s probe is 660 s, so a mutant would
stay green under the real constant. The held runs therefore lower RUNNER_LIVE_DRIVE_TIMEOUT_S to
--stage8-timeout-s (default 300, printed). The no-hold run keeps the real constant.

Runs (the orchestrator starts each as a child of this file, one at a time):
  nohold   full ci_check, stand-in with HELD_S = 0        -> stage 8 verdict and wall time
  held     full ci_check, stand-in with HELD_S = 600      -> stage 8 verdict and wall time
  mutant   stage 8 alone, held seconds counted again      -> must read FAIL "exceeded N s and was killed"
The mutant is gpu_yield's own source with `paused = max(0.0, yield_paused_seconds() - p0)` turned into
`paused = 0.0`, re-executed over the module, so it is the real function with one line changed.

Exit 0 only when: no-hold stage 8 OK; held stage 8 OK; both runs printed a verdict; the held
record shows the stand-in was read at least twice and returned HELD_S; the mutant run reads FAIL by timeout.

  python tools/ops/probe_stage8_held_run.py [--held-s 600] [--stage8-timeout-s 300] [--skip-frontend]
                                            [--tree DIR]   (the checkout whose ci_check.py is run; default this one)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]

PAUSED_LINE = "            paused = max(0.0, yield_paused_seconds() - p0)\n"
MUTANT_LINE = "            paused = 0.0\n"
STAGE8_HEADER = "--- [8/15]"


# ------------------------------------------------------------------------------------------------ the driver (child)
class StandIn:
    """The recording stand-in for the yield. Call 1 is p0; the hold lands on the first look at the clock or the pause after it."""

    def __init__(self, held_s: float):
        import time as real_time
        self._time = real_time
        self.held_s = float(held_s)
        self.offset = 0.0
        self.paused = 0.0
        self.calls: list[dict] = []
        self.read_p0 = False
        self.held = False

    def _hold(self) -> None:
        """The command is held: from the first look after p0, HELD_S seconds are on the clock and in the pause."""
        if self.read_p0 and not self.held:
            self.held = True
            self.paused = self.held_s
            self.offset = self.held_s

    def monotonic(self) -> float:
        self._hold()
        return self._time.monotonic() + self.offset

    def __getattr__(self, name):
        return getattr(self._time, name)

    def yield_paused_seconds(self) -> float:
        n = len(self.calls) + 1
        self._hold()
        self.read_p0 = True
        self.calls.append({"call": n, "returned_s": self.paused, "clock_offset_s": self.offset})
        return self.paused


def drive(args) -> int:
    tree = Path(args.tree).resolve()
    sys.path.insert(0, str(tree))
    sys.argv = ["ci_check.py"] + (["--skip-frontend"] if args.skip_frontend else [])
    from tools.ops import ci_check as cc
    from tools.ops import gpu_yield as gy

    stand = StandIn(args.held_s)
    real_stage8 = cc.check_runner_live_drive
    saved = {"time": gy.time, "yield_paused_seconds": gy.yield_paused_seconds}
    state = {"stage8": None}

    def stage8_with_standin():
        if args.mode != "nohold":
            cc.RUNNER_LIVE_DRIVE_TIMEOUT_S = args.stage8_timeout_s
        src = Path(gy.__file__).read_text(encoding="utf-8")
        if args.mode == "mutant":
            if src.count(PAUSED_LINE.replace("\n", "")) != 1:
                print("[mutant] the paused line is not in gpu_yield.py exactly once: the mutant cannot be made")
                state["stage8"] = "mutant-not-applied"
                return False
            src = src.replace(PAUSED_LINE.rstrip("\n"), MUTANT_LINE.rstrip("\n"))
            exec(compile(src, gy.__file__ + " (mutant)", "exec"), gy.__dict__)
        gy.time = stand
        gy.yield_paused_seconds = stand.yield_paused_seconds
        try:
            ok = real_stage8()
        finally:
            gy.time = saved["time"]
            gy.yield_paused_seconds = saved["yield_paused_seconds"]
        state["stage8"] = ok
        return ok

    cc.check_runner_live_drive = stage8_with_standin
    t0 = time.monotonic()
    code = 0
    try:
        if args.mode == "mutant":
            ok = cc.check_runner_live_drive()
            code = 0 if ok else 1
        else:
            try:
                cc.main()
            except SystemExit as exc:
                code = int(exc.code or 0)
    finally:
        Path(args.out).write_text(json.dumps({
            "mode": args.mode, "held_s": args.held_s, "exit": code, "wall_s": round(time.monotonic() - t0, 1),
            "stage8_ok": state["stage8"], "stage8_timeout_s": cc.RUNNER_LIVE_DRIVE_TIMEOUT_S,
            "calls": stand.calls[:6], "n_calls": len(stand.calls)}), encoding="utf-8")
    return code


# ------------------------------------------------------------------------------------------- the orchestrator (parent)
def stage8_lines(text: str) -> list[str]:
    out, on = [], False
    for line in text.splitlines():
        if line.startswith("--- ["):
            on = line.startswith(STAGE8_HEADER)
            continue
        if on and (line.startswith("[OK]") or line.startswith("[FAIL]")):
            out.append(line)
    return out


def stage_verdicts(text: str) -> dict[str, str]:
    """stage number -> FAIL if any line of the stage reads [FAIL], else OK (a stage with no verdict line reads none)."""
    out: dict[str, str] = {}
    cur = None
    for line in text.splitlines():
        m = re.match(r"--- \[(\d+)/\d+\]", line)
        if m:
            cur = m.group(1)
            out[cur] = "none"
        elif cur and line.startswith("[FAIL]"):
            out[cur] = "FAIL"
        elif cur and line.startswith("[OK]") and out[cur] == "none":
            out[cur] = "OK"
    return out


def verdict_line(text: str) -> str:
    m = re.findall(r"^\[VERDICT: (GREEN|RED)\]", text, re.M)
    return m[-1] if m else "none"


def run_child(mode: str, held_s: float, args, scratch: Path) -> dict:
    out = scratch / f"{mode}.json"
    log = scratch / f"{mode}.log"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--drive", mode, "--held-s", str(held_s),
           "--stage8-timeout-s", str(args.stage8_timeout_s), "--tree", str(args.tree), "--out", str(out)]
    if args.skip_frontend:
        cmd.append("--skip-frontend")
    t0 = time.monotonic()
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=str(args.tree), stdout=fh, stderr=subprocess.STDOUT, env=args.child_env)
    text = log.read_text(encoding="utf-8", errors="replace")
    rec = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    rec.update({"child_exit": proc.returncode, "child_wall_s": round(time.monotonic() - t0, 1),
                "stage8": stage8_lines(text), "stages": stage_verdicts(text), "overall": verdict_line(text), "log": str(log)})
    return rec


def reread(mode: str, scratch: Path) -> dict:
    log = scratch / f"{mode}.log"
    text = log.read_text(encoding="utf-8", errors="replace")
    rec = json.loads((scratch / f"{mode}.json").read_text(encoding="utf-8"))
    rec.update({"child_exit": rec.get("exit"), "child_wall_s": rec.get("wall_s"), "stage8": stage8_lines(text),
                "stages": stage_verdicts(text), "overall": verdict_line(text), "log": str(log)})
    return rec


def show(label: str, rec: dict) -> None:
    print(f"\n== {label} ==")
    print(f"   wall time          : {rec.get('child_wall_s')} s  (exit {rec.get('child_exit')}, overall {rec.get('overall')})")
    print(f"   stage 8 timeout    : {rec.get('stage8_timeout_s')} s")
    for line in rec.get("stage8", []) or ["(no stage 8 verdict line found)"]:
        print(f"   stage 8 verdict    : {line}")
    calls = rec.get("calls", [])
    print(f"   stand-in reads     : {rec.get('n_calls')}  first: {calls[:3]}")
    print(f"   log                : {rec.get('log')}")


def orchestrate(args) -> int:
    args.tree = Path(args.tree).resolve()
    print(f"=== probe_stage8_held_run (Z-406): tree {args.tree}, held {args.held_s:g} s, "
          f"held-run stage 8 timeout {args.stage8_timeout_s:g} s ===")
    base = next((p / "Temp" for p in (args.tree, HERE) if (p / "Temp").is_dir()), None)
    if base is None:
        print("no Temp/ directory in the tree under test or beside this file: scratch never goes to the system drive")
        return 2
    scratch = Path(args.reuse).resolve() if args.reuse else Path(tempfile.mkdtemp(prefix="zhr_", dir=str(base)))
    args.child_env = dict(os.environ, TEMP=str(base), TMP=str(base), TMPDIR=str(base))
    if args.reuse:
        print(f"   (--reuse: the two full runs are read back from {scratch}; only the mutant runs again)")
    nohold = reread("nohold", scratch) if args.reuse else run_child("nohold", 0.0, args, scratch)
    show("no hold: full ci_check", nohold)
    held = reread("held", scratch) if args.reuse else run_child("held", args.held_s, args, scratch)
    show(f"held {args.held_s:g} s: full ci_check", held)
    mutant = run_child("mutant", args.held_s, args, scratch)
    show("mutant (held seconds count again): stage 8 alone", mutant)

    def ok8(rec):
        return any(l.startswith("[OK]") for l in rec.get("stage8", [])) and rec.get("stage8_ok") is True
    held_calls = held.get("calls", [])
    checks = [
        ("no-hold stage 8 reads OK", ok8(nohold)),
        ("held stage 8 reads OK", ok8(held)),
        ("both full runs reached a verdict line", "none" not in (nohold.get("overall"), held.get("overall"))),
        ("the hold happened: stand-in read twice or more, returned the held seconds",
         held.get("n_calls", 0) >= 2 and any(c["returned_s"] == args.held_s for c in held_calls)),
        ("mutant stage 8 reads FAIL by timeout",
         any("exceeded" in l and "killed" in l for l in mutant.get("stage8", [])) and mutant.get("stage8_ok") is False),
    ]
    print("\n== stage by stage (no hold | held; information, not a check: a stage other than 8 that differs is "
          "that stage's own flake or load, the hold touches stage 8 only) ==")
    for n in sorted(set(nohold.get("stages", {})) | set(held.get("stages", {})), key=int):
        a, b = nohold.get("stages", {}).get(n, "-"), held.get("stages", {}).get(n, "-")
        print(f"   stage {int(n):>2}: {a:<5} | {b:<5}{'' if a == b else '   <-- differs'}")
    print("\n== checks ==")
    for name, ok in checks:
        print(f"   [{'PASS' if ok else 'FAIL'}] {name}")
    good = all(ok for _, ok in checks)
    print(f"\n{'ALL PASS' if good else 'FAILED'}  (scratch {scratch})")
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--held-s", type=float, default=600.0)
    ap.add_argument("--stage8-timeout-s", type=float, default=300.0)
    ap.add_argument("--skip-frontend", action="store_true")
    ap.add_argument("--tree", default=str(HERE))
    ap.add_argument("--reuse", help="a scratch directory of an earlier run: read its two full runs back instead of repeating them")
    ap.add_argument("--drive", choices=("nohold", "held", "mutant"), help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.drive:
        args.mode = args.drive
        return drive(args)
    return orchestrate(args)


if __name__ == "__main__":
    sys.exit(main())
