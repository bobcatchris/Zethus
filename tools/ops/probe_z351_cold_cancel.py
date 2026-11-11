"""Z-351 mutants: the cold load's per-layer cancel asks, each defence switched off in turn, and the case that guards it MUST go red by name.

Why this exists. Z-351 is the reason a cancel that lands while the joint model's weights are being read is seen there and not at the end of the
cold load: `Ltx25JointModel::create` asks the job's cancel before each layer it reads (both streams' head layers, then the six cross AdaLN heads
of each), as "while the joint model's weights load", and a yes ends the create with Errc::Cancelled. On the card that load was one stretch of 6.8 s
with no ask in it. A fix with no mutant is a fix nobody has proved can fail (the class Z-822 exists to prevent), so this file compiles the guard
back off and requires the case that exists for this row to go red.

How, for each mutant: the tree's own `native/core/src/ltx25_joint_model.cpp` is backed up byte for byte, ONE textual mutation is applied in place,
`ltx25_joint_test` is rebuilt incrementally through the same `native/tools/build.ps1` the suite uses, and that one case is run. The mutation is
undone before the next one, and every undo is verified by sha256. The file is mutated in place rather than in a scratch copy because the test links
the whole zethus_ltx25 library, so there is no single translation unit to stand in for it; the guard is that the tree is restored and hashed.

Usage:  python tools/ops/probe_z351_cold_cancel.py [--keep] [--build-timeout S] [--run-timeout S]
Exit:   0 every mutant was caught and the source is byte-exact at the end; 1 a mutant survived (the suite would NOT catch a regression), the guard
        case hung, or the source changed; 2 the environment is wrong (no build tool, no source, a dirty file, no test binary).

CPU only. The build and the test run on the host; no GPU, no lease, no card.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "native" / "core" / "src" / "ltx25_joint_model.cpp"
TARGET = "ltx25_joint_test"
EXE = ROOT / "Temp" / "build" / "windows-msvc-release" / "bin" / f"{TARGET}.exe"

# The case that exists for this row (native/tests/models/ltx25_joint_test.cpp): a create that is never told yes asks once before each layer, and a
# yes at the k-th ask ends it there for every k. Both defences - the ask exists, and the yes is honoured - are what it checks.
GUARD_CASE = "creating_the_model_asks_before_every_layer_and_a_yes_ends_it_where_it_was_asked"

# The ask inside the cross AdaLN head loop, as the tree writes it (one line, one occurrence).
ASK_LINE = ("      if (Status s = detail::ask_weights(cancel, kLoadSite); !s.ok()) return std::move(s).take_error();"
            "   // before each layer is read (Z-351)")


@dataclass
class Mutant:
    name: str
    what: str
    new: str


MUTANTS = [
    Mutant(
        "M01-cross-heads-never-asked",
        "the cross AdaLN heads are read with no ask at all, so the cold load's last 12 layers are one unbroken stretch",
        "      // mutant M01: the cross AdaLN heads are read without asking the job's cancel.\n",
    ),
    Mutant(
        "M02-ask-only-before-the-first-layer",
        "the ask is made once, before the first cross-head layer, and never again: a cancel that lands later waits out the rest of the load",
        "      if (i == 0) {\n"
        "        if (Status s = detail::ask_weights(cancel, kLoadSite); !s.ok()) return std::move(s).take_error();\n"
        "      }\n",
    ),
    Mutant(
        "M03-yes-is-asked-and-ignored",
        "the ask is made but its yes is thrown away, so a cancelled job goes on to build the whole model it was told to abandon",
        "      (void)detail::ask_weights(cancel, kLoadSite);   // mutant M03: the yes is discarded\n",
    ),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def failing_cases(output: str) -> set[str]:
    """Every case the test binary reported as [ FAILED ], by name (the format zt_test prints)."""
    out: set[str] = set()
    for line in output.splitlines():
        text = line.strip()
        if not text.startswith("[ FAILED ]"):
            continue
        head = text[len("[ FAILED ]"):].strip().partition(" (")[0].strip()
        if head:
            out.add(head.rsplit(".", 1)[-1])
    return out


def summary_line(output: str) -> str:
    for line in output.splitlines():
        if re.match(r"^\d+ tests? run, ", line.strip()):
            return line.strip()
    return "no count line (the binary did not reach its summary)"


def restore(path: Path, original: bytes, expected: str) -> bool:
    """Put the bytes back and prove it: the file's hash is the one taken before the mutation."""
    for attempt in range(6):
        try:
            path.write_bytes(original)
            break
        except OSError:
            time.sleep(0.3)
    else:
        return False
    return sha256(path) == expected


def dirty_paths() -> list[str]:
    """The paths the shared tree already has changes in (this probe refuses to start over someone else's edit)."""
    proc = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", str(SOURCE)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    return [line for line in proc.stdout.splitlines() if line.strip()]


def build(timeout_s: int) -> tuple[bool, str]:
    env = dict(os.environ)
    env["TEMP"] = str(ROOT / "Temp")
    env["TMP"] = str(ROOT / "Temp")
    env["TMPDIR"] = str(ROOT / "Temp")
    try:
        done = subprocess.run(["pwsh", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "native" / "tools" / "build.ps1"),
                               "-Target", TARGET], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                              errors="replace", env=env, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return False, f"the build hit the {timeout_s} s timeout"
    said = ((done.stdout or "") + (done.stderr or "")).strip().replace("\n", " ")
    return done.returncode == 0, said[-400:]


def run_mutant(mutant: Mutant, original: bytes, original_sha: str, build_timeout_s: int, run_timeout_s: int) -> tuple[bool, str]:
    if original.decode("utf-8", "replace").count(ASK_LINE) != 1:
        return False, "the ask line this mutant replaces is not in the file exactly once; the source moved"
    text = original.decode("utf-8")
    SOURCE.write_bytes(text.replace(ASK_LINE, mutant.new.rstrip("\n"), 1).encode("utf-8"))
    try:
        built, said = build(build_timeout_s)
        if not built:
            return False, f"the mutant did not build: ...{said[-300:]}"
        if not EXE.is_file():
            return False, f"the build reported success but {EXE.name} is absent"
        env = dict(os.environ, ZETHUS_GPU_LEASE_HELD="", TEMP=str(ROOT / "Temp"), TMP=str(ROOT / "Temp"), TMPDIR=str(ROOT / "Temp"))
        try:
            ran = subprocess.run([str(EXE), GUARD_CASE], cwd=str(EXE.parent), capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", env=env, timeout=run_timeout_s)
        except subprocess.TimeoutExpired:
            # A load that never asks has no way to end at the ask: the case's own asserts turn that into a red. A hang is the case failing to reach
            # them, which is not a named red - say so, do not call it a kill.
            return False, f"the guard case hung past the {run_timeout_s} s run timeout: it never reached its assertions"
        output = (ran.stdout or "") + (ran.stderr or "")
        red = failing_cases(output)
        tail = summary_line(output)
        if GUARD_CASE in red:
            return True, f"{GUARD_CASE} red by name; {tail}"
        return False, f"the guard case did not go red (exit {ran.returncode}); red cases: {sorted(red) or 'none'}; {tail}"
    finally:
        if not restore(SOURCE, original, original_sha):
            raise SystemExit(f"probe_z351_cold_cancel: {SOURCE} could NOT be restored to {original_sha}; stop and restore it by hand")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Z-351: prove the cold load's per-layer cancel asks redden the case that guards them.")
    ap.add_argument("--keep", action="store_true", help="leave the build tree as it is (the source is always restored)")
    ap.add_argument("--build-timeout", type=int, default=1200, help="per-mutant build timeout, seconds")
    ap.add_argument("--run-timeout", type=int, default=120, help="per-mutant test-binary timeout, seconds")
    args = ap.parse_args(argv)
    if not SOURCE.is_file():
        print(f"probe_z351_cold_cancel: {SOURCE} is absent", file=sys.stderr)
        return 2
    dirty = dirty_paths()
    if dirty:
        print("probe_z351_cold_cancel: the tree already has changes at the file this probe mutates; refusing to write over them:", file=sys.stderr)
        for line in dirty[:4]:
            print("   " + line, file=sys.stderr)
        return 2
    original = SOURCE.read_bytes()
    original_sha = hashlib.sha256(original).hexdigest().upper()
    print(f"source: {SOURCE.relative_to(ROOT)}  sha256 {original_sha}")
    print(f"guard case: {GUARD_CASE}  (target {TARGET})")
    built, said = build(args.build_timeout)
    if not built:
        print(f"probe_z351_cold_cancel: the unmutated tree did not build: ...{said[-400:]}", file=sys.stderr)
        return 2
    if not EXE.is_file():
        print(f"probe_z351_cold_cancel: no {EXE.name} after a successful build", file=sys.stderr)
        return 2
    results = []
    for mutant in MUTANTS:
        began = time.time()
        ok, detail = run_mutant(mutant, original, original_sha, args.build_timeout, args.run_timeout)
        results.append((mutant, ok, detail, time.time() - began))
    # the build tree is left describing the tree's own source, not the last mutant
    rebuilt, said = build(args.build_timeout)
    after = sha256(SOURCE)
    print()
    caught = 0
    for mutant, ok, detail, seconds in results:
        caught += 1 if ok else 0
        print(f"[{'KILLED' if ok else 'SURVIVED'}] {mutant.name} ({seconds:.1f} s): {mutant.what}")
        print(f"    {detail[:400]}")
    print(f"\nmutants: {len(results)}, killed: {caught}, survived: {len(results) - caught}")
    same = after == original_sha
    print(f"source byte-exact after the run: {'yes' if same else 'NO'}  (sha256 {after})")
    if not rebuilt:
        print(f"note: the final rebuild of the unmutated tree failed: ...{said[-200:]}", file=sys.stderr)
    return 0 if caught == len(results) and same and rebuilt else 1


if __name__ == "__main__":
    sys.exit(main())
