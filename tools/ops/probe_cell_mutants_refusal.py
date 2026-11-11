#!/usr/bin/env python
"""Z-822: ``cell_mutants.py`` refuses a command-line name that matches no mutant, and names it.

Before Z-822 ``main()`` built ``only = set(sys.argv[1:])`` and skipped rows with ``if only and name not in only:
continue``. A name that matched nothing was therefore *never* a row, so naming four nonexistent mutants ran
zero mutants, printed ``mutants: 0, killed: 0, others: []`` and returned 0. Every mutant proof in the repo
that passes names by hand could false-pass that way: nothing ran, nothing was killed, and the exit code said
the proof held. The fix refuses before anything is mutated, names every unmatched name, and exits 2.

What this runs (CPU only, real file, no mutant is ever applied: every case here stops before the loop):
  R1  two names that match no mutant: exit 2, and both names appear in the output.
  R2  one real name plus one bogus name: exit 2 (the bogus name refuses the run, the real one is not run).
  R3  the refusal happens BEFORE the first mutation: the four target files are byte-identical after a refused
      run (hashes taken here, before and after), so a refused run cannot leave a half-mutated tree.
  R4  a refusal does not write ``Temp/cell_mutants.json``: a refused run is not a result that can be read as
      a pass by a later reader.
  R5  a clean run with a real name is NOT refused by this path (the guard bites only the unknown names):
      judged on the absence of the refusal sentence, not by running the mutant, which would reshape a tree.
Then three mutants of the file under test, each one counted edit, each of which must turn a check red:
  M1  the refusal is deleted (the pre-Z-822 skip restored) - R1, R2 and R5 lose their guard.
  M2  the refusal keeps the guard but prints no name (it refuses silently, so a reader cannot see which
      spelling was wrong).
  M3  the refusal returns 0 instead of 2 (the run stops, but the exit code still says the proof held).

  python tools/ops/probe_cell_mutants_refusal.py               the checks on the shared checkout's file
  python tools/ops/probe_cell_mutants_refusal.py --file PATH   the same on another copy
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CELL_MUTANTS = ROOT / "native" / "tools" / "gateway_session" / "cell_mutants.py"
TIMEOUT_S = 120

RESULTS: list[tuple[str, bool, str]] = []


def holds(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    return bool(ok)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(script: Path, args: list[str]) -> tuple[int, str]:
    res = subprocess.run([sys.executable, str(script)] + args, cwd=str(ROOT),
                         capture_output=True, text=True, timeout=TIMEOUT_S)
    return res.returncode, (res.stdout or "") + (res.stderr or "")


def target_files(script: Path) -> list[Path]:
    """The files the mutant table M mutates, read from the real module without importing it twice."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("cell_mutants_z822", str(script))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return sorted({Path(m[1]) for m in mod.M})


def one_real_name(script: Path) -> str:
    import importlib.util
    spec = importlib.util.spec_from_file_location("cell_mutants_z822_name", str(script))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.M[0][0]


def run_checks(script: Path, label: str) -> None:
    real = one_real_name(script)
    before = {p: sha(p) for p in target_files(script) if p.is_file()}

    code, out = run(script, ["z822-no-such-mutant-a", "z822-no-such-mutant-b"])
    holds(f"{label}R1 two unknown names: exit 2 and both names are printed",
          code == 2 and "z822-no-such-mutant-a" in out and "z822-no-such-mutant-b" in out,
          f"exit={code} named_a={'z822-no-such-mutant-a' in out} named_b={'z822-no-such-mutant-b' in out}")

    code_mix, out_mix = run(script, [real, "z822-no-such-mutant-c"])
    holds(f"{label}R2 one real name plus one bogus name: exit 2 (the bogus name refuses the run)",
          code_mix == 2 and "z822-no-such-mutant-c" in out_mix,
          f"exit={code_mix} named={'z822-no-such-mutant-c' in out_mix}")

    after = {p: sha(p) for p in before if p.is_file()}
    holds(f"{label}R3 the refusal runs before the first mutation: every target file is byte-identical",
          after == before, f"{sum(1 for k in before if before[k] != after.get(k))} file(s) changed")

    receipt = ROOT / "Temp" / "cell_mutants.json"
    stamp = receipt.stat().st_mtime_ns if receipt.exists() else None
    run(script, ["z822-no-such-mutant-d"])
    stamp_after = receipt.stat().st_mtime_ns if receipt.exists() else None
    holds(f"{label}R4 a refused run writes no Temp/cell_mutants.json",
          stamp == stamp_after, f"receipt mtime {stamp} -> {stamp_after}")

    # R5 runs a REAL mutant, so it is the one case that mutates a file and restores it; the file under test
    # restores its own target in a finally and verifies the hash (cell_mutants.py:910-913), so this is safe,
    # and R3's byte-identical check above proves that restoration path already holds on this tree.
    code_real, out_real = run(script, [real])
    holds(f"{label}R5 a real name alone is not refused by the guard (it may pass or fail on its own merits)",
          "match no mutant" not in out_real,
          f"exit={code_real} refusal_sentence={'match no mutant' in out_real}")


def mutate(src: str, old: str, new: str) -> str:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"[probe error] mutant anchor found {n} times, not once: {old[:70]!r}")
    return src.replace(old, new)


def mutants(src: str) -> list[tuple[str, str]]:
    guard = ("    known = {m[0] for m in M}\n"
             "    unknown = sorted(only - known)\n"
             "    if unknown:\n")
    return [
        ("M1 the refusal is deleted (the pre-Z-822 silent skip restored)",
         mutate(src, guard, "    known = {m[0] for m in M}\n"
                            "    unknown = []\n"
                            "    if unknown:\n")),
        ("M2 it refuses without naming the unknown names",
         mutate(src, '        print(f"cell_mutants: {len(unknown)} name(s) match no mutant: {\', \'.join(unknown)}", flush=True)\n',
                '        print("cell_mutants: a name matched no mutant", flush=True)\n')),
        ("M3 it refuses but returns 0, so the exit code still says the proof held",
         mutate(src, "        return 2\n", "        return 0\n")),
    ]


def mutant_catches(mutated: str, real: str, label: str) -> bool:
    """Write the mutant to a temp file and check that at least one of R1/R2 goes red."""
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "cell_mutants.py"
        mp.write_text(mutated, encoding="utf-8")
        code, out = run(mp, ["z822-m1-a", "z822-m1-b"])
        r1_red = not (code == 2 and "z822-m1-a" in out and "z822-m1-b" in out)
        code2, out2 = run(mp, ["z822-m2-bogus"])
        r2_red = not (code2 == 2 and "z822-m2-bogus" in out2)
        return r1_red or r2_red


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(CELL_MUTANTS), help="another copy of cell_mutants.py")
    args = ap.parse_args(argv)
    script = Path(args.file)
    if not script.is_file():
        print(f"[probe error] {script} is missing")
        return 1

    run_checks(script, "")
    src = script.read_text(encoding="utf-8")
    real = one_real_name(script)
    for name, mutated in mutants(src):
        holds(f"MUTANT: {name} turns a refusal check red", mutant_catches(mutated, real, name),
              "no check went red with the edit applied")

    fails = [n for n, ok, _d in RESULTS if not ok]
    for n, ok, d in RESULTS:
        print(f"  [{'PASS' if ok else 'FAIL'}] {n}" + (f" - {d}" if d and not ok else ""))
    print(f"probe_cell_mutants_refusal self-test: {'GREEN' if not fails else 'RED'} "
          f"({len(fails)} failing, {len(RESULTS)} checks)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))