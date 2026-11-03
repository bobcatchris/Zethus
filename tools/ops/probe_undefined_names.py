#!/usr/bin/env python
"""The undefined-name gate (Z-306): a stock linter's E9/F63/F7/F82 class over the first-party tree.

msg-133 section 2: sixteen undefined names in eight of our files, five defects that crash the first time their path runs -
the pump's own except, the terminal-event drop, the pipe retry guard, the H3 latent compare, and `os` in a probe. Each sits
in code whose job is to survive a failure, so the failure it was written for takes it down. Nothing in ci_check parsed for
the class.

This file is the gate, not a rewrite of the linter. It runs the same command Argon ran, over the same first-party roots,
with an explicit exclusion list (each exclusion named with its reason) and the findings it must not see:

    python -m ruff check --isolated --no-cache --select E9,F63,F7,F82 <roots>

Exit codes: 0 clean, 1 findings (printed one per line), 2 the linter is not installed or did not run to a verdict (the
gate cannot judge, and says so rather than passing silently).

    python tools/ops/probe_undefined_names.py
    python tools/ops/probe_undefined_names.py --self-test      # proves the gate can fail, on a scratch tree
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
(ROOT / "Temp").mkdir(parents=True, exist_ok=True)   # rule 2: scratch never goes to the system drive
RUFF_SELECT = "E9,F63,F7,F82"

# The first-party roots. `backend/engine` is the vendored engine (Wan2GP's), and the two directories below carry
# upstream's optional-import code whose names are only bound when the optional package is installed:
#   * prompt_enhancer/florence2: BartTokenizer/T5Tokenizer are imported inside paths that need transformers' optional tiers
#   * radial_attention: `flashinfer` is an optional CUDA attention kernel, imported under its own guard in upstream
# Both are upstream's, ride the port untouched (the row says the ported model code stays out of Z-306), and fixing them
# would fork the vendored tree from its source. They are excluded by name, not by pattern, so a new file in a first-party
# directory cannot slip through.
ROOTS = ("backend/app", "backend/engine", "tools", "native/tools")
EXCLUDED = (
    ("backend/engine/models", "upstream ported model code (row Z-306: out of scope, 100+ findings and four syntax errors)"),
    ("backend/engine/shared/prompt_enhancer", "vendored Florence-2 processor: optional transformers tokenizer tiers"),
    ("backend/engine/shared/radial_attention", "vendored radial attention: optional flashinfer kernel"),
)


def ruff_args(paths: list[str], exclude: list[str], extra: tuple[str, ...] = ()) -> list[str]:
    # --color never: ruff colours piped output when FORCE_COLOR or CLICOLOR_FORCE is set (NO_COLOR does not stop it), and the
    # escape codes land inside the path and the line number, so the finding pattern below would match nothing
    args = ["check", "--isolated", "--no-cache", "--color", "never", "--select", RUFF_SELECT, "--output-format", "concise", *extra]
    for ex in exclude:
        args += ["--exclude", ex]
    return args + paths


def ruff_cmd(paths: list[str], exclude: list[str], extra: tuple[str, ...] = ()) -> list[str]:
    return [sys.executable, "-m", "ruff", *ruff_args(paths, exclude, extra)]


def ruff_binary() -> str | None:
    """A `ruff` executable on PATH, for an interpreter that cannot reach the module (Z-313)."""
    return shutil.which("ruff")


# a finding is "<path>:<line>:<col>: <code> <message>", or "<path>:<line>:<col>: invalid-syntax: <message>" for a file that
# does not parse (a syntax error carries no rule code, and it is the E9 class this gate exists for); the linter also prints
# summaries ("All checks passed!", "Found 3 errors") that are not findings and must not read as one.
_FINDING = re.compile(r"^.+\.py:\d+:\d+: (?:[A-Z]\d+ |invalid-syntax: )")


def _run(cmd: list[str]) -> tuple[int, list[str], str]:
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    except Exception as exc:                                      # noqa: BLE001 - the gate says why it cannot judge
        return 2, [], f"{type(exc).__name__}: {exc}"
    lines = [line for line in (proc.stdout or "").splitlines() if _FINDING.match(line)]
    # `python -m ruff` with no ruff installed exits 1 ("No module named ruff") with no finding on stdout, so a 1 with no
    # finding line is the linter failing to run, not the tree failing the gate: it reads 2 and carries what the linter said
    if proc.returncode not in (0, 1) or (proc.returncode == 1 and not lines):
        return 2, lines, (proc.stderr or proc.stdout or "").strip()[-300:]
    return proc.returncode, lines, ""


def findings(paths: list[str], exclude: list[str], extra: tuple[str, ...] = ()) -> tuple[int, list[str], str]:
    """(exit code, finding lines, stderr). 2 means the linter is not installed or gave no verdict."""
    code, lines, err = _run(ruff_cmd(paths, exclude, extra))
    if code == 2 and "No module named ruff" in err:
        # Z-313: the module call stays first (every landing receipt proved it); only a missing module falls back to a binary
        # on PATH, with the same arguments, and only if one exists - otherwise the exit 2 above stands, with its words.
        binary = ruff_binary()
        if binary:
            code, lines, err = _run([binary, *ruff_args(paths, exclude, extra)])
    return code, lines, err


def self_test() -> int:
    """Prove the gate bites: a scratch tree with one undefined name must read 1 and name it; a clean one must read 0."""
    with tempfile.TemporaryDirectory(prefix="z306_selftest_", dir=str(ROOT / "Temp")) as tmp:
        base = Path(tmp)
        # The scratch tree sits wherever TEMP points, and the repo's convention pins that to Temp/, which .gitignore lists.
        # A linter that honours a parent ignore file can skip the files below an ignored directory: the dirty file would
        # then be invisible and the self-test would fail where it should pass. Ignore files are not consulted for this
        # scratch scan, so the result does not depend on where TEMP is; the scan of the real tree keeps the default.
        scratch_only = ("--no-respect-gitignore",)
        (base / "clean.py").write_text("import os\n\n\ndef f():\n    return os.getcwd()\n", encoding="utf-8")
        code, lines, err = findings([str(base)], [], scratch_only)
        ok_clean = code == 0 and not lines
        (base / "dirty.py").write_text("def f():\n    return undefined_name_here\n", encoding="utf-8")
        code, lines, err = findings([str(base)], [], scratch_only)
        ok_dirty = code == 1 and any("undefined_name_here" in line for line in lines)
        dirty_lines, dirty_err = lines, err
        # a file that does not parse is the E9 class too, and the linter prints it with no rule code ("invalid-syntax: ...")
        (base / "bad.py").write_text("def f(:\n    return 1\n", encoding="utf-8")
        code, lines, err = findings([str(base)], [], scratch_only)
        syntax_lines = [line for line in lines if "invalid-syntax" in line]
        ok_syntax = code == 1 and bool(syntax_lines)
        # a coloured environment (FORCE_COLOR or CLICOLOR_FORCE set, as in some agent shells) must read the same
        saved_color = {key: os.environ.get(key) for key in ("FORCE_COLOR", "CLICOLOR_FORCE")}
        os.environ["FORCE_COLOR"] = "1"
        os.environ["CLICOLOR_FORCE"] = "1"
        try:
            code, lines, err = findings([str(base)], [], scratch_only)
        finally:
            for key, value in saved_color.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        color_lines = [line for line in lines if "undefined_name_here" in line]
        ok_color = code == 1 and bool(color_lines)
        # Z-313: the fallback itself, with the module call and the binary lookup stubbed - the machine's PATH is not read.
        here = sys.modules[__name__]
        real_run, real_binary = here._run, here.ruff_binary
        try:
            here._run = lambda cmd: (0, [], "") if cmd[1:3] == ["-m", "ruff"] else (1, [f"{base}/x.py:1:1: F821 Undefined name `x`"], "")
            here.ruff_binary = lambda: "/fake/ruff"
            code, lines, err = findings([str(base)], [], scratch_only)
            ok_module = code == 0 and not lines
            here._run = lambda cmd: (2, [], "No module named ruff") if cmd[1:3] == ["-m", "ruff"] else (1, [f"{base}/x.py:1:1: F821 Undefined name `x`"], "")
            code, lines, err = findings([str(base)], [], scratch_only)
            ok_fallback = code == 1 and any("Undefined name `x`" in line for line in lines)
            here._run = lambda cmd: (2, [], "No module named ruff")
            here.ruff_binary = lambda: None
            code, lines, err = findings([str(base)], [], scratch_only)
            ok_neither = code == 2 and "No module named ruff" in err
        finally:
            here._run, here.ruff_binary = real_run, real_binary
        # End-to-end verification of main(): an injected finding must cause main() to return 1
        dirty_pkg = base / "dirty_pkg"
        dirty_pkg.mkdir()
        (dirty_pkg / "bad.py").write_text("def f():\n    return undefined_name_in_main\n", encoding="utf-8")
        res_dirty = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--roots", str(dirty_pkg)],
                                   capture_output=True, text=True, timeout=60)
        ok_main_returns_1 = (res_dirty.returncode == 1 and "undefined_name_in_main" in res_dirty.stdout)
        print(f"[{'PASS' if ok_main_returns_1 else 'FAIL'}] main() returns 1 end-to-end when findings exist: exit {res_dirty.returncode}")

        print(f"[{'PASS' if ok_module else 'FAIL'}] the module call answers and the fallback stays out of its way")
        print(f"[{'PASS' if ok_fallback else 'FAIL'}] a missing module falls back to the ruff binary and reads its finding")
        print(f"[{'PASS' if ok_neither else 'FAIL'}] neither present keeps exit 2 with the linter's words")
        print(f"[{'PASS' if ok_clean else 'FAIL'}] a clean scratch tree reads 0")
        print(f"[{'PASS' if ok_dirty else 'FAIL'}] an undefined name reads 1 and is named: {dirty_lines[:1]}")
        print(f"[{'PASS' if ok_syntax else 'FAIL'}] a file that does not parse reads 1 and is named: {syntax_lines[:1]}")
        print(f"[{'PASS' if ok_color else 'FAIL'}] a coloured environment (FORCE_COLOR, CLICOLOR_FORCE) still reads 1 and names it: {color_lines[:1]}")
        if not (ok_clean and ok_dirty and ok_syntax and ok_color and ok_main_returns_1) and (dirty_err or err):
            print(f"        linter said: {dirty_err or err}")
        return 0 if (ok_clean and ok_dirty and ok_syntax and ok_color and ok_module and ok_fallback and ok_neither and ok_main_returns_1) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="prove the gate can fail, on a scratch tree")
    ap.add_argument("--json", action="store_true", help="emit the findings as JSON")
    ap.add_argument("--roots", nargs="*", default=None, help="override scan roots for testing")
    args = ap.parse_args()
    if args.self_test:
        return self_test()

    if args.roots:
        roots_to_scan = [Path(r) for r in args.roots]
    else:
        assert {"backend/app", "tools", "native/tools"}.issubset(set(ROOTS)), f"missing mandatory roots in ROOTS: {set(ROOTS)}"
        missing = [root for root in ROOTS if not (ROOT / root).is_dir()]
        if missing:
            print(f"[undefined-names] a first-party root is missing: {', '.join(missing)}")
            return 2
        roots_to_scan = [ROOT / root for root in ROOTS]
        excluded_check = [path for path, _ in EXCLUDED]
        scanned_files = [p for r in roots_to_scan for p in r.rglob("*.py") if not any(ex in str(p).replace("\\", "/") for ex in excluded_check)]
        assert len(scanned_files) >= 50, f"scanned file floor breached: {len(scanned_files)} < 50"

    excluded = [path for path, _ in EXCLUDED]
    code, lines, err = findings([str(r) for r in roots_to_scan], excluded)
    if code == 2:
        print(f"[undefined-names] the linter is not installed or did not run to a verdict, so the gate cannot judge: {err}")
        return 2
    if args.json:
        print(json.dumps({"select": RUFF_SELECT, "roots": list(ROOTS), "excluded": {p: why for p, why in EXCLUDED},
                          "findings": lines, "ok": code == 0}, indent=1))
    else:
        for line in lines:
            print(line)
        print(f"[undefined-names] {len(lines)} finding(s) in {', '.join(ROOTS)}"
              f"{' - the tree is clean' if code == 0 else ''}")
    return 0 if code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

