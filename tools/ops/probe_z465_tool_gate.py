"""Z-465's own gate on its own tool: main() must print a summary and return an int, whatever the fields do.

This exists because of a real regression. Commit a3cbb7c9 put `def _remove_tree` at module level INSIDE main()'s body
by accident, so main() ended at its try, printed no verdict and returned None - the tool exited 0 whatever a field
did, and so could not fail any gate, including the one that runs it. It survived three commits and was caught by
ci_check.py stage 7 (undefined names) rather than by anything that tested the tool's behaviour. This file is the thing
that should have caught it.

What it checks, with the build steps stubbed so nothing compiles:

  R1  main() returns an int (not None) and the summary is printed - once for a field that reads RED (exit 0) and once
      for a field that does not (exit 1)
  R2  the summary names the count, so a silent run cannot pass for a clean one
  R3  _remove_tree is defined ABOVE main in the source, so the accident that caused this cannot recur
  R4  no dead code after a return in ctest_case_from_log, the other half of what stage 7 found

CPU only, no build, about a second. Exit: 0 green, 1 red.

    python tools/ops/probe_z465_tool_gate.py
"""
from __future__ import annotations

import ast
import contextlib
import io
import pathlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "z465_survivor_check.py"

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def run_main_with(make_red: bool) -> tuple[object, str]:
    """Call the tool's main() with every build step stubbed, one field, and report (return value, stdout)."""
    sys.path.insert(0, str(HERE))
    import z465_survivor_check as Z

    saved = (Z.copy_tree, Z.run_test, Z.build_lock, Z._remove_tree, list(Z.FIELDS), pathlib.Path.read_text)

    def fake_copy(tree, rev):
        (tree / Z.PIPELINE).parent.mkdir(parents=True, exist_ok=True)
        (tree / Z.PIPELINE).write_text("ZERO_ME\n", encoding="utf-8")

    class _Lock:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    try:
        Z.copy_tree = fake_copy
        Z.build_lock = lambda: _Lock()
        Z._remove_tree = lambda *a, **k: True
        Z.FIELDS = [("probe_field", "ZERO_ME", "ZEROED", "probe")]
        pathlib.Path.read_text = lambda self, *a, **k: "ZERO_ME\n"
        if make_red:
            Z.run_test = lambda tree: (1, "[ FAILED ] probe_case\n", [])
        else:
            Z.run_test = lambda tree: (0, "", [])
        buf = io.StringIO()
        old_argv = sys.argv
        sys.argv = ["z465_survivor_check.py", "--only", "probe_field"]
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                rc = Z.main()
        finally:
            sys.argv = old_argv
        return rc, buf.getvalue()
    finally:
        Z.copy_tree, Z.run_test, Z.build_lock, Z._remove_tree, fields, read_text = saved
        Z.FIELDS = fields
        pathlib.Path.read_text = read_text


def main() -> int:
    if not TOOL.is_file():
        check("the tool exists", False, str(TOOL))
        return 1
    src = TOOL.read_text(encoding="utf-8")

    red_rc, red_out = run_main_with(True)
    red_summary = [l for l in red_out.splitlines() if "fields turned a named case red" in l]
    check("R1a. a RED field: main() returns the int 0 and prints its summary",
          isinstance(red_rc, int) and not isinstance(red_rc, bool) and red_rc == 0 and bool(red_summary),
          f"returned {red_rc!r}, summary {(red_summary[-1][:80] if red_summary else 'MISSING')}")

    bad_rc, bad_out = run_main_with(False)
    bad_summary = [l for l in bad_out.splitlines() if "fields turned a named case red" in l]
    check("R1b. a field that is NOT red: main() returns the int 1, so the tool can fail its own gate",
          isinstance(bad_rc, int) and not isinstance(bad_rc, bool) and bad_rc == 1 and bool(bad_summary),
          f"returned {bad_rc!r}, summary {(bad_summary[-1][:80] if bad_summary else 'MISSING')}")

    check("R2. the summary names the count and the verdicts, so a silent run cannot pass for a clean one",
          bool(red_summary) and "1 of 1" in red_summary[-1]
          and bool(bad_summary) and "NOT RED" in bad_summary[-1],
          f"{red_summary[-1][:90] if red_summary else 'none'}")

    rt_at = src.find("\ndef _remove_tree(")
    main_at = src.find("\ndef main(")
    check("R3. _remove_tree is defined ABOVE main, so the accident that broke main cannot recur",
          rt_at != -1 and main_at != -1 and rt_at < main_at,
          f"_remove_tree at char {rt_at}, main at char {main_at}")

    dead = []
    try:
        tree = ast.parse(src)
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef) and fn.name == "ctest_case_from_log":
                for idx, node in enumerate(fn.body[:-1]):
                    if isinstance(node, ast.Return):
                        rest = fn.body[idx + 1:]
                        if rest:
                            dead.append(f"ctest_case_from_log has {len(rest)} statement(s) after a return")
    except SyntaxError as exc:
        dead.append(f"does not parse: {exc}")
    check("R4. no dead code after a return in ctest_case_from_log (the other half of stage 7's finding)",
          not dead, "; ".join(dead) or "clean")

    failed = [r for r in results if not r["pass"]]
    print()
    print(f"probe_z465_tool_gate: {len(results) - len(failed)} passed, {len(failed)} failed"
          + (" - RED: " + "; ".join(r["check"].split(".")[0] for r in failed) if failed else " - GREEN"), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
