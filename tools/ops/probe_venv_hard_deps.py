"""Z-540: the interpreter's hard dependencies are all there, said before anything starts. Imports nothing.

On 2026-11-04 `git worktree remove` followed a junction and emptied part of backend\\.venv. Nothing showed it for hours: a leaf package
with no dependents (nothing requires `flash_attn`, and its metadata does not name `aiter`) is invisible
to RECORD, `pip check` and an import scan, and the first job died on `flash_attn = None` (Z-536). This probe names what the engine and the gateway cannot run without,
asks the interpreter that runs them whether each is there, and says which code needs each one.

How it asks, so that asking cannot start anything: `importlib.metadata.version(<dist>)` reads the dist-info (nothing imported) and
`importlib.util.find_spec(<top-level module>)` finds the package on the path without executing it. Neither starts torch, triton or the GPU
runtime, so it is safe while another lane holds the lease. A dotted name is never given to `find_spec` (it would import the parent). Both are
asked, because a package whose files are gone keeps its dist-info and a leaf copied in by hand has none.

  python tools/ops/probe_venv_hard_deps.py               run with the interpreter that will run the stack: exit 0, or exit 1 naming every missing one
  python tools/ops/probe_venv_hard_deps.py --list        the table, one line per dependency, and whether it is there
  python tools/ops/probe_venv_hard_deps.py --self-test   judges the judge: an absent name reads red and is named, a present one reads green
  python tools/ops/probe_venv_hard_deps.py --ci          the self-test, then the real check; exit 1 if either is red (what ci_check.py runs)

Where it runs: `tools/ops/ci_check.py` stage 15 (with the interpreter that runs CI) and `tools/ops/start_zethus.ps1` before the core starts
(with backend\\.venv\\Scripts\\python.exe; the probe exits 1 and the launcher refuses with exit 4, 'the interpreter lacks a hard dependency').
CPU only, about a second.

Two tiers. HARD_DEPS are the ones whose absence breaks a path a served family reaches (DeepSeek's three tests, Temp/ds/hard_deps.md): a missing
one is exit 1. DEGRADING are kernel providers that are present and used but whose caller catches the miss and takes a slower path: a missing one
is a NOTE line and exit 0, so the preflight does not fail on a venv that works. Adding a dependency is one row: (dist name or tuple of dist names,
top-level module, the code that needs it).
"""
from __future__ import annotations

import ast
import contextlib
import importlib.metadata as metadata
import importlib.util
import io
import os
import re
import tokenize
import sys

# (dist name, or every dist that claims the module; top-level module; the code that needs it)
HARD_DEPS = [
    # the gateway chain (backend/app/main.py, torch-free by AGENTS rule 3); the last seven are uvicorn's and fastapi's own and no repo import names them
    ("fastapi", "fastapi", "backend/app/main.py:33-36, the gateway app itself"),
    ("pydantic", "pydantic", "backend/app/main.py:37; request and event schemas"),
    ("starlette", "starlette", "fastapi's ASGI layer; main.py cannot import without it"),
    ("uvicorn", "uvicorn", "backend/run-backend.bat:88, -m uvicorn app.main:app (a process entry, not an import)"),
    ("anyio", "anyio", "starlette and uvicorn's runtime"),
    ("click", "click", "uvicorn's command line (the W7 stack died on 'No module named click')"),
    ("h11", "h11", "uvicorn's HTTP/1.1 parser"),
    ("httptools", "httptools", "uvicorn's default HTTP parser; the name the 02:40 deletion stopped at"),
    ("watchfiles", "watchfiles", "uvicorn's reload watcher"),
    ("websockets", "websockets", "uvicorn's websocket protocol; backend/app/ws/telemetry.py:30 uses FastAPI's WebSocket"),
    # the engine and the worker, behind the lease
    ("torch", "torch", "backend/engine/shared/attention.py:8; backend/app/engine/worker.py:387; every job"),
    ("gguf", "gguf", "backend/engine/shared/qtypes/gguf.py:48; the Q6_K families (ltx25_uncensored, h3_*)"),
    ("triton-windows", "triton", "backend/engine/models/minimax_h3/nvfp4_kmajor.py:27; H3's kernels, and flash_attn's Triton path"),
    ("psutil", "psutil", "backend/app/engine/worker.py:45; the worker and the lease"),
    ("flash_attn", "flash_attn", "backend/engine/shared/attention.py:785 (attention_kit.py:464); engine_bridge sets attention 'flash' itself at lines 175, 1089, 1481, 2194, so a missing flash_attn kills the first job (Z-536)"),
    ("amd-aiter", "aiter", "engine_bridge.py:174-176 ('flash' routes to the WMMA HIP kernel); holds the Triton kernels flash_attn_interface imports; flash_attn's metadata does not name it, so pip cannot say it is gone"),
    ("einops", "einops", "Requires-Dist of flash_attn and of amd-aiter (which also requires packaging and psutil)"),
    ("numpy", "numpy", "backend/engine/shared/qtypes/gguf.py:8; backend/app/engine/preview.py:17; exporter.py:25"),
    ("safetensors", "safetensors", "backend/engine/models/ltx2/ltx2.py:14 and 43 more module-level sites"),
    ("pillow", "PIL", "backend/app/engine/worker.py:750; exporter.py:132,149; 133 module-level sites"),
]

# present and used, but the caller catches the miss and degrades to a slower path
DEGRADING = [
    ("comfy-kitchen", "comfy_kitchen", "backend/engine/shared/kernels/ops.py:35, guarded by except (ImportError, OSError, RuntimeError); costs a fused kernel, not the job"),
    (("flash-linear-attention", "fla-core"), "fla", "backend/engine/shared/llm_engines/lmgp/models/qwen3_5.py:25 (qwen21_noctq); two dists claim 'fla' and both are installed"),
    ("sageattention", "sageattention", "backend/engine/models/hyvideo/modules/attenion.py:27 and shared/attention.py:183-197; only when sage is chosen"),
]


# Z-540b: where the NOTE lines of a degrading dependency are shown. The pins are the code that prints them; the self-test reads both files and
# judges the pins on the text and on a copy with the print taken out.
CI_PRINT_PIN = 'for note in (ln for ln in tail4 if ln.lstrip().startswith("NOTE ")): print(f"       {note.strip()}")'
PS_PRINT_PIN = r"""foreach ($noteLine in @($depsOut -split "`r?`n" | Where-Object { $_ -match '^\s*NOTE ' })) { Say "venv note: $($noteLine.Trim())" }"""


def read_text(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def code_py(src: str) -> str:
    """The Python source with every comment blanked out, found by tokenize (so a '#' inside a string is not a comment). Unreadable source gives no code at all."""
    lines = src.splitlines(keepends=True)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                (row, col), (_, end) = tok.start, tok.end
                lines[row - 1] = lines[row - 1][:col] + " " * (end - col) + lines[row - 1][end:]
    except (tokenize.TokenError, SyntaxError):
        return ""
    return "".join(lines)


def code_ps(src: str) -> str:
    """The PowerShell source without its comments: multi-line `<# ... #>` blocks removed first (their line count kept), then every whole-line `#` comment."""
    src = re.sub(r"<#.*?#>", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    return "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("#"))


def has_line(code: str, pin: str) -> bool:
    return any(pin in line for line in code.splitlines())


# Z-540c: the two terms of each pin are judged apart, on code and not on comments: the print itself, and the probe's name beside it
def ci_prints_notes(src: str) -> bool:
    """True when the source holds the print as a `for` statement that runs: found in the syntax tree, so a comment, a docstring or any other string that
    carries the same text is not a print. Unparseable source has none."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(node, ast.For) and (ast.get_source_segment(src, node) or "").strip() == CI_PRINT_PIN for node in ast.walk(tree))


def ci_names_probe(src: str) -> bool:
    return "probe_venv_hard_deps" in code_py(src)


def launcher_prints_notes(src: str) -> bool:
    return has_line(code_ps(src), PS_PRINT_PIN)


def launcher_names_probe(src: str) -> bool:
    return "probe_venv_hard_deps" in code_ps(src)


def dists_of(dist) -> list[str]:
    return [dist] if isinstance(dist, str) else list(dist)


def one(dist, module: str) -> list[str]:
    """What is wrong with one dependency, as words. Empty when it is all there."""
    wrong = []
    for name in dists_of(dist):
        try:
            metadata.version(name)
        except metadata.PackageNotFoundError:
            wrong.append(f"no dist-info for '{name}'")
    if "." in module:
        wrong.append(f"'{module}' is dotted: find_spec would import its parent")
    elif importlib.util.find_spec(module) is None:
        wrong.append(f"module '{module}' not found")
    return wrong


def missing(table) -> list[tuple[object, str, str, list[str]]]:
    return [(dist, module, why, wrong) for dist, module, why in table for wrong in [one(dist, module)] if wrong]


def label(dist) -> str:
    return " + ".join(dists_of(dist))


def report(hard=None, degrading=None) -> int:
    hard = HARD_DEPS if hard is None else hard
    degrading = DEGRADING if degrading is None else degrading
    for dist, module, why, wrong in missing(degrading):
        print(f"  NOTE {label(dist)} ({'; '.join(wrong)}): degrades, does not stop the stack: {why}")
    gone = missing(hard)
    if not gone:
        print(f"venv hard dependencies: all {len(hard)} present ({sys.executable})")
        return 0
    print(f"venv hard dependencies: {len(gone)} of {len(hard)} missing in {sys.executable}")
    for dist, module, why, wrong in gone:
        print(f"  MISSING {label(dist)} ({'; '.join(wrong)}): {why}")
    print("  restore them from the sources in docs/VENV_SOURCES.md (the owner's wheel or a sibling environment), never with a resolving pip run: torch must not move")
    return 1


def self_test() -> int:
    fails = 0

    def check(ok: bool, what: str) -> None:
        nonlocal fails
        print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
        fails += 0 if ok else 1

    present = [("pip", "pip", "stand-in: a dist and a module that are always here")]
    check(missing(present) == [], "a dependency that is there reads green")
    absent = present + [("zethus-z540-no-such-dist", "zethus_z540_no_such_module", "the mutant: a name that does not exist")]
    gone = missing(absent)
    check(len(gone) == 1 and gone[0][0] == "zethus-z540-no-such-dist", "MUTANT: a name that does not exist reads red and is the only one named")
    check(bool(gone) and len(gone[0][3]) == 2, "the mutant is named for both its missing dist-info and its missing module")
    only_dist = missing([("pip", "zethus_z540_no_such_module", "dist-info present, module absent")])
    check(len(only_dist) == 1 and len(only_dist[0][3]) == 1, "a dist-info with no module (the lost files) reads red")
    only_mod = missing([("zethus-z540-no-such-dist", "os", "module present, dist-info absent")])
    check(len(only_mod) == 1 and len(only_mod[0][3]) == 1, "a module with no dist-info (a leaf copied in by hand) reads red")
    two = missing([(("pip", "zethus-z540-no-such-dist"), "pip", "two dists claim one module; one is gone")])
    check(len(two) == 1 and len(two[0][3]) == 1, "a module claimed by two dists reads red when either is gone (the 'fla' trap)")
    check(missing([("pip", "os.path", "dotted")]) != [], "a dotted module name is refused, not imported")
    with contextlib.redirect_stdout(io.StringIO()):
        rc_ok, rc_bad = report(present, []), report(absent, [])
    check(rc_ok == 0 and rc_bad == 1, "the exit code is 0 when all are there and 1 when any is missing")
    buf = io.StringIO()  # the mutant's NOTE is captured, not printed: a NOTE for a dist that does not exist must never reach a CI log or a launcher
    with contextlib.redirect_stdout(buf):
        degrade_rc = report(present, absent)
    check(degrade_rc == 0, "a missing DEGRADING dependency is a NOTE and the exit code stays 0")
    check(any(line.lstrip().startswith("NOTE ") and "zethus-z540-no-such-dist" in line for line in buf.getvalue().splitlines()),
          "the NOTE line is printed and names the degrading dependency (Z-540b: a NOTE nobody sees is not a NOTE)")
    # Z-540b: the two places that show the NOTE lines still do, and removing either print reads red (a mutant of each file's text)
    here = os.path.dirname(os.path.abspath(__file__))
    ci_src = read_text(os.path.join(here, "ci_check.py"))
    ps_src = read_text(os.path.join(here, "start_zethus.ps1"))
    check(ci_prints_notes(ci_src), "ci_check.py stage 15 prints the NOTE lines of this probe into the CI log (the print, in code)")
    check(ci_names_probe(ci_src), "...and names this probe in code, not only in a comment")
    check(launcher_prints_notes(ps_src), "start_zethus.ps1 prints the NOTE lines at stack start (the print, in code)")
    check(launcher_names_probe(ps_src), "...and names this probe in code, not only in a comment")
    check(not ci_prints_notes(ci_src.replace(CI_PRINT_PIN, "")), "MUTANT: ci_check.py without its NOTE print reads red")
    check(not launcher_prints_notes(ps_src.replace(PS_PRINT_PIN, "")), "MUTANT: start_zethus.ps1 without its NOTE print reads red")
    # Z-540c (DeepSeek's Z-548 finding 1): a print that is commented out is no print, in either file and in either comment form of PowerShell
    check(not ci_prints_notes(ci_src.replace(CI_PRINT_PIN, "# " + CI_PRINT_PIN)), "MUTANT: ci_check.py with the print's line commented out ('# ') reads red")
    check(not launcher_prints_notes(ps_src.replace(PS_PRINT_PIN, "# " + PS_PRINT_PIN)), "MUTANT: start_zethus.ps1 with the print's line commented out ('# ') reads red")
    check(not launcher_prints_notes(ps_src.replace(PS_PRINT_PIN, "<#\n" + PS_PRINT_PIN + "\n#>")),
          "MUTANT: start_zethus.ps1 with the print inside a multi-line <# ... #> block reads red")
    check(not ci_prints_notes("'''" + CI_PRINT_PIN + "'''\n") and ci_prints_notes("tail4 = []\nif True:\n    " + CI_PRINT_PIN + "\n"),
          "MUTANT: the print's text inside a docstring is no print (the Python judge reads the syntax tree), the same text as a statement is")
    check(not ci_names_probe(ci_src.replace("probe_venv_hard_deps", "x")) and not launcher_names_probe(ps_src.replace("probe_venv_hard_deps", "x")),
          "MUTANT: either file without the probe's name reads red on the name term")
    check(all(len(row) == 3 and all(row) for row in HARD_DEPS + DEGRADING), "every row names a dist, a module and a reason")
    names = [label(row[0]) for row in HARD_DEPS + DEGRADING]
    check(len(set(names)) == len(names), "no dependency is listed twice")
    check(not any("." in row[1] for row in HARD_DEPS + DEGRADING), "no row has a dotted module name")
    print(f"probe_venv_hard_deps self-test: {'GREEN' if not fails else 'RED'} ({fails} failing)")
    return 1 if fails else 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return self_test()
    if "--ci" in argv:
        return max(self_test(), report())
    if "--list" in argv:
        for tier, table in (("hard", HARD_DEPS), ("degrading", DEGRADING)):
            for dist, module, why in table:
                print(f"{'MISSING' if one(dist, module) else 'ok     '} {tier:9s} {label(dist):34s} {module:16s} {why}")
        return 1 if missing(HARD_DEPS) else 0
    return report()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.exit(main(sys.argv[1:]))
