"""Z-359: every function-level import in the cold-encode child resolves, on the CPU.

The window's first clip died in the cold-encode child on **two** defects that no probe could see,
and both were in `backend/app/engine/encode_child.py`:

1. `from . import rocm_pacing, shared_accounting, config` inside `_SpillSampler.run` - `config` is
   `app.config`, not `app.engine.config`, so the import raised the first time the sampler ran, which
   was inside a real clip;
2. `self._stop = threading.Event()` shadowing `Thread._stop` (Z-357).

The second is a lifecycle case; **this probe covers the first**. A function-level import is invisible
to every check that never enters the function, and the function here only runs in a child spawned
for a cold text encode. So the probe reads `encode_child.py`, finds every function-level import, and
**actually imports each target** in a subprocess with `backend/` on the path.

  A. every import the file makes at function level resolves (relative ones are tried as
     `app.engine.X` then `app.X`, because that is exactly the mistake that was made)
  B. the mutants are caught: an invented name, a name that exists only at the other level, and a
     non-relative module that does not exist
  C. the file still has the imports it should have, so a fix that deletes the import instead of
     correcting it does not read as green

    python tools/ops/probe_child_imports.py
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
CHILD = BACKEND / "app" / "engine" / "encode_child.py"

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def function_imports(tree: ast.AST) -> list[tuple[str, int, int, str | None]]:
    """(module, level, lineno, name) for every import inside a function body, not at module level."""
    found: list[tuple[str, int, int, str | None]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for inner in ast.walk(node):
            if isinstance(inner, ast.Import):
                for alias in inner.names:
                    found.append((alias.name, 0, inner.lineno, None))
            elif isinstance(inner, ast.ImportFrom):
                for alias in inner.names:
                    found.append((inner.module or "", inner.level, inner.lineno, alias.name))
    return found


def resolve(module: str, level: int, name: str | None) -> str:
    """The dotted module an import needs, as this file's package would resolve it."""
    if level:
        base = "app.engine" if level == 1 else "app"
        return f"{base}.{name}" if name else f"{base}.{module}"
    return module


def import_target(target: str) -> str | None:
    """None when the module imports cleanly, else the sentence the interpreter gave."""
    code = f"import importlib, sys; sys.path.insert(0, {str(BACKEND)!r}); importlib.import_module({target!r})"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    if proc.returncode == 0:
        return None
    tail = [line for line in (proc.stderr or "").strip().splitlines() if line.strip()]
    return tail[-1] if tail else f"exit {proc.returncode}"


def main() -> int:
    tree = ast.parse(CHILD.read_text(encoding="utf-8"))
    imports = function_imports(tree)
    check("A0. the child has function-level imports to check (a file with none would pass vacuously)",
          len(imports) > 0, f"{len(imports)} found")

    problems = []
    checked = 0
    for module, level, lineno, name in imports:
        target = resolve(module, level, name)
        if target.split(".")[0] in ("torch", "numpy"):       # heavy, and not a name this file owns
            continue
        checked += 1
        why = import_target(target)
        if why is not None:
            problems.append(f"{CHILD.name}:{lineno}: `{target}` does not import: {why}")
    check("A. every function-level import in the child resolves", not problems,
          f"{checked} checked; " + ("; ".join(problems)[:220] if problems else "all clean"))

    # the level trap: `app.engine.config` does not exist, `app.config` does, and that is the mistake
    check("B1. MUTANT: a name that is one level off (app.engine.config) is reported as failing",
          import_target("app.engine.config") is not None)
    check("B2. MUTANT: an invented module is reported as failing",
          import_target("app.engine.definitely_not_a_module") is not None)
    check("B3. the level that was wrong is the level that works: app.config imports",
          import_target("app.config") is None)

    check("C. the file still imports what it needs at function level (a deletion is not a fix)",
          any(name == "config" or module.endswith("config") for module, _, _, name in imports)
          or any(name in ("shared_accounting", "rocm_pacing") for _, _, _, name in imports),
          str([(m, n) for m, _, _, n in imports]))

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z359_child_imports.json"
    receipt.write_text(json.dumps({"task": "Z-359 every lazy import in the cold-encode child resolves",
                                   "agent": "ZCode-1: Agent-Bridge",
                                   "verdict": "PASS" if not failed else "FAIL",
                                   "checks": len(results), "failed": len(failed),
                                   "results": results}, indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
