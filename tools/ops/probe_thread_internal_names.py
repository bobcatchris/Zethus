"""Z-360: every threading.Thread subclass that assigns a name Thread uses itself - the gate, not a one-off sweep.

`threading.Thread` owns a set of attribute names (`_stop`, `_started`, `_is_stopped`, `_tstate_lock`, ...) and the
interpreter calls some of them itself: `Thread._stop()` runs on join() and at thread exit, so a subclass that binds
`self._stop = threading.Event()` replaces a method the interpreter will call with an object it cannot call. That is
exactly how the first 30 s clip died 22 s in (Z-343's `_SpillSampler`, `encode_child.py:182`), and an AST read of the
source sees it without starting a thread, a process or a card.

Scope: our own code only - `backend/` (without the venv), `tools/` and `native/tools/` - because a vendored library's
Thread subclass is not ours to rename. Ten names, file and line each; exit 1 on any hit.

`--self-test` proves the gate bites: a synthetic tree with one bad subclass is caught, the same tree cleaned is green,
and a class that is not a Thread is not flagged.

Usage:
  python tools/ops/probe_thread_internal_names.py
  python tools/ops/probe_thread_internal_names.py --self-test
"""

from __future__ import annotations

import argparse
import ast
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INTRINSIC = ("_stop", "_started", "_is_stopped", "_tstate_lock", "_target", "_name", "_args", "_kwargs", "_daemonic", "_ident")
SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", "Temp", "outputs", "graphify-out", "graph-vault"}
SCOPE = ("backend", "tools", "native/tools")


def _is_thread_base(base: ast.expr) -> bool:
    if isinstance(base, ast.Name):
        return base.id == "Thread" or base.id.endswith("Thread")
    if isinstance(base, ast.Attribute):
        return base.attr == "Thread" or base.attr.endswith("Thread")
    return False


def scan(root: Path, skip: set[str] | None = None) -> list[tuple[str, int, str, str]]:
    """(path, line, class name, assigned name) for every Thread subclass that binds a Thread-internal name."""
    skip = SKIP_DIRS if skip is None else skip
    hits: list[tuple[str, int, str, str]] = []
    for scope in SCOPE:
        base = root / scope
        if not base.is_dir():
            continue
        for path in base.rglob("*.py"):
            try:
                rel_parts = path.relative_to(root).parts
            except ValueError:
                rel_parts = path.parts
            if any(part in skip for part in rel_parts):
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue                                # an unparsable file is stage 2's business, not this gate's
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef) or not any(_is_thread_base(b) for b in node.bases):
                    continue
                for sub in ast.walk(node):
                    names: list[tuple[str, int]] = []
                    if isinstance(sub, ast.FunctionDef):
                        names.append((sub.name, sub.lineno))
                    if isinstance(sub, ast.Assign):
                        for target in sub.targets:
                            for t in ast.walk(target):
                                if isinstance(t, ast.Attribute) and isinstance(t.ctx, ast.Store):
                                    names.append((t.attr, t.lineno))
                                elif isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                                    names.append((t.id, t.lineno))
                    for name, line in names:
                        if name in INTRINSIC:
                            hits.append((str(path.relative_to(root)), line, node.name, name))
    return sorted(set(hits))


def self_test() -> int:
    failures = 0

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        failures += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))

    bad = '''
import threading
class Sampler(threading.Thread):
    def __init__(self):
        super().__init__()
        self._stop = threading.Event()
'''
    clean = '''
import threading
class Sampler(threading.Thread):
    def __init__(self):
        super().__init__()
        self._halt = threading.Event()
'''
    not_a_thread = '''
class Helper:
    def __init__(self):
        self._stop = 1
'''
    (ROOT / "Temp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="z360_", dir=str(ROOT / "Temp")) as td:
        root = Path(td)
        pkg = root / "backend"
        pkg.mkdir()
        (pkg / "bad.py").write_text(bad, encoding="utf-8")
        hits = scan(root, skip=set())
        check("a Thread subclass binding self._stop is caught, with its file and line",
              len(hits) == 1 and hits[0][0].endswith("bad.py") and hits[0][3] == "_stop", str(hits))
        (pkg / "bad.py").write_text(clean, encoding="utf-8")
        check("the same tree with the name renamed is green", scan(root, skip=set()) == [], str(scan(root, skip=set())))
        (pkg / "bad.py").write_text(not_a_thread, encoding="utf-8")
        check("a class that is not a Thread is not flagged", scan(root, skip=set()) == [], str(scan(root, skip=set())))

    print(f"\n[VERDICT: {'GREEN' if failures == 0 else 'RED'}] {failures} failure(s)")
    return 0 if failures == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(ROOT), help="the tree to scan (default: this checkout)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    assert "_stop" in INTRINSIC, "INTRINSIC must include '_stop'"
    assert {"backend", "tools", "native/tools"}.issubset(set(SCOPE)), "SCOPE must include backend, tools, native/tools"
    root = Path(args.root).resolve()
    py_files = [p for s in SCOPE for p in (root / s).rglob("*.py") if not any(part in SKIP_DIRS for part in (p.relative_to(root).parts if p.is_relative_to(root) else p.parts))]
    assert len(py_files) >= 50, f"scanned file floor breached: {len(py_files)} < 50"
    hits = scan(root)
    for path, line, cls, name in hits:
        print(f"[HIT] {path}:{line} class {cls} assigns `{name}`, which threading.Thread uses itself")
    if hits:
        print(f"[VERDICT: RED] {len(hits)} Thread-internal name(s) assigned in {root}")
        return 1
    print(f"[VERDICT: GREEN] no Thread-internal name assigned under {', '.join(SCOPE)} in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
