#!/usr/bin/env python3
"""check_on_ramp -- does the page that tells agents which files to copy name EVERY file kb.py imports?

Why: the page once said "two files, kb.py and titles.py"; kb.py also imports union_rows.py, so an agent that followed the page stopped with
`ModuleNotFoundError: No module named 'union_rows'` (found 9 Nov 2026).  The class: an install list on a page that is shorter than the tool's real imports.

  python tools/kb/check_on_ramp.py [PAGE.md]      default docs/KANBOARD_ON_RAMP.md; exit 0 = every sibling file named, 1 = one is missing
  python tools/kb/check_on_ramp.py --selftest     RED on a page that lists two files, GREEN on one that lists three (no network)
"""
from __future__ import annotations

import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sibling_imports(kb_py: str) -> list[str]:
    """Names of the modules kb.py imports (anywhere in the file, also inside functions) that exist as a .py file next to it."""
    folder = os.path.dirname(os.path.abspath(kb_py))
    tree = ast.parse(open(kb_py, encoding="utf-8").read())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return sorted(n for n in names if os.path.exists(os.path.join(folder, n + ".py")))


def missing_from_page(page_text: str, kb_py: str) -> list[str]:
    """The files kb.py needs (kb.py itself and its siblings) whose name does not appear in the page."""
    need = ["kb.py"] + [n + ".py" for n in sibling_imports(kb_py)]
    return [f for f in need if f not in page_text]


def selftest() -> int:
    bad = 0
    kb = os.path.join(HERE, "kb.py")
    sib = sibling_imports(kb)
    old = "1. **The tool.** Two files, no install: `tools/kb/kb.py` and `tools/kb/titles.py`. Put them side by side."
    new = "1. **The tool.** Three files, no install: `tools/kb/kb.py`, `tools/kb/titles.py` and `tools/kb/union_rows.py`. Put them side by side."
    cells = [("RED: a page that lists two files is refused", old, True), ("GREEN: a page that lists the three files passes", new, False)]
    for label, page, want_missing in cells:
        miss = missing_from_page(page, kb)
        ok = bool(miss) == want_missing
        print(("PASS " if ok else "FAIL ") + label + (f" (missing: {', '.join(miss)})" if miss else ""))
        bad += 0 if ok else 1
    ok = "union_rows" in sib and "titles" in sib
    print(("PASS " if ok else "FAIL ") + f"kb.py's sibling imports are found: {', '.join(sib) or 'none'}")
    bad += 0 if ok else 1
    print("check_on_ramp selftest: " + ("ALL PASS" if not bad else f"{bad} FAILED"))
    return 1 if bad else 0


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--selftest":
        return selftest()
    page = argv[0] if argv else os.path.join(HERE, "..", "..", "docs", "KANBOARD_ON_RAMP.md")
    text = open(page, encoding="utf-8").read()
    miss = missing_from_page(text, os.path.join(HERE, "kb.py"))
    if miss:
        print(f"check_on_ramp: {os.path.relpath(page)} does not name: {', '.join(miss)} (kb.py imports them; an agent that copies only the named files stops with ModuleNotFoundError)")
        return 1
    print(f"check_on_ramp: ok, {os.path.relpath(page)} names every file kb.py needs")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
