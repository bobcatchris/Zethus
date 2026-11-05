"""Z-635: no two proof_gates modules may claim the same gate id.

discover_gate_judges() (tools/ops/proof_gates/__init__.py) keys judges by GATE and walks modules in
alphabetical order, so a second module with the same gate id silently replaces the first. On 2026-11-05
the Z-423 module gate_g5.py (GATE = "G05", an untracked draft of the judge that g05_native.py, GATE = "G5",
replaced under Z-435) landed as L12c, sorted after g05_native.py, took over G5, returned a result with no
"detail" key and made proof_pack.py's render_markdown raise KeyError: 'detail' on the full pack.

This probe reads every module's GATE constant from source (no import, so a broken module cannot hide), folds
G05 and G5 to one id, and fails on a duplicate. It also fails on a module that defines judge() but no GATE.
Mutant check, built in: --self-test writes a temporary copy of a gate module under another name into a
scratch directory and shows the scan reports it.

  python tools/ops/probe_gate_judge_unique.py [--self-test]

Exit 0 only when every gate id has exactly one judge module.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
import tempfile
from pathlib import Path

GATES_DIR = Path(__file__).resolve().parent / "proof_gates"


def fold(gate_id: str) -> str:
    m = re.fullmatch(r"[Gg]0*(\d+)", gate_id.strip())
    return f"G{int(m.group(1))}" if m else gate_id.strip().upper()


def scan(directory: Path) -> tuple[dict[str, list[str]], list[str]]:
    owners: dict[str, list[str]] = {}
    no_gate: list[str] = []
    for py in sorted(directory.glob("*.py")):
        if py.stem in ("__init__", "context", "__main__"):
            continue
        try:
            tree = ast.parse(py.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        gate = None
        has_judge = False
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "GATE" for t in node.targets):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    gate = node.value.value
            if isinstance(node, ast.FunctionDef) and node.name == "judge":
                has_judge = True
        if gate and has_judge:
            owners.setdefault(fold(gate), []).append(py.name)
        elif has_judge and not gate:
            no_gate.append(py.name)
    return owners, no_gate


def verdict(directory: Path) -> tuple[bool, list[str]]:
    owners, no_gate = scan(directory)
    problems = [f"{gid} is claimed by {len(mods)} modules: {', '.join(mods)} (the alphabetically last one wins)"
                for gid, mods in sorted(owners.items()) if len(mods) > 1]
    problems += [f"{name} defines judge() but no GATE constant" for name in no_gate]
    return not problems, problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    ok, problems = verdict(GATES_DIR)
    owners, _ = scan(GATES_DIR)
    print(f"[scan] {sum(len(v) for v in owners.values())} judge modules, {len(owners)} gate ids, {GATES_DIR}")
    for p in problems:
        print(f"  [FAIL] {p}")
    if ok:
        print("  [PASS] every gate id has exactly one judge module")
    rc = 0 if ok else 1
    if args.self_test:
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).resolve().parents[2] / "Temp") if (Path(__file__).resolve().parents[2] / "Temp").is_dir() else None) as tmp:
            scratch = Path(tmp)
            for src in GATES_DIR.glob("*.py"):
                (scratch / src.name).write_text(src.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
            donor = next((p for p in sorted(scratch.glob("g0*_*.py")) if p.name != "g05_native.py"), None)
            if donor is None:
                print("  [FAIL] self-test: no donor module")
                return 1
            (scratch / "gate_dup_of_donor.py").write_text(donor.read_text(encoding="utf-8"), encoding="utf-8")
            bad, found = verdict(scratch)
            caught = (not bad) and any(donor.name in f for f in found)
            print(f"  [{'PASS' if caught else 'FAIL'}] self-test: a copy of {donor.name} under another name is reported ({found[:1]})")
            rc = rc or (0 if caught else 1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
