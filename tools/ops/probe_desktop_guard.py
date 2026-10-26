"""CPU-only probe: the desktop-isolation gate of ci_check passes the real tree and catches violations.

The gate (stage 5, Z-015) keeps the optional desktop window in src-tauri/ from leaking into the browser
workflow. It is a static scan, so this probe copies the files it reads into a scratch tree under Temp/,
breaks them one rule at a time and checks that each break is reported for its own reason while the
untouched copy is accepted. No GPU, no torch, no cargo, no gateway:

    python tools/ops/probe_desktop_guard.py
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import ci_check  # noqa: E402

FRONTEND_FILES = ("package.json", "vite.config.ts", "lan.ts", "index.html")


def copy_tree(dest: Path) -> None:
    """Only what the gate reads: no node_modules, no cargo target, no icons."""
    (dest / "frontend").mkdir(parents=True)
    (dest / "backend" / "app").mkdir(parents=True)
    (dest / "tools" / "ops").mkdir(parents=True)
    for name in FRONTEND_FILES:
        shutil.copy(ROOT / "frontend" / name, dest / "frontend" / name)
    shutil.copytree(ROOT / "frontend" / "src", dest / "frontend" / "src")
    for name in ("config.py", "main.py"):
        shutil.copy(ROOT / "backend" / "app" / name, dest / "backend" / "app" / name)
    shutil.copy(HERE / "build_desktop.ps1", dest / "tools" / "ops" / "build_desktop.ps1")
    shutil.copytree(ROOT / "src-tauri", dest / "src-tauri", ignore=shutil.ignore_patterns("icons", "gen", "target"))


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise SystemExit(f"probe is stale: {old!r} not found in {path.name}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def add_file(path: Path, text: str):
    def apply(root: Path) -> None:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return apply


def swap(rel: str, old: str, new: str):
    return lambda root: edit(root / rel, old, new)


# name -> (mutation, fragment the refusal must contain; None = the tree must be accepted)
CASES = {
    "untouched copy": (lambda root: None, None),
    "no src-tauri at all": (lambda root: shutil.rmtree(root / "src-tauri"), None),
    "wrapper as a devDependency": (swap("frontend/package.json", '"devDependencies": {', '"devDependencies": {\n    "@tauri-apps/cli": "^2",'),
                                   "devDependencies mentions"),
    "dev script runs the wrapper": (swap("frontend/package.json", '"dev": "vite"', '"dev": "tauri dev"'), "scripts mentions"),
    "studio source mentions the wrapper": (add_file(Path("frontend/src/lib/probe_x.ts"), "export const t = window.__TAURI__;\n"),
                                           "probe_x.ts"),
    "studio served by default": (swap("backend/app/config.py", 'os.environ.get("ZETHUS_SERVE_STUDIO", "") == "1"',
                                      'os.environ.get("ZETHUS_SERVE_STUDIO", "1") == "1"'), "SERVE_STUDIO must be off"),
    "studio mount not gated": (swap("backend/app/main.py", 'if config.SERVE_STUDIO and (config.STUDIO_DIST / "index.html").is_file():',
                                    "if True:"), "must sit behind"),
    "route registered after the mount": (lambda root: (root / "backend/app/main.py").open("a", encoding="utf-8").write(
        '\n\n@app.get("/late")\nasync def late():\n    return {}\n'), "after every route"),
    "wrapper restarts the engine": (swap("src-tauri/src/engine.rs", '.args(["-Port"', '.args(["-Restart", "-Port"'), "never pass -Restart"),
    "window declared in the config": (swap("src-tauri/tauri.conf.json", '"windows": []', '"windows": [{"title": "x"}]'),
                                      "app.windows must stay empty"),
    "installer bundle switched on": (swap("src-tauri/tauri.conf.json", '"active": false', '"active": true'), "bundle.active must stay false"),
    "capability for a remote page": (add_file(Path("src-tauri/capabilities/default.json"), json.dumps(
        {"identifier": "x", "remote": {"urls": ["http://127.0.0.1:31100/*"]}, "permissions": ["core:default"]})), "remote page"),
    "build output not pinned": (swap("tools/ops/build_desktop.ps1", "$env:CARGO_TARGET_DIR = ", "$unused = "), "CARGO_TARGET_DIR must be pinned"),
}


def run_gate(root: Path) -> tuple[bool, list[str]]:
    saved = (ci_check.ROOT, ci_check.FRONTEND, ci_check.BACKEND)
    ci_check.ROOT, ci_check.FRONTEND, ci_check.BACKEND = root, root / "frontend", root / "backend"
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            ok = ci_check.check_desktop_isolation()
    finally:
        ci_check.ROOT, ci_check.FRONTEND, ci_check.BACKEND = saved
    return ok, [line for line in out.getvalue().splitlines() if line.startswith("[FAIL]")]


def main() -> int:
    if not (ROOT / "src-tauri").is_dir():
        print("src-tauri/ is absent: nothing to probe (the gate passes trivially).")
        return 0
    with contextlib.redirect_stdout(io.StringIO()):
        real_ok = ci_check.check_desktop_isolation()
    bad = 0 if real_ok else 1
    print(f"[{'PASS' if real_ok else 'FAIL'}] the real tree is accepted")
    scratch = ROOT / "Temp"
    scratch.mkdir(exist_ok=True)
    for name, (mutate, fragment) in CASES.items():
        with tempfile.TemporaryDirectory(dir=scratch, prefix="desktop_guard_") as tmp:
            root = Path(tmp)
            copy_tree(root)
            mutate(root)
            ok, fails = run_gate(root)
        if fragment is None:
            good, note = ok, ""
        else:
            hit = [line for line in fails if fragment in line]
            good, note = (not ok) and bool(hit), (hit[0][7:100] if hit else f"unexpected: {fails[:1]}")
        bad += 0 if good else 1
        print(f"[{'PASS' if good else 'FAIL'}] {name}" + (f"  ->  {note}" if note else ""))
    total = len(CASES) + 1
    print(f"\n{total - bad}/{total} behave" + ("" if not bad else "  (SOME FAILED)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
