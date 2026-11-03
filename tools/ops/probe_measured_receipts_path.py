"""Z-374 follow-up probe: the limits route finds the receipts it cites, in a tree whose receipts exist.

Cursor's G6 limits leg read `max_frames` null, source "none" for four geometries that have a measured clip while
`native_core.connected` was true: `_MEASURED_AVAILABLE` kept an entry only if
`config.OUTPUTS_ROOT.parent / "receipts" / name` was a file, and that path is `<workspace>/receipts`, which exists in
no tree (the receipts live in `<workspace>/outputs/receipts`). Every ceiling was dropped everywhere; the existing probe
could not see it because it only asserted the branch the tree happened to be in, and a worktree has no receipts.

This probe builds its own tree: a temporary workspace whose `outputs/receipts` holds the four named receipt files,
points `config.OUTPUTS_ROOT` at it, and loads the gateway's source from there.

  A  with the four receipts present, all four geometries are available and none is reported missing
  B  `GET /api/v1/limits` answers measured, 721 frames, citing the receipt, for ltx25_distilled at 832x512
  C  with the receipts absent the answer degrades to none/null and names every geometry as missing
     (the degradation stays visible, as the existing probe pins)
  D  a mutant (the first version's `.parent` path) turns A and B red
  E  the gateway stays torch-free

Hygiene only: no engine, no card. Run with backend\\.venv\\Scripts\\python.exe.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


GOOD = 'if (config.OUTPUTS_ROOT / "receipts" / value[1]).is_file()}'
BAD = 'if (config.OUTPUTS_ROOT.parent / "receipts" / value[1]).is_file()}'


def load_gateway(outputs_root: Path, mutant: bool):
    import app  # noqa: F401
    from app import config
    config.OUTPUTS_ROOT = outputs_root
    path = BACKEND / "app" / "main.py"
    src = path.read_text(encoding="utf-8")
    if mutant:
        assert src.count(GOOD) == 1, "the receipt path line is not where the probe expects it"
        src = src.replace(GOOD, BAD)
    spec = importlib.util.spec_from_loader("app.main", loader=None, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules["app.main"] = module
    exec(compile(src, str(path), "exec"), module.__dict__)
    return module


def run(mutant: bool) -> None:
    scratch = Path(os.environ.get("TEMP") or tempfile.gettempdir())
    with tempfile.TemporaryDirectory(dir=scratch, prefix="receipts_probe_") as tmp:
        workspace = Path(tmp)
        outputs = workspace / "outputs"
        (outputs / "receipts").mkdir(parents=True)
        gateway = load_gateway(outputs, mutant)
        names = [receipt for _frames, receipt in gateway._MEASURED_CLIP_CEILINGS.values()]
        empty = gateway.api_limits("ltx25_distilled", 832, 512)
        check("C. with the receipts absent the answer is none/null and every geometry is named missing",
              empty["source"] == "none" and empty["max_frames"] is None
              and len(gateway._MEASURED_MISSING) == len(gateway._MEASURED_CLIP_CEILINGS),
              f"{empty['source']} missing={len(gateway._MEASURED_MISSING)}")
        for name in names:
            (outputs / "receipts" / name).write_text("{}", encoding="utf-8")
        gateway = load_gateway(outputs, mutant)
        check("A. with the four receipts present, every geometry is available and none is missing",
              len(gateway._MEASURED_AVAILABLE) == len(names) == 4 and not gateway._MEASURED_MISSING,
              f"available={len(gateway._MEASURED_AVAILABLE)} missing={gateway._MEASURED_MISSING}")
        got = gateway.api_limits("ltx25_distilled", 832, 512)
        check("B. ltx25_distilled at 832x512 answers measured, 721 frames, citing its receipt",
              got["source"] == "measured" and got["max_frames"] == 721 and "smokeB_clip_pass" in got["reason"],
              f"{got['source']} {got['max_frames']!r} {got['reason'][:90]}")


def main() -> int:
    if "--mutant" in sys.argv:
        run(True)
        print("MUTANT_RESULT " + json.dumps({"red": [n for n, ok in results if not ok]}))
        return 0
    print("== Z-374 follow-up: the limits route finds the receipts it cites ==")
    run(False)
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mutant"], capture_output=True, text=True,
                          timeout=300, env=dict(os.environ))
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("MUTANT_RESULT ")), None)
    red = json.loads(line.split(" ", 1)[1])["red"] if line else []
    check("D. MUTANT (the first version's OUTPUTS_ROOT.parent path) turns A and B red",
          any(r.startswith("A. ") for r in red) and any(r.startswith("B. ") for r in red),
          f"red: {[r[:50] for r in red]}" if line else f"child did not report: {proc.stdout[-200:]} {proc.stderr[-300:]}")
    check("E. the gateway ran without importing torch", "torch" not in sys.modules, "")
    passed = sum(1 for _, ok in results if ok)
    print(f"\n{'ALL PASS' if passed == len(results) else 'FAILED'}  {passed}/{len(results)}  (hygiene only)")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
