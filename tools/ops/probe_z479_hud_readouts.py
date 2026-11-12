"""Z-479: the HardwareHUD's two unwritten readouts are gated, or they lie.

`cu_occupancy_pct` and `gpu_temp_c` have no writer anywhere in `backend/app`, `backend/engine/worker` or
`native/core` (probe_studio_wire.py Finding F), yet the HUD drew both unconditionally, so every real job read
`0 %` and `0 °C` under a bar and a green band: a shipped zero dressed as a measurement. This probe pins the
gate, and it reads the gate out of the component rather than trusting a copy of the rule:

  A  CU Occupancy: the readout sits behind a guard that tests the field for presence AND a real reading (a
     payload of 0 or absent renders nothing), the label, the percentage and the bar width live INSIDE that
     guard, and a measured 85 renders "85%".
  B  GPU Temp: same guard shape (0 or absent renders nothing, 67 renders "67°C"), the bar divides the measured
     degrees by the 110 °C scale inside the guard, and the colour thresholds come from the source itself:
     above 90 crimson, above 75 amber, otherwise the safe band - the value's class and the bar's class agree.
  C  Parity with Finding F: nothing in this tree writes either field, and the names the HUD gates are the names
     the packet type declares and the store maps. If a writer ever appears, this check goes red on purpose and
     says so: the gate was the answer while the field was unwritten, and a writer has to be a deliberate change.
  M  Mutants: four source edits - the unconditional render restored, the occupancy guard reduced to a presence
     test, the temperature guard reduced to a presence test, the temperature thresholds flattened - each must
     turn its named check red.

CPU only, no card, no gateway, no browser: the guard, the format and the thresholds are evaluated from the
component's own text. Run with `backend\\Scripts\\python.exe tools/ops/probe_z479_hud_readouts.py [--mutants]`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HUD = ROOT / "frontend" / "src" / "components" / "hud" / "HardwareHUD.tsx"
FAILS: list[str] = []


def tree_paths(root: Path) -> tuple[Path, Path, Path]:
    """The component, the store and the packet type under `root` (a mutant child names its own root)."""
    return (root / "frontend" / "src" / "components" / "hud" / "HardwareHUD.tsx",
            root / "frontend" / "src" / "store" / "useZethusStore.ts",
            root / "frontend" / "src" / "types" / "zethus.ts")


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f" - {detail}" if detail else ""), flush=True)
    if not ok:
        FAILS.append(label)


# --- reading the component ---------------------------------------------------------------------------------------
class _AnyNone:
    """Any other `telemetry.x` in a guard reads as absent."""

    def __getattr__(self, _name: str):
        return None


def guarded_block(src: str, field: str) -> tuple[str | None, str | None]:
    """The guard condition in front of `field`'s readout and the JSX rendered inside it."""
    i = src.find("{telemetry.%s" % field)
    while i != -1:
        m = re.compile(r"\{([^{}]*?)&&\s*\(").match(src, i)
        if m and f"telemetry.{field}" in m.group(1):
            start = m.end()
            depth, j = 1, start
            while j < len(src) and depth:
                if src[j] == "(":
                    depth += 1
                elif src[j] == ")":
                    depth -= 1
                j += 1
            return m.group(1).strip(), src[start:j - 1]
        i = src.find("{telemetry.%s" % field, i + 1)
    return None, None


def guard_holds(cond: str, field: str, value) -> bool:
    """Evaluate the guard exactly as written: `&&`, `!= null`, `> 0`."""
    expr = cond.replace("&&", " and ").replace("!==", "!=").replace("null", "None")
    expr = expr.replace(f"telemetry.{field}", "v").replace("telemetry.", "other.")
    return bool(eval(expr, {"__builtins__": {}}, {"v": value, "other": _AnyNone()}))  # noqa: S307 - source text, one expression


def fixed(v: float, n: int) -> str:
    return f"{v:.{n}f}"


def rendered_value(block: str, field: str, value) -> str | None:
    m = re.search(r"value=\{`([^`]*)`\}", block)
    if not m:
        return None
    tpl = m.group(1)

    def sub(mm: re.Match) -> str:
        e = mm.group(1).replace(f"telemetry.{field}", "v")
        e = re.sub(r"Math\.round\((.*?)\)", r"round(\1)", e)
        e = re.sub(r"v\.toFixed\((\d+)\)", r"fixed(v, \1)", e)
        return str(eval(e, {"__builtins__": {}}, {"v": value, "round": round, "fixed": fixed}))  # noqa: S307

    return re.sub(r"\$\{([^{}]*)\}", sub, tpl)


def threshold_chain(expr: str, field: str) -> tuple[list[tuple[int, str]], str | None]:
    """The descending `> N ? "class" : ...` chain, in document order, plus its final class."""
    pairs = [(int(t), c) for t, c in re.findall(r"telemetry\.%s > (\d+)\s*\?\s*\"([^\"]+)\"" % field, expr)]
    tail = re.findall(r":\s*\"([^\"]+)\"", expr)
    return pairs, (tail[-1] if tail else None)


def class_for(pairs: list[tuple[int, str]], default: str | None, value: float) -> str | None:
    for t, c in pairs:
        if value > t:
            return c
    return default


def bar_class(block: str, field: str) -> tuple[list[tuple[int, str]], str | None]:
    m = re.search(r"barClass=\{cn\((.*?)\)\}", block, re.S)
    return threshold_chain(m.group(1), field) if m else ([], None)


def value_class(src: str) -> tuple[list[tuple[int, str]], str | None]:
    m = re.search(r"function tempClass\(c: number\): string \{(.*?)\n\}", src, re.S)
    if not m:
        return [], None
    body = m.group(1)
    pairs = [(int(t), c) for t, c in re.findall(r"if \(c > (\d+)\) return \"([^\"]+)\"", body)]
    returns = re.findall(r"return \"([^\"]+)\"", body)
    return pairs, (returns[-1] if returns else None)


def no_writer(key: str) -> list[str]:
    """Finding F's own scan: is there a writer of this quoted key in the backend or the core?"""
    roots = [ROOT / "backend" / "app", ROOT / "native" / "core" / "src", ROOT / "backend" / "engine" / "worker"]
    out = []
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*"):
            if p.is_file() and p.suffix in (".py", ".cpp", ".hpp", ".h", ".proto"):
                try:
                    t = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if re.search(r"[\"']" + key + r"[\"']", t):
                    out.append(p.relative_to(ROOT).as_posix())
    return out


def main(src_path: Path | None = None, root: Path = ROOT) -> int:
    hud, store_path, types_path = tree_paths(root)
    src = (src_path or hud).read_text(encoding="utf-8", errors="replace")
    store = store_path.read_text(encoding="utf-8", errors="replace")
    types = types_path.read_text(encoding="utf-8", errors="replace")

    # A. CU Occupancy
    cond, block = guarded_block(src, "cu_occupancy_pct")
    check("A1 CU Occupancy sits behind a guard that asks for presence and a real reading (0 and absent render nothing, 85 renders)",
          cond is not None and block is not None and "!= null" in cond
          and not guard_holds(cond, "cu_occupancy_pct", 0) and not guard_holds(cond, "cu_occupancy_pct", None)
          and guard_holds(cond, "cu_occupancy_pct", 85),
          f"guard={cond!r}")
    check("A2 the label, the percentage and the bar width are INSIDE that guard, so a zero cannot be drawn",
          block is not None and 'label="CU Occupancy"' in block and "Math.round(telemetry.cu_occupancy_pct)" in block
          and re.search(r"barPct=\{telemetry\.cu_occupancy_pct\}", block) is not None
          and rendered_value(block, "cu_occupancy_pct", 85) == "85%",
          f"value at 85={rendered_value(block, 'cu_occupancy_pct', 85) if block else None!r}")

    # B. GPU Temp
    tcond, tblock = guarded_block(src, "gpu_temp_c")
    check("B1 GPU Temp sits behind a guard that asks for presence and a real reading (0 and absent render nothing, 67 renders)",
          tcond is not None and tblock is not None and "!= null" in tcond
          and not guard_holds(tcond, "gpu_temp_c", 0) and not guard_holds(tcond, "gpu_temp_c", None)
          and guard_holds(tcond, "gpu_temp_c", 67),
          f"guard={tcond!r}")
    check("B2 the label, the 0-decimal degree value and the 110-degree bar live INSIDE that guard",
          tblock is not None and 'label="GPU Temp"' in tblock and "toFixed(0)" in tblock and "/ 110" in tblock
          and rendered_value(tblock, "gpu_temp_c", 67) == "67°C",
          f"value at 67={rendered_value(tblock, 'gpu_temp_c', 67) if tblock else None!r}")
    bpairs, bdefault = bar_class(tblock or "", "gpu_temp_c")
    vpairs, vdefault = value_class(src)
    check("B3 the thresholds come from the source and the bar and the value agree: 95 crimson, 80 amber, 67 the safe band",
          bool(bpairs) and bool(vpairs) and [t for t, _ in bpairs] == [90, 75] and [t for t, _ in vpairs] == [90, 75]
          and class_for(bpairs, bdefault, 95) == "bg-telemetry-crimson" and class_for(bpairs, bdefault, 80) == "bg-telemetry-amber"
          and class_for(bpairs, bdefault, 67) == "bg-telemetry-emerald"
          and (class_for(vpairs, vdefault, 95) or "").endswith("crimson") and (class_for(vpairs, vdefault, 80) or "").endswith("amber")
          and "hud-safe-text" in (class_for(vpairs, vdefault, 67) or ""),
          f"bar={bpairs}/{bdefault!r} value={vpairs}/{vdefault!r}")

    # C. parity with Finding F and the wire names
    w1, w2 = no_writer("cu_occupancy_pct"), no_writer("gpu_temp_c")
    check("C1 Finding F still holds: nothing in backend/app, backend/engine/worker or native/core writes either field (a writer means the gate was the wrong answer - relax it deliberately)",
          not w1 and not w2, f"writers={w1 + w2}")
    check("C2 the gated names are the names the packet type declares and the store maps (the HUD hides the wire's own fields)",
          re.search(r"^\s*cu_occupancy_pct: number;", types, re.M) is not None
          and re.search(r"^\s*gpu_temp_c: number;", types, re.M) is not None
          and "cu_occupancy_pct: num(raw.cu_occupancy_pct)" in store and "gpu_temp_c: num(raw.gpu_temp_c)" in store)

    print(f"\n{len(FAILS)} FAIL: {FAILS}" if FAILS else "\nALL PASS")
    return 1 if FAILS else 0


# --- mutants ------------------------------------------------------------------------------------------------------
MUTANTS: dict[str, tuple[list[tuple[str, str]], str]] = {
    "unconditional-render": (
        [("{telemetry.cu_occupancy_pct != null && telemetry.cu_occupancy_pct > 0 && (", "{("),
         ("{telemetry.gpu_temp_c != null && telemetry.gpu_temp_c > 0 && (", "{(")],
        "A1"),
    "occupancy-presence-only": (
        [("{telemetry.cu_occupancy_pct != null && telemetry.cu_occupancy_pct > 0 && (",
          "{telemetry.cu_occupancy_pct != null && (")],
        "A1"),
    "temperature-presence-only": (
        [("{telemetry.gpu_temp_c != null && telemetry.gpu_temp_c > 0 && (",
          "{telemetry.gpu_temp_c != null && (")],
        "B1"),
    "thresholds-flattened": (
        [("telemetry.gpu_temp_c > 90", "telemetry.gpu_temp_c > 900"),
         ("telemetry.gpu_temp_c > 75", "telemetry.gpu_temp_c > 750")],
        "B3"),
}


def mutated_copy(name: str) -> Path:
    edits, _ = MUTANTS[name]
    src = HUD.read_text(encoding="utf-8", errors="replace")
    for old, new in edits:
        if src.count(old) != 1:
            raise SystemExit(f"mutant {name}: {old!r} occurs {src.count(old)} times, expected 1")
        src = src.replace(old, new)
    out = Path(tempfile.mkdtemp(prefix="z479_", dir=str(ROOT / "Temp" / "proof")))
    path = out / "HardwareHUD.tsx"
    path.write_text(src, encoding="utf-8")
    return path


def run_mutants() -> int:
    print(f"== Z-479 mutants: {len(MUTANTS)} edits, each must turn its named check red ==")
    bad = []
    for name, (_, expect) in MUTANTS.items():
        t0 = time.time()
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mutant", name, "--root", str(ROOT)],
                           capture_output=True, text=True, cwd=str(ROOT))
        tail = (r.stdout or "") + (r.stderr or "")
        hit = any(line.startswith("[FAIL]") and line[7:].startswith(expect) for line in tail.splitlines())
        print(f"[{'CAUGHT' if hit else 'MISSED'}] {name} -> {expect} red={hit} exit={r.returncode} {time.time() - t0:.2f} s")
        if not hit or r.returncode == 0:
            bad.append(name)
    print(f"\n{len(MUTANTS) - len(bad)}/{len(MUTANTS)} mutants caught" if not bad else f"\nMISSED: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", help="run the checks against this mutant's edited component")
    ap.add_argument("--mutants", action="store_true", help="one child per mutant; each must turn its check red")
    ap.add_argument("--root", default=str(ROOT), help="the checkout to read the component and the wire names from")
    args = ap.parse_args()
    (ROOT / "Temp" / "proof").mkdir(parents=True, exist_ok=True)
    if args.mutants:
        raise SystemExit(run_mutants())
    keep = mutated_copy(args.mutant) if args.mutant else None
    try:
        raise SystemExit(main(keep, Path(args.root)))
    finally:
        if keep is not None:
            shutil.rmtree(keep.parent, ignore_errors=True)
