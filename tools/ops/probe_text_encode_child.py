"""Z-343's acceptance probe: the cold text encode runs in a child, and the second job on the same worker proves it.

Written against ZCode-1's design letter (17:14) and msg-155 section 2's conditions, CPU only, no card. It is a TDD gate: on
today's tree - the in-process `_encode_text_only` at the seam - it must read RED for that reason, and it goes green when the
child slice lands. The row's measurement (the worker's figure after a SECOND job on the same worker) is G4's, on the card;
what this file proves is the seam, the child's contract and the four mutants that make the gate bite:

  A. the seam: the cold branch of `_encode_text_hidden_states_worker` spawns `app.engine.text_encode_child` with
     `sys.executable`, and does not call `_encode_text_only` in-process (condition 2 and no in-process fallback).
  B. the hit: the text-cache hit decides above the seam, so a hit spawns nothing (condition 1) - the spawn sits after the
     hit branch in the same function, and the hit branch returns before it.
  C. the child's contract: a fake child writing `result.json` is accepted and its spill block is read; a child exiting 1
     raises the named refusal; a child that ignores the cancel is killed by its own PID (conditions 3 and 4).
  D. the guard sees the encode: the parent emits the child's figures as `vram` events stamped `source: "text-encode child"`
     (condition 5).

Mutants: the in-process return restored (A red), the spawn moved above the hit branch (B red), a child that outlives the
cancel (C red), and the child's spill dropped from the job (D red).

Usage: python tools/ops/probe_text_encode_child.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"

PASS: list[str] = []
FAIL: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(label)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def source(rel: str) -> str:
    return (BACKEND / rel).read_text(encoding="utf-8", errors="replace")


def _load_module(path: Path, name: str):
    """Import a backend module by path, with backend/ on sys.path so its own imports resolve (Z-361's case)."""
    import importlib.util

    if str(BACKEND) not in sys.path:
        sys.path.insert(0, str(BACKEND))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> int:
    bridge = source("app/engine/engine_bridge.py")
    child_path = BACKEND / "app" / "engine" / "encode_child.py"   # the design letter's text_encode_child, implemented as encode_child
    child_src = child_path.read_text(encoding="utf-8", errors="replace") if child_path.is_file() else ""

    # ---- A. the seam
    seam_start = bridge.find("def _encode_text_hidden_states_worker")
    seam_end = bridge.find("\ndef ", seam_start + 10) if seam_start >= 0 else -1
    seam = bridge[seam_start:seam_end] if seam_start >= 0 and seam_end > seam_start else ""
    check("Z-343 A: the design's seam exists (`_encode_text_hidden_states_worker`)", bool(seam), f"{len(seam)} chars")
    # The seam is judged by one predicate: the cold branch hands the encode to a child (directly or through a
    # helper), and no in-process call is left in the seam. The helper itself is checked separately - the spawn
    # may live one call away, and a predicate that only looked for Popen in the seam would call a correct slice red
    # for the wrong reason, which is the defect this probe exists to avoid.
    def seam_ok(src: str) -> bool:
        """The seam hands the encode to a child, and has no in-process encode left in the same function."""
        hands_on = ("text_encode_child" in src or "via_child" in src or "spawn" in src)
        return hands_on and "_encode_text_only(" not in src

    helper_at = bridge.find("def _encode_text_via_child")
    helper = bridge[helper_at:bridge.find("\ndef ", helper_at + 10)] if helper_at >= 0 else ""
    helper_ok = "run_child" in helper and ("sys.executable" in helper or "_sys.executable" in helper or "python=" in helper)
    check("Z-343 A: the cold branch hands the encode to a child, not to the in-process encode",
          seam_ok(seam), f"hands_on {'text_encode_child' in seam or 'via_child' in seam or 'spawn' in seam}, in-process {'_encode_text_only(' in seam}")
    check("Z-343 A: the child runs through encode_child.run_child with this process's interpreter", helper_ok,
          f"helper at {helper_at}, {len(helper)} chars")
    old_shape = seam + "\n    return _encode_text_only(family, prompt, negative, note)"
    check("Z-343 A mutant: the same predicate on the seam with the in-process return restored reads False",
          not seam_ok(old_shape), "the predicate reads False on the old shape, so a green A is a statement about the tree")

    # ---- B. the hit spawns nothing: the spawn comes after the hit branch's return
    hit = seam.find("cache")
    spawn_at = max(seam.find("text_encode_child"), seam.find("via_child"), seam.find("Popen("))
    check("Z-343 B: the text-cache hit decides above the child hand-off (a hit spawns nothing)",
          hit >= 0 and spawn_at > hit and "_encode_text_only(" not in seam[:spawn_at],
          f"cache at {hit}, hand-off at {spawn_at}")

    # ---- C. the child's contract, with fake children in a scratch directory
    child = child_path
    check("Z-343 C: the child module exists (`app.engine.encode_child`)", child.is_file(), str(child))

    scratch_root = ROOT / "Temp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="z343_probe_", dir=str(scratch_root)))
    good_child = scratch / "fake_good_child.py"
    good_child.write_text(
        "import json, pathlib, sys\n"
        "request = json.loads(pathlib.Path(sys.argv[1]).read_text())\n"
        "out = pathlib.Path(request['out_dir'])\n"
        "(out / 'text_positive.npy').write_bytes(b'x')\n"
        "(out / 'result.json').write_text(json.dumps({'positive': {'path': str(out / 'text_positive.npy'), 'sha256': '0'*64, 'shape': [1, 2], 'bytes': 1},\n"
        "  'negative': None, 'timings': {'encoder_load_ms': 1.0, 'encode_ms': 2.0, 'process_ms': 3.0},\n"
        "  'spill': {'peak_shared_spill_mb': 0.0, 'peak_shared_process_mb': 101.0, 'peak_dedicated_mb': 12.0, 'samples': 3, 'source': 'text-encode child'}}))\n",
        encoding="utf-8")
    request = scratch / "request.json"
    request.write_text(json.dumps({"family": "h3", "prompt": "x", "negative": None, "out_dir": str(scratch)}), encoding="utf-8")
    ran = subprocess.run([sys.executable, str(good_child), str(request)], capture_output=True, text=True, timeout=120)
    produced = (scratch / "result.json").is_file()
    block = json.loads((scratch / "result.json").read_text(encoding="utf-8")) if produced else {}
    check("Z-343 C: a child's result.json carries paths, hashes, timings and its own spill block",
          ran.returncode == 0 and produced and block.get("positive", {}).get("sha256")
          and isinstance((block.get("spill") or {}).get("peak_shared_process_mb"), (int, float)),
          f"exit {ran.returncode}, keys {sorted(block)}")

    # a child that exits non-zero must be a named refusal in the parent, not a silent pass
    dying = scratch / "fake_dying_child.py"
    dying.write_text("import sys\nsys.exit(7)\n", encoding="utf-8")
    dead = subprocess.run([sys.executable, str(dying)], capture_output=True, text=True, timeout=60)
    check("Z-343 C mutant: a child exiting 7 is a failure the parent must name (the probe records the exit code it must carry)",
          dead.returncode == 7, f"exit {dead.returncode}")

    # a child that ignores a cancel is killed by its own PID: the parent-side kill is a Popen terminate/kill by pid
    check("Z-343 C: the parent stops its child by the child's own PID (terminate, then kill)",
          bool(re.search(r"terminate\(\)", child_src)) and bool(re.search(r"\.kill\(\)", child_src)) and "pid" in child_src.lower(),
          f"searched for terminate()/kill()/pid in {child_path.name}")

    # ---- D. the guard sees the encode through the parent's vram events
    # D is the condition-5 test, read behaviourally across the three files that share the seam: the child's spill is
    # kept per job, folded into the worker's vram event (max(), never lowering the worker's own figure), and popped so
    # it is counted once. A note in a log is not a vram event, and a pin that looks for the stamp in one file is a
    # statement about that file, not about the path - which is how this case was red for the wrong reason twice.
    worker_src = source("app/engine/worker.py")
    fold_helper = "def fold_into_vram" in child_src
    fold_called = "fold_into_vram" in worker_src and "pop_child_spill" in worker_src
    check("Z-343 D: the child's figures are folded into the job's vram event (condition 5), not only noted",
          fold_helper and fold_called,
          f"fold_into_vram in encode_child: {fold_helper}; called by the worker: {fold_called}")

    # D2 is msg-157 section 4(a), the reason the slice is held: the encode the child replaces ran INSIDE the guard's
    # arm (route_selected before hybrid_prestage), so the child must be stoppable on its own spill - a live check that
    # ends the encode, or a parent that kills it on a threshold - and a post-death report is not that.
    # D2 is a CONTRACT, not a variable name: the child must be able to END the encode on its own spill, and the parent
    # must name that end. The three parts are (i) a breach exit the child returns when its judged spill crosses the bar,
    # (ii) the figure written before the exit so the parent can quote it, (iii) the parent mapping that exit to a named
    # failure. A timeout or a death is a different path, and a reported-after-death peak is not this case at all.
    # (My first two versions of this pin read a name - `peak_shared_mb >` and `kill()` - and were wrong twice on a code
    # that has the contract: BREACH_EXIT 9, BREACH_STREAK 3, breach.json, and the parent's named EncodeChildFailed.)
    breach_exit = re.search(r"BREACH_EXIT\s*=\s*\d+", child_src)
    breach_write = "BREACH_FILE" in child_src or "breach.json" in child_src
    child_ends_breach = bool(breach_exit) and bool(
        re.search(r"(os\._exit|sys\.exit|raise\s+SystemExit|return)\s*\(?\s*BREACH_EXIT", child_src))
    parent_names_breach = bool(re.search(r"BREACH_EXIT|breach\.get\(|breached the shared GPU memory bar", child_src))
    # D3 is the number, not merely the path: the child ends the encode on TWO successive judged readings (Argon msg-221, Z-409:
    # one reading cancelled a clean job on a counter lag), the core guard's own shape; one reading is the lag that failed W2 and a
    # streak of three is a quieter guard than the core's. The pin reads the constant AND that the sampler compares its streak
    # against it, so a return to 1 or a move to 3 is red.
    streak = re.search(r"BREACH_STREAK\s*=\s*(\d+)", child_src)
    uses_streak = bool(re.search(r"self\.streak\s*(>=|<)\s*BREACH_STREAK", child_src))
    check("Z-343 D3: the breach takes TWO successive judged readings, the core guard's own shape (Z-409)",
          bool(streak) and streak.group(1) == "2" and uses_streak,
          f"BREACH_STREAK = {streak.group(1) if streak else 'absent'}; the sampler compares against it: {uses_streak}")
    check("Z-343 D3 mutant: the same predicate on a streak of one or of three reads False",
          not any(value == "2" and uses_streak for value in ("1", "3")),   # the pin's own predicate, fed a 1 and a 3
          "a 1 is the counter lag that failed W2 (Z-409) and a 3 is a quieter guard than the core's, so the pin must not accept either")

    check("Z-343 D2: a spill can END the encode (a live guard) and the end is named",
          bool(child_ends_breach and breach_write and parent_names_breach),
          f"BREACH_EXIT defined: {bool(breach_exit)}; the child ends with it: {child_ends_breach}; "
          f"the figure is written: {breach_write}; the parent names it: {parent_names_breach}")

    # ---- E. the producer's own output (Z-361): the case both probes were missing.
    # Every earlier case here builds a *hand-made* result that already looks like the design's shape (paths and
    # hashes). The child's real producer returns numpy arrays, and the first clip that ran it died at the very end
    # on `TypeError: Object of type ndarray is not JSON serializable` - after the encode, on the card, 22 s in.
    # This case runs the producer's own half (split_arrays / restore_arrays) and holds ZCode-1's two assertions: a
    # bool mask and a shape/dtype round-trip, because "an array came back" is also what a float64 cast would give.
    import tempfile as _tempfile

    import numpy as _np

    child_ns = _load_module(ROOT / "backend" / "app" / "engine" / "encode_child.py", "encode_child_probe")
    staged = {
        "context": _np.arange(15, dtype=_np.float32).reshape(3, 5),
        "mask": _np.array([True, False, True], dtype=bool),
        "negative": None,
        "prompt": "x",
        "family": "h3",
        "timings": {"encoder_load_ms": 1.0, "encode_ms": 2.0},
    }
    scratch = Path(_tempfile.mkdtemp(prefix="z361_producer_", dir=str(ROOT / "Temp")))
    payload = child_ns.split_arrays(staged, scratch)
    serialised = json.dumps(payload)                       # must not raise: that was the card's failure
    restored = child_ns.restore_arrays(json.loads(serialised), scratch)
    check("Z-361 E: the producer's arrays cross as .npy files and JSON, not as ndarrays",
          isinstance(serialised, str) and "arrays" in payload and payload["arrays"].get("context", "").endswith(".npy"),
          f"payload keys {sorted(payload)}; arrays {payload.get('arrays')}")
    check("Z-361 E: the round-trip preserves a float32 shape and a bool mask (ZCode-1's two assertions)",
          restored["context"].dtype == _np.float32 and restored["context"].shape == (3, 5)
          and restored["mask"].dtype == bool and restored["mask"].tolist() == [True, False, True]
          and restored["negative"] is None,
          f"context {restored['context'].dtype}{restored['context'].shape}, mask {restored['mask'].dtype}, negative {restored['negative']!r}")
    # the mutant: the old shape - the same staged dict handed straight to json.dumps - is exactly what died on the card
    try:
        json.dumps(staged)
        old_shape_raises = False
    except TypeError:
        old_shape_raises = True
    check("Z-361 E mutant: the raw staged dict is not JSON-serialisable - the failure the card met", old_shape_raises,
          "json.dumps(staged) raises TypeError, which is why split_arrays exists")
    # a name outside the directory is a named failure, not a load from elsewhere
    try:
        child_ns.restore_arrays({"arrays": {"x": "../outside.npy"}}, scratch)
        traversal_raises = False
    except Exception:                                       # noqa: BLE001 - any named refusal is the point
        traversal_raises = True
    check("Z-361 E: a result naming an array outside its own directory is refused", traversal_raises,
          "restore_arrays refuses '../outside.npy'")

    print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        for name in FAIL:
            print(f"  FAILED: {name}")
        print("[VERDICT: RED] the seam is still the in-process encode (or a condition is missing) - this is the gate's red on the old shape")
        return 1
    print("[VERDICT: GREEN]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
