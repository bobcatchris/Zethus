"""Z-263 guard: every timing key a reader reaches must exist in the runner's receipt.

Why this file exists: my first Z-263 branch renamed `timing.step_times_s` to a new name and kept
none - and `run_generation_test.py`'s own end-of-job report reads `tm['step_times_s']` BEFORE it
writes the receipt, so every job would have raised there and produced no receipt at all (msg-129
section 1(a)). A rename that empties a receipt silently is the same failure without the traceback.
This check is the tripwire for both: it reads the timing dict the runner actually builds (AST, so
nothing is imported or executed) and refuses if a key any reader reaches is missing.

The readers are declared here by name, because that is the contract: the key, the file, and the
line that reaches it. Adding a reader without adding it here is a gap, not a pass - the guard can
only prove what it is told, and the point is that the list is short and explicit.

Run (CPU only, no card, no lease, no gateway):
  python tools/ops/probe_timing_contract.py
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "tools" / "ops" / "run_generation_test.py"

# key -> the readers that reach it (file, why). msg-129's (a)-(d), made into a check.
REQUIRED: dict[str, list[tuple[str, str]]] = {
    "step_times_s": [
        ("run_generation_test.py", "the end-of-job report reads tm['step_times_s'] before writing the receipt"),
        ("native/tools/gateway_session/h3_cell_check.py", "h3_facts: the converged step and steady-step fallback"),
        ("native/tools/gateway_session/bank_check.py", "the bank judge's step timing"),
        ("native/tools/gateway_session/adapter_check.py", "the adapter judge's step timing"),
        ("tools/ops/probe_phase3_gate.py", "converged_step_s"),
        ("tools/ops/attribute_e2e.py", "attribution needs the per-step series"),
    ],
    "raw_step_times_ms": [
        ("tools/ops/soak.py", "timeline_denoise_ms zips it against the timeline's step_progress counts"),
        ("native/tools/gateway_session/preset_check.py", "denoise_times_s: same zip, same length contract"),
    ],
    "denoise_span_s": [
        ("tools/ops/soak.py", "the fallback where the per-step series is absent (span_first_event_to_last)"),
        ("tools/ops/probe_stat_suite.py", "M18: the speed metric's fallback span"),
    ],
    "first_step_after_dispatch_s": [
        ("tools/ops/probe_attention_telemetry_ui.mjs", "the UI panel's front-of-job figure, pinned to first event of any phase"),
    ],
    "end_to_end_s": [("tools/ops/soak.py", "the job's wall figure")],
    # Z-263's additive half: the phase-true figures. A reader moves to these by choice, so they
    # are part of the contract too - a rename here has the same cost, one layer later.
    "first_denoise_step_after_dispatch_s": [("(phase-true reader, by choice)", "the first denoising step")],
    "denoise_steps_span_s": [("(phase-true reader, by choice)", "first to last denoising step")],
    "raw_denoise_step_times_ms": [("(phase-true reader, by choice)", "one entry per denoising step")],
    "denoise_steps": [("(reader, by choice)", "how many denoising steps the receipt holds")],
    "step_progress_events": [("(reader, by choice)", "how many step_progress events of any phase")],
}


def _timing_keys(path: Path) -> set[str]:
    """The string keys of the dict literal assigned to a "timing" key, read without executing."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keys: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "timing" and isinstance(v, ast.Dict):
                    for kk in v.keys:
                        if isinstance(kk, ast.Constant) and isinstance(kk.value, str):
                            keys.add(kk.value)
    return keys


def main() -> int:
    keys = _timing_keys(RUNNER)
    if not keys:
        print(f"[FAIL] no timing dict found in {RUNNER.relative_to(ROOT)} - the guard cannot see the receipt")
        return 1
    print(f"the runner's timing dict holds {len(keys)} keys")
    failures = []
    for key, readers in REQUIRED.items():
        present = key in keys
        where = ", ".join(f"{f} ({why})" for f, why in readers)
        print(f"[{'PASS' if present else 'FAIL'}] timing.{key} is present - reached by {where}")
        if not present:
            failures.append(key)
    for key in sorted(keys - set(REQUIRED)):
        print(f"[note] timing.{key} is written but no reader is declared for it (fine; not part of the contract)")
    print(f"\n{len(REQUIRED) - len(failures)}/{len(REQUIRED)} contract keys present")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
