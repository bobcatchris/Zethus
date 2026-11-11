"""Z-486 mutants: each fix of tools/ops/proof_gates (A diagnostics, B pinned bank, C recovery window, D lease session) is switched off in turn and the
fixture that guards it MUST turn red. Usage: python tools/ops/probe_z486_mutants.py   (exit 0 when every mutant is caught)."""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.ops.probe_proof_gates import run_fixtures_for_module  # noqa: E402
from tools.ops.proof_gates import context  # noqa: E402


def failing(mod) -> set[str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_fixtures_for_module(mod, verbose=True)
    return set(re.findall(r"\[FAIL\] (\S+?):", buf.getvalue()))


def fixture_verdict(mod, name: str) -> str:
    """What the module's judge says on one of its own fixtures (the 'before' reading of a mutant)."""
    from tools.ops.proof_gates.context import make_context
    fix = next(f for f in mod.FIXTURES if f["name"] == name)
    return mod.judge(make_context(receipt_items=fix["receipts"], since=fix.get("since", 0.0), shared_root=ROOT))["verdict"]


def mutated_source(module_name: str, old: str, new: str):
    path = ROOT / "tools" / "ops" / "proof_gates" / (module_name.rsplit(".", 1)[1] + ".py")
    src = path.read_text(encoding="utf-8")
    assert src.count(old) == 1, (module_name, old)
    spec = importlib.util.spec_from_file_location(module_name + "_mutant", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "tools.ops.proof_gates"
    exec(compile(src.replace(old, new), str(path), "exec"), mod.__dict__)
    return mod


def main() -> int:
    ok = True

    def verdict(name: str, guard: str, bad: set[str], clean: set[str]) -> None:
        nonlocal ok
        caught = guard in bad and guard not in clean
        ok &= caught
        print(f"[{'PASS' if caught else 'FAIL'}] MUTANT [{name}] turns {guard} red (red with the mutant: {sorted(bad - clean)})")

    g06 = importlib.import_module("tools.ops.proof_gates.g06_clip_lengths")
    g08 = importlib.import_module("tools.ops.proof_gates.g08_cancel")
    g12 = importlib.import_module("tools.ops.proof_gates.g12_soak")
    clean06, clean08, clean12 = failing(g06), failing(g08), failing(g12)
    assert not (clean06 or clean08 or clean12), ("the fixtures are not clean before the mutants", clean06, clean08, clean12)

    # A: a diagnostic receipt counts again
    orig = context.Receipt.is_diagnostic
    context.Receipt.is_diagnostic = property(lambda self: False)
    try:
        verdict("A: a d1_ diagnostic leg counts and displaces the counted one", "green_a_later_diagnostic_leg_does_not_displace_the_counted_one", failing(g06), clean06)
    finally:
        context.Receipt.is_diagnostic = orig

    # B: the bank row never looks at the pin
    orig_bank = g06._bank_row
    g06._bank_row = lambda r, label, family: g06.crit(f"{label}: bank", "none", "not read", True, r.filename)
    try:
        verdict("B: the bank row reads GREEN whatever the plan says", "red_pinned_bank_is_a_diagnostic_not_the_proof", failing(g06), clean06)
    finally:
        g06._bank_row = orig_bank

    # C: the next-job rule has no window. The window test is on the `if` line Z-504 wrote (g08 `_first_follow`):
    #    `if st > at and st - at <= RECOVERY_WINDOW_S \` (the `and (base ...)` continues on the next line).
    m_c = mutated_source("tools.ops.proof_gates.g08_cancel", "if st > at and st - at <= RECOVERY_WINDOW_S", "if st > at")
    verdict("C: the next job completes at any time after the cancel", "no_receipt_next_job_forty_minutes_after_the_cancel", failing(m_c), clean08)

    # C2 (own, same anchor): the window is zero seconds, so an in-window follow-up is not found
    m_c2 = mutated_source("tools.ops.proof_gates.g08_cancel", "if st > at and st - at <= RECOVERY_WINDOW_S", "if st > at and st - at <= 0.0")
    verdict("C2: the window is zero seconds: an in-window follow-up is not found", "red_next_job_failed_inside_window", failing(m_c2), clean08)

    # C3 (own, same anchor): the window is 45 minutes, so the 40-minute follow-up counts
    m_c3 = mutated_source("tools.ops.proof_gates.g08_cancel", "if st > at and st - at <= RECOVERY_WINDOW_S", "if st > at and st - at <= RECOVERY_WINDOW_S * 3")
    verdict("C3: the window is 45 minutes: the 40-minute follow-up counts", "no_receipt_next_job_forty_minutes_after_the_cancel", failing(m_c3), clean08)

    # D: the lease row never stops at a later acquire
    m12 = mutated_source("tools.ops.proof_gates.g12_soak", "if r.timestamp > loop_end and (", "if False and (")
    verdict("D: the lease row reads a release after a later acquire", "no_receipt_a_later_session_release_is_not_the_loops", failing(m12), clean12)

    # F: the core's file-step cancel `export:<n>` is not the mux row (the judge as it stood before Z-486 F)
    guard = "green_the_core_export_cancel_is_the_mux_row"
    m_stage = mutated_source("tools.ops.proof_gates.g08_cancel", 'STAGE_ALIASES = {"export": "mux"}', "STAGE_ALIASES = {}")
    bad = failing(m_stage)
    verdict("F1: `export` is not mapped onto the mux row", guard, bad, clean08)
    print(f"      before the map the judge reads that receipt shape as {fixture_verdict(m_stage, guard)!r}, with it {fixture_verdict(g08, guard)!r}")
    m_tok = mutated_source("tools.ops.proof_gates.g08_cancel", '"mux": ("mux|export",)', '"mux": ("mux",)')
    verdict("F2: the idle row looks for the leg token `mux` only", guard, failing(m_tok), clean08)
    print(f"      with the idle token `mux` only the judge reads it as {fixture_verdict(m_tok, guard)!r}")

    # F3 (Z-489): the 18:07 receipt's own shape, transcribed field for field under a counted name
    # (the file itself is `<stamp>_d1_`, a diagnostic leg that is never a W4 receipt). The
    # runner builds the world with real_export_cancel_world(); no hand-typed payload here (R4).
    from tools.ops.proof_gates.context import make_context  # noqa: E402
    from tools.ops.probe_proof_gates import real_export_cancel_world  # noqa: E402
    shape = real_export_cancel_world()

    def shape_verdict(mod) -> str:
        return mod.judge(make_context(receipt_items=shape["receipts"],
                                      since=shape["since"], shared_root=ROOT))["verdict"]

    clean_shape, reverted_shape = shape_verdict(g08), shape_verdict(m_stage)
    caught = clean_shape == "GREEN" and reverted_shape == "NO RECEIPT"
    ok &= caught
    print(f"[{'PASS' if caught else 'FAIL'}] MUTANT [F3: the real 18:07 export receipt shape, "
          f"map reverted] reads NO RECEIPT (clean {clean_shape!r}, mutant {reverted_shape!r})")

    # H (OpenCode's want): the scan stops at ANY acquire, the loop's own restarts included
    g12 = "green_an_acquire_during_the_loop_does_not_hide_the_loops_own_stop"
    m_any = mutated_source("tools.ops.proof_gates.g12_soak", "if r.timestamp > loop_end and (", "if (")
    verdict("H: the lease scan stops at any acquire, one inside the loop too", g12, failing(m_any), clean12)

    # I, J, K (audit 19:40): the first receipt on disk speaks instead of the right one
    g13m = __import__("tools.ops.proof_gates.g13_stop_restart", fromlist=["x"]); g09m = __import__("tools.ops.proof_gates.g09_settings_labels", fromlist=["x"])
    clean13, clean09 = failing(g13m), failing(g09m)
    m_i = mutated_source("tools.ops.proof_gates.g08_cancel", "if i.timestamp >= r.timestamp\n                 and all(", "if all(")
    verdict("I: the first idle receipt on disk is the cancel's, whichever window wrote it", "red_the_cancels_own_idle_receipt_not_an_older_windows", failing(m_i), clean08)
    m_j = mutated_source("tools.ops.proof_gates.g13_stop_restart", 'g13 = max((r for r in w4 if r.schema == "zethus.g13/1"), key=lambda r: r.timestamp, default=None)',
                         'g13 = next((r for r in w4 if r.schema == "zethus.g13/1"), None)')
    verdict("J: the oldest g13 receipt speaks", "green_a_later_g13_receipt_speaks_over_an_older_one", failing(m_j), clean13)
    m_k = mutated_source("tools.ops.proof_gates.g09_settings_labels", 'return r.data.get("family_kind") or (r.data.get("selected") or {}).get("family_kind")',
                         'return (r.data.get("selected") or {}).get("family_kind")')
    verdict("K: the page rows read selected.family_kind only", "green_the_real_probe_shape_family_kind_at_the_top", failing(m_k), clean09)

    # L, M, N (Z-436 row (a), newest PUT per model): the row pools the worst of old and new / the newest PUT hides every other model / a clearing PUT displaces an override
    m_l = mutated_source("tools.ops.proof_gates.g09_settings_labels", "    if newest_per_model:\n", "    if False:\n")
    verdict("L: the memory-profile row pools every PUT, the older tree's RED wins", "green_newest_memory_profile_put_supersedes_an_older_red", failing(m_l), clean09)
    m_m = mutated_source("tools.ops.proof_gates.g09_settings_labels", 'or ("unmatched", r.filename)', 'or ("unmatched", r.filename)\n            model = "all"')
    verdict("M: the newest PUT of the field hides every other model's PUT", "red_a_newer_put_for_another_model_does_not_hide_this_models_red", failing(m_m), clean09)
    m_n = mutated_source("tools.ops.proof_gates.g09_settings_labels", '            if r.data["put"][put_key] == 0:\n                continue\n', "")
    verdict("N: a clearing PUT (0) supersedes the override's reading", "green_a_clearing_put_supersedes_nothing", failing(m_n), clean09)

    # G (audit): the idle rows must find the leg ids the W6 manifest names
    wid = "green_the_w6_leg_ids_find_their_idle_rows"
    m_leg = mutated_source("tools.ops.proof_gates.g08_cancel", '"native denoise": ("ltx", "step2")', '"native denoise": ("ltx", "step_2")')
    verdict("G1: the native idle row looks for `step_2`, not the W6 leg id `w6_cancel_ltx_step2`", wid, failing(m_leg), clean08)

    print("ALL MUTANTS CAUGHT" if ok else "A MUTANT SURVIVED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
