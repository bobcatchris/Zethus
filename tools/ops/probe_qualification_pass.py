"""CPU self-test for tools/ops/qualification_pass.py's judges (Z-256).

AUTHORED 2026-11-01 under the soak window, UNEXECUTED; it runs at the soak's close
before the pass's first GPU leg. Fixtures are shaped like the producers' own receipts:
run_generation_test.py writes receipt["cancel"] = {"seconds_to_terminal_event",
"lag_source", ...}; soak job records carry verdict / workload / core_judged_excess_mb /
denoise_ms. Mutants: an over-law cancel, a harness-stamped (non-ws_event) lag, a missing
cancel block, a switch that never returns, a spilling job - each must go RED.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qualification_pass import judge_cancel, judge_fault_suite, judge_switch  # noqa: E402

checks = 0
failures = []


def check(name, cond):
    global checks
    checks += 1
    if not cond:
        failures.append(name)
        print(f"  RED  {name}")


def cancel_receipt(lag=0.073, source="ws_event", spill=0.0):
    return {"cancel": {"seconds_to_terminal_event": lag, "lag_source": source},
            "core_judged_excess_mb": spill}


def job(workload, verdict="PASS", excess=0.0, denoise_ms=1000.0):
    return {"workload": workload, "verdict": verdict,
            "core_judged_excess_mb": excess, "denoise_ms": denoise_ms}


# fault suites: exit code is the verdict
check("fault suite exit 0 passes", judge_fault_suite("ipc_protocol", 0)["ok"])
check("fault suite exit 1 fails", not judge_fault_suite("ipc_protocol", 1)["ok"])

# cancel: the law, the source, the spill, the missing block
check("cancel 73 ms on ws_event passes", judge_cancel(cancel_receipt())["ok"])
check("cancel at exactly 250 ms passes", judge_cancel(cancel_receipt(lag=0.250))["ok"])
check("MUTANT cancel 264 ms fails (the Z-251 c4 reading)",
      not judge_cancel(cancel_receipt(lag=0.264))["ok"])
check("MUTANT cancel stamped by the harness fails",
      not judge_cancel(cancel_receipt(source="runner"))["ok"])
check("MUTANT receipt with no cancel block fails", not judge_cancel({})["ok"])
check("MUTANT cancel over a spilling job fails",
      not judge_cancel(cancel_receipt(spill=12.5))["ok"])
check("MUTANT cancel with no spill figure fails",
      not judge_cancel({"cancel": {"seconds_to_terminal_event": 0.1,
                                    "lag_source": "ws_event"}})["ok"])

# switching: A -> B -> A, all pass, cold/warm reported; the named defects fail
good = [job("ltx25-short", denoise_ms=1200.0), job("h3-short", denoise_ms=3000.0),
        job("ltx25-short", denoise_ms=900.0)]
verdict = judge_switch(good)
check("switch A-B-A passes", verdict["ok"])
check("switch reports warm under cold",
      verdict["cold_warm"] and verdict["cold_warm"]["warm_over_cold"] == 0.75)
check("MUTANT switch that never returns fails",
      not judge_switch([job("ltx25-short"), job("h3-short"), job("h3-fasth3-omni-short")])["ok"])
check("MUTANT switch with a failed job fails",
      not judge_switch([job("ltx25-short"), job("h3-short", verdict="FAIL"), job("ltx25-short")])["ok"])
check("MUTANT switch with a spilling job fails",
      not judge_switch([job("ltx25-short"), job("h3-short", excess=3.0), job("ltx25-short")])["ok"])
check("MUTANT two-job switch fails", not judge_switch([job("ltx25-short"), job("h3-short")])["ok"])

print(f"[{checks - len(failures)} PASS / {len(failures)} FAIL] probe_qualification_pass")
raise SystemExit(1 if failures else 0)
