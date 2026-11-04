"""Z-498: CPU probe for the cancelled-run core check (``engine_expectation_checks``), on RECORDED samples.

No stack, no card, nothing written. The samples are the core_vram blocks and cancel triggers that the five
W6 cancel receipts of 2026-11-03 carry (``20261103-225436_w6_cancel_ltx_step2_fail``,
``..231104_w6_z351b_cold_load_fail``, ``..225705_w6_cancel_unc_step2_pass``,
``..230836_w6_cancel_mux_export_721_pass``, ``..231324_w6_cancel_vae_decode_121_pass``), copied as literals.

    python tools/ops/probe_cancel_core_check.py
"""
from __future__ import annotations

import importlib.util
import inspect
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("run_generation_test", _HERE / "run_generation_test.py")
R = importlib.util.module_from_spec(_spec)
sys.modules["run_generation_test"] = R
_spec.loader.exec_module(R)

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def row(core, trigger, expect="hybrid", wrong=False):
    return R.engine_expectation_checks(expect, {}, core, cancelled=True, trigger=trigger, wrong_engine=wrong)[0]


# Recorded W6 samples: (leg, core_vram as the receipt carried it, trigger dict as the receipt carried it, runner verdict then)
DENOISE = {"status": "denoise", "step": 2, "total_steps": 11, "phase": "denoise"}
COLD = {"status": "cold_load", "step": 0, "total_steps": 11, "phase": "cold_load"}
LTX_STEP2 = {"pid": 27048, "samples": 1, "peak_dedicated_mb": 343.8, "peak_shared_mb": 41.8,
             "timeline": [{"t": 7.6, "dedicated_mb": 343.8, "shared_mb": 41.8}]}
UNC_STEP2 = {"pid": 27048, "samples": 5, "peak_dedicated_mb": 16077.5}
MUX_EXPORT = {"pid": 27048, "samples": 121, "peak_dedicated_mb": 17125.0}
VAE_DECODE = {"pid": 27048, "samples": 5, "peak_dedicated_mb": 17615.8}


def main() -> int:
    print("# the five recorded W6 cancel legs")
    ok, name, detail = row(LTX_STEP2, DENOISE)[1], "ltx_step2", row(LTX_STEP2, DENOISE)[2]
    check("ltx_step2 (1 sample, 343.8 MB, trigger denoise): PASS (read FAIL in W6)", ok, detail)
    check("ltx_step2 detail names the unjudgeable floor and the core's status event",
          "not judgeable" in detail and "'denoise'" in detail and "Z-498" in detail, detail)
    r = row(None, COLD)
    check("cold_load (no core_vram, trigger cold_load): PASS (read FAIL in W6)", r[1], r[2])
    check("cold_load detail names the unjudgeable floor and the core's status event",
          "not judgeable" in r[2] and "'cold_load'" in r[2], r[2])
    check("unc_step2 (5 samples, 16,077.5 MB): PASS", row(UNC_STEP2, DENOISE)[1])
    check("mux_export_721 (121 samples, 17,125.0 MB): PASS", row(MUX_EXPORT, {"status": "export", "phase": "export"})[1])
    check("vae_decode_121 (5 samples, 17,615.8 MB): PASS", row(VAE_DECODE, {"status": "vae_decode", "phase": "vae_decode"})[1])

    print("\n# the check still bites")
    check("1 sample, trigger only REQUESTED ('denoise:2' string): FAIL", not row(LTX_STEP2, "denoise:2")[1])
    check("1 sample, dict trigger, no pid: FAIL", not row({"pid": None, "samples": 1, "peak_dedicated_mb": 343.8}, DENOISE)[1])
    check("3 samples all at 200 MB, dict denoise trigger: FAIL (a real under-floor core)",
          not row({"pid": 36056, "samples": 3, "peak_dedicated_mb": 200.0}, DENOISE)[1])
    check("2 samples at 343.8 MB, dict denoise trigger: FAIL (two ticks judge the floor)",
          not row({"pid": 36056, "samples": 2, "peak_dedicated_mb": 343.8}, DENOISE)[1])
    check("no core_vram, dict DENOISE trigger (not an early one): FAIL", not row(None, DENOISE)[1])
    check("no core_vram, trigger None: FAIL (Z-316)", not row(None, None)[1])
    check("a worker-engine status as the trigger is no core evidence: FAIL",
          not row({"pid": 36056, "samples": 1, "peak_dedicated_mb": 343.8}, {"status": "denoising", "phase": "denoising"})[1])
    check("wrong_engine set: the mode row fails first", not row(None, COLD, wrong="worker engine status")[1])
    check("the row keeps its first words",
          row(LTX_STEP2, DENOISE)[0].startswith(
              "the cancelled run ran on the core (core_vram: live pid, a sample, peak dedicated >= 1024 MB"))

    print("\n# mutants")
    src = inspect.getsource(R.engine_expectation_checks)
    cases = [("1 sample string", LTX_STEP2, "denoise:2"), ("2 samples dict", {"pid": 1, "samples": 2, "peak_dedicated_mb": 343.8}, DENOISE),
             ("none, dict denoise", None, DENOISE), ("1 sample no pid", {"pid": None, "samples": 1, "peak_dedicated_mb": 343.8}, DENOISE)]
    for label, a, b in (
        ("drop the observed-dict requirement", "isinstance(trigger, dict) and trig_phase in CORE_STATUSES", "trig_phase in CORE_STATUSES"),
        ("judge up to 2 samples as unjudgeable", "observed_core_status and samples < 2", "observed_core_status and samples < 3"),
        ("zero samples always live", "live = waived       #", "live = True       #"),
        ("one sample needs no pid", "live = bool(pid)    #", "live = True    #"),
    ):
        ns: dict = {}
        if a not in src:
            check(f"mutant '{label}' applies", False, "anchor not found")
            continue
        exec(compile(src.replace(a, b), "<mutant>", "exec"), {**R.__dict__}, ns)
        caught = [c for c, core, t in cases
                  if ns["engine_expectation_checks"]("hybrid", {}, core, cancelled=True, trigger=t)[0][1] != row(core, t)[1]]
        check(f"mutant '{label}' is caught", bool(caught), ", ".join(caught))

    print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        for n in FAIL:
            print(f"  FAILED: {n}")
        return 1
    print("[VERDICT: GREEN]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
