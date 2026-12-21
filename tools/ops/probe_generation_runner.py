"""CPU-only unit probe (Z-118): the generation runner's engine-expectation and cancel-budget audits.

Exercises the two helpers `run_generation_test.py` exposes for the Z-094 qualification receipts on
synthetic results - no gateway, no GPU, no model. Also pins that importing the runner stays
torch-free (it is a gateway-side tool).

    python tools/ops/probe_generation_runner.py
"""
from __future__ import annotations

import copy
import inspect
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def main() -> int:
    import run_generation_test as R

    check("importing the runner does not pull in torch (gateway-side tool)",
          "torch" not in sys.modules)

    rows = R.engine_expectation_checks("legacy", {"execution_mode": "legacy"})
    check("legacy: one row, and it passes", len(rows) == 1 and all(ok for _n, ok, _d in rows), str(rows))

    # handoff 2026-12-20 (release gates): a kernel id names a device backend the tree builds; "zethus.conv.v1", the old fixture, names none.
    rows = R.engine_expectation_checks("native", {"execution_mode": "native",
                                                  "component_routes": {"denoise": "native"},
                                                  "kernel_ids": ["hip.gemm"]})
    check("native with provenance: five rows, all pass (a video result carries no stage record, so none is asked of it)",
          len(rows) == 5 and all(ok for _n, ok, _d in rows), str([n for n, _o, _d in rows]))

    rows = R.engine_expectation_checks("native", {"execution_mode": "legacy"})
    check("native expected but legacy reported: the mode row fails and names what it saw",
          rows and not rows[0][1] and "legacy" in rows[0][2], rows[0][2])

    rows = R.engine_expectation_checks("native", {"execution_mode": "native"})
    oks = [ok for _n, ok, _d in rows]
    check("native without component_routes/kernel_ids: those rows fail (a label is not provenance)",
          len(rows) == 5 and oks[0] and not oks[1] and not oks[2], str(oks))

    rows = R.engine_expectation_checks("hybrid", {"execution_mode": "hybrid",
                                                  "component_routes": {"text_encoder": "python_compatibility"},
                                                  "kernel_ids": []})
    check("hybrid with routes but no kernel ids: the kernel row fails",
          not rows[2][1], rows[2][2])
    rows = R.engine_expectation_checks("hybrid", {"execution_mode": "hybrid",
                                                  "component_routes": {"text_encoder": "python_compatibility"},
                                                  "kernel_ids": ["hip.gemm"]})
    check("hybrid with routes and kernel ids: all four pass (the historical label keeps its python route; the kernel ids are still read)",
          len(rows) == 4 and all(ok for _n, ok, _d in rows), str(rows))

    # Z-316: a cancelled run proves it ran on the core from the core's own counters; the completed-run fields are gone
    live_core = {"pid": 36056, "samples": 7, "peak_dedicated_mb": 12792.0}
    rows = R.engine_expectation_checks("hybrid", {}, live_core, cancelled=True)
    check("cancelled with the core's counters: one row, and it passes", len(rows) == 1 and rows[0][1], str(rows))

    rows = R.engine_expectation_checks("hybrid", {}, None, cancelled=True)
    check("cancelled with no core_vram: the core row fails", len(rows) == 1 and not rows[0][1], str(rows))

    rows = R.engine_expectation_checks("native", {}, {"pid": 36056, "samples": 0, "peak_dedicated_mb": 12792.0},
                                       cancelled=True)
    check("cancelled with a core pid but no sample: the core row fails", not rows[0][1], rows[0][2])

    rows = R.engine_expectation_checks("hybrid", {}, {"pid": 36056, "samples": 3, "peak_dedicated_mb": 200.0},
                                       cancelled=True)
    check("cancelled with a peak under the floor: the core row fails", not rows[0][1], rows[0][2])

    # Z-481: memory floor waiver for early triggers before weight load (text_encode, cold_load)
    c1_core = {"pid": 32952, "samples": 1, "peak_dedicated_mb": 998.0}
    rows_c1 = R.engine_expectation_checks("hybrid", {}, c1_core, cancelled=True, trigger="text_encode:0")
    check("Z-481: early trigger text_encode:0 waives the memory floor (998 MB passes)",
          len(rows_c1) == 1 and rows_c1[0][1] and "waived" in rows_c1[0][0], str(rows_c1))

    rows_cold = R.engine_expectation_checks("native", {}, c1_core, cancelled=True, trigger={"status": "cold_load", "phase": "cold_load"})
    check("Z-481: early trigger dict cold_load waives the memory floor",
          len(rows_cold) == 1 and rows_cold[0][1] and "waived" in rows_cold[0][0], str(rows_cold))

    rows_denoise = R.engine_expectation_checks("hybrid", {}, c1_core, cancelled=True, trigger="denoise:0")
    check("Z-481: non-early trigger denoise:0 does not waive the floor (998 MB fails)",
          len(rows_denoise) == 1 and not rows_denoise[0][1], str(rows_denoise))

    # Z-481 mutant: waiver disabled -> text_encode:0 fails under 1024 MB
    mutant_ec: dict = {}
    mut_src = inspect.getsource(R.engine_expectation_checks).replace("waived = trig_phase in EARLY_TRIGGERS", "waived = False")
    exec(compile(mut_src, "<mutant>", "exec"), {**R.__dict__, "CORE_CANCEL_FLOOR_MB": R.CORE_CANCEL_FLOOR_MB, "EARLY_TRIGGERS": R.EARLY_TRIGGERS}, mutant_ec)
    m_res = mutant_ec["engine_expectation_checks"]("hybrid", {}, c1_core, cancelled=True, trigger="text_encode:0")
    check("Z-481 mutant: waiver disabled -> c1 fails", not m_res[0][1], str(m_res))

    # Z-481: wrong engine detection
    check("Z-481: expect native but worker status -> mismatch detected",
          bool(R.check_engine_status_mismatch("native", "denoising")))
    check("Z-481: expect legacy but core status -> mismatch detected",
          bool(R.check_engine_status_mismatch("legacy", "denoise")))
    check("Z-481: expect native and core status -> no mismatch",
          R.check_engine_status_mismatch("native", "denoise") is None)
    check("Z-481: expect legacy and worker status -> no mismatch",
          R.check_engine_status_mismatch("legacy", "denoising") is None)

    rows_wrong = R.engine_expectation_checks("native", {}, None, cancelled=True, wrong_engine="worker engine status detected")
    check("Z-481: wrong_engine flag fails the mode check immediately",
          len(rows_wrong) == 1 and not rows_wrong[0][1] and "wrong engine" in rows_wrong[0][2], str(rows_wrong))

    # Z-481 mutant: wrong engine check disabled -> no mismatch
    mut_mismatch = inspect.getsource(R.check_engine_status_mismatch).replace("if expect_engine in (\"native\", \"hybrid\") and st in WORKER_STATUSES:", "if False:")
    mutant_mm: dict = {}
    exec(compile(mut_mismatch, "<mutant>", "exec"), {**R.__dict__, "WORKER_STATUSES": R.WORKER_STATUSES, "CORE_STATUSES": R.CORE_STATUSES}, mutant_mm)
    check("Z-481 mutant: mismatch logic disabled -> returns None",
          mutant_mm["check_engine_status_mismatch"]("native", "denoising") is None)

    # Z-481: CLI exposes --cancel-delay-ms
    help_text_runner = subprocess.run([sys.executable, str(HERE / "run_generation_test.py"), "--help"],
                                      capture_output=True, text=True, timeout=60).stdout
    check("the CLI exposes --cancel-delay-ms (Z-481)", "--cancel-delay-ms" in help_text_runner)

    rows = R.engine_expectation_checks("hybrid", {"execution_mode": "hybrid", "component_routes": {"denoise": "native"},
                                                  "kernel_ids": ["hip.gemm"]})
    check("a completed run still reads its four provenance rows", len(rows) == 4 and all(r[1] for r in rows), str(rows))

    rows = R.engine_expectation_checks("hybrid", {"execution_mode": "hybrid", "component_routes": {"denoise": "native"}},
                                       None, cancelled=False)
    check("a completed run missing kernel ids still fails that row (unchanged)", not rows[2][1], rows[2][2])

    name, ok, detail = R.cancel_budget_check(250.0, 0.02)
    check("a 20 ms unwind passes the owner's 250 ms budget", ok and "250 ms" in name, detail)
    name, ok, detail = R.cancel_budget_check(250.0, 0.9)
    check("a 900 ms unwind fails it", not ok, detail)
    name, ok, detail = R.cancel_budget_check(250.0, None)
    check("no terminal event fails it", not ok, detail)

    help_text = subprocess.run([sys.executable, str(HERE / "run_generation_test.py"), "--help"],
                               capture_output=True, text=True, timeout=60).stdout
    check("the CLI exposes --expect-engine and --test-cancel-ms",
          "--expect-engine" in help_text and "--test-cancel-ms" in help_text)
    check("the CLI exposes --lora ID[:WEIGHT] (Z-207; probe_runner_lora.py holds the rest of it)",
          "--lora ID[:WEIGHT]" in help_text and callable(getattr(R, "parse_lora", None)) and callable(getattr(R, "lora_checks", None)))

    rows = R.engine_expectation_checks("native", None)
    check("a missing result is a failure, not a crash", rows and not rows[0][1], rows[0][2])

    # ---- Z-247: the --preset expectation, from the gateway's own recipe table
    exp = R.preset_expectation("wan22", "fast", 0, None)
    check("wan22 fast with no step opinion: the table's expansion (steps 4, cfg 1.0, the Lightning pair)",
          exp["name"] == "fast" and exp["applied"] is True and exp["steps"] == 4 and exp["cfg"] == 1.0
          and [row["name"] for row in exp["loras"]] == ["wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors",
                                                        "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors"]
          and all(row["strength"] == 1.0 for row in exp["loras"]), str(exp)[:200])
    exp_steps = R.preset_expectation("wan22", "fast", 12, None)
    check("a step opinion stands: the expected record's steps is null, cfg still the recipe's",
          exp_steps["steps"] is None and exp_steps["cfg"] == 1.0, str(exp_steps)[:160])
    exp_cfg = R.preset_expectation("wan22", "fast", 0, 2.0)
    check("a cfg opinion stands likewise", exp_cfg["steps"] == 4 and exp_cfg["cfg"] is None, str(exp_cfg)[:160])
    exp_q = R.preset_expectation("wan22", "quality", 0, None)
    check("quality expands to an empty recipe: applied false, nothing set",
          exp_q["applied"] is False and exp_q["steps"] is None and exp_q["cfg"] is None and exp_q["loras"] == [])
    for fam, word, why in (("wan22", "turbo", "an unknown word"), ("qwen21", "fast", "a family with no recipe")):
        try:
            R.preset_expectation(fam, word, 0, None)
            raised = ""
        except ValueError as exc:
            raised = str(exc)
        check(f"the expectation refuses {why}", bool(raised), raised)

    rec = dict(exp, loras=[dict(row) for row in exp["loras"]])
    check("the record the gateway stamps matches the expectation field for field",
          R.preset_mismatch(exp, rec, "job_completed") == "")
    check("no record (or a null one) is a mismatch, not a crash",
          "no preset record" in R.preset_mismatch(exp, None, "job_completed")
          and "no preset record" in R.preset_mismatch(exp, "fast", "job_completed"))
    check("a wrong step count is named", "steps" in R.preset_mismatch(exp, dict(rec, steps=8), "job_completed"))
    swapped = dict(rec, loras=[rec["loras"][1], rec["loras"][0]])
    check("the pair in the wrong order is named", "loras" in R.preset_mismatch(exp, swapped, "job_completed"))
    weak = dict(rec, loras=[dict(rec["loras"][0], strength=0.5), rec["loras"][1]])
    check("a wrong strength is named", "loras" in R.preset_mismatch(exp, weak, "job_completed"))
    check("applied flipped is named", "applied" in R.preset_mismatch(exp, dict(rec, applied=False), "job_completed"))
    check("a completed job under a refused preset is a mismatch",
          R.preset_mismatch(None, None, "job_completed") != "")
    check("a refused preset on a failed job with no record agrees",
          R.preset_mismatch(None, None, "job_failed") == "")
    check("a record left by a refused preset is named",
          R.preset_mismatch(None, rec, "job_failed") != "")
    check("the CLI exposes --preset (Z-247)", "--preset" in help_text)

    # ---- Z-247, the audit half (ZCode-1 14:00): with a preset, the recipe's adapters lead the expectation
    pair = [{"name": "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors", "strength": 1.0},
            {"name": "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors", "strength": 1.0}]
    control = {"features": {"loras_applied": pair + [{"name": "user_adapter.safetensors", "strength": 0.7}]}}
    asked = [{"id": "user_adapter.safetensors", "weight": 0.7}]
    rows = R.lora_checks(asked, control)
    check("without the preset's adapters the control reads red (the false red ZCode-1 measured)",
          rows and not rows[0][1], rows[0][2][:160])
    rows = R.lora_checks(asked, control, pair)
    check("with them, the recipe's lead is expected, in order, at its strengths",
          rows and rows[0][1], rows[0][2][:160])
    weak_pair = [dict(pair[0], strength=0.5), pair[1]]
    rows = R.lora_checks(asked, {"features": {"loras_applied": weak_pair + [{"name": "user_adapter.safetensors", "strength": 0.7}]}}, pair)
    check("a recipe adapter at the wrong strength still fails", rows and not rows[0][1])
    rows = R.lora_checks(asked, {"features": {"loras_applied": pair}}, pair)
    check("the user's adapter dropped behind the pair still fails", rows and not rows[0][1])
    rows = R.lora_checks(asked, {"features": {"loras_applied": pair + [{"name": "user_adapter.safetensors", "strength": 0.7},
                                                                    {"name": "extra.safetensors", "strength": 1.0}]}}, pair)
    check("padding behind the merged set still fails", rows and not rows[0][1])
    native = {"features": dict(control["features"]),
              "adapters": [{"name": n, "strength": s, "applied": True, "modules": 12, "applied_modules": 12,
                            "skipped_modules": 0} for n, s in
                           [(g["name"], g["strength"]) for g in pair] + [("user_adapter.safetensors", 0.7)]]}
    rows = R.lora_checks(asked, native, pair)
    check("a native control's adapters[] is judged over the merged set too",
          len(rows) == 4 and all(ok for _n, ok, _d in rows), str([(n[:40], o) for n, o, _d in rows]))

    # ---- Z-195: the conditions stamp carries the machine's memory (a cold bank refill is a number)
    ram = R.host_ram()
    check("host_ram reads this machine: total and available in MB, source named",
          "error" not in ram and ram["total_mb"] > 1000 and 0 < ram["available_mb"] <= ram["total_mb"]
          and (ram["used_pct"] == 0 or ram["available_mb"] < ram["total_mb"])
          and "standby" in ram["source"], str(ram))

    # Z-333: the guard's own record per receipt, and the worker's word when it has no guard
    guard_events = [
        {"job_id": "j1", "core_guard": "clean", "core_judged_excess_mb": 0.0, "core_over_readings": 0, "core_reading_age_s": 1.2},
        {"job_id": "j1", "core_guard": "over", "core_judged_excess_mb": 421.7, "core_over_readings": 1, "core_reading_age_s": 2.4},
        {"job_id": "j1", "core_guard": "over", "core_judged_excess_mb": 512.0, "core_over_readings": 2, "core_reading_age_s": 3.1},
        {"job_id": "j2", "core_guard": "unarmed"},
    ]
    block = R.core_guard_block(guard_events, "j1")
    check("Z-333: the receipt's core_guard block counts the ticks by state and keeps the largest figures",
          isinstance(block, dict) and block["ticks"] == 3 and block["states"] == {"clean": 1, "over": 2}
          and block["max_judged_excess_mb"] == 512.0 and block["max_over_readings"] == 2 and block["max_reading_age_s"] == 3.1,
          str(block))
    check("Z-333: a receipt whose ticks carry no field says UNARMED, not nothing",
          R.core_guard_block([{"job_id": "j1", "event": "vram"}], "j1") == "UNARMED"
          and R.core_guard_block([], "j1") == "UNARMED",
          str(R.core_guard_block([{"job_id": "j1", "event": "vram"}], "j1")))

    # the mutant: the same function with its UNARMED return dropped must red the case above
    mutant_ns: dict = {}
    exec(compile(inspect.getsource(R.core_guard_block).replace('return "UNARMED"', "return {}"), "<mutant>", "exec"), mutant_ns)
    check("mutant: the UNARMED return dropped -> the silent receipt would read as an empty block",
          mutant_ns["core_guard_block"]([], "j1") != "UNARMED", str(mutant_ns["core_guard_block"]([], "j1")))

    # the worker side: every tick without a guard says `unarmed`, and the arm and the first reading are logged
    worker_src = (ROOT / "backend" / "app" / "engine" / "worker.py").read_text(encoding="utf-8", errors="replace")
    pin_worker = lambda src: ('else {"core_guard": "unarmed"}' in src
                              and "[core_guard] armed for" in src
                              and "[core_guard] first core reading" in src)
    check("Z-333: the worker says `unarmed` on every tick without a guard and logs the arm and the first reading", pin_worker(worker_src))
    check("mutant: the unarmed fallback dropped -> the worker pin goes red",
          pin_worker(worker_src) and not pin_worker(worker_src.replace('else {"core_guard": "unarmed"}', "else")),
          "the pin's own predicate no longer discriminates")

    # Z-329's label, read by Z-364: the green spill line names whose figure the peak is - the worker's own, a folded
    # child's judged value, or a folded child's raw value (reporting only) - and prints the core's judged figure beside it
    runner_src = (ROOT / "tools" / "ops" / "run_generation_test.py").read_text(encoding="utf-8", errors="replace")
    pin_label = lambda src: "the peak is {_whose}" in src and "a folded child's RAW figure only" in src and "the core's judged figure is" in src
    check("Z-329: the green spill line names which instrument carried the figure", pin_label(runner_src))
    check("mutant: the label dropped -> the pin goes red",
          pin_label(runner_src) and not pin_label(runner_src.replace("the peak is {_whose}", "the peak is")),
          "the pin's own predicate no longer discriminates")

    # Z-336: the receipt names the desktop's share beside the worker's and the core's figures
    runner_src2 = (ROOT / "tools" / "ops" / "run_generation_test.py").read_text(encoding="utf-8", errors="replace")
    pin_desktop = lambda src: '"desktop_mb"' in src and "the desktop held" in src
    check("Z-336: the receipt carries the desktop's share and the line prints it", pin_desktop(runner_src2))
    check("mutant: the desktop field dropped -> the pin goes red",
          pin_desktop(runner_src2) and not pin_desktop(runner_src2.replace('"desktop_mb"', '"desktop_old"')),
          "the pin's own predicate no longer discriminates")

    # Z-333, second commit: the runner takes the gateway's config through a helper that puts backend/ on sys.path, because `app` is
    # not importable from the repo root where every window starts the runner (the bare import in run() killed the first live job
    # after the 13:00 instrument landed: the core finished, the receipt was never written). Only a fresh interpreter tells: this
    # probe's own may already carry the backend on its path.
    import json as _json
    import os as _os

    clean_env = {k: v for k, v in _os.environ.items() if k.upper() != "PYTHONPATH"}

    def fresh(code: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=clean_env, capture_output=True, text=True, timeout=120)

    real = fresh("import sys, json; sys.path.insert(0, 'tools/ops'); import run_generation_test as R; c = R.backend_config(); "
                 "print(json.dumps([c.VRAM_CORE_PINNED_BOUND_MB, c.VRAM_SHARED_FLOOR_MB]))")
    try:
        figures = _json.loads(real.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        figures = None
    check("Z-333 (second commit): from the repo root in a fresh interpreter, backend_config() returns the gateway's config and the two figures the spill line prints",
          real.returncode == 0 and isinstance(figures, list) and len(figures) == 2
          and all(isinstance(x, (int, float)) and x > 0 for x in figures),
          f"exit {real.returncode}, {figures}, {real.stderr.strip()[-160:]}")

    helper_src = inspect.getsource(R.backend_config)
    mutated = helper_src.replace("sys.path.insert(0, str(backend))", "pass")
    mutant = fresh("import sys\nfrom pathlib import Path\n" f"ROOT = Path({str(ROOT)!r})\n" + mutated + "\nbackend_config()\nprint('IMPORTED')")
    check("mutant: the sys.path insert dropped -> the same helper dies with ModuleNotFoundError, the crash the live job met",
          helper_src != mutated and mutant.returncode != 0 and "ModuleNotFoundError" in mutant.stderr and "IMPORTED" not in mutant.stdout,
          f"differs {helper_src != mutated}, exit {mutant.returncode}, {mutant.stderr.strip()[-120:]}")

    runner_src3 = (ROOT / "tools" / "ops" / "run_generation_test.py").read_text(encoding="utf-8", errors="replace")
    pin_site = lambda src: "_config = backend_config()" in src and src.count("from app import config") == 1
    check("Z-333 (second commit): run() takes the config through backend_config() and no other bare `from app import config` is left", pin_site(runner_src3))
    check("mutant: the bare import put back at the call site -> the pin goes red",
          pin_site(runner_src3) and not pin_site(runner_src3.replace("_config = backend_config()", "from app import config as _config")),
          "the pin's own predicate no longer discriminates")

    # Z-364: the spill row judges by SOURCE. summarise_vram keeps the event the peak came from, the worker's own peak
    # (events with no child field), and the folded child's judged figure when one is there; a raw child figure in the
    # judged field must not condemn the clip, and a worker figure above 0.0 must.
    def _vram_event(t, shared, process=5.9, **extra):
        return {"job_id": "j364", "_t": t, "vram_dedicated_mb": 2000.0, "vram_shared_mb": shared,
                "vram_shared_process_mb": process, "vram_pinned_registered_mb": 0.0, "vram_pinned_allocator_mb": 0.0,
                "vram_shared_allowance_mb": 256.0, **extra}

    worker_spill = R.summarise_vram([_vram_event(1.0, 0.0), _vram_event(2.0, 301.6)], "j364")
    check("Z-364: a worker figure of 301.6 is kept as the worker's own peak and names its event",
          worker_spill["worker_peak_shared_spill_mb"] == 301.6 and (worker_spill.get("spill_event") or {}).get("t_s") == 1.0,
          f"worker peak {worker_spill['worker_peak_shared_spill_mb']}, event {worker_spill.get('spill_event')}")
    folded = R.summarise_vram([_vram_event(1.0, 0.0),
                               _vram_event(2.0, 301.6, child_spill_mb=3543.0, child_spill_judged_mb=0.0, child_spill_samples=4,
                                           child_spill_source="text-encode child")], "j364")
    check("Z-364: a folded child's raw 301.6 with a judged 0.0 is NOT the worker's peak, and the event carries the fields",
          folded["worker_peak_shared_spill_mb"] is not None and folded["worker_peak_shared_spill_mb"] < 1.0
          and (folded.get("spill_event") or {}).get("child_spill_judged_mb") == 0.0
          and (folded.get("spill_event") or {}).get("child_spill_source") == "text-encode child",
          f"worker peak {folded['worker_peak_shared_spill_mb']}, event {folded.get('spill_event')}")
    folded_hot = R.summarise_vram([_vram_event(2.0, 512.0, child_spill_mb=3543.0, child_spill_judged_mb=5.0, child_spill_samples=4)], "j364")
    check("Z-364: a folded child's judged 5.0 is a red the row can see",
          (folded_hot.get("spill_event") or {}).get("child_spill_judged_mb") == 5.0,
          f"event {folded_hot.get('spill_event')}")

    # Release and measurement gates (handoff 2026-12-20): a label is not provenance, and a phase announcement is not a step.
    # A native run publishes a component map that holds only the core's own words and kernel ids that name a device backend the tree
    # builds (the conformance build's mock and the stage record's unnamed "core" executed nothing on a card); a still also publishes
    # the stage record of the denoise it says it ran, and that record is carried to the receipt's top level.
    still = {"execution_mode": "native",
             "component_routes": {"vision_encoder": "unused", "text_encoder": "native", "vae_encoder": "unused",
                                  "transformer": "native", "vae_decoder": "native", "export": "host"},
             "kernel_ids": ["hip.op.row_norm", "hip.gemm", "hip.weight_decode", "hip.op.conv"],
             "stage_kernels": {"vision_encoder": [], "text_encoder": ["hip.op.row_norm", "hip.gemm"], "vae_encoder": [],
                               "transformer": ["hip.gemm", "hip.weight_decode"], "vae_decoder": ["hip.op.conv"], "export": []},
             "stage_work": {"text_encoder": {"ms": 250, "uploads": 3, "upload_bytes": 4096, "downloads": 1, "download_bytes": 64,
                                             "gemms": 7, "ops": 11},
                            "transformer": {"ms": 4000, "uploads": 900, "upload_bytes": 1 << 30, "downloads": 0,
                                            "download_bytes": 0, "gemms": 28 * 4, "ops": 9000},
                            "vae_decoder": {"ms": 900, "uploads": 1, "upload_bytes": 4096, "downloads": 1,
                                            "download_bytes": 1 << 24, "gemms": 0, "ops": 400},
                            "export": {"ms": 40, "uploads": 0, "upload_bytes": 0, "downloads": 0, "download_bytes": 0,
                                       "gemms": 0, "ops": 0}},
             "frames": 1, "steps": 4, "output_file": "outputs/images/x.png"}

    def still_rows(change: dict) -> list:
        res = copy.deepcopy(still)
        res.update(change)
        return R.engine_expectation_checks("native", res)

    def failed(rows: list, *words: str) -> bool:
        return any(not ok and all(w in detail for w in words) for _n, ok, detail in rows)

    rows = R.engine_expectation_checks("native", still)
    check("a native still with the core's own stage record: six rows, all pass",
          len(rows) == 6 and all(ok for _n, ok, _d in rows), str(rows))
    check("a still whose transformer was staged for it fails the route row, naming the stage",
          failed(still_rows({"component_routes": {**still["component_routes"], "transformer": "staged"}}), "transformer", "staged"))
    check("a native label over a python component fails the route row, naming the component and the word",
          failed(still_rows({"component_routes": {**still["component_routes"], "text_encoder": "python_compatibility"}}),
                 "text_encoder", "python_compatibility"))
    check("a route word in another case is not the core's word",
          failed(still_rows({"component_routes": {**still["component_routes"], "transformer": "Native"}}), "transformer", "Native"))
    for kernel in ("mock.gemm", "core.gemm", "zethus.conv.v1", "gemm", "hip", ""):
        check(f"a kernel id that names no device backend the tree builds fails the kernel row: {kernel!r}",
              failed(still_rows({"kernel_ids": [kernel]}), repr(kernel)), still_rows({"kernel_ids": [kernel]})[-1][2])
    check("a still whose result carries no stage record fails the stage row (the denoise is unproven)",
          failed(still_rows({"stage_kernels": None, "stage_work": None}), "stage record"))
    check("a denoise stage that published no kernel fails the stage row",
          failed(still_rows({"stage_kernels": {**still["stage_kernels"], "transformer": []}}), "transformer"))
    check("a denoise stage that submitted no GEMM fails the stage row",
          failed(still_rows({"stage_work": {**still["stage_work"], "transformer": {**still["stage_work"]["transformer"], "gemms": 0}}}), "gemms"))
    check("a denoise stage whose own kernels are stand-ins fails the stage row, whatever the union says",
          failed(still_rows({"stage_kernels": {**still["stage_kernels"], "transformer": ["mock.gemm"]}}), "mock.gemm"))
    video = {k: v for k, v in still.items() if not k.startswith("stage_")}
    video.update(frames=33, output_file="outputs/videos/x.mp4", component_routes={"transformer": "native", "text_encoder": "native"},
                 kernel_ids=["hip.gemm", "hip.ops"])
    rows = R.engine_expectation_checks("native", video)
    check("a native video result: five rows and no stage row, all pass",
          len(rows) == 5 and all(ok for _n, ok, _d in rows) and not any(n.startswith("the denoise stage") for n, _o, _d in rows), str(rows))
    rows = R.engine_expectation_checks("hybrid", {**video, "execution_mode": "hybrid", "kernel_ids": ["mock.gemm"],
                                                  "component_routes": {"transformer": "native", "text_encoder": "python_compatibility"}})
    check("under the historical label a python route passes and a stand-in kernel id still fails its row",
          len(rows) == 4 and all(r[1] for r in rows[:3]) and not rows[3][1], str(rows))
    check("legacy: still one row", len(R.engine_expectation_checks("legacy", {"execution_mode": "legacy"})) == 1)

    carried = {"stage_kernels": still["stage_kernels"], "stage_work": still["stage_work"], "execution_mode": "native"}
    top = R.carry_result_fields({"verdict": "PASS"}, carried)
    check("the still's stage record rides to the receipt's top level beside execution_mode (a judge reads one place)",
          "stage_kernels" in R.CARRIED_RESULT_KEYS and "stage_work" in R.CARRIED_RESULT_KEYS
          and top.get("stage_kernels") == still["stage_kernels"] and top.get("stage_work") == still["stage_work"]
          and "stage_kernels" in R.carry_result_fields({}, carried), str(sorted(top)))

    engine_src = (ROOT / "native" / "core" / "src" / "ipc_engine.cpp").read_text(encoding="utf-8", errors="replace")
    pin_identity = lambda src: src.count("write_dit2d_result_identity(w, job->model.family);") == 1
    check("the core's still result names its engine and its family, as the video lanes' results do (ipc_engine.cpp)", pin_identity(engine_src))
    check("mutant: the call dropped -> the pin goes red",
          pin_identity(engine_src) and not pin_identity(engine_src.replace("write_dit2d_result_identity(w, job->model.family);", "")),
          "the pin's own predicate no longer discriminates")

    # Count unique numbered timed denoise steps. The core announces each phase with a step_progress event whose status is the phase
    # name (dit2d_pipeline.cpp, emit_phase("denoise")): under the old count that announcement alone satisfied "denoising steps
    # observed", and it added one to every real receipt (an LTX 2.5 receipt on this host: 12 over 11 timed steps).
    count = getattr(R, "timed_denoise_steps", None)
    check("the runner has timed_denoise_steps (denoise steps counted by number, with a time)", count is not None,
          "run_generation_test has no timed_denoise_steps")
    if count is not None:
        announcement = {"event": "step_progress", "status": "denoise", "phase": "denoise", "step": 0, "total_steps": 4}
        timed = [{"event": "step_progress", "status": "denoise", "phase": "denoise", "step": i, "total_steps": 4, "step_time_s": 1.25}
                 for i in (1, 2, 3, 4)]
        after = [{"event": "step_progress", "status": s, "phase": s, "step": 4, "total_steps": 4} for s in ("vae_decode", "export", "end_to_end")]
        check("four timed steps count four", count([announcement] + timed + after) == 4, str(count([announcement] + timed + after)))
        check("a phase announcement alone counts zero", count([announcement]) == 0, str(count([announcement])))
        twice = timed + [dict(timed[-1])]
        check("a numbered step seen twice (a relayed duplicate) counts once", count([announcement] + twice) == 4, str(count([announcement] + twice)))
        untimed = {"event": "step_progress", "status": "denoise", "phase": "denoise", "step": 2, "total_steps": 4}
        check("a numbered step that carries no time is not a timed step", count(timed[:1] + [untimed]) == 1, str(count(timed[:1] + [untimed])))
        raw = [{"event": "step_progress", "status": "denoising", "step": i, "step_time_raw_s": 0.5} for i in (1, 2)]
        check("the worker engine's raw figure is a time too", count(raw) == 2, str(count(raw)))
        passes = [{"event": "step_progress", "status": "denoise", "step": 1, "pass_no": 1, "step_time_s": 1.0},
                  {"event": "step_progress", "status": "denoise", "step": 1, "pass_no": 2, "step_time_s": 1.0}]
        check("a step number seen in a later pass is the same step (the core numbers a job's steps once across its passes)",
              count(passes) == 1, str(count(passes)))

    runner_src4 = (ROOT / "tools" / "ops" / "run_generation_test.py").read_text(encoding="utf-8", errors="replace")
    pin_count = lambda src: ('"denoise_steps_timed": timed_denoise_steps(steps)' in src
                             and "_timed >= 1" in src and "_timed == _executed" in src)
    check("the completed-job block counts timed steps by number, records the count under its own name, and holds it to the result's step count",
          pin_count(runner_src4))
    check("mutant: the count swapped back for the event list -> the pin goes red",
          pin_count(runner_src4) and not pin_count(runner_src4.replace("_timed >= 1", "len(denoise_steps) >= 1")),
          "the pin's own predicate no longer discriminates")

    print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        for n in FAIL:
            print(f"  FAILED: {n}")
        return 1
    print("[VERDICT: GREEN]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
