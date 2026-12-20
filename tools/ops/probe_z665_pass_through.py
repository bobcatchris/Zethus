"""Z-665 pass-through A: the LTX generate() is handed the attached adapters, and the job record names the factor.

CPU only, torch-free. It runs the bridge's helpers and the engine's own pipeline functions (loaded from their
files), and pins the call sites by AST and text: the LTX pipeline.generate() fed by steer_paths, the record
merge into the LTX return, and the receipt path. Exit 0 = ALL PASS.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
ENGINE = BACKEND / "engine"
BRIDGE = BACKEND / "app" / "engine" / "engine_bridge.py"
WORKER = BACKEND / "app" / "engine" / "worker.py"
LTX2 = ENGINE / "models" / "ltx2" / "ltx2.py"
LORA_UTILS = ENGINE / "models" / "ltx2" / "lora_utils.py"
MULTIPLIERS = ENGINE / "shared" / "utils" / "loras_mutipliers.py"

RESULTS: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def load_file(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    sys.path.insert(0, str(BACKEND))
    sys.path.insert(0, str(ENGINE))
    bridge = importlib.import_module("app.engine.engine_bridge")
    lora_utils = load_file("z665_lora_utils", LORA_UTILS)
    mult = load_file("z665_loras_mutipliers", MULTIPLIERS)

    IC = "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"
    ST = "style.safetensors"
    ic_entry = {"name": IC, "strength": 1.0, "path": f"S:/ckpts/loras/{IC}"}
    st_entry = {"name": ST, "strength": 0.8, "path": f"S:/ckpts/loras/{ST}"}
    paths = [ic_entry["path"], st_entry["path"]]

    # A. the bridge helper: what the LTX call is handed
    sel, sl, rec = bridge.ltx_adapter_steering([])
    check("A1 no adapter: call unchanged (loras_selected None, loras_slists None)",
          sel is None and sl is None and rec["loras_passed"] == [], repr((sel, sl, rec)))
    sel, sl, rec = bridge.ltx_adapter_steering([st_entry])
    check("A2 non-IC adapter only: path passed, no slists (load-time strength stands)",
          sel == [st_entry["path"]] and sl is None and rec["loras_passed"] == [ST], repr((sel, sl, rec)))
    sel, sl, rec = bridge.ltx_adapter_steering([ic_entry, st_entry])
    check("A3 IC-LoRA stacked: loras_selected is both paths, in order",
          sel == paths, repr(sel))
    check("A4 IC-LoRA stacked: phase1 is the user's strengths",
          sl is not None and sl["phase1"] == [1.0, 0.8], repr(sl))
    check("A5 IC-LoRA at phase-2 multiplier 0; the non-IC adapter keeps its strength in phase 2",
          sl is not None and sl["phase2"] == [0.0, 0.8] and rec["ic_lora_phase2_multiplier"] == 0.0,
          repr((sl, rec)))
    check("A6 shared is False so the two stages are read separately",
          sl is not None and sl["shared"] == [False, False])
    sel1, sl1, rec1 = bridge.ltx_adapter_steering([ic_entry], phase2_multiplier=1.0)
    check("A7 the steer-both value is a parameter that reaches slists (phase2 1.0)",
          sl1 is not None and sl1["phase2"] == [1.0] and rec1["ic_lora_phase2_multiplier"] == 1.0,
          repr((sl1, rec1)))
    check("A8 module default phase-2 multiplier is 0.0 (msg-522)", bridge.IC_LORA_PHASE2_MULTIPLIER == 0.0)
    check("A9 record names adapters by name, not path", rec["loras_passed"] == [IC, ST], repr(rec))

    # B. the pipeline's own readers on the slists the helper built (distilled.py L785-796 and L992-1000)
    s1_ic = mult.expand_slist(sl, 0, 1, 1, 1)
    check("B1 stage 1 (one step, switches at the step count) reads the user strength",
          s1_ic == [1.0], repr(s1_ic))
    s2_ic = mult.expand_slist(sl, 0, 3, 0, 3)
    s2_st = mult.expand_slist(sl, 1, 3, 0, 3)
    check("B2 stage 2 reads the IC-LoRA phase-2 multiplier 0: the adapter is inert in stage 2",
          s2_ic == [0.0, 0.0, 0.0], repr(s2_ic))
    # expand_slist returns the scalar when all phases agree (activate_loras takes either form)
    flat_st = s2_st if isinstance(s2_st, list) else [s2_st]
    check("B3 stage 2 of the non-IC adapter keeps its strength (scalar shortcut allowed)",
          bool(flat_st) and all(v == 0.8 for v in flat_st), repr(s2_st))
    check("B4 phase2_ic_lora_name is None at 0: stage 2 is uncontrolled, as today (msg-522)",
          lora_utils.phase2_ic_lora_name(paths, sl) is None)
    check("B5 at phase-2 multiplier 1 the IC-LoRA is named for phase 2 (the other arm)",
          lora_utils.phase2_ic_lora_name([ic_entry["path"]], sl1) == IC)

    # C. the factor: the engine's own rule, read from ltx2.py (no torch needed to read it)
    tree = ast.parse(LTX2.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_infer_ic_lora_downscale_factor")
    ns = {"os": os, "re": re, "is_ic_lora_filename": lora_utils.is_ic_lora_filename}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "ltx2_factor", "exec"), ns)
    engine_factor = ns["_infer_ic_lora_downscale_factor"]
    check("C1 engine rule: union-control -ref0.5 gives factor 2 (the reference-latent path)",
          engine_factor([ic_entry["path"]]) == 2)
    check("C2 engine rule: no IC-LoRA gives None", engine_factor([st_entry["path"]]) is None)
    check("C3 engine rule: stacked IC + style gives 2", engine_factor(paths) == 2)
    check("C4 bridge factor with no adapter is 1 (keyframe path), no import needed",
          bridge._ltx_ic_factor(None) == 1 and bridge._ltx_ic_factor([]) == 1)
    # C5: the wrapper returns what the engine's function returns. The engine module needs torch, so the probe
    # puts the real function (extracted above) in its place for the duration of the check, then restores it.
    import types
    fake = types.ModuleType("models.ltx2.ltx2")
    fake._infer_ic_lora_downscale_factor = engine_factor
    saved_mod = sys.modules.get("models.ltx2.ltx2")
    sys.modules["models.ltx2.ltx2"] = fake
    try:
        f_ic = bridge._ltx_ic_factor([ic_entry["path"]])
        f_st = bridge._ltx_ic_factor([st_entry["path"]])
    finally:
        if saved_mod is None:
            sys.modules.pop("models.ltx2.ltx2", None)
        else:
            sys.modules["models.ltx2.ltx2"] = saved_mod
    check("C5 the wrapper returns the engine's factor: 2 with the IC-LoRA, 1 without",
          f_ic == 2 and f_st == 1, f"ic={f_ic} style={f_st}")

    # D. the call sites, pinned by AST and text
    btext = BRIDGE.read_text(encoding="utf-8")
    btree = ast.parse(btext)
    gen_calls = [n for n in ast.walk(btree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "generate"
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == "pipeline"
                 and any(k.arg == "loras_selected" for k in n.keywords)]
    # The LTX branch is the call fed by ltx_adapter_steering's steer_paths. Since the all-model LoRA wiring
    # (de057931) the H3 branch also passes loras_selected (from lora_paths), so the LTX pass-through is pinned
    # by its steering source, not by being the only call that names adapters: a lost, renamed or duplicated
    # steer_paths call still reads red here.
    ltx_calls = [n for n in gen_calls
                 if any(k.arg == "loras_selected" and isinstance(k.value, ast.Name) and k.value.id == "steer_paths"
                        for k in n.keywords)]
    check("D1 exactly one pipeline.generate() is fed loras_selected=steer_paths (the LTX branch)",
          len(ltx_calls) == 1, f"found {len(ltx_calls)} of {len(gen_calls)} adapter-taking call(s)")
    kw = {k.arg: k.value for k in ltx_calls[0].keywords} if len(ltx_calls) == 1 else {}
    check("D2 loras_selected is fed by steer_paths",
          isinstance(kw.get("loras_selected"), ast.Name) and kw["loras_selected"].id == "steer_paths")
    check("D3 loras_slists is fed by steer_slists",
          isinstance(kw.get("loras_slists"), ast.Name) and kw["loras_slists"].id == "steer_slists")
    check("D4 the LTX call keeps its denoise, input_video and image_end arguments",
          "denoising_strength" in kw and "input_video" in kw and "image_end" in kw)
    check("D5 steering reads the job's attached set (the same list the load used)",
          'ltx_adapter_steering(list(job.get("_attached_loras") or []))' in btext)
    check("D6 the factor is the engine's own function, through _ltx_ic_factor(steer_paths)",
          "_ltx_ic_factor(steer_paths)" in btext)
    check("D7 the steer record rides cont_record into the LTX return",
          "cont_record = {**cont_record, **steer_record}" in btext)
    wtext = WORKER.read_text(encoding="utf-8")
    # the worker's legacy receipt path (feature_outcome(family, job, gen) in _real_generate_job) went with the Python generator (27769eaa7);
    # a core result's features are stamped by the native dispatch
    check("D8 the receipt path: the native dispatch stamps feature_outcome on the core's result, and the worker no longer has a legacy one",
          "engine_bridge.feature_outcome(family, job, gen)" not in wtext
          and 'result["features"] = {**(result.get("features") or {}), **feature_outcome(family, job, _gen)}' in btext)
    gen = {"loras_passed": [IC], "ic_lora_downscale_factor": 2, "ic_lora_phase2_multiplier": 0.0,
           "guide_frames_sent": 64, "guide_frames_used": 57, "guide_indices": [0, 1]}
    out = bridge.feature_outcome("ltx25_distilled", {}, gen)
    check("D9 receipt features carry the six Z-665 keys (runtime feature_outcome)",
          all(out.get(k) == v for k, v in gen.items()), repr({k: out.get(k) for k in gen}))

    check("E1 torch not loaded (the probe is CPU and torch-free)", "torch" not in sys.modules)

    failed = [name for name, ok in RESULTS if not ok]
    total = len(RESULTS)
    if failed:
        print(f"FAILED {len(failed)} of {total}: " + "; ".join(failed))
        return 1
    print(f"ALL PASS ({total} of {total})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
