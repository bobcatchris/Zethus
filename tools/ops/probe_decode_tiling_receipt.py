"""Probe (Z-371, the receipt half): the core's `decode_tiling` account of a clip's decode reaches the job receipt, and a gap stays a gap.

The core (Cursor's b2b8d223, `native/core/src/ipc_engine.cpp`) now puts `decode_tiling` on a native job's finished event: an object
(`tiled`, `axis`, `tile_size`, `overlap`, `count`, the per-axis tile and overlap sizes, `latent`, `whole_peak_elements`, `tile_peak_elements`).
The Python side assumes no key inside it. The receipt that `tools/ops/run_generation_test.py` writes holds the whole terminal result under
`result`, and now also copies `decode_tiling` to its top level (`carry_result_fields`), so a judge reads one place, the same way it reads
`execution_mode` and `component_routes`.

What this proves (CPU, no card, nothing started, no receipt written):
  A  the seam the core's event travels (`messages.event_to_dict` on a frame whose `result_json` carries the key) and the bridge's three stamps
     (`stamp_attention_record`, `stamp_preset_record`, `stamp_geometry_record`) leave `decode_tiling` inside the result untouched
  B  a result that HAS it (the 721-frame clip at 832x512: frames axis, tile 46, overlap 2, 3 tiles) gives a receipt that carries the same object
  C  a result that has NOT (an older core, a legacy job, the hybrid path whose decode is the gateway's) gives a receipt WITHOUT the key, so a
     judge reads "no reading" and never mistakes the gap for "one piece"; a result that carries `null` gives a receipt that carries `null`; a
     decode in one piece (axis none, count 1) is carried as the object it is
  D  the older carried keys still travel (execution_mode, component_routes, ...), the copy never overwrites a key the receipt already has, and
     `main()` builds its receipt through `carry_result_fields`
  E  mutants turn it red: the copy dropped (B), an absent key written as null (C), a null dropped (C), the old key list restored (B), `main()`
     no longer calling the helper (D)

Run with backend/.venv/Scripts/python.exe.
"""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "ops"))
try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine import engine_bridge as eb                        # noqa: E402
from app.engine.ipc import messages                               # noqa: E402
import run_generation_test as R                                   # noqa: E402

failures = 0


def check(ok: bool, label: str, detail: str = "", quiet: bool = False) -> bool:
    global failures
    if not quiet:
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""), flush=True)
    return bool(ok)


# The shape Cursor's letter (2026-11-03 13:07) lists for a tiled decode: the 721-frame clip at 832x512, cut on the frames axis.
TILED = {"tiled": True, "axis": "frames", "tile_size": 46, "overlap": 2, "count": 3,
         "tile_frames": 46, "overlap_frames": 2, "tile_rows": 0, "overlap_rows": 0, "tile_cols": 0, "overlap_cols": 0,
         "latent": {"frames": 91, "height": 16, "width": 26},
         "whole_peak_elements": 4034920448, "tile_peak_elements": 1234567}
ONE_PIECE = {"tiled": False, "axis": "none", "tile_size": 0, "overlap": 0, "count": 1,
             "tile_frames": 0, "overlap_frames": 0, "tile_rows": 0, "overlap_rows": 0, "tile_cols": 0, "overlap_cols": 0,
             "latent": {"frames": 16, "height": 16, "width": 26},
             "whole_peak_elements": 1000, "tile_peak_elements": 1000}


def finished_result(decode_tiling=...):
    result = {"family": "ltx25_distilled", "output_file": "outputs/videos/x.mp4", "duration_s": 30.0,
              "execution_mode": "native", "component_routes": {"video_vae": "native_core"}}
    if decode_tiling is not ...:
        result["decode_tiling"] = decode_tiling
    return result


def receipt_for(result, carry=None):
    """The receipt's top level after the terminal result is carried up, starting from a receipt that has the keys main() sets first."""
    receipt = {"receipt": "zethus.generation-proof/v1", "outcome": "job_completed", "timing": {}}
    (carry or R.carry_result_fields)(receipt, result)
    return receipt


def section_a(quiet=False) -> bool:
    result = finished_result(copy.deepcopy(TILED))
    frame = {"name": "job_completed", "job_id": "j1",
             "outcome": {"status": "job_completed", "result_json": json.dumps({"result": result}, separators=(",", ":")).encode()}}
    event = messages.event_to_dict(frame)
    arrived = (event.get("result") or {}).get("decode_tiling")
    ok = check(arrived == TILED, "A. the core's finished event carries decode_tiling through the wire decode into the job result", str(arrived)[:90], quiet)
    stamped = eb.stamp_geometry_record(eb.stamp_preset_record(eb.stamp_attention_record(dict(event["result"]), "ltx25_distilled"), {}), {})
    ok &= check(stamped.get("decode_tiling") == TILED, "A. the bridge's attention, preset and geometry stamps leave it untouched", str(stamped.get("decode_tiling"))[:90], quiet)
    return bool(ok)


def section_b(carry=None, quiet=False) -> bool:
    receipt = receipt_for(finished_result(copy.deepcopy(TILED)), carry)
    ok = check(receipt.get("decode_tiling") == TILED, "B. a result that has decode_tiling gives a receipt that carries the same object", str(receipt.get("decode_tiling"))[:90], quiet)
    ok &= check(isinstance(receipt.get("decode_tiling"), dict) and receipt["decode_tiling"]["axis"] == "frames"
                and receipt["decode_tiling"]["tile_size"] == 46 and receipt["decode_tiling"]["overlap"] == 2 and receipt["decode_tiling"]["count"] == 3,
                "B. the 721-frame clip reads axis frames, tile 46, overlap 2, 3 tiles", "", quiet)
    return bool(ok)


def section_c(carry=None, quiet=False) -> bool:
    absent = receipt_for(finished_result(), carry)
    ok = check("decode_tiling" not in absent, "C. a result WITHOUT decode_tiling gives a receipt WITHOUT the key (no reading, not 'one piece')", str(absent.get("decode_tiling", "<absent>")), quiet)
    null = receipt_for(finished_result(None), carry)
    ok &= check("decode_tiling" in null and null["decode_tiling"] is None, "C. a result that carries null gives a receipt that carries null", str(null.get("decode_tiling", "<absent>")), quiet)
    one = receipt_for(finished_result(copy.deepcopy(ONE_PIECE)), carry)
    ok &= check(one.get("decode_tiling") == ONE_PIECE and one["decode_tiling"]["count"] == 1 and one["decode_tiling"]["axis"] == "none",
                "C. a decode in one piece (axis none, count 1) is carried as the object it is", str(one.get("decode_tiling"))[:80], quiet)
    return bool(ok)


def section_d(carry=None, main_src=None, quiet=False) -> bool:
    receipt = receipt_for(finished_result(copy.deepcopy(TILED)), carry)
    ok = check(receipt.get("execution_mode") == "native" and receipt.get("component_routes") == {"video_vae": "native_core"},
               "D. the older carried keys still travel (execution_mode, component_routes)", "", quiet)
    pre = {"execution_mode": "legacy", "decode_tiling": {"kept": True}}
    (carry or R.carry_result_fields)(pre, finished_result(copy.deepcopy(TILED)))
    ok &= check(pre["execution_mode"] == "legacy" and pre["decode_tiling"] == {"kept": True},
                "D. the copy never overwrites a key the receipt already holds", str(pre)[:80], quiet)
    src = main_src if main_src is not None else Path(R.__file__).read_text(encoding="utf-8")
    ok &= check(src.count("carry_result_fields(receipt, result)") == 1,
                "D. main() builds the receipt's top level through carry_result_fields", "", quiet)
    ok &= check("decode_tiling" in R.CARRIED_RESULT_KEYS and "execution_mode" in R.CARRIED_RESULT_KEYS and "staged_text" in R.CARRIED_RESULT_KEYS,
                "D. the carried-key list holds the old keys and decode_tiling", str(R.CARRIED_RESULT_KEYS), quiet)
    return bool(ok)


print("== Z-371 (receipt half): decode_tiling reaches the job receipt ==")
section_a()
section_b()
section_c()
section_d()
check("torch" not in sys.modules, "the gateway side stays torch-free")

# -- E ----------------------------------------------------------------------------------------------------
print("-- mutants: each must turn its section red --")


def dropped(receipt, result):
    for k in R.CARRIED_RESULT_KEYS:
        if k != "decode_tiling" and k in result and k not in receipt:
            receipt[k] = result[k]
    return receipt


check(not section_b(dropped, quiet=True), "E. MUTANT [the decode_tiling copy dropped] turns B red")
check(not section_c(dropped, quiet=True), "E. MUTANT [the decode_tiling copy dropped] turns C red too")


def absent_as_null(receipt, result):
    R.carry_result_fields(receipt, result)
    receipt.setdefault("decode_tiling", None)
    return receipt


check(not section_c(absent_as_null, quiet=True), "E. MUTANT [an absent key written as null: the gap reads as 'one piece'] turns C red")


def null_dropped(receipt, result):
    R.carry_result_fields(receipt, result)
    if receipt.get("decode_tiling") is None:
        receipt.pop("decode_tiling", None)
    return receipt


check(not section_c(null_dropped, quiet=True), "E. MUTANT [a null dropped] turns C red")


def old_keys(receipt, result):
    for k in ("execution_mode", "component_routes", "kernel_ids", "phases", "latents", "staged_text"):
        if k in result and k not in receipt:
            receipt[k] = result[k]
    return receipt


check(not section_b(old_keys, quiet=True), "E. MUTANT [the old key list restored] turns B red")

main_src = Path(R.__file__).read_text(encoding="utf-8")
check(not section_d(main_src=main_src.replace("carry_result_fields(receipt, result)", "pass"), quiet=True),
      "E. MUTANT [main() no longer calls the helper] turns D red")

print("ALL PASS" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
