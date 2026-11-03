"""Z-409: the cold-encode child ends on two successive judged readings over the bar, not one, and a breach shows its figures.

A scripted sampler stands in for the OS counters (CPU only, no GPU, no torch): the readings are fed to the
sampler's own `observe`, the same code `run` calls once a second.

  A  [0, 45.6, 0] is no breach; the lone 45.6 stays out of the judged peak the worker would judge (it is kept as the single peak)
  B  [45.6, 45.6] is a breach, and the first sentence of the breach names both readings
  C  [0, 45.6, 45.6] is a breach, naming both readings
  D  one lone reading is no breach, and with one sample the single reading stands as the judged peak
  E  breach.json carries the raw, both pinned figures, the floor and the judged figure; a child that ends on it makes
     run_child raise with a spill block, and the vram event folded from that block shows the figures
  F  engine_bridge records that block for the job (the next vram event, or the last one on failure, folds it)
  G  MUTANT: BREACH_STREAK = 1 makes [0, 45.6, 0] a breach, the exact failure W2 read on 832x480x17 (check A goes red)

    python tools/ops/probe_encode_breach_streak.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import encode_child, engine_bridge              # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

failures = 0
RAW, FLOOR = 301.6, 256.0            # the failing child's raw peak and the floor: 301.6 - 256 = 45.6


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


class Scripted(encode_child._SpillSampler):
    ended = 0

    def _end(self) -> None:                      # the real one is os._exit
        Scripted.ended += 1


def reading(judged: float, raw: float | None = None) -> dict:
    return {"raw_mb": RAW if raw is None else raw, "dedicated_mb": 9000.0, "pinned_registered_mb": 0.0,
            "pinned_allocator_mb": 0.0, "floor_mb": FLOOR, "judged_mb": judged}


def feed(values, work: Path):
    sampler = Scripted(limit_mb=0.0, breach_path=work / "breach.json")
    fired = [sampler.observe(reading(v), 0.0) for v in values]
    return sampler, fired


work = Path(tempfile.mkdtemp(prefix="encode_breach_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None))
try:
    check(encode_child.BREACH_STREAK == 2, "the streak is two successive readings", str(encode_child.BREACH_STREAK))

    s, fired = feed([0.0, 45.6, 0.0], work)
    check(not any(fired) and not (work / "breach.json").exists(), "A: [0, 45.6, 0] is no breach and writes no breach.json", str(fired))
    check(s.peak_judged_mb == 0.0 and s.peak_single_judged_mb == 45.6,
          "A: the judged peak is 0.0 (the lone reading is not sustained); the single peak 45.6 is kept for diagnosis",
          f"judged {s.peak_judged_mb} single {s.peak_single_judged_mb}")

    (work / "breach.json").unlink(missing_ok=True)
    s, fired = feed([45.6, 45.6], work)
    record = json.loads((work / "breach.json").read_text(encoding="utf-8")) if (work / "breach.json").exists() else {}
    first = record.get("sentence", "").split(";")[0]
    check(fired == [False, True], "B: [45.6, 45.6] is a breach on the second reading", str(fired))
    check("45.6 MB then 45.6 MB" in record.get("sentence", "") and record.get("sentence", "").startswith(
        "the cold text encode breached the shared GPU memory bar: judged spill 45.6 MB then 45.6 MB"),
          "B: the first sentence names both readings", first[:150])

    (work / "breach.json").unlink(missing_ok=True)
    s, fired = feed([0.0, 45.6, 45.6], work)
    record = json.loads((work / "breach.json").read_text(encoding="utf-8")) if (work / "breach.json").exists() else {}
    check(fired == [False, False, True] and "45.6 MB then 45.6 MB" in record.get("sentence", ""),
          "C: [0, 45.6, 45.6] is a breach on the third reading, naming both readings", str(fired))

    s, fired = feed([45.6], work)
    check(not any(fired) and s.peak_judged_mb == 45.6, "D: one lone reading is no breach; with one sample the single reading stands as the peak",
          str(s.peak_judged_mb))

    check(all(record.get(k) is not None for k in ("raw_mb", "pinned_registered_mb", "pinned_allocator_mb", "floor_mb", "judged_mb")),
          "E: breach.json carries raw, both pinned figures, the floor and the judged figure", str(sorted(record)))
    check(record.get("raw_mb") == RAW and record.get("floor_mb") == FLOOR and abs(record["raw_mb"] - record["floor_mb"] - 45.6) < 0.05,
          "E: the figures are the W2 failure's (301.6 raw less the 256 floor is 45.6)")

    # run_child on a child that exits with the breach code and has written breach.json
    class Proc:
        returncode = encode_child.BREACH_EXIT

        def poll(self):
            return self.returncode

    result_dir = work / "child"
    result_dir.mkdir()
    (result_dir / encode_child.BREACH_FILE).write_text(json.dumps(record), encoding="utf-8")
    try:
        encode_child.run_child({}, python="py", cwd=work, env={}, request_path=result_dir / "request.json",
                               result_path=result_dir / "result.json", log_path=result_dir / "child.log",
                               popen=lambda *a, **k: Proc())
        raised = None
    except encode_child.EncodeChildFailed as exc:
        raised = exc
    spill = getattr(raised, "spill", None)
    check(raised is not None and spill and spill.get("breach") and spill["peak_shared_process_mb"] == RAW
          and spill["peak_judged_mb"] == 45.6,
          "E: a child that ends on a breach makes run_child raise EncodeChildFailed carrying the spill block", str(spill))
    folded = encode_child.fold_into_vram({"event": "vram", "job_id": "j", "vram_dedicated_mb": 0.0, "vram_shared_mb": 0.0}, spill)
    check(folded.get("child_spill_breach") is True and folded["child_spill_mb"] == RAW and folded["child_spill_judged_mb"] == 45.6
          and folded["child_spill_floor_mb"] == FLOOR and "child_spill_pinned_registered_mb" in folded
          and "child_spill_pinned_allocator_mb" in folded and folded["vram_shared_mb"] == 45.6,
          "E: the folded vram event shows raw, judged, floor and both pinned figures", str({k: v for k, v in folded.items() if k.startswith('child_')}))

    # F  engine_bridge keeps the block for the job when the child fails
    def failing(*a, **k):
        raise encode_child.EncodeChildFailed(record["sentence"], spill=spill)

    saved = encode_child.run_child
    encode_child.run_child = failing
    try:
        engine_bridge._encode_text_via_child("ltx25_uncensored", "p", "", None, "job-z409")
        refused = None
    except engine_bridge.HybridStagingRefused as exc:
        refused = str(exc)
    finally:
        encode_child.run_child = saved
    kept = engine_bridge.pop_child_spill("job-z409")
    check(refused == record["sentence"] and kept and kept.get("breach") and kept["peak_judged_mb"] == 45.6,
          "F: the refusal keeps the error sentence and the job's next vram event gets the child's figures", str(kept)[:120])
    check(engine_bridge.pop_child_spill("job-z409") is None, "F: the figures are taken once")

    # G  mutant
    saved_streak = encode_child.BREACH_STREAK
    encode_child.BREACH_STREAK = 1
    try:
        (work / "breach.json").unlink(missing_ok=True)
        _, fired = feed([0.0, 45.6, 0.0], work)
    finally:
        encode_child.BREACH_STREAK = saved_streak
    check(any(fired), "G: MUTANT: with BREACH_STREAK = 1 the counter-lag reading [0, 45.6, 0] breaches (check A would go red)", str(fired))
finally:
    shutil.rmtree(work, ignore_errors=True)

print(f"\n{'ALL PASS' if not failures else str(failures) + ' FAILED'}  (hygiene only: a scripted sampler proves the rule, not the counters)")
sys.exit(1 if failures else 0)
