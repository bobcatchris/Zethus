"""Z-409 (msg-224 2a): the cold-encode child's single highest judged reading is never absent from the receipt.

The guard judges the SUSTAINED peak (two successive readings); a lone reading the streak let through must still travel
with it: in the child's result block, in the job's `vram` event as `child_peak_single_judged_mb`, and in the runner's
receipt (`vram.child_peak_single_judged_mb`). CPU only, a scripted sampler, no GPU, no torch.

  A  [0, 45.6, 0]: the result block says peak_judged_mb 0.0 AND peak_single_judged_mb 45.6
  B  the folded vram event carries child_spill_judged_mb 0.0 beside child_peak_single_judged_mb 45.6; what the worker judges is 0.0
  C  the runner's summary keeps the single peak (and its spill_event shows it); no child figure reads None, not 0.0
  D  a block with no single figure (an older child) folds without inventing one
  E  a breach block carries the single peak too
  F  MUTANT: a block that drops the single peak fails B and C

    python tools/ops/probe_child_single_peak.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.engine import encode_child                              # noqa: E402
import run_generation_test as R                                   # noqa: E402

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


class Scripted(encode_child._SpillSampler):
    def _end(self) -> None:
        pass


def reading(judged: float) -> dict:
    return {"raw_mb": 301.6, "dedicated_mb": 100.0, "pinned_registered_mb": 0.0, "pinned_allocator_mb": 0.0,
            "floor_mb": 256.0, "judged_mb": judged}


def block_for(values) -> dict:
    sampler = Scripted(limit_mb=0.0)
    for value in values:
        sampler.observe(reading(value), 0.0)
    return sampler.spill_block()


def vram_event(t: float, **extra) -> dict:
    return {"event": "vram", "job_id": "j", "_t": t, "vram_dedicated_mb": 2000.0, "vram_shared_mb": 0.0,
            "vram_shared_process_mb": 5.9, "vram_pinned_registered_mb": 0.0, "vram_pinned_allocator_mb": 0.0,
            "vram_shared_allowance_mb": 256.0, **extra}


block = block_for([0.0, 45.6, 0.0])
check(block["peak_judged_mb"] == 0.0 and block["peak_single_judged_mb"] == 45.6,
      "A: [0, 45.6, 0] result block: judged (sustained) 0.0, single 45.6", str(block))

folded = encode_child.fold_into_vram(vram_event(2.0), block)
check(folded.get("child_spill_judged_mb") == 0.0 and folded.get("child_peak_single_judged_mb") == 45.6
      and encode_child.judged_peak_of(block) == 0.0,
      "B: the vram event carries the sustained 0.0 beside the single 45.6, and the worker judges 0.0",
      str({k: v for k, v in folded.items() if k.startswith("child_")}))

summary = R.summarise_vram([vram_event(1.0), folded], "j")
check(summary.get("child_peak_single_judged_mb") == 45.6
      and (summary.get("spill_event") or {}).get("child_peak_single_judged_mb") == 45.6,
      "C: the runner's receipt block keeps the single peak, and its spill_event shows it",
      str({"summary": summary.get("child_peak_single_judged_mb"), "event": (summary.get("spill_event") or {}).get("child_peak_single_judged_mb")}))
none = R.summarise_vram([vram_event(1.0)], "j")
check("child_peak_single_judged_mb" in none and none["child_peak_single_judged_mb"] is None,
      "C: a job with no child figure reads None (not 0.0)", str(none.get("child_peak_single_judged_mb", "missing")))

older = encode_child.fold_into_vram(vram_event(2.0), {"peak_shared_process_mb": 301.6, "peak_judged_mb": 0.0, "samples": 4})
check("child_peak_single_judged_mb" not in older and older["child_spill_judged_mb"] == 0.0,
      "D: an older block with no single figure folds without inventing one")

breach = encode_child.breach_spill({"breach": True, "judged_mb": 45.6, "raw_mb": 301.6, "samples": 3,
                                    "peak_single_judged_mb": 45.6, "floor_mb": 256.0})
check(breach and encode_child.fold_into_vram(vram_event(3.0), breach).get("child_peak_single_judged_mb") == 45.6,
      "E: a breach block carries the single peak into its vram event")

stripped = {k: v for k, v in block.items() if k != "peak_single_judged_mb"}
gone = encode_child.fold_into_vram(vram_event(2.0), stripped)
check("child_peak_single_judged_mb" not in gone and R.summarise_vram([gone], "j").get("child_peak_single_judged_mb") is None,
      "F: MUTANT: a block that drops the single peak loses it in the event and the receipt (B and C would go red)")

# G-H. Z-409 clause 3: a forced breach reaches the RECEIPT's vram block with raw, both pinned figures, the floor and the judged figure.
# The event half is probe_encode_breach_streak.py (checks E and F); `summarise_vram` copied only five child keys and dropped the breach's.
breach_block = {"peak_shared_process_mb": 301.6, "peak_judged_mb": 45.6, "peak_single_judged_mb": 45.6, "peak_dedicated_mb": 9000.0, "samples": 3,
                "source": "text-encode child (breach)", "breach": True, "pinned_registered_mb": 11.5, "pinned_allocator_mb": 7.25,
                "floor_mb": 256.0, "previous_judged_mb": 45.6, "streak": 2}
breach_event = encode_child.fold_into_vram(vram_event(4.0), breach_block)
receipt = R.summarise_vram([vram_event(1.0), breach_event, vram_event(5.0, vram_shared_mb=0.0)], "j")
kept = receipt.get("child_breach") or {}
check(kept == {"raw_mb": 301.6, "judged_mb": 45.6, "pinned_registered_mb": 11.5, "pinned_allocator_mb": 7.25, "floor_mb": 256.0,
               "previous_judged_mb": 45.6},
      "G: a forced breach's receipt carries raw 301.6, judged 45.6, both pinned figures, the floor and the previous judged figure", str(kept))
peak = receipt.get("spill_event") or {}
check(peak.get("child_spill_breach") is True and peak.get("child_spill_floor_mb") == 256.0 and peak.get("child_spill_pinned_registered_mb") == 11.5
      and peak.get("child_spill_pinned_allocator_mb") == 7.25 and peak.get("child_spill_mb") == 301.6 and peak.get("child_spill_judged_mb") == 45.6,
      "G: ...and the spill_event the peak came from shows the same five breach keys beside raw and judged", str(peak)[:220])
check(R.summarise_vram([vram_event(1.0), folded], "j").get("child_breach") is None,
      "G: a job with a child figure but no breach reads child_breach None")
check(R.summarise_vram([vram_event(1.0, vram_shared_mb=900.0), breach_event, vram_event(6.0, vram_shared_mb=900.0, child_spill_judged_mb=900.0,
                                                                                      child_spill_mb=900.0)], "j").get("child_breach") == kept,
      "G: a later event with a larger figure does not replace the breach's own figures")

import importlib.util  # noqa: E402


def runner_without(old: str, new: str):
    """run_generation_test.py with one edit, loaded as its own module (a mutant of the receipt code)."""
    path = Path(R.__file__)
    text = path.read_text(encoding="utf-8")
    assert text.replace("\r\n", "\n").count(old) == 1, old[:60]
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("rgt_mutant", loader=None, origin=str(path)))
    module.__file__ = str(path)
    exec(compile(text.replace("\r\n", "\n").replace(old, new), str(path), "exec"), module.__dict__)
    return module


def breach_reads_whole(mod) -> bool:
    got = mod.summarise_vram([vram_event(1.0), breach_event], "j")
    return (got.get("child_breach") or {}).get("floor_mb") == 256.0 and (got.get("spill_event") or {}).get("child_spill_floor_mb") == 256.0


check(breach_reads_whole(R), "H: the unmutated runner reads the breach whole (control for the mutants)")
check(not breach_reads_whole(runner_without('"child_spill_floor_mb", "child_spill_previous_judged_mb"):', '"child_spill_previous_judged_mb"):')),
      "H: MUTANT: the floor dropped from the spill_event keys turns G red")
check(not breach_reads_whole(runner_without('"floor_mb": e.get("child_spill_floor_mb"), ', '"floor_mb": None, ')),
      "H: MUTANT: child_breach built without the floor turns G red")
check(not breach_reads_whole(runner_without('            if e.get("child_spill_breach"):\n', '            if False:\n')),
      "H: MUTANT: child_breach never built turns G red")

print(f"\n{'ALL PASS' if not failures else str(failures) + ' FAILED'}  (hygiene only)")
sys.exit(1 if failures else 0)
