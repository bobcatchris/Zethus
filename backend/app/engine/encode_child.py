"""The cold text encode runs in a child process whose exit returns the commit (Z-343).

The hybrid pre-stage needs text hidden states before the core can be handed a job. On a worker with
no resident pipeline that encode builds a gemma encoder **in the worker**, and the HIP runtime keeps
the segments it committed for that encoder **until the process exits** - `rocm_pacing.py:296-302`,
`worker.py:824-828` and `config.py:197-199` all say so. G4's own tap recorded the consequence: an
in-process release, a counter that did not move, and a worker holding 3,543 MB after a new prompt.

So the encode moves to a child (`python -m app.engine.encode_child <request.json>`): the encoder and
its committed segments die with that process, and the parent reads the result back: the plain fields from JSON and the arrays from the .npy files beside it.

The same child also encodes the start picture of an LTX job (``"kind": "first_frame"``): the family's video VAE encoder alone, at the two stage sizes, so the
core can hold the clip's first frame at the picture (the capability ``ltx.first_frame``). It is the same spawn, the same spill judgement and the same named
failures, with the sentences saying "first-frame encode" where the text encode's say "cold text encode". The end picture is the same encode with the engine's
guide recipe (``"kind": "last_frame"``, capability ``ltx.last_frame``): "last-frame encode".

This module holds **both sides** and imports no torch at module scope, so the spawn contract can be
probed on the CPU with fake children:

* `run_child(...)` - the parent: write the request, spawn `sys.executable`, stop the child by PID on
  cancel or timeout, read the result, and raise `EncodeChildFailed` with a **named sentence** for
  every way it can end badly. There is **no in-process fallback**: a fallback would recreate the
  residue and make the acceptance unmeasurable.
* `child_main(...)` - the child: run the encode, sample its own shared/dedicated figures at ~1 Hz
  (condition 5), write the result and die.
"""
from __future__ import annotations

import json
import re
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

CHILD_TIMEOUT_S = 120.0          # the measured encode is 22.4 s (encoder_load 6.4 s inside it)
BREACH_EXIT = 9                  # the child's own exit when it breaches the shared bar (Z-343 4a)
# Two successive judged readings over the bar end the child, the shape the core guard uses
# (shared_accounting.py: the cancel needs successive readings over the bar). One reading is not enough
# (Z-409): the judged figure is the OS per-process counter minus the pinned figures, and those are read
# at a different instant from the counter, so a single sample can see the encoder's pinned shuttle in
# the counter before the pinned bookkeeping shows it. That cancelled a clean hybrid job on a 45.6 MB
# reading (301.6 MB raw less the 256 MB floor, pinned read as 0) that the identical encode, a run
# earlier, judged 0.0. A real spill persists for seconds; a counter lag does not.
BREACH_STREAK = 2
BREACH_FILE = "breach.json"      # written before the exit so the parent can name the figure
DEFAULT_WHAT = "cold text encode"        # what a child is doing, in the sentences that name it (the first-frame encode says its own)
DEFAULT_SOURCE = "text-encode child"     # the spill block's source
FIRST_FRAME_WHAT = "first-frame encode"
FIRST_FRAME_SOURCE = "first-frame encode child"
LAST_FRAME_WHAT = "last-frame encode"
LAST_FRAME_SOURCE = "last-frame encode child"
KILL_GRACE_S = 5.0               # terminate, wait this long, then kill
SAMPLE_INTERVAL_S = 1.0


class EncodeChildFailed(RuntimeError):
    """The cold text encode could not be completed by its child. The sentence is the job's error.

    ``spill`` is set when the child ended on a breach: the same block a finished child's result carries,
    built from its breach.json, so the failed job's vram events show the figures the error names."""

    def __init__(self, message: str, spill: dict | None = None) -> None:
        super().__init__(message)
        self.spill = spill


def breach_spill(breach: dict) -> dict | None:
    """The spill block for a child that ended on a breach (from its breach.json), or None when it names no figure."""
    if not isinstance(breach, dict) or not breach.get("breach"):
        return None
    block = {"peak_shared_process_mb": breach.get("raw_mb") or 0.0,
             "peak_judged_mb": breach.get("judged_mb") or 0.0,
             "peak_single_judged_mb": breach.get("peak_single_judged_mb") or breach.get("judged_mb") or 0.0,
             "peak_dedicated_mb": breach.get("peak_dedicated_mb") or 0.0,
             "samples": breach.get("samples") or 0,
             "source": f"{breach.get('source') or DEFAULT_SOURCE} (breach)", "breach": True}
    for key in ("pinned_registered_mb", "pinned_allocator_mb", "floor_mb", "previous_judged_mb", "streak"):
        if breach.get(key) is not None:
            block[key] = breach[key]
    return block


def _tail(path: Path, lines: int = 8) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        return ""
    return " | ".join(line.strip() for line in text[-lines:] if line.strip())


def _json_default(value):
    """A numpy scalar (np.float32 and friends) reads back as the Python number it holds; anything else is still an error."""
    import numpy as np                              # noqa: PLC0415
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")


def split_arrays(staged: dict, directory: Path) -> dict:
    """The child's half of the hand-back: the encode returns numpy arrays, and JSON cannot carry them.

    Every array goes to ``<key>.npy`` in ``directory`` (float32 stays float32, shape and order exact) and the payload names it under ``arrays``; everything else stays in
    the payload. The first real encode through the child (2026-11-02 20:42, clip 1's second attempt) finished its work and died at the end on
    ``TypeError: Object of type ndarray is not JSON serializable`` for want of this.
    """
    import numpy as np                              # noqa: PLC0415  (numpy only: this module stays torch-free)
    payload: dict = {}
    arrays: dict[str, str] = {}
    for key, value in staged.items():
        if isinstance(value, np.ndarray):
            name = f"{key}.npy"
            np.save(directory / name, value, allow_pickle=False)
            arrays[key] = name
        else:
            payload[key] = value
    payload["arrays"] = arrays
    return payload


def restore_arrays(result: dict, directory: Path, what: str = DEFAULT_WHAT) -> dict:
    """The parent's half: read the named .npy files back into the dict, as ``_encode_text_only`` would have returned it, and remove them.

    A name that is not a plain file name, or a file that will not read, is a named failure, not a KeyError further on.
    """
    import numpy as np                              # noqa: PLC0415
    restored = {key: value for key, value in result.items() if key != "arrays"}
    for key, name in (result.get("arrays") or {}).items():
        path = directory / name
        if Path(name).name != name:
            raise EncodeChildFailed(f"the {what} child's result names an array outside its own directory: {name!r}")
        try:
            restored[key] = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise EncodeChildFailed(f"the {what} child's result names an array it did not leave readable ({name}): {exc}") from exc
        finally:
            try:
                path.unlink()
            except OSError:
                pass
    return restored


def stop_child(proc: subprocess.Popen) -> None:
    """Stop the child by its own PID: terminate, grace, then kill. Never leaves it running."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=KILL_GRACE_S)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=KILL_GRACE_S)
    except subprocess.TimeoutExpired:
        pass


_EXCEPTION_LINE = re.compile(r"^(?:[A-Za-z_][\w.]*(?:Error|Exception|Warning)|[A-Za-z_][\w.]*)\s*:\s*\S")


def child_failure_sentence(code: int, log_path: Path, what: str = DEFAULT_WHAT) -> str:
    """The sentence for a child that exited non-zero: the child's own last line when it names one.

    A traceback's last non-empty line is the exception the child actually raised, and it is the only
    line that says WHY. Reporting "exited 3" plus a log tail made the reader hunt; the reason belongs
    in the sentence. When the last line is not an exception sentence (a bare print, a killed process),
    the sentence says so and still carries the tail, so nothing is lost.
    """
    lines = []
    try:
        lines = [line.strip() for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                 if line.strip()]
    except OSError:
        pass
    last = lines[-1] if lines else ""
    if last and _EXCEPTION_LINE.match(last) and len(last) <= 400:
        return f"the {what} child exited {code}: {last}"
    return f"the {what} child exited {code}; log: {_tail(log_path)}"


def run_child(request: dict, *, python: str, cwd: Path, env: dict, request_path: Path,
              result_path: Path, log_path: Path, timeout_s: float = CHILD_TIMEOUT_S,
              cancel_flag=None, popen=subprocess.Popen, now=time.monotonic,
              sleep=time.sleep, what: str = DEFAULT_WHAT) -> dict:
    """Run the encode in a child and return its result. Raises EncodeChildFailed with a sentence (``what`` names the encode in it)."""
    request = {**request, "result_path": str(result_path)}
    request_path.parent.mkdir(parents=True, exist_ok=True)
    request_path.write_text(json.dumps(request), encoding="utf-8")
    if result_path.exists():
        result_path.unlink()                        # a stale result must never be read as this run's

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = popen([python, "-m", "app.engine.encode_child", str(request_path)],
                     cwd=str(cwd), env=env, stdout=log, stderr=log)
        deadline = now() + timeout_s
        while proc.poll() is None:
            if cancel_flag is not None and cancel_flag.is_set():
                stop_child(proc)
                raise EncodeChildFailed(f"the job was cancelled while the {what} was running")
            if now() > deadline:
                stop_child(proc)
                raise EncodeChildFailed(
                    f"the {what} exceeded {timeout_s:g} s and was killed; log: {_tail(log_path)}")
            sleep(0.1)

    if proc.returncode == BREACH_EXIT:
        breach = {}
        try:
            breach = json.loads((result_path.parent / BREACH_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        raise EncodeChildFailed(breach.get("sentence")
                                or f"the {what} breached the shared GPU memory bar and was "
                                   f"stopped; log: {_tail(log_path)}",
                                spill=breach_spill(breach))
    if proc.returncode != 0:
        raise EncodeChildFailed(child_failure_sentence(proc.returncode, log_path, what))
    if not result_path.exists():
        raise EncodeChildFailed(
            f"the {what} child exited 0 without writing its result; log: " + _tail(log_path))
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EncodeChildFailed(f"the {what} child wrote an unreadable result: {exc}") from exc
    return restore_arrays(result, result_path.parent, what)


_CHILD_SPILL: dict[str, dict] = {}
_CHILD_SPILL_KEEP = 8


_PEAK_KEYS = ("peak_shared_process_mb", "peak_judged_mb", "peak_single_judged_mb", "peak_dedicated_mb")


def merge_spills(earlier: dict, later: dict) -> dict:
    """Two children's spill blocks of one job as one: the highest of each peak, every sample counted, and a breach kept.

    A job with a text encode AND a first-frame encode runs two children before the core takes the card, and the guard judges one block at the job's
    next vram event: the second child's must not replace the first's, or a spill in the first would never be judged."""
    merged = {**earlier, **later}       # a breach block's own keys (breach, streak, the pinned figures, the floor) are in whichever block carries them
    for key in _PEAK_KEYS:
        if key in earlier or key in later:
            merged[key] = max(float(earlier.get(key) or 0.0), float(later.get(key) or 0.0))
    merged["samples"] = int(earlier.get("samples") or 0) + int(later.get("samples") or 0)
    if earlier.get("source") and later.get("source") and earlier["source"] != later["source"]:
        merged["source"] = f"{earlier['source']} + {later['source']}"
    return merged


def record_child_spill(job_id: str, spill: dict) -> None:
    """Remember a finished child's spill for the job's next vram event (Z-343 condition 5). A second child of the same job adds to the first's."""
    if not job_id:
        return
    new = dict(spill or {})
    earlier = _CHILD_SPILL.get(job_id)
    _CHILD_SPILL[job_id] = merge_spills(earlier, new) if earlier else new
    while len(_CHILD_SPILL) > _CHILD_SPILL_KEEP:
        _CHILD_SPILL.pop(next(iter(_CHILD_SPILL)))


def merge_child_spill(job_id: str, spill: dict) -> None:
    """Combine multiple child spills for the same job (e.g. H3 conditioning + prompt children)."""
    if not job_id:
        return
    existing = _CHILD_SPILL.get(job_id)
    if not existing:
        record_child_spill(job_id, spill)
        return
    spill = dict(spill or {})
    merged = {
        "peak_shared_process_mb": max(float(existing.get("peak_shared_process_mb") or 0.0),
                                      float(spill.get("peak_shared_process_mb") or 0.0)),
        "peak_judged_mb": max(judged_peak_of(existing), judged_peak_of(spill)),
        "peak_single_judged_mb": max(float(existing.get("peak_single_judged_mb") or 0.0),
                                     float(spill.get("peak_single_judged_mb") or 0.0)),
        "peak_dedicated_mb": max(float(existing.get("peak_dedicated_mb") or 0.0),
                                 float(spill.get("peak_dedicated_mb") or 0.0)),
        "samples": int(existing.get("samples") or 0) + int(spill.get("samples") or 0),
        "source": spill.get("source") or existing.get("source") or "text-encode child",
    }
    if spill.get("breach") or existing.get("breach"):
        merged["breach"] = True
        for key in ("pinned_registered_mb", "pinned_allocator_mb", "floor_mb", "previous_judged_mb", "streak"):
            if spill.get(key) is not None:
                merged[key] = spill[key]
            elif existing.get(key) is not None:
                merged[key] = existing[key]
    record_child_spill(job_id, merged)


def pop_child_spill(job_id: str) -> dict | None:
    """Take the child's spill for this job, once: the fold must not count it twice."""
    return _CHILD_SPILL.pop(job_id, None) if job_id else None


def fold_into_vram(event: dict, spill: dict | None) -> dict:
    """Fold a child's spill into a vram event, so the guard judges the encode as part of the job.

    Rule 4 judges the spill, and the child's own figure is the only reading of an encode that now
    happens in another process. ``samples 0`` is carried as a NAMED warning field: a silent zero is
    the exact failure the guard spent six days in (Z-333).
    """
    if not spill:
        return event
    raw = float(spill.get("peak_shared_process_mb") or 0.0)
    # Z-363: the judged figure is what the guard's rule judges, so it is what the judged key gets.
    # A spill block with no judged figure falls back to the raw one, which can only OVER-report.
    judged = spill.get("peak_judged_mb")
    judged = float(judged) if isinstance(judged, (int, float)) else raw
    dedicated = float(spill.get("peak_dedicated_mb") or 0.0)
    samples = int(spill.get("samples") or 0)
    folded = dict(event)
    folded["vram_shared_mb"] = round(max(float(event.get("vram_shared_mb") or 0.0), judged), 3)
    folded["child_spill_judged_mb"] = round(judged, 1)
    # Z-409 (msg-224 2a): the single highest reading beside the sustained one. A spill block from an older child has none: the key is then
    # absent and says so (child_peak_single_judged_mb is not invented from the sustained figure).
    single = spill.get("peak_single_judged_mb")
    if isinstance(single, (int, float)):
        folded["child_peak_single_judged_mb"] = round(float(single), 1)
    peak = raw
    folded["vram_dedicated_mb"] = round(max(float(event.get("vram_dedicated_mb") or 0.0), dedicated), 1)
    # Z-547 (e): only when the spill CARRIES a dedicated number. A spill block with none would otherwise pin 0.0,
    # which reads as a measured child peak of zero; `child_peak_single_judged_mb` beside it is absent in that case
    # and says so, and this key follows the same rule.
    if isinstance(spill.get("peak_dedicated_mb"), (int, float)):
        folded["child_peak_dedicated_mb"] = round(float(spill["peak_dedicated_mb"]), 1)
    folded["child_spill_mb"] = round(peak, 1)
    folded["child_spill_samples"] = samples
    folded["child_spill_source"] = spill.get("source") or "text-encode child"
    if spill.get("breach"):
        # Z-409: the figures the breach error names, beside it: raw counter, the two pinned figures, the floor
        folded["child_spill_breach"] = True
        for key, field in (("pinned_registered_mb", "child_spill_pinned_registered_mb"),
                           ("pinned_allocator_mb", "child_spill_pinned_allocator_mb"),
                           ("floor_mb", "child_spill_floor_mb"),
                           ("previous_judged_mb", "child_spill_previous_judged_mb")):
            if spill.get(key) is not None:
                folded[field] = spill[key]
    if samples <= 0:
        folded["child_spill_warning"] = (f"the {spill.get('what') or DEFAULT_WHAT} child sampled no spill figure; the "
                                         "guard cannot see this encode (Z-343 condition 5)")
    return folded


def judged_peak_of(spill: dict | None) -> float:
    """The judged peak in a child's spill block, with the same raw fallback the fold uses."""
    if not spill:
        return 0.0
    judged = spill.get("peak_judged_mb")
    if isinstance(judged, (int, float)):
        return float(judged)
    return float(spill.get("peak_shared_process_mb") or 0.0)


class _SpillSampler(threading.Thread):
    """Sample this process's shared and dedicated figures at ~1 Hz and keep the peaks."""

    def __init__(self, interval: float = SAMPLE_INTERVAL_S, limit_mb: float | None = None,
                 breach_path: Path | None = None, what: str = DEFAULT_WHAT, source: str = DEFAULT_SOURCE) -> None:
        super().__init__(name="z343-spill-sampler", daemon=True)
        self.interval = interval
        self.limit_mb = limit_mb
        self.breach_path = breach_path
        self.what = what                 # what the child is doing, in the sentence that names a breach
        self.source = source             # the spill block's source
        self.samples = 0
        self.streak = 0
        self.previous_judged_mb: float | None = None
        self.peak_shared_mb = 0.0
        self.peak_single_judged_mb = 0.0         # the highest ONE judged reading (diagnosis; may be a counter lag)
        self.peak_sustained_mb = 0.0             # the highest level two successive readings both reached
        self.peak_dedicated_mb = 0.0
        # Not `_stop`: threading.Thread has a method of that name which join() calls once the thread has finished (Python 3.12), and an Event
        # there raised "TypeError: 'Event' object is not callable" at sampler.stop(), so every cold text encode child exited 1 (2026-11-02 20:17).
        self._halt = threading.Event()

    @property
    def peak_judged_mb(self) -> float:
        """The judged peak the result carries and the worker's guard judges: the sustained one.

        A single reading above the sustained level is what BREACH_STREAK exists to tell from a counter
        lag (Z-409); handing the worker that lone reading would cancel the job it just let through.
        With one sample there is no second reading to test it against, so the single reading stands."""
        return self.peak_sustained_mb if self.samples >= 2 else self.peak_single_judged_mb

    def _read(self) -> dict | None:
        """One reading of this process: the OS counters and the pinned figures, or None when the counter query failed."""
        from . import rocm_pacing, shared_accounting
        from .. import config                      # app/config.py: there is no app.engine.config, and the thread died here before it sampled once
        try:
            rocm_pacing._gpu_memory_counters()
        except Exception:
            return None
        registered = rocm_pacing.pinned_registered_mb()
        allocator = rocm_pacing.pinned_allocator_mb()
        if rocm_pacing.spill_is_evicted_vram():
            # a Linux AMD host: the spill is this process's evicted VRAM, against 0.0 with no allowance and no floor (docs/AMD_LINUX_CELL.md section 4); a
            # kernel that prints no such line gives no reading, and no reading is not a sample (a 0.0 there would pass for a clean child)
            if rocm_pacing.last_process_evicted_vram_mb is None:
                return None
            evicted = float(rocm_pacing.amd_spill_mb())
            return {"raw_mb": evicted, "dedicated_mb": float(rocm_pacing.last_process_dedicated_mb),
                    "pinned_registered_mb": registered, "pinned_allocator_mb": allocator,
                    "floor_mb": 0.0, "judged_mb": evicted, "bar": "evicted VRAM"}
        raw = float(rocm_pacing.last_process_shared_mb)
        return {"raw_mb": raw, "dedicated_mb": float(rocm_pacing.last_process_dedicated_mb),
                "pinned_registered_mb": registered, "pinned_allocator_mb": allocator,
                "floor_mb": float(config.VRAM_SHARED_FLOOR_MB),
                "judged_mb": shared_accounting.spill_mb(raw, registered, allocator)}

    def observe(self, reading: dict, limit: float) -> bool:
        """Take one reading: update the peaks and the streak; True when the breach rule is met (and breach.json is written)."""
        judged = float(reading["judged_mb"])
        previous = self.previous_judged_mb
        self.samples += 1
        self.peak_shared_mb = max(self.peak_shared_mb, float(reading["raw_mb"]))
        self.peak_dedicated_mb = max(self.peak_dedicated_mb, float(reading.get("dedicated_mb") or 0.0))
        self.peak_single_judged_mb = max(self.peak_single_judged_mb, judged)
        if previous is not None:
            self.peak_sustained_mb = max(self.peak_sustained_mb, min(previous, judged))
        self.previous_judged_mb = judged
        self.streak = self.streak + 1 if judged > limit else 0
        if self.streak < BREACH_STREAK:
            return False
        shown = f"{previous:.1f} MB then {judged:.1f} MB" if previous is not None else f"{judged:.1f} MB"
        bar = reading.get("bar") or "shared GPU memory"      # a Linux AMD host's reading names its own: the evicted VRAM
        sentence = (f"the {self.what} breached the {bar} bar: judged spill {shown} "
                    f"over {limit:.1f} MB on {self.streak} successive readings "
                    f"(raw {reading['raw_mb']:.1f} MB, pinned registered {_mb(reading.get('pinned_registered_mb'))} "
                    f"and allocator {_mb(reading.get('pinned_allocator_mb'))}, floor {reading['floor_mb']:.0f} MB; "
                    f"peak {self.peak_single_judged_mb:.1f} MB over {self.samples} samples)")
        print(f"z343: {sentence}", file=sys.stderr, flush=True)
        if self.breach_path is not None:
            try:
                self.breach_path.write_text(json.dumps({
                    "breach": True, "sentence": sentence, "source": self.source, "judged_mb": round(judged, 1),
                    "previous_judged_mb": None if previous is None else round(previous, 1),
                    "limit_mb": round(limit, 1), "streak": self.streak, "samples": self.samples,
                    "raw_mb": round(float(reading["raw_mb"]), 1),
                    "pinned_registered_mb": reading.get("pinned_registered_mb"),
                    "pinned_allocator_mb": reading.get("pinned_allocator_mb"),
                    "floor_mb": reading["floor_mb"],
                    "peak_single_judged_mb": round(self.peak_single_judged_mb, 1),
                    "peak_dedicated_mb": round(self.peak_dedicated_mb, 1)}), encoding="utf-8")
            except OSError:
                pass
        return True

    def spill_block(self) -> dict:
        """The spill block the child's result carries (and the parent folds into the job's vram events).

        Z-363: the JUDGED peak is the one the guard's rule is about; the raw one rides beside it for diagnosis, never
        instead of it. Z-409: the judged peak is the sustained one, and the single highest reading rides beside it as
        ``peak_single_judged_mb``, so a lone reading that the streak let through is in the receipt and never absent."""
        block = {"peak_shared_process_mb": round(self.peak_shared_mb, 1),
                 "peak_judged_mb": round(self.peak_judged_mb, 1),
                 "peak_single_judged_mb": round(self.peak_single_judged_mb, 1),
                 "peak_dedicated_mb": round(self.peak_dedicated_mb, 1),
                 "samples": self.samples, "source": self.source}
        if self.what != DEFAULT_WHAT:
            block["what"] = self.what            # only a child that is not the text encode says what it was, so a text block is what it always was
        return block

    def _end(self) -> None:
        """End the process by name on a breach (the probe replaces this)."""
        import os
        os._exit(BREACH_EXIT)

    def run(self) -> None:
        """Sample, and JUDGE against the shared bar at the sampler's own cadence.

        The in-process encode this replaces ran inside the guard's arm - `route_selected` arms it,
        `hybrid_prestage` follows, the encode follows that - so a spill during the encode could
        cancel the job while it happened. A child that only reports after death is the guard told,
        not armed. This applies the guard's own rule (the JUDGED spill, not raw shared, and the
        guard's successive-readings shape) and ends the process by name when it breaches.
        """
        from .. import config
        limit = self.limit_mb if self.limit_mb is not None else float(config.VRAM_SHARED_LIMIT_MB)
        while not self._halt.wait(self.interval):
            reading = self._read()
            if reading is not None and self.observe(reading, limit):
                self._end()

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)


def _mb(value) -> str:
    return "n/a" if value is None else f"{float(value):.1f} MB"


def _run_h3_conditioning_child(request: dict, note) -> dict:
    from . import h3_hybrid
    conditions = h3_hybrid.encode_conditioning_latents(
        request.get("job") or {},
        height=int(request["height"]),
        width=int(request["width"]),
        note=note,
        family=request.get("family") or h3_hybrid.H3_FAMILY,
    )
    staged: dict = {"items": []}
    for idx, entry in enumerate(conditions):
        latent_key = f"cond_{idx}_latent"
        pres_key = f"cond_{idx}_presentation"
        staged[latent_key] = entry["latent"]
        staged[pres_key] = entry["presentation"]
        staged["items"].append({
            "anchor": entry["anchor"],
            "shape": list(entry["shape"]),
            "timestep": entry["timestep"],
            "latent_key": latent_key,
            "presentation_key": pres_key,
        })
    return staged


def _run_h3_prompt_child(request: dict, note) -> dict:
    import numpy as np
    import torch
    from . import h3_hybrid

    items = []
    for item in request.get("items") or ():
        frames_path = item.get("frames_path")
        if frames_path:
            frames = np.load(frames_path, allow_pickle=False)
            items.append({"type": item.get("type", "image"), "frames": frames})
        else:
            items.append(item)
    out = h3_hybrid.encode_prompt_standalone(request.get("prompt") or "", items=items, note=note,
                                             family=request.get("family") or h3_hybrid.H3_FAMILY)
    context = out["context"]
    tags = out["token_tags"]
    if hasattr(context, "detach"):
        context = context.detach().to("cpu")
        context_arr = context.view(torch.uint16).numpy() if context.dtype == torch.bfloat16 else context.float().numpy()
    else:
        context_arr = np.asarray(context)
    if hasattr(tags, "detach"):
        tags_arr = tags.detach().to("cpu").long().numpy()
    else:
        tags_arr = np.asarray(tags)
    return {
        "context": context_arr,
        "token_tags": tags_arr,
        "prompt": out.get("prompt"),
        "family": out.get("family"),
        "encoder_load_ms": out.get("encoder_load_ms"),
        "timings": {"encoder_load_ms": out.get("encoder_load_ms")},
    }

def apply_request_profile(request: dict) -> int | None:
    """Give the child the memory profile the user chose in Settings, if they chose one.

    The choice lives in ``config`` of the worker process (``config.set_memory_profile``), and a child
    is a fresh interpreter: without this it always rebuilt the encoder under the family's split
    default (video: Profile 4) whatever the Settings drawer said, so the one stage that runs before
    every new prompt ignored a choice the text beside the chip promises for "every later job". The
    parent sends the override (or null while the split default decides); a null changes nothing, so
    an unchosen profile behaves exactly as before. Returns the profile applied, or None."""
    chosen = request.get("memory_profile")
    if not chosen:
        return None
    from .. import config
    config.set_memory_profile(int(chosen))      # raises ValueError for anything but 1, 2 or 4: a named failure
    return int(chosen)


def child_main(argv: list[str]) -> int:
    """The child: encode, sample, write the result. Runs only inside the spawned process."""
    if len(argv) < 2:
        print("usage: python -m app.engine.encode_child <request.json>", file=sys.stderr)
        return 2
    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    result_path = Path(request["result_path"])
    apply_request_profile(request)
    from . import engine_bridge

    kind = request.get("kind") or "text"
    if kind == "first_frame":
        sampler = _SpillSampler(breach_path=result_path.parent / BREACH_FILE, what=FIRST_FRAME_WHAT, source=FIRST_FRAME_SOURCE)
    elif kind == "last_frame":
        sampler = _SpillSampler(breach_path=result_path.parent / BREACH_FILE, what=LAST_FRAME_WHAT, source=LAST_FRAME_SOURCE)
    elif kind in ("text", "h3_conditioning", "h3_prompt"):
        sampler = _SpillSampler(breach_path=result_path.parent / BREACH_FILE)
    else:
        print(f"the child has no encode of kind {kind!r} (text, first_frame, last_frame, h3_conditioning, h3_prompt)", file=sys.stderr)
        return 2
    sampler.start()
    started = time.perf_counter()
    note = lambda message: print(message, flush=True)
    kind = request.get("kind") or "text_encode"
    try:
        if kind == "h3_conditioning":
            staged = _run_h3_conditioning_child(request, note)
        elif kind == "h3_prompt":
            staged = _run_h3_prompt_child(request, note)
        elif kind == "first_frame":
            staged = engine_bridge._encode_first_frame_only(request, lambda message: print(message, flush=True))
        elif kind == "last_frame":
            staged = engine_bridge._encode_last_frame_only(request, lambda message: print(message, flush=True))
        else:
            staged = engine_bridge._encode_text_only(
                request["family"], request.get("prompt") or "", request.get("negative") or "", note)
    finally:
        sampler.stop()
        if sampler.samples == 0:
            print("z343: the spill sampler got no reading; the result says samples 0", file=sys.stderr)

    result_path.parent.mkdir(parents=True, exist_ok=True)
    payload = split_arrays(staged, result_path.parent)      # the arrays go beside the result as .npy; the result is written last, so the parent never sees one without them
    payload["timings"] = {**(staged.get("timings") or {}),
                          "process_ms": round((time.perf_counter() - started) * 1000.0, 1)}
    payload["spill"] = sampler.spill_block()
    result_path.write_text(json.dumps(payload, default=_json_default), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(child_main(sys.argv))
