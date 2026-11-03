"""The cold text encode runs in a child process whose exit returns the commit (Z-343).

The hybrid pre-stage needs text hidden states before the core can be handed a job. On a worker with
no resident pipeline that encode builds a gemma encoder **in the worker**, and the HIP runtime keeps
the segments it committed for that encoder **until the process exits** - `rocm_pacing.py:296-302`,
`worker.py:824-828` and `config.py:197-199` all say so. G4's own tap recorded the consequence: an
in-process release, a counter that did not move, and a worker holding 3,543 MB after a new prompt.

So the encode moves to a child (`python -m app.engine.encode_child <request.json>`): the encoder and
its committed segments die with that process, and the parent reads the result back: the plain fields from JSON and the arrays from the .npy files beside it.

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
# The worker's own rule, which the in-process encode ran under, is ONE judged reading over the bar
# (worker.py:458 `shared_over = shared_mb > config.VRAM_SHARED_LIMIT_MB`), so the child breaches on
# one too: a child less eager than the guard it replaces would be the wrong trade in the direction
# that matters (it would let a spill through that the worker would have cancelled).
BREACH_STREAK = 1
BREACH_FILE = "breach.json"      # written before the exit so the parent can name the figure
KILL_GRACE_S = 5.0               # terminate, wait this long, then kill
SAMPLE_INTERVAL_S = 1.0


class EncodeChildFailed(RuntimeError):
    """The cold text encode could not be completed by its child. The sentence is the job's error."""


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


def restore_arrays(result: dict, directory: Path) -> dict:
    """The parent's half: read the named .npy files back into the dict, as ``_encode_text_only`` would have returned it, and remove them.

    A name that is not a plain file name, or a file that will not read, is a named failure, not a KeyError further on.
    """
    import numpy as np                              # noqa: PLC0415
    restored = {key: value for key, value in result.items() if key != "arrays"}
    for key, name in (result.get("arrays") or {}).items():
        path = directory / name
        if Path(name).name != name:
            raise EncodeChildFailed(f"the cold text encode child's result names an array outside its own directory: {name!r}")
        try:
            restored[key] = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise EncodeChildFailed(f"the cold text encode child's result names an array it did not leave readable ({name}): {exc}") from exc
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


def child_failure_sentence(code: int, log_path: Path) -> str:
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
        return f"the cold text encode child exited {code}: {last}"
    return f"the cold text encode child exited {code}; log: {_tail(log_path)}"


def run_child(request: dict, *, python: str, cwd: Path, env: dict, request_path: Path,
              result_path: Path, log_path: Path, timeout_s: float = CHILD_TIMEOUT_S,
              cancel_flag=None, popen=subprocess.Popen, now=time.monotonic,
              sleep=time.sleep) -> dict:
    """Run the encode in a child and return its result. Raises EncodeChildFailed with a sentence."""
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
                raise EncodeChildFailed("the job was cancelled while the cold text encode was running")
            if now() > deadline:
                stop_child(proc)
                raise EncodeChildFailed(
                    f"the cold text encode exceeded {timeout_s:g} s and was killed; log: {_tail(log_path)}")
            sleep(0.1)

    if proc.returncode == BREACH_EXIT:
        breach = {}
        try:
            breach = json.loads((result_path.parent / BREACH_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        raise EncodeChildFailed(breach.get("sentence")
                                or f"the cold text encode breached the shared GPU memory bar and was "
                                   f"stopped; log: {_tail(log_path)}")
    if proc.returncode != 0:
        raise EncodeChildFailed(child_failure_sentence(proc.returncode, log_path))
    if not result_path.exists():
        raise EncodeChildFailed(
            "the cold text encode child exited 0 without writing its result; log: " + _tail(log_path))
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EncodeChildFailed(f"the cold text encode child wrote an unreadable result: {exc}") from exc
    return restore_arrays(result, result_path.parent)


_CHILD_SPILL: dict[str, dict] = {}
_CHILD_SPILL_KEEP = 8


def record_child_spill(job_id: str, spill: dict) -> None:
    """Remember a finished child's spill for the job's next vram event (Z-343 condition 5)."""
    if not job_id:
        return
    _CHILD_SPILL[job_id] = dict(spill or {})
    while len(_CHILD_SPILL) > _CHILD_SPILL_KEEP:
        _CHILD_SPILL.pop(next(iter(_CHILD_SPILL)))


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
    peak = raw
    folded["vram_dedicated_mb"] = round(max(float(event.get("vram_dedicated_mb") or 0.0), dedicated), 1)
    folded["child_spill_mb"] = round(peak, 1)
    folded["child_spill_samples"] = samples
    folded["child_spill_source"] = spill.get("source") or "text-encode child"
    if samples <= 0:
        folded["child_spill_warning"] = ("the cold text encode child sampled no spill figure; the "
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
                 breach_path: Path | None = None) -> None:
        super().__init__(name="z343-spill-sampler", daemon=True)
        self.interval = interval
        self.limit_mb = limit_mb
        self.breach_path = breach_path
        self.samples = 0
        self.streak = 0
        self.peak_shared_mb = 0.0
        self.peak_judged_mb = 0.0
        self.peak_dedicated_mb = 0.0
        # Not `_stop`: threading.Thread has a method of that name which join() calls once the thread has finished (Python 3.12), and an Event
        # there raised "TypeError: 'Event' object is not callable" at sampler.stop(), so every cold text encode child exited 1 (2026-11-02 20:17).
        self._halt = threading.Event()

    def run(self) -> None:
        """Sample, and JUDGE against the shared bar at the sampler's own cadence.

        The in-process encode this replaces ran inside the guard's arm - `route_selected` arms it,
        `hybrid_prestage` follows, the encode follows that - so a spill during the encode could
        cancel the job while it happened. A child that only reports after death is the guard told,
        not armed. This applies the guard's own rule (the JUDGED spill, not raw shared, and the
        guard's successive-readings shape) and ends the process by name when it breaches.
        """
        import os
        from . import rocm_pacing, shared_accounting
        from .. import config                      # app/config.py: there is no app.engine.config, and the thread died here before it sampled once

        def _judged() -> float:
            return shared_accounting.spill_mb(
                float(rocm_pacing.last_process_shared_mb),
                rocm_pacing.pinned_registered_mb(), rocm_pacing.pinned_allocator_mb())

        limit = self.limit_mb if self.limit_mb is not None else float(config.VRAM_SHARED_LIMIT_MB)
        while not self._halt.wait(self.interval):
            try:
                rocm_pacing._gpu_memory_counters()
            except Exception:
                continue
            self.samples += 1
            self.peak_shared_mb = max(self.peak_shared_mb, float(rocm_pacing.last_process_shared_mb))
            self.peak_dedicated_mb = max(self.peak_dedicated_mb,
                                         float(rocm_pacing.last_process_dedicated_mb))
            judged = _judged()
            self.peak_judged_mb = max(self.peak_judged_mb, judged)
            self.streak = self.streak + 1 if judged > limit else 0
            if self.streak >= BREACH_STREAK:
                sentence = (f"the cold text encode breached the shared GPU memory bar: judged spill "
                            f"{judged:.1f} MB over {limit:.1f} MB on {self.streak} successive readings "
                            f"(peak {self.peak_judged_mb:.1f} MB over {self.samples} samples)")
                print(f"z343: {sentence}", file=__import__("sys").stderr, flush=True)
                if self.breach_path is not None:
                    try:
                        self.breach_path.write_text(
                            __import__("json").dumps({"breach": True, "sentence": sentence,
                                                      "judged_mb": round(judged, 1),
                                                      "limit_mb": round(limit, 1),
                                                      "streak": self.streak,
                                                      "samples": self.samples}), encoding="utf-8")
                    except OSError:
                        pass
                os._exit(BREACH_EXIT)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)


def child_main(argv: list[str]) -> int:
    """The child: encode, sample, write the result. Runs only inside the spawned process."""
    if len(argv) < 2:
        print("usage: python -m app.engine.encode_child <request.json>", file=sys.stderr)
        return 2
    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    result_path = Path(request["result_path"])
    from . import engine_bridge

    sampler = _SpillSampler(breach_path=result_path.parent / BREACH_FILE)
    sampler.start()
    started = time.perf_counter()
    try:
        staged = engine_bridge._encode_text_only(
            request["family"], request.get("prompt") or "", request.get("negative") or "",
            lambda message: print(message, flush=True))
    finally:
        sampler.stop()
        if sampler.samples == 0:
            print("z343: the spill sampler got no reading; the result says samples 0", file=sys.stderr)

    result_path.parent.mkdir(parents=True, exist_ok=True)
    payload = split_arrays(staged, result_path.parent)      # the arrays go beside the result as .npy; the result is written last, so the parent never sees one without them
    payload["timings"] = {**(staged.get("timings") or {}),
                          "process_ms": round((time.perf_counter() - started) * 1000.0, 1)}
    payload["spill"] = {"peak_shared_process_mb": round(sampler.peak_shared_mb, 1),
                        # Z-363: the JUDGED peak is the one the guard's rule is about; the raw one
                        # rides beside it for diagnosis, never instead of it
                        "peak_judged_mb": round(sampler.peak_judged_mb, 1),
                        "peak_dedicated_mb": round(sampler.peak_dedicated_mb, 1),
                        "samples": sampler.samples, "source": "text-encode child"}
    result_path.write_text(json.dumps(payload, default=_json_default), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(child_main(sys.argv))
