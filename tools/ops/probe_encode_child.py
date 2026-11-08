"""Z-343: the cold text encode's child contract - every ending is a named sentence, none leaks.

The encode moved out of the worker because the HIP runtime keeps an encoder's committed segments
until the process exits. That only helps if the child's **whole lifetime** is commanded: it must not
outlive a cancel, must not run past its timeout, must not die silently, and there must be **no
in-process fallback** - a fallback would put the encoder back in the worker and make the acceptance
(G4) unmeasurable.

The probe drives the real `run_child` loop with **real child processes** through its `popen` seam:
tiny fake children that succeed, die, hang, or must be killed on a cancel.

    python tools/ops/probe_encode_child.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import encode_child  # noqa: E402

results: list[dict] = []
(ROOT / "Temp").mkdir(parents=True, exist_ok=True)     # a fresh worktree has no Temp yet
TMP = Path(tempfile.mkdtemp(prefix="z343_probe_", dir=str(ROOT / "Temp")))


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def fake(name: str, body: str) -> Path:
    path = TMP / f"{name}.py"
    path.write_text("import json, sys, time\nfrom pathlib import Path\n"
                    "request = json.loads(Path(sys.argv[1]).read_text())\n"
                    "result_path = Path(request['result_path'])\n" + body, encoding="utf-8")
    return path


def launcher(script: Path):
    """A popen that runs the fake script instead of `-m app.engine.encode_child`."""
    def popen(cmd, **kwargs):
        return subprocess.Popen([sys.executable, str(script), cmd[-1]], **kwargs)
    return popen


def run(script: Path, *, timeout_s=5.0, cancel_flag=None):
    return encode_child.run_child(
        {"family": "ltx25_uncensored_v1.1-Q6_K"}, python=sys.executable, cwd=ROOT,
        env=None or {}, request_path=TMP / "req.json", result_path=TMP / "result.json",
        log_path=TMP / f"{script.stem}.log", timeout_s=timeout_s, cancel_flag=cancel_flag,
        popen=launcher(script), sleep=time.sleep)


def main() -> int:
    # A. the good child's result comes back
    ok = fake("ok", "result_path.write_text(json.dumps({'staged': {'positive': {'sha256': 'abc'}},"
                    "'spill': {'samples': 3, 'peak_shared_process_mb': 41.5, 'source': 'text-encode child'}}))\n"
                    "sys.exit(0)\n")
    try:
        out = run(ok)
        check("A. a child that writes its result returns it", out["staged"]["positive"]["sha256"] == "abc", str(out)[:120])
        check("A2. the child's spill samples ride back with their source",
              out["spill"]["samples"] == 3 and out["spill"]["source"] == "text-encode child", str(out.get("spill")))
    except encode_child.EncodeChildFailed as exc:
        check("A. a child that writes its result returns it", False, str(exc))

    # B. a dying child becomes a named sentence carrying its exit code
    die = fake("die", "print('boom', flush=True)\nsys.exit(3)\n")
    try:
        run(die)
        check("B. a failing child raises a named failure", False, "no exception")
    except encode_child.EncodeChildFailed as exc:
        message = str(exc)
        check("B. a failing child names its exit code and its log",
              "exited 3" in message and "boom" in message, message[:160])

    # C. a hanging child is killed at the timeout, not waited on
    hang = fake("hang", "time.sleep(30)\n")
    t0 = time.monotonic()
    try:
        run(hang, timeout_s=1.0)
        check("C. a hanging child raises a named failure", False, "no exception")
    except encode_child.EncodeChildFailed as exc:
        elapsed = time.monotonic() - t0
        check("C. a hanging child is killed at the timeout, not waited on",
              "exceeded" in str(exc) and elapsed < 15.0, f"{elapsed:.1f} s: {str(exc)[:110]}")

    # D. a cancel stops the child by PID and says so
    cancel_flag = threading.Event()
    slow = fake("slow", "time.sleep(30)\n")
    timer = threading.Timer(0.6, cancel_flag.set)
    timer.start()
    try:
        run(slow, timeout_s=30.0, cancel_flag=cancel_flag)
        check("D. a cancelled encode raises a named failure", False, "no exception")
    except encode_child.EncodeChildFailed as exc:
        check("D. a cancel names itself as a cancel", "cancelled" in str(exc), str(exc)[:110])
    finally:
        timer.cancel()

    # E. exit 0 with no result is a failure, not an empty success
    mute = fake("mute", "sys.exit(0)\n")
    try:
        run(mute)
        check("E. exit 0 without a result is a failure", False, "no exception")
    except encode_child.EncodeChildFailed as exc:
        check("E. exit 0 without a result is a failure, not an empty success",
              "without writing its result" in str(exc), str(exc)[:130])

    # G-H-I. condition 5: the child's spill reaches the guard's line, once, and a zero says so
    folded = encode_child.fold_into_vram({"vram_shared_mb": 0.0, "vram_dedicated_mb": 900.0},
                                         {"peak_shared_process_mb": 41.5, "peak_dedicated_mb": 1200.0,
                                          "samples": 3, "source": "text-encode child"})
    check("G. the child's peak is folded into the vram line the guard judges",
          folded["vram_shared_mb"] == 41.5 and folded["child_spill_samples"] == 3
          and folded["child_spill_source"] == "text-encode child", str(folded)[:150])
    check("G2. a lower child figure never lowers the worker's own reading",
          encode_child.fold_into_vram({"vram_shared_mb": 99.0}, {"peak_shared_process_mb": 41.5,
                                                                 "samples": 1})["vram_shared_mb"] == 99.0)
    zero = encode_child.fold_into_vram({"vram_shared_mb": 0.0}, {"peak_shared_process_mb": 0.0, "samples": 0})
    check("H. samples 0 is a NAMED warning, not a silent zero",
          "child_spill_warning" in zero and "cannot see this encode" in zero["child_spill_warning"],
          str(zero.get("child_spill_warning"))[:110])
    encode_child.record_child_spill("job_x", {"peak_shared_process_mb": 5.0, "samples": 1})
    once = encode_child.pop_child_spill("job_x")
    twice = encode_child.pop_child_spill("job_x")
    check("I. the spill is taken ONCE, so a fold cannot count it on every tick",
          once is not None and twice is None, f"once={bool(once)} twice={twice}")

    # J. condition 4a: a child that breaches the bar itself exits by name, and the parent says so
    breaching = fake("breach", "import os\n"
                    "(result_path.parent / 'breach.json').write_text(json.dumps("
                    "{'breach': True, 'sentence': 'the cold text encode breached the shared GPU memory bar: "
                    "judged spill 1234.5 MB over 0.0 MB on 3 successive readings', 'judged_mb': 1234.5}))\n"
                    f"os._exit({encode_child.BREACH_EXIT})\n")
    try:
        run(breaching)
        check("J. a child that breaches the bar ends the job", False, "no exception")
    except encode_child.EncodeChildFailed as exc:
        message = str(exc)
        check("J. a child that breaches the bar ends the job with the child's own named sentence",
              "breached the shared GPU memory bar" in message and "1234.5" in message, message[:150])

    # K. the sampler's rule is the guard's: the JUDGED figure and the streak, not one reading
    check("K. the breach shape is the core guard's: TWO successive judged readings over the bar (Z-409), "
          "not one reading a counter lag can fake",
          encode_child.BREACH_STREAK == 2, f"streak {encode_child.BREACH_STREAK}")

    # L-M-O-N. the child's sampler, which no probe ever ran to its end: every other check here drives a fake child. The first cold prompt on the hybrid route since
    # the sampler landed (2026-11-02 20:17, clip 1 of the owner's four) found two defects in it: run() imported `config` from the wrong package, so the thread died on
    # its first line and sampled nothing, and the stop flag was called `_stop`, which shadows threading.Thread._stop - Python 3.12's join() calls it for a finished
    # thread and an Event there raises "TypeError: 'Event' object is not callable" - so the child exited 1 before it wrote its result. A lifecycle is probed from
    # start to stop to join, with a mutant that breaks the end (Z-357).
    import types
    import app.engine as engine_pkg
    fake_pacing = types.SimpleNamespace(last_process_shared_mb=0.0, last_process_dedicated_mb=123.0, _gpu_memory_counters=lambda: None,
                                        pinned_registered_mb=lambda: 0.0, pinned_allocator_mb=lambda: 0.0, spill_is_evicted_vram=lambda: False)
    fake_accounting = types.SimpleNamespace(spill_mb=lambda shared, registered, allocator: 0.0)
    saved = {name: (sys.modules.get(f"app.engine.{name}"), getattr(engine_pkg, name, None)) for name in ("rocm_pacing", "shared_accounting")}

    def lifecycle(make):
        """start -> run -> stop() -> join, the sampler's whole life: what it raised ('' if nothing), whether its thread is still alive, and the sampler."""
        sampler = make()
        sampler.start()
        time.sleep(0.4)                                   # the thread samples every 10 ms: a few dozen readings
        raised, alive = "", False
        try:
            sampler.stop()
            sampler.join(timeout=30)
            alive = sampler.is_alive()                    # is_alive() reaches Thread._stop() too, so it belongs inside the try
        except Exception as exc:  # noqa: BLE001
            raised = f"{type(exc).__name__}: {exc}"
        return raised, alive, sampler

    class _OldFlag(encode_child._SpillSampler):
        """The sampler with its old flag name put back: an Event where threading.Thread keeps a method."""
        def __init__(self) -> None:
            super().__init__(interval=0.01)
            self._stop = threading.Event()

    try:
        for name, stand_in in (("rocm_pacing", fake_pacing), ("shared_accounting", fake_accounting)):
            sys.modules[f"app.engine.{name}"] = stand_in  # the sampler reads the GPU counters through these; the stand-ins keep the probe torch-free and fast
            setattr(engine_pkg, name, stand_in)
        flag = getattr(encode_child._SpillSampler(interval=0.01), "_stop", None)
        check("L. the sampler's stop flag does not shadow threading.Thread's own _stop", not isinstance(flag, threading.Event), f"_stop is {type(flag).__name__}")
        raised, alive, sampler = lifecycle(lambda: encode_child._SpillSampler(interval=0.01))
        check("M. the real sampler starts, stops and joins without raising, and the thread is gone", not raised and not alive,
              raised or ("thread still alive" if alive else "started, stopped and joined"))
        check("O. the sampler reached its loop: its own imports resolve, it took samples and kept the dedicated peak",
              sampler.samples >= 1 and sampler.peak_dedicated_mb == 123.0, f"samples {sampler.samples}, peak dedicated {sampler.peak_dedicated_mb}")
        mutant_raised, _, _ = lifecycle(_OldFlag)
        if sys.version_info[:2] == (3, 12):
            check("N. (seeded) the sampler with its old flag name put back FAILS the same lifecycle check, so the check can red",
                  "not callable" in mutant_raised, mutant_raised or f"no error on Python {sys.version.split()[0]}")
        else:
            check("N. the old-flag mutant is only exercised on Python 3.12, where join() calls Thread._stop() for a finished thread (3.13 joins through a handle)",
                  True, f"Python {sys.version.split()[0]}")
        # P-Q-R-S-T. the hand-back. The encode returns numpy arrays (the text hidden states and their mask) and JSON cannot carry them: the first real encode through the child
        # (2026-11-02 20:42, clip 1's second attempt) finished its work and died at the end on "TypeError: Object of type ndarray is not JSON serializable". Every check above
        # stood in for the encode with a fake child that wrote a hand-made result, so none of them ever saw what the real one returns. These run child_main itself, in this
        # process, over an encode stand-in that returns that real shape, and then feed what comes back to hybrid_prestage the way the worker does.
        import os
        import numpy as np
        from app.engine import engine_bridge
        rng = np.random.default_rng(7)

        def encode_like() -> dict:
            """What engine_bridge._encode_text_only returns: float32 hidden states [tokens, 3840, 49], their mask, no negative, and plain fields."""
            return {"text_hidden_states": rng.standard_normal((5, 3840, 49)).astype("<f4"), "text_attention_mask": np.ones(5, dtype="<f4"),
                    "negative_text_hidden_states": None, "negative_text_attention_mask": None,
                    "prompt": "a red ball", "negative_prompt": "", "family": "ltx25_distilled", "encoder_load_ms": 6412.5}

        expected = encode_like()
        p_name = "P. (seeded) the encode's own result does not go through json.dumps as it is, so the stand-in carries what the real encode does"
        try:
            json.dumps(dict(expected))
            check(p_name, False, "json.dumps accepted the arrays")
        except TypeError as exc:
            check(p_name, "ndarray" in str(exc), str(exc)[:90])

        hand = TMP / "handback"
        hand.mkdir(parents=True, exist_ok=True)
        split = encode_child.split_arrays(expected, hand)
        wrote = sorted(entry.name for entry in hand.glob("*.npy"))
        check("Q. split_arrays leaves every array as a .npy beside the result, and the payload goes through json.dumps and names them",
              wrote == ["text_attention_mask.npy", "text_hidden_states.npy"]
              and json.loads(json.dumps(split))["arrays"] == {"text_hidden_states": "text_hidden_states.npy", "text_attention_mask": "text_attention_mask.npy"}
              and split["prompt"] == "a red ball", f"files {wrote}")
        restored = encode_child.restore_arrays(json.loads(json.dumps(split, default=encode_child._json_default)), hand)
        check("Q2. restore_arrays returns the arrays bit for bit as float32, the plain fields and the Nones as they were, and removes the files",
              np.array_equal(restored["text_hidden_states"], expected["text_hidden_states"]) and restored["text_hidden_states"].dtype == np.dtype("<f4")
              and restored["text_hidden_states"].shape == (5, 3840, 49) and np.array_equal(restored["text_attention_mask"], expected["text_attention_mask"])
              and restored["negative_text_hidden_states"] is None and restored["encoder_load_ms"] == 6412.5 and restored["family"] == "ltx25_distilled"
              and "arrays" not in restored and not list(hand.glob("*.npy")), f"keys {sorted(restored)}")
        check("Q3. a numpy scalar in the payload (np.float32) is written as the number it holds, not refused",
              json.loads(json.dumps({"encoder_load_ms": np.float32(6.5)}, default=encode_child._json_default)) == {"encoder_load_ms": 6.5})
        (hand / "gone.npy").write_bytes(b"not an array")
        try:
            encode_child.restore_arrays({"arrays": {"text_hidden_states": "gone.npy"}}, hand)
            check("Q4. an array file that will not read is a named failure", False, "no exception")
        except encode_child.EncodeChildFailed as exc:
            check("Q4. an array file that will not read is a named failure, not a bare ValueError", "did not leave readable" in str(exc), str(exc)[:110])
        try:
            encode_child.restore_arrays({"arrays": {"text_hidden_states": "../../escape.npy"}}, hand)
            check("Q5. an array name outside the result's directory is refused", False, "no exception")
        except encode_child.EncodeChildFailed as exc:
            check("Q5. an array name outside the result's directory is refused", "outside its own directory" in str(exc), str(exc)[:110])
        # the backslash spelling is a separator only where the OS says so: on Windows it is the same refusal, on
        # POSIX it is one odd file name that does not exist in the directory - still a named failure, never a read outside
        try:
            encode_child.restore_arrays({"arrays": {"text_hidden_states": "..\\..\\escape.npy"}}, hand)
            check("Q5b. the backslash spelling of that name is a named failure too", False, "no exception")
        except encode_child.EncodeChildFailed as exc:
            check("Q5b. the backslash spelling of that name is a named failure too",
                  "outside its own directory" in str(exc) or "did not leave readable" in str(exc), str(exc)[:110])

        request_file = TMP / "child_request.json"
        child_dir = TMP / "child_run"
        result_file = child_dir / "result.json"
        request_file.write_text(json.dumps({"family": "ltx25_distilled", "prompt": "a red ball", "negative": "", "result_path": str(result_file)}), encoding="utf-8")

        def slow_encode(family, prompt, negative, note=None):
            time.sleep(1.6)                           # longer than the sampler's 1 s interval, so it takes a reading while the encode runs
            return dict(expected)

        original_encode = engine_bridge._encode_text_only
        engine_bridge._encode_text_only = slow_encode
        try:
            code = encode_child.child_main(["encode_child", str(request_file)])
            child_json = json.loads(result_file.read_text(encoding="utf-8"))
            back = encode_child.restore_arrays(dict(child_json), child_dir)
            r_detail = f"exit {code}, keys {sorted(child_json)}"
        except Exception as exc:  # noqa: BLE001
            code, child_json, back, r_detail = -1, {}, {}, f"{type(exc).__name__}: {exc}"
        finally:
            engine_bridge._encode_text_only = original_encode
        check("R. child_main, run to its end over an encode that returns the real shape, exits 0 and its result gives the arrays back intact",
              code == 0 and np.array_equal(back.get("text_hidden_states"), expected["text_hidden_states"])
              and np.array_equal(back.get("text_attention_mask"), expected["text_attention_mask"]), r_detail)
        spill = child_json.get("spill") or {}
        check("R2. the sampler took a reading while that encode ran, and the result carries it with its source",
              spill.get("samples", 0) >= 1 and spill.get("source") == "text-encode child" and spill.get("peak_dedicated_mb") == 123.0, str(spill))

        os.environ["ZETHUS_TEXT_CACHE"] = "off"       # this check is about the hand-back, not the text cache
        try:
            staged_text = engine_bridge.hybrid_prestage(
                {"job_id": "z357_handback", "model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot", "prompt": "a red ball", "steps": 8, "seed": 1},
                emit=None, encode=lambda job, note=None: dict(back), flush=lambda note=None: {}, staging_root=TMP)
            s_ok = (Path(staged_text["text_hidden_states_path"]).exists()
                    and staged_text["staging"]["text_hidden_states"]["shape"] == [5, 3840, 49] and staged_text["staging"]["prompt"] == "a red ball")
            s_detail = str(staged_text["staging"]["text_hidden_states"])[:110]
        except Exception as exc:  # noqa: BLE001
            s_ok, s_detail = False, f"{type(exc).__name__}: {exc}"
        finally:
            os.environ.pop("ZETHUS_TEXT_CACHE", None)
        check("S. hybrid_prestage stages what the child handed back (the file exists, shape [5, 3840, 49], the prompt as asked)", s_ok, s_detail)

        original_split = encode_child.split_arrays
        encode_child.split_arrays = lambda staged, directory: dict(staged)          # the child as it was: the arrays left in the payload
        engine_bridge._encode_text_only = lambda family, prompt, negative, note=None: dict(expected)
        mutant_error = ""
        try:
            encode_child.child_main(["encode_child", str(request_file)])
        except TypeError as exc:
            mutant_error = str(exc)
        finally:
            encode_child.split_arrays = original_split
            engine_bridge._encode_text_only = original_encode
        check("T. (seeded) the child as it was, arrays left in the payload, dies on json.dumps, so R can red", "not JSON serializable" in mutant_error, mutant_error[:90])

        # U-V. across the REAL boundary (Argon, msg-178): a real child process runs the real child_main over an encode stub that returns float32 arrays at about 30 MB, and the real
        # run_child reads the result. The sampler's stand-ins are installed inside the child, because it is another process; V is the same child with the old payload.
        def real_child(name: str, old_payload: bool) -> Path:
            body = [
                "import sys, time, types",
                f"sys.path.insert(0, {str(ROOT / 'backend')!r})",
                "import numpy as np",
                "import app.engine as engine_pkg",
                "from app.engine import encode_child, engine_bridge",
                "pacing = types.SimpleNamespace(last_process_shared_mb=0.0, last_process_dedicated_mb=123.0, _gpu_memory_counters=lambda: None,",
                "                               pinned_registered_mb=lambda: 0.0, pinned_allocator_mb=lambda: 0.0, spill_is_evicted_vram=lambda: False)",
                "accounting = types.SimpleNamespace(spill_mb=lambda shared, registered, allocator: 0.0)",
                "for stand_name, stand_in in (('rocm_pacing', pacing), ('shared_accounting', accounting)):",
                "    sys.modules['app.engine.' + stand_name] = stand_in",
                "    setattr(engine_pkg, stand_name, stand_in)",
                "def encode(family, prompt, negative, note=None):",
                "    time.sleep(1.6)",
                "    states = np.random.default_rng(11).standard_normal((40, 3840, 49)).astype('<f4')",
                "    return {'text_hidden_states': states, 'text_attention_mask': np.ones(40, dtype='<f4'), 'negative_text_hidden_states': None,",
                "            'negative_text_attention_mask': None, 'prompt': prompt, 'negative_prompt': negative, 'family': family, 'encoder_load_ms': 6412.5}",
                "engine_bridge._encode_text_only = encode",
            ]
            if old_payload:
                body.append("encode_child.split_arrays = lambda staged, directory: dict(staged)          # the child as it was")
            body.append("raise SystemExit(encode_child.child_main(['encode_child', sys.argv[1]]))")
            path = TMP / f"{name}.py"
            path.write_text("\n".join(body) + "\n", encoding="utf-8")
            return path

        def cross(script: Path):
            return encode_child.run_child({"family": "ltx25_distilled", "prompt": "a red ball", "negative": ""}, python=sys.executable, cwd=ROOT, env=dict(os.environ),
                                          request_path=TMP / "cross_req.json", result_path=TMP / "cross" / "result.json", log_path=TMP / f"{script.stem}.log",
                                          timeout_s=120.0, popen=launcher(script), sleep=time.sleep)

        try:
            crossed = cross(real_child("real_child", False))
            sent = np.random.default_rng(11).standard_normal((40, 3840, 49)).astype("<f4")
            u_ok = (np.array_equal(crossed["text_hidden_states"], sent) and crossed["text_hidden_states"].dtype == np.dtype("<f4")
                    and crossed["spill"]["samples"] >= 1 and crossed["prompt"] == "a red ball" and "arrays" not in crossed)
            u_detail = f"{crossed['text_hidden_states'].shape} {crossed['text_hidden_states'].nbytes / 1e6:.0f} MB, spill {crossed['spill']}"
        except encode_child.EncodeChildFailed as exc:
            u_ok, u_detail = False, str(exc)[:160]
        check("U. a real child process, the real child_main and the real run_child: about 30 MB of float32 states cross the boundary intact, with the spill samples",
              u_ok, u_detail)
        v_name = "V. (seeded) the same real child with the old payload (the arrays left in the JSON) fails by name, so U can red"
        try:
            cross(real_child("real_child_old", True))
            check(v_name, False, "no exception")
        except encode_child.EncodeChildFailed as exc:
            check(v_name, "not JSON serializable" in str(exc), str(exc)[:130])
    finally:
        for name, (module, attribute) in saved.items():
            if module is None:
                sys.modules.pop(f"app.engine.{name}", None)
            else:
                sys.modules[f"app.engine.{name}"] = module
            if attribute is None:
                if hasattr(engine_pkg, name):
                    delattr(engine_pkg, name)
            else:
                setattr(engine_pkg, name, attribute)

    # L. Z-362: a non-zero exit is classified by the child's OWN last line
    raising = fake("raising", "print('loading encoder', flush=True)\n"
                  "raise RuntimeError('the encoder could not be built: no weights at the path')\n")
    try:
        run(raising)
        check("L. a child that raises ends the job", False, "no exception")
    except encode_child.EncodeChildFailed as exc:
        message = str(exc)
        check("L. the sentence carries the child's own exception line, not just a log tail",
              "RuntimeError" in message and "could not be built" in message and "exited 1" in message,
              message[:170])

    quiet = fake("quiet", "print('working', flush=True)\nsys.exit(4)\n")
    try:
        run(quiet)
    except encode_child.EncodeChildFailed as exc:
        check("L2. a bare exit with no exception line still names the code and the tail",
              "exited 4" in str(exc) and "log:" in str(exc), str(exc)[:150])

    # M. the classifier itself, without a process
    log = TMP / "classify.log"
    log.write_text("line one\nValueError: the staged directory is gone\n", encoding="utf-8")
    check("M. an exception line is promoted to the front of the sentence",
          "ValueError: the staged directory is gone" in encode_child.child_failure_sentence(2, log))
    log.write_text("just a print\n", encoding="utf-8")
    check("M2. a non-exception last line is not promoted, and the tail still rides along",
          "log:" in encode_child.child_failure_sentence(2, log))
    long_log = TMP / "long.log"
    long_log.write_text("E" * 900 + ": x\n", encoding="utf-8")
    check("M3. an absurdly long last line is not promoted into the sentence",
          "log:" in encode_child.child_failure_sentence(2, long_log))

    # N. Z-363: the fold judges by the JUDGED figure, keeps the raw beside it, and the guard sees it
    folded2 = encode_child.fold_into_vram(
        {"vram_shared_mb": 0.0},
        {"peak_shared_process_mb": 900.0, "peak_judged_mb": 120.0, "samples": 4,
         "source": "text-encode child"})
    check("N. the judged peak goes into the judged key, and the raw stays beside it",
          folded2["vram_shared_mb"] == 120.0 and folded2["child_spill_mb"] == 900.0
          and folded2["child_spill_judged_mb"] == 120.0, str(folded2)[:170])
    legacy = encode_child.fold_into_vram({"vram_shared_mb": 0.0},
                                         {"peak_shared_process_mb": 900.0, "samples": 2})
    check("N2. a spill block with no judged figure falls back to the raw one (over-report, never hide)",
          legacy["vram_shared_mb"] == 900.0, str(legacy)[:150])
    check("N3. the guard's reader gets the judged figure, with the same fallback",
          encode_child.judged_peak_of({"peak_judged_mb": 120.0, "peak_shared_process_mb": 900.0}) == 120.0
          and encode_child.judged_peak_of({"peak_shared_process_mb": 900.0}) == 900.0
          and encode_child.judged_peak_of(None) == 0.0)

    # P. the profile the user chose in Settings reaches the child: the choice is process-local to the
    # worker (config._USER_MEMORY_PROFILE), a child is a fresh interpreter, so the request has to carry it
    import inspect
    import shutil
    from app import config as _config
    from app.engine import engine_bridge as _bridge

    saved_profile = (_config._USER_MEMORY_PROFILE, _config.MEMORY_PROFILE)
    real_run_child = encode_child.run_child
    seen: dict = {}

    def _record_run_child(request, **kwargs):
        seen["request"] = dict(request)
        seen["dir"] = Path(kwargs["result_path"]).parent
        return {"arrays": {}, "spill": {}}

    def _request_for(chosen):
        _config.set_memory_profile(chosen)
        encode_child.run_child = _record_run_child
        try:
            _bridge._encode_text_via_child("ltx25_distilled", "a prompt", "")
        finally:
            encode_child.run_child = real_run_child
            staging_dir = seen.pop("dir", None)                    # the parent's own staging dir (it never removes it)
            if staging_dir is not None:
                shutil.rmtree(staging_dir, ignore_errors=True)
        return seen["request"]

    try:
        check("P. the parent's request carries the profile the user chose",
              _request_for(2).get("memory_profile") == 2 and _request_for(1).get("memory_profile") == 1,
              str(seen.get("request"))[:140])
        check("P2. while the split default decides the request says null, so nothing changes",
              "memory_profile" in _request_for(None) and _request_for(None)["memory_profile"] is None)

        _config.set_memory_profile(None)
        check("P3. a null, a zero and a missing key apply nothing",
              encode_child.apply_request_profile({"memory_profile": None}) is None
              and encode_child.apply_request_profile({"memory_profile": 0}) is None
              and encode_child.apply_request_profile({}) is None
              and _config.memory_profile_override() is None and _config.set_profile_for_kind("video") == 4
              and _config.set_profile_for_kind("image") == 1)
        applied = encode_child.apply_request_profile({"memory_profile": 2})
        check("P4. a chosen profile is applied in the child and wins over the video default",
              applied == 2 and _config.memory_profile_override() == 2 and _config.set_profile_for_kind("video") == 2,
              f"applied {applied}, video kind now {_config.set_profile_for_kind('video')}")
        try:
            encode_child.apply_request_profile({"memory_profile": 3})
            refused = False
        except ValueError:
            refused = True
        check("P5. a profile the memory manager does not have is refused by name, not applied", refused)
        source_text = inspect.getsource(encode_child.child_main)
        check("P6. the child applies it before it builds the encoder",
              "apply_request_profile(request)" in source_text
              and source_text.index("apply_request_profile(request)") < source_text.index("_encode_text_only"))
    finally:
        _config._USER_MEMORY_PROFILE, _config.MEMORY_PROFILE = saved_profile
        encode_child.run_child = real_run_child

    # F. stop_child actually ends a live process
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    encode_child.stop_child(sleeper)
    check("F. stop_child ends a live child and reaps it", sleeper.poll() is not None,
          f"returncode {sleeper.returncode}")

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z343_encode_child.json"
    receipt.write_text(json.dumps({"task": "Z-343 the cold text encode child contract",
                                   "agent": "ZCode-1: Agent-Bridge",
                                   "verdict": "PASS" if not failed else "FAIL",
                                   "checks": len(results), "failed": len(failed), "results": results},
                                  indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
