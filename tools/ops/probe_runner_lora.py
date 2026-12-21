"""QA probe for the generation runner's --lora (Z-207): a LoRA run is judged on what the engine says it attached, not on what was asked.

CPU only: no gateway, no GPU, no model, no real queue. The runner (tools/ops/run_generation_test.py) takes ``--lora ID[:WEIGHT]``
(up to 3) and sends the studio's ``loras`` list. Each link is held to its own claim; the end-to-end links run the runner's real
``main()`` against a fake gateway that answers like the real one (the same harness idea as probe_cpu_load.py group F).

  P  parse_lora(): every valid spelling and the gateway's exact weight bounds; every malformed one refused by name (a path, a
     traversal, a colon, no name, no weight, not a number, nan, inf, out of range, a control character); the limits are the engine's
     (engine_bridge) and the gateway's own LoraRef accepts exactly the weights the runner does; the CLI refuses a bad weight and a
     fourth adapter with exit 2 before anything is sent, and takes three
  C  lora_checks() on every shape a finished job can report: native applied; the conformance core's "echoed, none applied"; a
     legacy run that reports nothing (with the family's note); legacy reported; wrong strength / order / extra / missing adapter;
     strength 0; contradictory or missing merge counts; hostile shapes that must fail a row and never crash the runner;
     rejection_receipt() on the gateway's three refusal shapes
  E  the runner end to end: with --lora the request carries [{id, weight}] in order, the receipt names the stack in its tag and holds
     the four lora rows, the verdict reads them (the same run passes with a true report and fails with an echo that applied nothing),
     the console says what became of each adapter, and a 422 leaves a receipt with the gateway's reason; without --lora nothing
     about the request, the tag or the rows changes
  B  the CPU line of the console names the busiest process where the stamp keeps it (processes.windows.<label>.top; it used to
     read a key the stamp does not have, so it never printed one)

Exit: 0 pass; 1 fail. Receipt: outputs/receipts/<stamp>_runner_lora_probe.json
Options: --no-receipt   --groups PCEB (default all; E drives the runner five times, about 25 s; B brings E with it)
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

import cpu_load as C  # noqa: E402
import run_generation_test as R  # noqa: E402

RUNNER = HERE / "run_generation_test.py"
SCRATCH = ROOT / "Temp" / "qa_scratch"
RESULTS: list[dict] = []
NOTES: list[dict] = []

REQ = [{"id": "style.safetensors", "weight": 0.8}, {"id": "detail.safetensors", "weight": -0.5}]
ROWS = ("features.loras_applied", "adapters[] has an entry", "every adapter of non-zero weight", "an applied adapter reports its merge")


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def note(name: str, detail: str) -> None:
    NOTES.append({"note": name, "detail": detail})
    print(f"[NOTE] {name} - {detail}", flush=True)


def holds(fn) -> tuple[bool, str]:
    try:
        return bool(fn()), ""
    except Exception as exc:                                   # noqa: BLE001 - a raise is a failed check, not an aborted probe
        return False, f"{type(exc).__name__}: {exc}"


def tree_state() -> dict:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "tools/ops"], cwd=ROOT, capture_output=True, text=True,
                               timeout=30).stdout.splitlines()
        return {"rev": rev, "dirty": [line.strip() for line in dirty]}
    except Exception as exc:                                   # noqa: BLE001
        return {"rev": "unknown", "dirty": [], "error": f"{type(exc).__name__}"}


# ------------------------------------------------------------------------------------------------ P: parse_lora
def parsed(text):
    try:
        return R.parse_lora(text), None
    except argparse.ArgumentTypeError as exc:
        return None, str(exc)
    except Exception as exc:                                   # noqa: BLE001 - anything but the argparse error is a bug the check names
        return None, f"UNEXPECTED {type(exc).__name__}: {exc}"


def group_p() -> None:
    good = [("style.safetensors", "style.safetensors", 1.0), ("style.safetensors:0.8", "style.safetensors", 0.8),
            ("style.safetensors:-1", "style.safetensors", -1.0), ("style.safetensors:2", "style.safetensors", 2.0),
            ("style.safetensors:0", "style.safetensors", 0.0), ("style.safetensors:.5", "style.safetensors", 0.5),
            ("style.safetensors:1e0", "style.safetensors", 1.0), ("  style.safetensors : 0.25 ", "style.safetensors", 0.25),
            ("my style v2.safetensors:1.5", "my style v2.safetensors", 1.5), ("a..b.safetensors:1", "a..b.safetensors", 1.0),
            ("style", "style", 1.0)]
    wrong = []
    for text, want_id, want_w in good:
        got, err = parsed(text)
        if not (got == {"id": want_id, "weight": want_w} and isinstance(got["id"], str) and isinstance(got["weight"], float)):
            wrong.append(f"{text!r} -> {got} ({err})")
    check("P1 every valid spelling gives {id: str, weight: float}: a bare name weighs 1.0, the bounds -1 and 2 and 0 are in, whitespace and "
          "dots inside a name are fine", not wrong, "; ".join(wrong)[:300] or f"{len(good)} spellings")

    bad = [("", "no adapter"), ("   ", "no adapter"), (":0.5", "no adapter"),
           ("style.safetensors:", "not a number"), ("style.safetensors:abc", "not a number"), ("style.safetensors:0,8", "not a number"),
           ("style.safetensors:nan", "outside"), ("style.safetensors:inf", "outside"), ("style.safetensors:-inf", "outside"),
           ("style.safetensors:2.0001", "outside"), ("style.safetensors:-1.0001", "outside"), ("style.safetensors:3", "outside"),
           ("style.safetensors:-2", "outside"), ("style.safetensors:1e9", "outside"),
           ("../style.safetensors", "plain file name"), ("sub/style.safetensors", "plain file name"),
           ("sub\\style.safetensors", "plain file name"), ("C:\\loras\\style.safetensors", "plain file name"),
           ("/abs/style.safetensors:1", "plain file name"), ("..", "plain file name"), (".:1", "plain file name"),
           ("a:b:1", "plain file name"), ("style\x00.safetensors", "plain file name"), ("style\n.safetensors:1", "plain file name")]
    wrong = []
    for text, keyword in bad:
        got, err = parsed(text)
        if got is not None or err is None or err.startswith("UNEXPECTED") or keyword not in err or repr(text) not in err:
            wrong.append(f"{text!r}: got {got}, said {err!r}")
    check("P2 every malformed spelling is refused with argparse's own error, naming the text and the problem (no name, not a number, "
          "outside the range, not a plain file name)", not wrong, "; ".join(wrong)[:360] or f"{len(bad)} spellings")

    sys.path.insert(0, str(ROOT / "backend"))
    try:
        from app.engine import engine_bridge as eb
        from app.main import LoraRef
        from pydantic import ValidationError
    except Exception as exc:                                   # noqa: BLE001
        check("P3 the runner's limits are the engine's, and the gateway's LoraRef accepts exactly the weights the runner does", False,
              f"the gateway modules did not import: {type(exc).__name__}: {exc}")
    else:
        same_limits = R.LORA_MAX == eb.MAX_LORAS and tuple(R.LORA_WEIGHT_RANGE) == tuple(eb.LORA_STRENGTH_RANGE)
        grid = [-1.0, math.nextafter(-1.0, -2.0), math.nextafter(-1.0, 0.0), -0.5, 0.0, 1.0, math.nextafter(2.0, 0.0), 2.0,
                math.nextafter(2.0, 3.0), 3.0, -5.0, float("nan"), float("inf"), float("-inf")]
        differ = []
        for w in grid:
            try:
                LoraRef(id="x.safetensors", weight=w)
                gateway = True
            except ValidationError:
                gateway = False
            runner = parsed(f"x.safetensors:{w!r}")[0] is not None
            if gateway != runner:
                differ.append(f"weight {w!r}: gateway {'accepts' if gateway else 'refuses'}, runner {'accepts' if runner else 'refuses'}")
        check("P3 the runner's limits are the engine's (MAX_LORAS, LORA_STRENGTH_RANGE), and the gateway's own LoraRef accepts exactly the "
              "weights the runner does (both bounds, the next float beyond each, nan, inf)", same_limits and not differ,
              "; ".join(differ)[:300] or f"max {R.LORA_MAX}, range {R.LORA_WEIGHT_RANGE}, {len(grid)} weights agree")
    finally:
        sys.path.remove(str(ROOT / "backend"))

    def cli(*extra):
        proc = subprocess.run([sys.executable, str(RUNNER), "--model", "m", "--base", "http://127.0.0.1:9", "--wait-ready", "1", *extra],
                              capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
        return proc.returncode, proc.stderr + proc.stdout

    rc, text = cli("--lora", "style.safetensors:9")
    check("P4 the CLI refuses a weight outside the range with exit 2, naming --lora and the weight, before any gateway is asked",
          rc == 2 and "--lora" in text and "outside" in text and "not ready" not in text, f"rc {rc}: {text.strip().splitlines()[-1][:150] if text.strip() else ''}")
    rc, text = cli("--lora", "a", "--lora", "b", "--lora", "c", "--lora", "d")
    check("P5 the CLI refuses a fourth adapter with exit 2 and the gateway's limit in the message, before any gateway is asked",
          rc == 2 and "at most 3" in text and "not ready" not in text, f"rc {rc}: {text.strip().splitlines()[-1][:150] if text.strip() else ''}")
    rc, text = cli("--lora", "a", "--lora", "b:0.5", "--lora", "c:-1")
    check("P6 the CLI takes three adapters: it gets as far as asking the (absent) gateway and says so, exit 3",
          rc == 3 and "not ready" in text, f"rc {rc}: {text.strip().splitlines()[-1][:150] if text.strip() else ''}")


# ------------------------------------------------------------------------------------------------ C: lora_checks
def entry(name, strength, applied=True, modules=336, merged=None, skipped=0, **over):
    merged = modules if merged is None else merged
    row = {"name": name, "strength": strength, "path": f"S:/ckpts/loras/{name}", "rank": 16, "alpha": 16.0, "applied": applied,
           "modules": modules, "applied_modules": merged if applied else 0, "skipped_modules": skipped, "rank_min": 16, "rank_max": 16}
    row.update(over)
    return row


def native(entries, applied=None, notes=None, **extra):
    if applied is None:
        applied = [{"name": e["name"], "strength": e["strength"]} for e in entries if e.get("applied")]
    return {"execution_mode": "native", "adapters": entries, "features": {"loras_applied": applied, "notes": notes or []}, **extra}


def legacy(applied, notes=None):
    return {"execution_mode": "legacy", "features": {"loras_applied": applied, "notes": notes or []}}


def verdicts(requested, result):
    found = {}
    for name, ok, detail in R.lora_checks(requested, result):
        for key in ROWS:
            if name.startswith(key):
                found[key] = (ok, detail)
    return found


def group_c() -> None:
    good = native([entry("style.safetensors", 0.8), entry("detail.safetensors", -0.5)])
    rows = R.lora_checks(REQ, good)
    check("C1 a native run that attached both adapters passes all four rows", len(rows) == 4 and all(ok for _n, ok, _d in rows),
          "; ".join(f"{n[:30]}={ok}" for n, ok, _d in rows))

    echo = native([{"name": "style.safetensors", "strength": 0.8, "path": "", "rank": 0, "alpha": 0.0, "applied": False},
                   {"name": "detail.safetensors", "strength": -0.5, "path": "", "rank": 0, "alpha": 0.0, "applied": False}],
                  notes=["2 adapter descriptors received and not applied: the conformance workload has no weights to merge them into"])
    v = verdicts(REQ, echo)
    check("C2 the conformance core's answer (echoed, none applied) fails: the loras_applied row quotes the engine's note, the applied row "
          "names both adapters, while the echo row (it did answer) holds",
          not v["features.loras_applied"][0] and "not applied" in v["features.loras_applied"][1]
          and v["adapters[] has an entry"][0] and not v["every adapter of non-zero weight"][0]
          and "style.safetensors" in v["every adapter of non-zero weight"][1] and "detail.safetensors" in v["every adapter of non-zero weight"][1],
          json.dumps({k[:24]: ok for k, (ok, _d) in v.items()}))

    silent = legacy([], ["the LoRA adapters were not attached by this family's profile; the base checkpoint rendered the job"])
    rows = R.lora_checks(REQ, silent)
    check("C3 a legacy run that reports nothing attached fails its one row, quoting the family's note (there is no adapters[] to judge)",
          len(rows) == 1 and not rows[0][1] and "not attached by this family's profile" in rows[0][2], str(rows)[:240])
    rows = R.lora_checks(REQ, legacy([{"name": "style.safetensors", "strength": 0.8}, {"name": "detail.safetensors", "strength": -0.5}]))
    check("C4 a legacy run that reports both adapters attached passes its one row", len(rows) == 1 and rows[0][1], str(rows)[:200])

    def one(applied, notes=None):
        return verdicts(REQ, legacy(applied, notes))["features.loras_applied"][0]
    a, b = {"name": "style.safetensors", "strength": 0.8}, {"name": "detail.safetensors", "strength": -0.5}
    check("C5 strengths are compared as numbers with a 1e-6 tolerance: 0.8 + 1e-9 passes; 0.81 and 0.5 fail",
          one([{**a, "strength": 0.8 + 1e-9}, b]) and not one([{**a, "strength": 0.81}, b]) and not one([{**a, "strength": 0.5}, b])
          and not one([{**a, "strength": "0.8x"}, b]) and not one([{**a, "strength": None}, b]), "")
    check("C6 order is part of the claim: swapped in loras_applied fails; swapped in adapters[] fails the echo row",
          not one([b, a]) and not verdicts(REQ, native([entry("detail.safetensors", -0.5), entry("style.safetensors", 0.8)]))["adapters[] has an entry"][0],
          "")
    check("C7 an extra adapter and a missing one both fail, in loras_applied and in adapters[]",
          not one([a, b, {"name": "extra.safetensors", "strength": 1.0}]) and not one([a])
          and not verdicts(REQ, native([entry("style.safetensors", 0.8)]))["adapters[] has an entry"][0]
          and not verdicts(REQ, native([entry("style.safetensors", 0.8), entry("detail.safetensors", -0.5), entry("x.safetensors", 1.0)]))["adapters[] has an entry"][0],
          "")
    check("C8 names are compared exactly: case and a missing extension are different adapters",
          not one([{**a, "name": "Style.safetensors"}, b]) and not one([{**a, "name": "style"}, b]), "")

    zero = [{"id": "style.safetensors", "weight": 0.8}, {"id": "off.safetensors", "weight": 0.0}]
    ok_zero = native([entry("style.safetensors", 0.8), entry("off.safetensors", 0.0, applied=False, modules=336, note="strength 0: opened and checked, and contributes nothing")])
    check("C9 an adapter of weight 0 is opened and contributes nothing: expected absent from loras_applied and not applied, all four rows hold",
          all(ok for _k, (ok, _d) in verdicts(zero, ok_zero).items()) and len(verdicts(zero, ok_zero)) == 4, "")
    claims = native([entry("style.safetensors", 0.8), entry("off.safetensors", 0.0, applied=True)])
    claims_listed = native([entry("style.safetensors", 0.8), entry("off.safetensors", 0.0, applied=False)],
                           applied=[{"name": "style.safetensors", "strength": 0.8}, {"name": "off.safetensors", "strength": 0.0}])
    check("C10 an engine that claims a weight-0 adapter applied (in adapters[]), or lists it in loras_applied, fails",
          not verdicts(zero, claims)["every adapter of non-zero weight"][0] and not verdicts(zero, claims_listed)["features.loras_applied"][0], "")

    def merge(**over):
        return verdicts(REQ, native([entry("style.safetensors", 0.8, **over), entry("detail.safetensors", -0.5)]))["an applied adapter reports its merge"]
    bad_counts = {"merged zero": merge(applied_modules=0), "merged above modules": merge(applied_modules=400),
                  "skipped past the total": merge(applied_modules=300, skipped_modules=100), "counts absent": merge(modules=None, applied_modules=None),
                  "string counts": merge(modules="336", applied_modules="336"), "bool counts": merge(modules=True, applied_modules=True),
                  "negative skipped": merge(skipped_modules=-1)}
    leaked = [k for k, (ok, _d) in bad_counts.items() if ok]
    check("C11 an applied adapter's merge counts must make sense: merged zero, merged above the modules it holds, skipped past the total, "
          "absent, strings, booleans and a negative all fail", not leaked, f"passed anyway: {leaked}")
    check("C12 a merge that skipped some modules on purpose (the text path) still holds while applied + skipped fit in the modules",
          merge(applied_modules=300, skipped_modules=36)[0], "")

    hostile = {"None": None, "{}": {}, "features None": {"features": None}, "loras_applied None": {"features": {"loras_applied": None}},
               "loras_applied str": {"features": {"loras_applied": "x"}}, "loras_applied ints": {"features": {"loras_applied": [1, 2]}},
               "notes str": {"features": {"loras_applied": [], "notes": "LoRA"}}, "adapters str": {"adapters": "x"},
               "adapters ints": {"adapters": [1]}, "adapters empty": {"adapters": []}, "names None": {"adapters": [{"name": None}], "features": {}},
               "strength nested": {"adapters": [{"name": "style.safetensors", "strength": {"a": 1}, "applied": True}], "features": {}}}
    died, passed = [], []
    for label, result in hostile.items():
        try:
            rows = R.lora_checks(REQ, result)
        except Exception as exc:                               # noqa: BLE001
            died.append(f"{label}: {type(exc).__name__}: {exc}")
            continue
        if not rows or all(ok for _n, ok, _d in rows):
            passed.append(label)
    check("C13 hostile shapes (no result, no features, wrong types, an empty adapters list) fail at least one row and never raise",
          not died and not passed, f"raised {died}; passed anyway {passed}"[:300])

    lines = R.lora_summary_lines(REQ, good)
    check("C14 the console summary names each adapter with its strength and, on the native route, the merge it reports",
          lines == ["  LoRA style.safetensors @ 0.8: attached (336 of 336 modules merged, 0 skipped, rank 16-16)",
                    "  LoRA detail.safetensors @ -0.5: attached (336 of 336 modules merged, 0 skipped, rank 16-16)"], str(lines)[:300])
    lines = R.lora_summary_lines(REQ, silent)
    check("C15 and says NOT reported attached where the engine did not say so, without crashing on a result with no adapters[]",
          all("NOT reported attached" in ln for ln in lines) and len(lines) == 2
          and R.lora_summary_lines(REQ, None) == [f"  LoRA {r['id']} @ {r['weight']:g}: NOT reported attached" for r in REQ], str(lines)[:200])

    shapes = {"detail string": (json.dumps({"detail": "loras: style.safetensors: no such adapter in loras/"}).encode(), "loras: style.safetensors: no such adapter in loras/"),
              "detail list": (json.dumps({"detail": [{"loc": ["body", "loras", 0, "weight"], "msg": "less than or equal to 2"}]}).encode(), "less than or equal to 2"),
              "plain text": (b"Unprocessable Entity", "Unprocessable Entity"), "empty": (b"", "")}
    failed = []
    for label, (body, expect) in shapes.items():
        rec = R.rejection_receipt("http://x", {"gpu": "G"}, {"loras": REQ}, 422, body, {"schema": "zethus.cpu_load/1"})
        if not (rec["outcome"] == "dispatch_rejected" and rec["verdict"] == "FAIL" and rec["http"]["status"] == 422 and expect in str(rec["http"]["reason"])
                and rec["request"] == {"loras": REQ} and rec["job_id"] is None and rec["checks"][0]["ok"] is False
                and rec["receipt"] == "zethus.generation-proof/v1" and rec["conditions"]["cpu_load"]["schema"] == "zethus.cpu_load/1"
                and str(422) in rec["error"]):
            failed.append(f"{label}: {json.dumps(rec)[:160]}")
    check("C16 the refusal receipt says outcome dispatch_rejected, verdict FAIL, the status and the gateway's reason (a string detail, FastAPI's "
          "list detail, plain text, an empty body), the request as sent and the CPU stamp", not failed, "; ".join(failed)[:300])


# ------------------------------------------------------------------------------------------------ E / B: the runner against a fake gateway
def make_png(path: Path) -> Path:
    import numpy as np
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(7).integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(path)
    return path


def drive(extra_args: list[str], make_result=None, post=(200, b""), model="fake-lora", baseline=0.0, burner=False) -> dict:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="lora_probe_", dir=str(SCRATCH)))
    # a still belongs under outputs/images: the runner holds it there (Z-845), so the fixture follows
    png = make_png(work / "outputs" / "images" / "lora_probe.png")
    job_id = "job-lora-probe-1"
    result = make_result(png) if make_result else {}
    state = {"events": None, "payload": None}
    timers = []

    def step(n):
        return {"event": "step_progress", "status": "denoising", "phase": "base", "step": n, "total_steps": 2, "step_time_s": 0.3,
                "vram_dedicated_mb": 4000.0, "vram_shared_mb": 0.0}
    script = [(0.1, {"event": "job_started", "dispatch_ms": 5.0}), (0.4, step(1)), (0.7, step(2)),
              (1.0, {"event": "job_completed", "wall_s": 0.9, "result": result}), (1.1, {"event": "job_released"})]

    def fake_get_json(url, timeout=15.0):
        if url.endswith("/api/v1/system/health"):
            return {"status": "ok", "gpu": "Fake GPU", "torch": "0", "rocm_hip": "0", "active_job_id": None,
                    "limits": {"vram_dedicated_cap_mb": 14000, "vram_shared_limit_mb": 0.0}}
        return {"status": "running"}

    def fake_http(method, url, payload=None, headers=None, **kw):
        if method == "POST" and url.endswith("/api/v1/generate"):
            state["payload"] = json.loads(json.dumps(payload))
            if post[0] != 200:
                return post[0], {}, post[1]
            for delay, evt in script:
                timer = threading.Timer(delay, lambda e=evt: state["events"].append({**e, "job_id": job_id, "_t": time.time()}))
                timer.daemon = True
                timer.start()
                timers.append(timer)
            return 200, {}, json.dumps({"job_id": job_id}).encode()
        if method == "GET" and url.endswith("/outputs/images/" + png.name):
            data = png.read_bytes()
            if (headers or {}).get("Range"):
                n = min(1024, len(data))
                return 206, {"content-range": f"bytes 0-{n - 1}/{len(data)}"}, data[:n]
            return 200, {"accept-ranges": "bytes", "content-type": "image/png"}, b""
        return 404, {}, b"{}"

    async def fake_collect(ws_url, events, ready, stop):
        import asyncio
        state["events"] = events
        ready.set()
        while not stop.is_set():
            await asyncio.sleep(0.05)

    saved = {k: getattr(R, k) for k in ("get_json", "http", "collect", "adapter_counters", "core_counters", "OUTPUTS", "CPU_BASELINE_S")}
    real_sampler = C.CpuLoadSampler
    R.get_json, R.http, R.collect = fake_get_json, fake_http, fake_collect
    R.adapter_counters = lambda: {"dedicated_mb": 100.0, "shared_mb": 0.0}
    R.core_counters = lambda: {}
    R.OUTPUTS = work / "outputs"
    R.CPU_BASELINE_S = baseline
    C.CpuLoadSampler = lambda: real_sampler(interval_s=0.25)
    argv = sys.argv
    sys.argv = ["run_generation_test.py", "--model", model, "--steps", "2", "--frames", "1", "--resolution", "64x48",
                "--wait-ready", "10", "--timeout", "30", *extra_args]
    out = io.StringIO()
    rc, raised = None, None
    spinner = subprocess.Popen([sys.executable, "-c", "while True: pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) if burner else None
    try:
        with contextlib.redirect_stdout(out):
            rc = R.main()
    except BaseException as exc:                               # noqa: BLE001 - reported as a failed check, not an aborted probe
        raised = f"{type(exc).__name__}: {exc}"
    finally:
        sys.argv = argv
        C.CpuLoadSampler = real_sampler
        for k, v in saved.items():
            setattr(R, k, v)
        for timer in timers:
            timer.cancel()
        if spinner is not None:
            spinner.kill()
    receipts = {}
    folder = work / "outputs" / "receipts"
    for f in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        receipts[f.name] = json.loads(f.read_text(encoding="utf-8"))
    shutil.rmtree(work, ignore_errors=True)
    return {"rc": rc, "raised": raised, "stdout": out.getvalue(), "payload": state["payload"], "receipts": receipts}


def lora_rows(receipt):
    return {key: c for c in (receipt or {}).get("checks", []) for key in ROWS if c["name"].startswith(key)}


def failing(receipt):
    return {c["name"] for c in (receipt or {}).get("checks", []) if not c["ok"]}


def only(drove):
    return next(iter(drove["receipts"].items()), (None, None))


def group_e(opts) -> dict:
    def native_result(png, entries=None, applied=None, notes=None):
        entries = entries if entries is not None else [entry("style.safetensors", 0.8), entry("detail.safetensors", -0.5)]
        base = {"family": "ltx25_distilled", "seed": 1, "steps": 2, "frames": 1, "width": 64, "height": 48, "codec": "png", "duration_s": 0.0,
                "load_s": 0.1, "output_file": str(png), "video_url": f"/outputs/images/{png.name}", "image_url": f"/outputs/images/{png.name}",
                "file_size_bytes": png.stat().st_size, "kernels": {}}
        return {**base, **native(entries, applied, notes)}

    have_psutil = True
    try:
        import psutil  # noqa: F401
    except ImportError:
        have_psutil = False

    stacked = ["--lora", "style.safetensors:0.8", "--lora", "detail.safetensors:-0.5"]
    a = drive(stacked, native_result, model="fake-lora-a", baseline=2.3, burner=have_psutil)
    name_a, rec_a = only(a)
    check("E0 the fixture is sound: the stacked run with a true engine report completes and its receipt PASSES every check (so a red below is "
          "the lora rows' doing, nothing else)", a["raised"] is None and a["rc"] == 0 and rec_a is not None and rec_a.get("verdict") == "PASS",
          a["raised"] or f"rc {a['rc']}, verdict {(rec_a or {}).get('verdict')}, failing {sorted(failing(rec_a))[:3]}")
    rows_a = lora_rows(rec_a)
    check("E1 the receipt holds the four lora rows and all four pass", len(rows_a) == 4 and all(c["ok"] for c in rows_a.values()),
          json.dumps({k[:24]: c["ok"] for k, c in rows_a.items()}))
    check("E2 the request carries loras as [{id, weight}] in the order given, floats, and the receipt shows the same list",
          (a["payload"] or {}).get("loras") == REQ and all(isinstance(e["weight"], float) for e in (a["payload"] or {}).get("loras", []))
          and ((rec_a or {}).get("request") or {}).get("loras") == REQ, json.dumps((a["payload"] or {}).get("loras")))
    check("E3 the default receipt tag counts the stack (the file name ends _lora2_pass.json), so a stacked run never overwrites the plain one",
          bool(name_a) and name_a.endswith("_lora2_pass.json"), str(name_a))
    lines = [ln for ln in a["stdout"].splitlines() if ln.startswith("  LoRA ")]
    check("E4 the console says what became of each adapter (name, strength, attached, the merge it reports)",
          lines == ["  LoRA style.safetensors @ 0.8: attached (336 of 336 modules merged, 0 skipped, rank 16-16)",
                    "  LoRA detail.safetensors @ -0.5: attached (336 of 336 modules merged, 0 skipped, rank 16-16)"], str(lines)[:300])

    b = drive(stacked, lambda png: native_result(png, entries=[
        {"name": "style.safetensors", "strength": 0.8, "path": "", "rank": 0, "alpha": 0.0, "applied": False},
        {"name": "detail.safetensors", "strength": -0.5, "path": "", "rank": 0, "alpha": 0.0, "applied": False}], applied=[],
        notes=["2 adapter descriptors received and not applied: the conformance workload has no weights to merge them into"]), model="fake-lora-b")
    _name_b, rec_b = only(b)
    rows_b = lora_rows(rec_b)
    broke = {k for k, c in rows_b.items() if not c["ok"]}
    check("E5 the same run fails when the engine echoes the adapters and applied none: exit 1, verdict FAIL, and the only checks that fail are "
          "the lora rows (the loras_applied row and the applied row), the first quoting the engine's note",
          b["raised"] is None and b["rc"] == 1 and (rec_b or {}).get("verdict") == "FAIL"
          and failing(rec_b) == {rows_b[k]["name"] for k in broke} and broke == {ROWS[0], ROWS[2]}
          and "not applied" in rows_b[ROWS[0]]["detail"], f"rc {b['rc']}, failing {sorted(n[:30] for n in failing(rec_b))}")
    check("E6 and the console says NOT reported attached for both adapters",
          [ln for ln in b["stdout"].splitlines() if ln.startswith("  LoRA ")] ==
          [f"  LoRA {r['id']} @ {r['weight']:g}: NOT reported attached" for r in REQ], "")

    c = drive(["--lora", "style.safetensors:0.8"], lambda png: {**native_result(png), "adapters": None, "execution_mode": "legacy",
                                                               "features": {"loras_applied": [], "notes": ["the LoRA adapters were not attached by this family's profile; the base checkpoint rendered the job"]}},
              model="fake-lora-c")
    _name_c, rec_c = only(c)
    rows_c = lora_rows(rec_c)
    check("E7 a legacy run that never reports the adapter attached fails exactly one check, the loras_applied row, quoting the family's note "
          "(this is what every legacy LoRA run reads until the worker publishes what the loader attached)",
          c["rc"] == 1 and len(rows_c) == 1 and failing(rec_c) == {next(iter(rows_c.values()))["name"]}
          and "not attached by this family's profile" in next(iter(rows_c.values()))["detail"], f"rc {c['rc']}, rows {len(rows_c)}, failing {sorted(n[:30] for n in failing(rec_c))}")

    d = drive([], native_result, model="fake-lora-d")
    name_d, rec_d = only(d)
    check("E8 without --lora nothing changes: the payload has no loras key, the receipt's request neither, no lora row, no _lora in the tag, "
          "and the run passes", d["raised"] is None and d["rc"] == 0 and "loras" not in (d["payload"] or {"loras": 1})
          and "loras" not in ((rec_d or {}).get("request") or {"loras": 1}) and not lora_rows(rec_d)
          and bool(name_d) and "_lora" not in name_d and (rec_d or {}).get("verdict") == "PASS" and not any(ln.startswith("  LoRA ") for ln in d["stdout"].splitlines()),
          d["raised"] or f"rc {d['rc']}, receipt {name_d}, payload keys {sorted((d['payload'] or {}).keys())}")

    reason = "loras: style.safetensors: no such adapter in loras/"
    e = drive(["--lora", "style.safetensors:0.8"], None, post=(422, json.dumps({"detail": reason}).encode()), model="fake-lora-e")
    name_e, rec_e = only(e)
    check("E9 a gateway refusal (422) of a stacked request ends the run with exit 3 and leaves a *_lora1_rejected.json receipt: outcome "
          "dispatch_rejected, verdict FAIL, the status and the gateway's reason, the request as sent, a CPU stamp",
          e["raised"] is None and e["rc"] == 3 and bool(name_e) and name_e.endswith("_lora1_rejected.json") and len(e["receipts"]) == 1
          and (rec_e or {}).get("outcome") == "dispatch_rejected" and (rec_e or {}).get("verdict") == "FAIL"
          and ((rec_e or {}).get("http") or {}).get("status") == 422 and ((rec_e or {}).get("http") or {}).get("reason") == reason
          and ((rec_e or {}).get("request") or {}).get("loras") == [{"id": "style.safetensors", "weight": 0.8}]
          and (((rec_e or {}).get("conditions") or {}).get("cpu_load") or {}).get("schema") == "zethus.cpu_load/1"
          and "dispatch rejected: HTTP 422" in e["stdout"] and "[VERDICT: FAIL]" in e["stdout"],
          e["raised"] or f"rc {e['rc']}, receipts {list(e['receipts'])}, stdout tail {e['stdout'].strip().splitlines()[-1:]}")
    return {"a": a, "rec_a": rec_a, "have_psutil": have_psutil}


def group_b(held: dict | None) -> None:
    def top(name, pct):
        return {"pid": 1, "name": name, "cpu_pct": pct}
    both = {"processes": {"windows": {"before_dispatch": {"top": [top("before.exe", 90.0)]}, "during_job": {"top": [top("during.exe", 55.5), top("second.exe", 30.0)]}}}}
    only_before = {"processes": {"windows": {"before_dispatch": {"top": [top("before.exe", 90.0)]}, "during_job": {"top": []}}}}
    old_shape = {"processes": {"top": [top("old.exe", 99.0)]}}
    r_both, r_before = R.busiest_process(both), R.busiest_process(only_before)
    check("B1 busiest_process reads processes.windows.<label>.top: the job's own window first, then the baseline before it",
          r_both is not None and r_both["name"] == "during.exe" and r_both["window"] == "during_job" and r_both["cpu_pct"] == 55.5
          and r_before is not None and r_before["name"] == "before.exe" and r_before["window"] == "before_dispatch",
          f"{r_both} / {r_before}")
    hollow = {"the old, wrong key (processes.top)": old_shape, "None": None, "{}": {}, "processes None": {"processes": None},
              "windows None": {"processes": {"windows": None}}, "empty tops": {"processes": {"windows": {"during_job": {"top": []}, "before_dispatch": {}}}},
              "top row not a dict": {"processes": {"windows": {"during_job": {"top": ["x"]}}}}}
    wrong = []
    for label, stamp in hollow.items():
        got, err = holds(lambda s=stamp: R.busiest_process(s) is None)
        if not got:
            wrong.append(f"{label}: {err or 'returned a row'}")
    check("B2 a stamp with no process rows (including the old, wrong key) gives None, and nothing crashes", not wrong, "; ".join(wrong)[:300])
    if held is None or held["rec_a"] is None:
        check("B3 the console names the busiest process the receipt's own stamp holds", False, "the stacked run did not produce a receipt")
        return
    stamp = ((held["rec_a"].get("conditions") or {}).get("cpu_load")) or {}
    windows = ((stamp.get("processes") or {}).get("windows")) or {}
    expected = next((row for label in ("during_job", "before_dispatch") for row in (windows.get(label) or {}).get("top", [])[:1]), None)
    line = next((ln for ln in held["a"]["stdout"].splitlines() if "CPU load" in ln), "")
    if expected is None:
        if not held["have_psutil"]:
            note("B3 skipped", "psutil is not installed here: the stamp holds no process rows to compare the console against")
        else:
            check("B3 the console names the busiest process the receipt's own stamp holds", False,
                  f"the stamp holds no process row even with a burner running: {json.dumps(stamp.get('processes'))[:200]}")
        return
    check("B3 the console's CPU line names the busiest process the receipt's own stamp holds (worked out here from the stamp, not through the runner)",
          f"busiest process {expected['name']} {expected['cpu_pct']}% of one core" in line, line[-160:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-receipt", action="store_true")
    ap.add_argument("--groups", default="PCEB")
    opts = ap.parse_args()
    groups = opts.groups.upper()
    if "B" in groups and "E" not in groups:
        groups += "E"                                          # B3 reads the stamp of the stacked run that group E drives
    started = time.time()
    held = None
    try:
        if "P" in groups:
            print("--- group P: parse_lora and the CLI")
            group_p()
        if "C" in groups:
            print("\n--- group C: lora_checks and the refusal receipt")
            group_c()
        if "E" in groups or "B" in groups:
            print("\n--- group E: the runner against a fake gateway")
            held = group_e(opts) if "E" in groups else None
        if "B" in groups:
            print("\n--- group B: the busiest-process line")
            group_b(held)
    except BaseException as exc:                               # noqa: BLE001 - a group that dies is a failed check naming where
        check("the probe ran to the end", False, f"{type(exc).__name__}: {exc}")
    failed = [r for r in RESULTS if not r["pass"]]
    print(f"\n{len(RESULTS) - len(failed)} PASS / {len(failed)} FAIL in {time.time() - started:.0f} s")
    for r in failed:
        print(f"  FAILED: {r['check'][:140]}")
    if not opts.no_receipt:
        out = ROOT / "outputs" / "receipts" / f"{datetime.now():%Y%m%d-%H%M%S}_runner_lora_probe.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"receipt": "zethus.runner-lora-probe/1", "task": "Z-207", "created": datetime.now().isoformat(timespec="seconds"),
                                   "tree": tree_state(), "groups": groups, "pass": len(RESULTS) - len(failed), "fail": len(failed),
                                   "results": RESULTS, "notes": NOTES}, indent=2), encoding="utf-8")
        print("receipt:", out)
    print("[VERDICT: GREEN]" if not failed else "[VERDICT: RED]")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
