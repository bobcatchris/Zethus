"""CPU-only probe (Z-661, Cursor): the generation runner's opt-in ``--accept-released-worker``.

Hygiene only. It proves what the runner's readiness wait ACCEPTS and what it does next; it proves nothing about the gateway or the
engine after an Unload click (that is the judged GPU leg G-E, from receipts). No GPU, no model, no real gateway: the wire is stubbed
(in-process for groups R, A, W, H; a small stand-in gateway on a loopback port for group L).

Why the flag exists. The gateway reports ``degraded`` whenever no worker process is alive (``backend/app/main.py``), which is the
designed reading after the Studio's Unload click (Z-649). The runner waited for ``ok`` before it posted a generate, and the generate is
what respawns the worker, so no job could start after a click (the 14:10 stop of G-E's second attempt: exit 3 after 240 s, no POST).
With the flag, the wait also takes ONE other reading: ``degraded`` with no job active and the native core connected.

Run it with any interpreter that has the standard library (the runner imports no torch):  python tools/ops/probe_runner_ready_degraded.py

  R  gateway_ready() truth table on named payloads, the real payload of the 14:10 stop first (the flag off and on, every neighbour
     of the accepted reading refused: an active job, a core that is not connected (missing, null, false, the text "true", the number 1),
     another status, an unknown GPU, a payload that is not a dict), and a differential: with the flag OFF it equals the old inline test
     (status ok and a known GPU) on 588 generated payloads; with the flag ON it equals that test OR the one accepted reading, on the same 588
  A  the flag is default off, adds exactly one key to the parsed arguments of six argv shapes the repo's callers send, takes no value, shows
     in --help; each of the six parses to the same BYTES as a base runner derived from this text with the flag's one statement removed (the
     other callers' argv is untouched); no file under tools/ other than the runner and this probe names it (no existing caller opts in)
  W  the wiring in the source: the wait calls gateway_ready with the flag's value (read with a default, so an arguments object built before
     the flag existed means off), the old inline test is gone from the wait, Rule 1's active-job refusal still follows the wait, the
     `readiness` record is written to the success receipt and the refusal receipt only when the flag was given
  H  the runner's own main() with every wire call stubbed: the flag off refuses the degraded payload after the wait with no POST and no
     receipt; the flag on posts ONCE and leaves a refusal receipt carrying the record; an active job or a core that is not connected is refused by
     the wait itself (not by Rule 1 after it); an ok gateway posts the same bytes with and without the flag; a receipt of a run without the flag has
     no `readiness` key; an arguments object without the attribute runs as off
  L  the real runner as a fresh process against a stand-in gateway that serves the degraded payload and completes the job: with the flag
     the receipt is written, the job completed and the record says `released_worker`; without it the run exits 3 after the wait and writes
     nothing; an ok gateway's receipt has no `readiness` key
  M  mutants: each wrong runner below must fail at least one check of R, A, W, H (M11 of L), or the probe is not testing what it claims
       M1 degraded with an active job accepted      M2 degraded with a core not connected accepted    M3 `connected` taken as truthy
       M4 the accepted reading refused (flag does nothing)  M5 flag on by default      M6 any status but ok accepted with the flag
       M7 unknown GPU accepted      M8 the flag narrows `ok`     M9 the wait ignores the flag      M10 refusal receipt without the record
       M11 success receipt without the record (judged by L)   M12 no refusal receipt under the flag   M13 the record on every run
       M14 `args.accept_released_worker` read without a default

Exit: 0 all green, 1 any failure.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import itertools
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNNER = HERE / "run_generation_test.py"
SCRATCH = ROOT / "Temp" / "z661_probe"
sys.path.insert(0, str(HERE))

import probe_runner_denoise as DEN                                          # noqa: E402 - the stub harness that runs the runner's own main()
from probe_runner_denoise import capture, load_from_source                  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []
QUIET = False        # set while a mutant is judged: its own failures are the expected result, not output

# the health payload of the G-E stop (call GE2-1401-QA, cycle 2, 14:10:52), trimmed to the keys the runner reads
C2_HEALTH = {
    "status": "degraded", "backend_uptime_s": 461.8, "gpu": "AMD Radeon RX 7900 XTX", "rocm_hip": "7.2.0",
    "torch": "2.12.0a0+rocm7.13.0a20260313", "engine_kind": "python_worker",
    "native_core": {"connected": True, "families": ["model.h3_fasth3_omni", "model.h3_fl2va", "model.ltx25_distilled", "model.ltx25_uncensored"],
                    "protocol": "1.3", "snapshot_connected": True},
    "worker_pid": 34096, "active_job_id": None,
    "limits": {"vram_dedicated_cap_mb": 20876, "vram_cap_source": "card", "vram_shared_limit_mb": 0.0, "vram_shared_floor_mb": 256.0,
               "vram_shared_accounting": "pinned", "vram_shared_allowance_mb": 1024.0, "memory_profile": 4, "cancel_latency_budget_ms": 250},
}


def payload(**over) -> dict:
    out = copy.deepcopy(C2_HEALTH)
    for key, value in over.items():
        if value is _MISSING:
            out.pop(key, None)
        else:
            out[key] = value
    return out


_MISSING = object()
OK = payload(status="ok")


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    if not QUIET:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    return bool(ok)


def old_ready(h) -> bool:
    """The test the wait applied before Z-661, verbatim."""
    return h.get("status") == "ok" and h.get("gpu") not in (None, "unknown")


def new_reading(h) -> bool:
    """The one reading the flag adds, restated here from the ruling (msg-488): degraded, no job active, the native core connected."""
    native = h.get("native_core")
    return (h.get("status") == "degraded" and h.get("gpu") not in (None, "unknown") and not h.get("active_job_id")
            and isinstance(native, dict) and native.get("connected") is True)


# ---------------------------------------------------------------------------------------------------------------- R
def group_r(R, tag="") -> list[bool]:
    f = R.gateway_ready
    rows = [
        ("R1 the real payload of the 14:10 stop, flag off: keep waiting (what the runner always did)", C2_HEALTH, False, None),
        ("R2 the same payload, flag on: taken as a released worker", C2_HEALTH, True, "released_worker"),
        ("R3 an ok gateway is `ok` with the flag off", OK, False, "ok"),
        ("R4 an ok gateway is `ok` with the flag on (the flag narrows nothing)", OK, True, "ok"),
        ("R5 degraded with a job active, flag on: keep waiting", payload(active_job_id="zethus_job_1"), True, None),
        ("R6 degraded with a job active, flag off: keep waiting", payload(active_job_id="zethus_job_1"), False, None),
        ("R7 ok with a job active, flag on: still `ok` (Rule 1's own refusal follows, as before)", payload(status="ok", active_job_id="zethus_job_1"), True, "ok"),
    ]
    ok = []
    for name, health, flag, want in rows:
        got = f(copy.deepcopy(health), flag)
        ok.append(check(f"{tag}{name}", got == want, f"got {got!r}, want {want!r}"))
    cores = [("connected false", {"connected": False}), ("native_core missing", _MISSING), ("native_core null", None), ("native_core an empty object", {}),
             ("connected absent", {"protocol": "1.3"}), ("connected the text 'true'", {"connected": "true"}), ("connected the number 1", {"connected": 1}),
             ("native_core a list", [True]), ("native_core the text 'connected'", "connected")]
    wrong = [label for label, value in cores if f(payload(native_core=value), True) is not None]
    ok.append(check(f"{tag}R8 degraded with a core that is not connected (nine shapes), flag on: keep waiting", not wrong, f"accepted: {wrong}" if wrong else f"{len(cores)} shapes"))
    statuses = ["starting", "error", "", None, "OK", "Degraded", "idle", "ready", 1, True]
    wrong = [s for s in statuses if f(payload(status=s), True) is not None]
    ok.append(check(f"{tag}R9 no other status is taken with the flag on (ten values, `ok` and `degraded` are case-exact)", not wrong, f"accepted: {wrong}" if wrong else f"{len(statuses)} values"))
    gpus = [("unknown", "unknown", False), ("null", None, False), ("missing", _MISSING, False), ("empty text", "", True)]      # the third: is the GPU 'known' by the old test
    wrong = [(s, label, flag) for s in ("degraded", "ok") for label, g, known in gpus for flag in (False, True)
             if (f(payload(status=s, gpu=g), flag) is not None) != (known and (s == "ok" or (flag and s == "degraded")))]
    ok.append(check(f"{tag}R10 a gateway whose worker never started (unknown, null or missing GPU) is not ready either way, ok or degraded; the empty text passes as it did before",
                    not wrong, f"disagree: {wrong}" if wrong else "16 cases"))
    wrong = [repr(v) for v in (None, [], "ok", 7, ["status"]) if f(v, True) is not None or f(v, False) is not None]
    ok.append(check(f"{tag}R11 a payload that is not an object is never ready", not wrong, ", ".join(wrong)))
    ok.append(check(f"{tag}R12 the flag defaults to off in the function itself", f(copy.deepcopy(C2_HEALTH)) is None and f(copy.deepcopy(OK)) == "ok"))
    # the differential
    statuses = ["ok", "degraded", "starting", "error", "", None, "OK"]
    gpus = ["AMD Radeon RX 7900 XTX", "unknown", None, _MISSING]
    actives = [None, "", "zethus_job_9"]
    natives = [_MISSING, None, {}, {"connected": False}, {"connected": True}, {"connected": "true"}, {"connected": 1}]
    off_bad, on_bad, n = [], [], 0
    for s, g, a, nat in itertools.product(statuses, gpus, actives, natives):
        h = payload(status=s, gpu=g, active_job_id=a, native_core=nat)
        n += 1
        if (f(copy.deepcopy(h), False) is not None) != old_ready(h):
            off_bad.append((s, g, a, nat))
        if (f(copy.deepcopy(h), True) is not None) != (old_ready(h) or new_reading(h)):
            on_bad.append((s, g, a, nat))
    ok.append(check(f"{tag}R13 differential, flag OFF: ready exactly when the old inline test was ({n} payloads)", not off_bad, f"{len(off_bad)} differ, first {off_bad[:1]}" if off_bad else f"{n} agree"))
    ok.append(check(f"{tag}R14 differential, flag ON: ready exactly when the old test was or the one accepted reading holds ({n} payloads)", not on_bad, f"{len(on_bad)} differ, first {on_bad[:1]}" if on_bad else f"{n} agree"))
    return ok


# ---------------------------------------------------------------------------------------------------------------- A
ARGV_SAMPLES = {
    "G-E cycle": ["--base", "http://127.0.0.1:31100", "--model", "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot", "--prompt", "a man at the sea", "--resolution", "832x480",
                  "--steps", "8", "--seed", "424242", "--format", "h264", "--timeout", "600", "--tag", "x", "--frames", "22", "--expect-engine", "hybrid"],
    "cancel leg": ["--model", "ltx25_uncensored_v1.1-Q6_K", "--resolution", "832x512", "--frames", "721", "--steps", "8", "--cancel-at", "export:0",
                   "--test-cancel-ms", "250", "--expect-engine", "hybrid", "--tag", "x"],
    "bare": ["--model", "x"],
    "step cache": ["--model", "m", "--step-cache", "first_block", "--step-cache-strength", "0.08"],
    "pictures": ["--model", "m", "--image", "first.png", "--image-end", "last.png", "--denoising-strength", "0.5"],
    "wait": ["--model", "m", "--wait-ready", "30", "--timeout", "90", "--preset", "fast"],
}


def parse_args_of(R, argv):
    seen: dict = {}

    async def fake_run(ns):
        seen["ns"] = ns
        return 0

    with mock.patch.object(R, "run", fake_run), mock.patch.object(sys, "argv", ["run_generation_test.py", *argv]):
        try:
            code = R.main()
        except SystemExit as exc:
            return None, exc.code
    return seen.get("ns"), code


def canonical(ns) -> bytes:
    """The parsed arguments as bytes, without the new key: what every other caller's argv turns into."""
    return json.dumps({k: v for k, v in vars(ns).items() if k != "accept_released_worker"}, sort_keys=True, default=str).encode()


def group_a(R, tag="", src: str | None = None) -> list[bool]:
    ok = []
    if src is not None:
        # the base runner, derived from this very text by deleting the flag's one add_argument statement: every sample argv must parse to the
        # same BYTES with and without the flag defined (QA's gate condition: the other callers' argv is byte-identical)
        base_src = re.sub(r'\n    ap\.add_argument\("--accept-released-worker".*?`readiness` record"\)\n', "\n", src, count=1, flags=re.S)
        if base_src == src or "--accept-released-worker" in base_src.split("def main()", 1)[-1]:
            ok.append(check(f"{tag}A5 the base runner (the flag's statement removed) could be derived from the text", False, "the regex found nothing to remove"))
        else:
            base = load_from_source(base_src, "base_runner")
            rows = []
            for name, argv in ARGV_SAMPLES.items():
                with_flag_defined, _ = parse_args_of(R, argv)
                without, _ = parse_args_of(base, argv)
                if with_flag_defined is None or without is None or canonical(with_flag_defined) != canonical(without) or hasattr(without, "accept_released_worker"):
                    rows.append(name)
            ok.append(check(f"{tag}A5 byte-identical: each of six caller argv shapes parses to the same bytes with the flag defined as with the base runner (flag statement removed)",
                            not rows, f"differ: {rows}" if rows else f"{len(ARGV_SAMPLES)} shapes equal"))
    rows = []
    for name, argv in ARGV_SAMPLES.items():
        plain, _ = parse_args_of(R, argv)
        flagged, _ = parse_args_of(R, argv + ["--accept-released-worker"])
        if plain is None or flagged is None:
            rows.append((name, "did not parse"))
            continue
        a, b = vars(plain).copy(), vars(flagged).copy()
        flag_off, flag_on = a.pop("accept_released_worker", "ABSENT"), b.pop("accept_released_worker", "ABSENT")
        if flag_off is not False or flag_on is not True or a != b:
            rows.append((name, f"off={flag_off!r} on={flag_on!r} other keys equal={a == b}"))
    ok.append(check(f"{tag}A1 the flag is False when not given, True when given, and moves no other parsed value, on six argv shapes the callers send", not rows, str(rows)[:300] or f"{len(ARGV_SAMPLES)} shapes"))
    return ok


def group_a_cli() -> None:
    r = subprocess.run([sys.executable, str(RUNNER), "--model", "x", "--accept-released-worker=yes"], capture_output=True, text=True, timeout=60)
    check("A2 the flag takes no value (`=yes` is refused by the parser with exit 2, nothing is sent)", r.returncode == 2 and "accept-released-worker" in r.stderr, f"exit {r.returncode}")
    h = subprocess.run([sys.executable, str(RUNNER), "--help"], capture_output=True, text=True, timeout=60)
    check("A3 --help names the flag and says it is off by default", "--accept-released-worker" in h.stdout and "Default off" in " ".join(h.stdout.split()), "")
    hits = []
    for path in (ROOT / "tools").rglob("*"):
        if path.is_file() and path.suffix in (".py", ".ps1", ".mjs", ".cmd", ".bat", ".sh", ".json", ".md") and path not in (RUNNER, Path(__file__).resolve()):
            try:
                if "accept-released-worker" in path.read_text(encoding="utf-8", errors="replace"):
                    hits.append(str(path.relative_to(ROOT)))
            except OSError:
                pass
    check("A4 no other file under tools/ names the flag (no existing caller opts in)", not hits, str(hits))


# ---------------------------------------------------------------------------------------------------------------- W
def group_w(src: str, tag="") -> list[bool]:
    run_src = src.split("async def run(args)", 1)[1].split("\n\n\n", 1)[0] if "async def run(args)" in src else ""
    i_wait = run_src.find("deadline = time.time() + args.wait_ready")
    i_call = run_src.find("gateway_ready(health, accept_released)")
    i_rule1 = run_src.find("if health.get(\"active_job_id\"):")
    i_record = run_src.find("readiness = {")
    flag_at = src.find('ap.add_argument("--accept-released-worker"')
    ok1 = check(f"{tag}W1 the flag is a store_true argument with no default of its own", flag_at > 0 and 'action="store_true"' in src[flag_at:flag_at + 80] and "default=" not in src[flag_at:flag_at + 80])
    ok2 = check(f"{tag}W2 the wait reads the flag with a default of off and passes it to gateway_ready", 'accept_released = bool(getattr(args, "accept_released_worker", False))' in run_src and i_call > i_wait > -1, f"wait@{i_wait} call@{i_call}")
    ok3 = check(f"{tag}W3 the old inline test is gone from the wait", 'health.get("status") == "ok" and health.get("gpu") not in' not in run_src)
    ok4 = check(f"{tag}W4 Rule 1's active-job refusal still follows the wait, and the record is built after it", 0 < i_call < i_rule1 < i_record, f"call@{i_call} rule1@{i_rule1} record@{i_record}")
    ok5 = check(f"{tag}W5 the record is built only when the flag was given and is attached to the success receipt and to the refusal receipt",
                'if accept_released:' in run_src and run_src.count('**({"readiness": readiness} if readiness else {}),') == 1 and 'if readiness:\n                refused["readiness"] = readiness' in run_src,
                "")
    cond = [ln for ln in run_src.splitlines() if "if args.lora or args.image_end" in ln]
    ok6 = check(f"{tag}W6 a refused dispatch under the flag leaves a receipt (a post-click refusal is a result)", len(cond) == 1 and " or accept_released or args.denoising_strength is not None" in cond[0], str(cond)[:200])
    return [ok1, ok2, ok3, ok4, ok5, ok6]


# ---------------------------------------------------------------------------------------------------------------- H
REFUSAL_422 = json.dumps({"detail": "probe: the stub refuses so the run ends after the POST"}).encode()
BASE_ARGV = ["--model", "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot", "--resolution", "832x480", "--frames", "22", "--steps", "8", "--seed", "424242",
             "--expect-engine", "hybrid"]
_REAL_SLEEP = asyncio.sleep


async def _fast_sleep(delay, *a, **k):
    return await _REAL_SLEEP(0)


def case(R, name: str, health: dict, tmp: Path, extra=(), wrap_run: bool = False) -> dict:
    argv = BASE_ARGV + ["--wait-ready", "0.3", "--tag", name, *extra]
    patches = [mock.patch.object(DEN, "FAKE_HEALTH", copy.deepcopy(health)), mock.patch.object(asyncio, "sleep", _fast_sleep)]
    if wrap_run:
        orig = R.run

        async def run_without_attribute(ns):
            if hasattr(ns, "accept_released_worker"):
                delattr(ns, "accept_released_worker")
            return await orig(ns)

        patches.append(mock.patch.object(R, "run", run_without_attribute))
    try:
        from contextlib import ExitStack
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            return capture(R, argv, tmp / name, reply=REFUSAL_422, status=422)
    except BaseException as exc:                                  # noqa: BLE001 - a crash is a result a check names, never a probe crash
        return {"code": None, "posts": [], "receipts": [], "stdout": "", "exc": f"{type(exc).__name__}: {exc}"}


def receipt_of(c: dict) -> dict:
    return json.loads(c["receipts"][0].read_text(encoding="utf-8")) if len(c.get("receipts", [])) == 1 else {}


def body_of(c: dict):
    return json.dumps(c["posts"][0][1], sort_keys=True) if len(c.get("posts", [])) == 1 else None


def group_h(R, tag="") -> list[bool]:
    with tempfile.TemporaryDirectory(prefix="probe_runner_ready_degraded_") as tmp:
        tmp = Path(tmp)
        flag = ["--accept-released-worker"]
        h1 = case(R, "h1", C2_HEALTH, tmp)
        h2 = case(R, "h2", C2_HEALTH, tmp, flag)
        h3 = case(R, "h3", payload(active_job_id="zethus_job_1"), tmp, flag)
        h4 = case(R, "h4", payload(native_core={"connected": False}), tmp, flag)
        h5 = case(R, "h5", OK, tmp, flag)
        h6 = case(R, "h6", OK, tmp)
        h7 = case(R, "h7", OK, tmp, ["--step-cache", "none"])
        h8 = case(R, "h8", C2_HEALTH, tmp, wrap_run=True)
        h9 = case(R, "h9", OK, tmp, wrap_run=True)
        ok = []
        ok.append(check(f"{tag}H1 flag OFF, the real degraded payload: refused after the wait, no POST, no receipt, exit 3",
                        h1["code"] == 3 and h1["posts"] == [] and "not ready after" in h1["stdout"] and h1["receipts"] == [],
                        f"code={h1['code']} posts={len(h1['posts'])} receipts={len(h1['receipts'])} {h1.get('exc', '')}"))
        rec = receipt_of(h2)
        want = {"flag": "--accept-released-worker", "accepted_as": "released_worker", "health_status": "degraded", "active_job_id": None, "native_core_connected": True}
        ok.append(check(f"{tag}H2 flag ON, the real degraded payload: ONE POST to /api/v1/generate, the stub's refusal leaves a *_rejected.json receipt carrying the record, exit 3",
                        len(h2["posts"]) == 1 and h2["posts"][0][0].endswith("/api/v1/generate") and h2["code"] == 3 and len(h2["receipts"]) == 1
                        and h2["receipts"][0].name.endswith("_h2_rejected.json") and rec.get("readiness") == want,
                        f"posts={len(h2['posts'])} code={h2['code']} receipts={[p.name for p in h2['receipts']]} readiness={rec.get('readiness')} {h2.get('exc', '')}"))
        ok.append(check(f"{tag}H3 flag ON, the stdout says what was accepted and by which flag",
                        "[ready] the gateway reads 'degraded'" in h2["stdout"] and "--accept-released-worker" in h2["stdout"], h2["stdout"][-200:].replace("\n", " | ")))
        ok.append(check(f"{tag}H4 flag ON with a job active: refused by the WAIT ('not ready after'), no POST, no receipt, and not by Rule 1 after an acceptance",
                        h3["code"] == 3 and h3["posts"] == [] and "not ready after" in h3["stdout"] and "Rule 1" not in h3["stdout"] and h3["receipts"] == [],
                        f"code={h3['code']} posts={len(h3['posts'])} {h3['stdout'][-120:]!r} {h3.get('exc', '')}"))
        ok.append(check(f"{tag}H5 flag ON with a core that is not connected: refused by the wait, no POST, no receipt",
                        h4["code"] == 3 and h4["posts"] == [] and "not ready after" in h4["stdout"] and h4["receipts"] == [],
                        f"code={h4['code']} posts={len(h4['posts'])} {h4.get('exc', '')}"))
        r5 = receipt_of(h5)
        ok.append(check(f"{tag}H6 flag ON with an ok gateway: one POST, a refusal receipt whose record says accepted_as `ok`, and no 'degraded' line on the console",
                        len(h5["posts"]) == 1 and (r5.get("readiness") or {}).get("accepted_as") == "ok" and (r5.get("readiness") or {}).get("health_status") == "ok"
                        and "[ready] the gateway reads 'degraded'" not in h5["stdout"], f"posts={len(h5['posts'])} readiness={r5.get('readiness')} {h5.get('exc', '')}"))
        ok.append(check(f"{tag}H7 an ok gateway gets the same request bytes with the flag and without it, and without it a plain refusal leaves no receipt (as before)",
                        body_of(h5) is not None and body_of(h5) == body_of(h6) and h6["receipts"] == [] and h6["code"] == 3,
                        f"flag body={'present' if body_of(h5) else None} plain body equal={body_of(h5) == body_of(h6)} plain receipts={len(h6['receipts'])} {h6.get('exc', '')}"))
        r7 = receipt_of(h7)
        ok.append(check(f"{tag}H8 a receipt of a run WITHOUT the flag has no `readiness` key (here a step-cache refusal, which always left a receipt)",
                        len(h7["receipts"]) == 1 and "readiness" not in r7 and r7.get("outcome") == "dispatch_rejected", f"keys={sorted(r7)[:12]} {h7.get('exc', '')}"))
        ok.append(check(f"{tag}H9 an arguments object built before the flag existed (no attribute) runs as off: the degraded payload is refused after the wait, an ok one posts",
                        h8["code"] == 3 and h8["posts"] == [] and "not ready after" in h8["stdout"] and len(h9["posts"]) == 1 and h9["code"] == 3 and not h8.get("exc") and not h9.get("exc"),
                        f"degraded: code={h8['code']} posts={len(h8['posts'])} {h8.get('exc', '')}; ok: posts={len(h9['posts'])} {h9.get('exc', '')}"))
        return ok


# ---------------------------------------------------------------------------------------------------------------- L
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
JOB_ID = "z661_stub_job"
STEP = {"event": "step_progress", "job_id": JOB_ID, "status": "denoising", "step": 1, "total_steps": 2, "step_time_s": 0.1, "step_time_raw_s": 0.1,
        "vram_dedicated_mb": 1234.0, "vram_shared_mb": 0.0}
EVENTS = [{"event": "job_started", "job_id": JOB_ID}, STEP, {"event": "job_completed", "job_id": JOB_ID, "result": {}, "wall_s": 0.1},
          {"event": "job_released", "job_id": JOB_ID}]


def start_stub(health: dict):
    posted = threading.Event()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/ws/live"):
                self._ws()
            elif self.path == "/api/v1/system/health":
                self._json(health)
            elif self.path.startswith("/api/v1/jobs/"):
                self._json({"status": "running"})
            else:
                self._json({}, 404)

        def do_POST(self):
            if self.path == "/api/v1/generate":
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                posted.set()
                self._json({"job_id": JOB_ID, "status": "queued"})
            else:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self._json({}, 404)

        def _ws(self):
            accept = base64.b64encode(hashlib.sha1((self.headers.get("Sec-WebSocket-Key", "") + GUID).encode()).digest()).decode()
            self.connection.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                                     f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode())
            self.close_connection = True
            conn = self.connection
            conn.settimeout(120)
            posted.wait(timeout=60)
            for evt in EVENTS:
                self._frame(conn, json.dumps(evt).encode())
                time.sleep(0.15)
            try:
                while True:
                    head = conn.recv(2)
                    if len(head) < 2:
                        return
                    op, ln = head[0] & 0x0F, head[1] & 0x7F
                    if ln == 126:
                        ln = int.from_bytes(conn.recv(2), "big")
                    elif ln == 127:
                        ln = int.from_bytes(conn.recv(8), "big")
                    mask = conn.recv(4) if head[1] & 0x80 else b""
                    data = b""
                    while len(data) < ln:
                        chunk = conn.recv(ln - len(data))
                        if not chunk:
                            return
                        data += chunk
                    if mask:
                        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
                    if op == 0x8:
                        return
                    if op == 0x9:
                        self._frame(conn, data, opcode=0xA)
            except OSError:
                return

        @staticmethod
        def _frame(conn, data: bytes, opcode: int = 0x1) -> None:
            head = bytes([0x80 | opcode])
            if len(data) < 126:
                head += bytes([len(data)])
            elif len(data) < 65536:
                head += bytes([126]) + len(data).to_bytes(2, "big")
            else:
                head += bytes([127]) + len(data).to_bytes(8, "big")
            conn.sendall(head + data)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{httpd.server_address[1]}", httpd


def drive(runner: Path, health: dict, tag: str, wait_ready: float, extra=()) -> tuple[subprocess.CompletedProcess, list[Path]]:
    base, httpd = start_stub(health)
    try:
        proc = subprocess.run([sys.executable, str(runner), "--base", base, "--model", "z661-stub", "--resolution", "256x192", "--frames", "17", "--steps", "2",
                               "--tag", tag, "--timeout", "90", "--wait-ready", str(wait_ready), *extra], cwd=ROOT, capture_output=True, text=True, timeout=300)
    finally:
        httpd.shutdown()
    return proc, sorted((ROOT / "outputs" / "receipts").glob(f"*_{tag}_*.json"))


def keep_or_drop(files, ok: bool, mutant: bool = False) -> None:
    """A receipt from a case that passed is scratch; one from a case that failed is evidence and stays. A mutant's red is the expected
    result: its receipts are scratch whatever the verdict."""
    for f in files:
        if ok or mutant:
            f.unlink(missing_ok=True)
        else:
            print(f"    kept: {f}")


def group_l(runner: Path, tag: str = "") -> list[bool]:
    ok = []
    proc, receipts = drive(runner, C2_HEALTH, "z661live", 20, ["--accept-released-worker"])
    rec = json.loads(receipts[0].read_text(encoding="utf-8")) if len(receipts) == 1 else {}
    good = len(receipts) == 1 and rec.get("outcome") == "job_completed" and rec.get("readiness") == {
        "flag": "--accept-released-worker", "accepted_as": "released_worker", "health_status": "degraded", "active_job_id": None, "native_core_connected": True}
    ok.append(check(f"{tag}L1 flag ON against a stand-in gateway that reads degraded and completes the job: the receipt exists, the job completed, the record says released_worker",
                    good, f"exit {proc.returncode}; receipts={[p.name for p in receipts]} outcome={rec.get('outcome')} readiness={rec.get('readiness')}; {(proc.stdout + proc.stderr).strip().splitlines()[-1][:120] if (proc.stdout + proc.stderr).strip() else ''}"))
    keep_or_drop(receipts, good, mutant=tag.startswith("mutant"))
    proc, receipts = drive(runner, C2_HEALTH, "z661off", 3)
    good = proc.returncode == 3 and "not ready after" in proc.stdout and receipts == []
    ok.append(check(f"{tag}L2 flag OFF against the same stand-in gateway: exit 3 after the wait, no POST, no receipt", good, f"exit {proc.returncode}; receipts={[p.name for p in receipts]}"))
    keep_or_drop(receipts, good, mutant=tag.startswith("mutant"))
    proc, receipts = drive(runner, OK, "z661ok", 20)
    rec = json.loads(receipts[0].read_text(encoding="utf-8")) if len(receipts) == 1 else {}
    good = len(receipts) == 1 and rec.get("outcome") == "job_completed" and "readiness" not in rec
    ok.append(check(f"{tag}L3 an ok stand-in gateway and no flag: the receipt exists and has no `readiness` key (a default receipt is as it was)", good,
                    f"exit {proc.returncode}; receipts={[p.name for p in receipts]} has_key={'readiness' in rec}"))
    keep_or_drop(receipts, good, mutant=tag.startswith("mutant"))
    return ok


# ---------------------------------------------------------------------------------------------------------------- M
def run_mutants(src: str) -> None:
    global QUIET
    mutants = {
        "M1 degraded with an active job accepted": (' and not health.get("active_job_id"):\n        native', ':\n        native', "rawh"),
        "M2 degraded with a core not connected accepted": ('if isinstance(native, dict) and native.get("connected") is True:', 'if True:', "rawh"),
        "M3 `connected` taken as truthy": ('native.get("connected") is True:\n            return', 'native.get("connected"):\n            return', "rawh"),
        "M4 the accepted reading refused (the flag does nothing)": ('return "released_worker"', 'return None', "rawh"),
        "M5 flag on by default": ('ap.add_argument("--accept-released-worker", action="store_true",', 'ap.add_argument("--accept-released-worker", action="store_true", default=True,', "rawh"),
        "M6 any status but ok accepted with the flag": ('status == "degraded" and not', 'status != "ok" and not', "rawh"),
        "M7 unknown GPU accepted": ('if not isinstance(health, dict) or health.get("gpu") in (None, "unknown"):', 'if not isinstance(health, dict):', "rawh"),
        "M8 the flag narrows `ok`": ('if status == "ok":\n        return "ok"', 'if status == "ok" and not accept_released_worker:\n        return "ok"', "rawh"),
        "M9 the wait ignores the flag": ("ready_how = gateway_ready(health, accept_released)", "ready_how = gateway_ready(health, False)", "rawh"),
        "M10 refusal receipt without the record": ('            if readiness:\n                refused["readiness"] = readiness', '            if False:\n                refused["readiness"] = readiness', "rawh"),
        "M11 success receipt without the record": ('        **({"readiness": readiness} if readiness else {}),\n', '', "live"),
        "M12 no refusal receipt under the flag": (' or accept_released or args.denoising_strength is not None', ' or args.denoising_strength is not None', "rawh"),
        "M13 the record on every run": ('    if accept_released:                       # Z-661', '    if True:                                  # Z-661', "rawh"),
        "M14 the flag read without a default": ('accept_released = bool(getattr(args, "accept_released_worker", False))', 'accept_released = bool(args.accept_released_worker)', "rawh"),
    }
    for name, (old, new, judged_by) in mutants.items():
        if old not in src:
            check(f"{name} is catchable", False, "the text this mutant replaces is not in the runner (the probe is stale)")
            continue
        msrc = src.replace(old, new, 1)
        before = len(RESULTS)
        QUIET = True
        try:
            if judged_by == "live":
                SCRATCH.mkdir(parents=True, exist_ok=True)
                mpath = SCRATCH / "runner_m11.py"                 # beside Temp/, so the runner's own ROOT (parents[2]) is this tree and its receipts land in outputs/
                mpath.write_text(msrc, encoding="utf-8")
                outcomes = group_l(mpath, "mutant ")
            else:
                mod = load_from_source(msrc, "mutant")
                outcomes = group_r(mod, "mutant ") + group_a(mod, "mutant ", msrc) + group_w(msrc, "mutant ") + group_h(mod, "mutant ")
        finally:
            QUIET = False
        del RESULTS[before:]
        check(f"{name}: at least one check goes RED on it", any(o is False for o in outcomes), f"{outcomes.count(False)} of {len(outcomes)} checks failed")


def main() -> int:
    src = RUNNER.read_text(encoding="utf-8", errors="replace")
    import run_generation_test as R
    check("importing the runner does not pull in torch (a gateway-side tool)", "torch" not in sys.modules)
    group_r(R)
    group_a(R, src=src)
    group_a_cli()
    group_w(src)
    group_h(R)
    group_l(RUNNER)
    run_mutants(src)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print()
    print(f"probe_runner_ready_degraded: {len(failed)} failures of {len(RESULTS)}" if failed else f"probe_runner_ready_degraded: all {len(RESULTS)} green")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
