"""Z-546 probe: the bank plan's 'desktop' reading after a cold text encode.

The cold text encode runs in a child process (Z-343). The bridge reads the desktop's share of the card for the bank plan
(`engine_bridge._bank_desktop_mb` -> `rocm_pacing.desktop_dedicated_mb`) right after `hybrid_prestage` returns, which is within about a
second of the child's exit. On W7 job 1 (the one cold job among 18 receipts with both figures) `bank_plan.desktop_mb_at_plan` read
6,042.2 MB against 2,758.2 at the job's start and 2,585.7 on the next job: the child's 3.3 GB was still on the counter, so the plan cut the
cap from 18,714.3 to 15,257.8 MB and the resident blocks from 39 to 31 on the same family, tokens and reference peak.

The fix (Argon msg-349): when the pre-stage ran a cold child, `_bank_desktop_reading` reads the desktop up to four times in a row, stops at the first
reading that has not fallen by more than 150 MB since the one before, takes that reading and records every read (seconds since the pre-stage ended, MB)
in `bank_plan.desktop_series`. A warm job reads once, as before.

CPU only, no torch, no GPU, no model. Two halves:

  Section 1, through the REAL `engine_bridge.dispatch_generate` over the Python mock core, hybrid route for `ltx25_distilled`:
    * a fake child: a real process started through the real `encode_child.run_child` and the real `_encode_text_via_child` (the fake-child contract of
      probe_encode_child.py: `popen` replaced by a script that sleeps and writes a result), so the child really exits;
    * a fake counter in place of `rocm_pacing.desktop_dedicated_mb`: the BASE desktop, plus the child's megabytes while it lives, then falling to the
      base over DECAY_S after its exit (the counter's own lag); every read takes READ_S, as the real round trip does, and is counted.
    H1  the fake counter reads base, base + child while the child lives, and the base after the decay
    A   a WARM job (no child): the plan's reading is the base, ONE read was made, there is no desktop_series (the control; no added time)
    H2  the fake child really exited before the plan was read
    B   a COLD job: the plan's reading is the base within NOISE_MB                              (red on 13e2afa2: it reads base + child)
    C   a COLD job's bank (blocks, budget, cap) equals the warm job's, same family, frames and size   (red on 13e2afa2)
    E   a COLD job's bank_plan carries desktop_series: at most four reads, the first one high, the last one the plan's reading, seconds since the
        pre-stage ended ascending                                                                 (red on 13e2afa2)

  Section 2, `_bank_desktop_reading` driven on scripted counters (its text is taken from engine_bridge.py, so a mutant can be run):
    S1 falls then settles; S2 a flat desktop reads four times, a fall then a flat pair settles at three, a PLATEAU (flat, then the drop) is read through; S3 a counter that keeps falling stops at four reads; S4 a rising figure is accepted at once;
    S5 a warm job reads once with no series; S6 a counter that cannot be read (None, or the fail-closed figure) ends the settle at once
    M1-M5 five mutants, each red: no settle; a settle on a warm job; an unbounded settle; a settle that waits on a rising figure; a settle that stops on a flat pair

Run:  python tools/ops/probe_bank_desktop_cold_encode.py
Exit: 0 every check passed; 1 a check failed (13e2afa2: B, C, E and the whole of section 2).
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
for p in (str(BACKEND), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-z546-{os.getpid()}-{os.urandom(3).hex()}"
os.environ.pop("ZETHUS_FORCE_ROUTE", None)
os.environ.pop("ZETHUS_NATIVE_RESIDENT_BUDGET_MB", None)
os.environ["ZETHUS_TEXT_CACHE"] = "off"

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:  # pragma: no cover
    pass

FAMILY = "ltx25_distilled"
MODEL_ID = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
HARDWARE = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}
CARD_CAP_MB = 20876                # probe_resident_budget.RULE_CAP_MB: the card's cap the plan starts from
BASE_MB = 2758.2                   # the sampler's vram.desktop_mb at W7 job 1's start
CHILD_MB = 3284.0                  # 6,042.2 less 2,758.2: what the plan's reading carried beyond the base
DECAY_S = 2.0                      # after the child's exit the counter falls from base + child to the base over this long (a few seconds, scaled)
PLATEAU_S = 1.4                    # a plateau lasts through two reads (at about READ_S and 2 x READ_S after the exit), then the drop
READ_S = 0.6                       # one read of the counter (the real round trip is about 1.5 s; scaled with DECAY_S)
CHILD_RUN_S = 0.4                  # the fake child's life
NOISE_MB = 50.0                    # the counter's own noise: two reads of an idle desktop differ by about this much
JOB = {"frames": 721, "resolution": "832x512", "steps": 2}

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


class FakeCounter:
    """The adapter-wide dedicated counter less this process and the core: BASE, plus the child's megabytes while it lives, falling to BASE over DECAY_S."""

    def __init__(self) -> None:
        self.child_started: float | None = None
        self.child_exited: float | None = None
        self.reads = 0
        self.plateau_s = 0.0         # PLATEAU: after the exit the counter holds base + child flat for this long, then falls over DECAY_S (0: a cliff)
        self.decay_s = DECAY_S

    def reset(self) -> None:
        self.child_started = self.child_exited = None
        self.reads = 0
        self.plateau_s, self.decay_s = 0.0, DECAY_S

    def value(self) -> float:
        now = time.monotonic()
        if self.child_started is not None and self.child_exited is None:
            return BASE_MB + CHILD_MB
        if self.child_exited is not None:
            gone = now - self.child_exited - self.plateau_s
            if gone <= 0:
                return BASE_MB + CHILD_MB
            left = 0.0 if self.decay_s <= 0 else max(0.0, 1.0 - gone / self.decay_s)
            return round(BASE_MB + CHILD_MB * left, 1)
        return BASE_MB

    def read(self) -> float:
        self.reads += 1
        time.sleep(READ_S)                 # the round trip; the sample is taken inside it
        return self.value()


def scripted(values, on_call=None):
    """A `_bank_desktop_mb` that answers the given values in turn (the last one for ever) and counts its calls; `on_call(n)` runs after the n-th."""
    state = {"calls": 0}

    def reader(family):
        if state["calls"] >= 40:
            raise RuntimeError("runaway: more than 40 reads (an unbounded settle on a counter that never changes)")
        i = min(state["calls"], len(values) - 1)
        state["calls"] += 1
        if on_call is not None:
            on_call(state["calls"])
        return values[i]
    reader.state = state
    return reader


def reading_function(source: str, mutate=None):
    """`_bank_desktop_reading` taken from engine_bridge.py's text (optionally with a mutant applied), ready to run against a scripted reader."""
    match = re.search(r"^def _bank_desktop_reading\(.*?(?=^\S)", source, re.S | re.M)
    if match is None:
        return None
    text = match.group(0)
    if mutate is not None:
        for old, new, *count in mutate:
            if text.count(old) != (count[0] if count else 1):
                raise ValueError(f"mutant text not found: {old!r}")
            text = text.replace(old, new)
    from app import config
    namespace = {"__name__": "app.engine._probe", "config": config, "time": time,
                 "BANK_SETTLE_MAX_READS": 4, "BANK_SETTLE_FALL_MB": 150.0}
    for name in ("BANK_SETTLE_MAX_READS", "BANK_SETTLE_FALL_MB"):
        found = re.search(rf"^{name} = ([0-9.]+)", source, re.M)
        if found:
            namespace[name] = float(found.group(1)) if "." in found.group(1) else int(found.group(1))
    exec(compile(text, "_bank_desktop_reading", "exec"), namespace)          # noqa: S102 - this repo's own text, possibly edited by a mutant
    return namespace


MUTANTS = (
    ("M1 no settle", [("while len(series) < BANK_SETTLE_MAX_READS and last != config.NATIVE_BANK_DESKTOP_FAILCLOSED_MB:",
                       "while False and last != config.NATIVE_BANK_DESKTOP_FAILCLOSED_MB:")]),
    ("M2 a settle on a warm job", [("if cold_since is None or first is None or (", "if first is None or ("),
                                   ("time.monotonic() - cold_since", "time.monotonic() - (cold_since or 0.0)", 2)]),
    ("M3 an unbounded settle", [("while len(series) < BANK_SETTLE_MAX_READS and", "while True and")]),
    ("M4 a settle that waits on a rising figure", [("if step > BANK_SETTLE_FALL_MB:", "if False:")]),
    ("M5 a settle that stops on a flat pair (Argon's first rule)", [("if fallen and abs(step) <= BANK_SETTLE_FALL_MB:", "if abs(step) <= BANK_SETTLE_FALL_MB:")]),
    ("M6 (Z-556) a settle on a job that is already cancelled", [(" or (cancel_flag is not None and cancel_flag.is_set()):", ":")]),
    ("M7 (Z-556) a settle that does not look at the flag between reads", [("        if cancel_flag is not None and cancel_flag.is_set():\n            break", "        if False:\n            break")]),
)


def scripted_failures(source: str, mutate=None) -> list[str]:
    """What the six scripted cases say is wrong with the function (empty: all hold). A function that is missing or crashes is wrong in every case."""
    namespace = reading_function(source, mutate)
    if namespace is None:
        return ["no _bank_desktop_reading in engine_bridge.py"]
    from app import config
    failclosed = config.NATIVE_BANK_DESKTOP_FAILCLOSED_MB
    bad: list[str] = []

    def run(values, cold, cancel_at=None):
        """cancel_at: None (no flag), 0 (set before the call), n (set by the n-th read)."""
        flag = None if cancel_at is None else threading.Event()
        if cancel_at == 0:
            flag.set()
        reader = scripted(values, on_call=(lambda n: flag.set() if n == cancel_at else None) if cancel_at else None)
        namespace["_bank_desktop_mb"] = reader
        try:
            last, series = namespace["_bank_desktop_reading"]("f", cold_since=(time.monotonic() if cold else None), cancel_flag=flag)
        except Exception as exc:                                                       # noqa: BLE001
            return None, None, -1, f"{type(exc).__name__}: {exc}"
        return last, series, reader.state["calls"], ""

    last, series, calls, err = run([6042.2, 4100.0, 2758.2, 2760.0], True)         # 4,100: not config.NATIVE_BANK_DESKTOP_FAILCLOSED_MB, which ends a settle by design
    if (last, calls, len(series or [])) != (2760.0, 4, 4):
        bad.append(f"S1 falling then settled: want 2760.0 after 4 reads, got {last} after {calls} {err}")
    last, series, calls, err = run([2758.2, 2758.2, 2758.2, 2758.2, 2758.2], True)
    if (last, calls) != (2758.2, 4):
        bad.append(f"S2 a flat desktop that never fell reads all four times (a leftover can hold flat first): want 2758.2 after 4 reads, got {last} after {calls} {err}")
    last, series, calls, err = run([6042.2, 2758.2, 2758.2, 9000.0], True)
    if (last, calls) != (2758.2, 3):
        bad.append(f"S2b a fall and then a flat pair settles at the third read: want 2758.2 after 3 reads, got {last} after {calls} {err}")
    last, series, calls, err = run([6042.2, 6042.2, 2758.2, 2758.2, 9000.0], True)
    if (last, calls) != (2758.2, 4):
        bad.append(f"S2c PLATEAU, the counter holds base + child flat for two reads and then drops: want 2758.2 after 4 reads, got {last} after {calls} {err}")
    last, series, calls, err = run([6042.2, 6042.2, 6042.2, 6042.2, 2758.2], True)
    if (last, calls) != (6042.2, 4):
        bad.append(f"S2d a plateau that outlasts the reads is read four times and no more: want 6042.2 after 4 reads, got {last} after {calls} {err}")
    last, series, calls, err = run([8000.0 - 500.0 * i for i in range(16)], True)
    if (calls, len(series or [])) != (4, 4):
        bad.append(f"S3 a counter that keeps falling: want exactly 4 reads, got {calls} {err}")
    last, series, calls, err = run([3000.0, 3600.0, 4200.0, 4800.0], True)
    if (last, calls) != (3600.0, 2):
        bad.append(f"S4 a rising figure: want 3600.0 accepted after 2 reads, got {last} after {calls} {err}")
    last, series, calls, err = run([6042.2, 2758.2], False)
    if (last, series, calls) != (6042.2, None, 1):
        bad.append(f"S5 a warm job: want one read and no series, got {last}, {series}, {calls} reads {err}")
    last, series, calls, err = run([failclosed, 1000.0], True)
    if calls != 1:
        bad.append(f"S6a the fail-closed figure ends the settle: want 1 read, got {calls} {err}")
    last, series, calls, err = run([None, 1000.0], True)
    if (last, series, calls) != (None, None, 1):
        bad.append(f"S6b a counter that answers nothing: want None, no series, 1 read, got {last}, {series}, {calls} {err}")
    last, series, calls, err = run([6042.2, 6000.0], True)
    if series is None or [pair[1] for pair in series] != [6042.2, 6000.0, 6000.0, 6000.0] or not all(isinstance(pair[0], float) for pair in series):
        bad.append(f"S7 the series records every read as [seconds, MB]: got {series} {err}")
    last, series, calls, err = run([6042.2, 6042.2, 6042.2, 6042.2], True, cancel_at=0)
    if (last, series, calls) != (6042.2, None, 1):
        bad.append(f"C1 a job already cancelled reads once and does not settle: want 6042.2, no series, 1 read, got {last}, {series}, {calls} reads {err}")
    last, series, calls, err = run([6042.2, 6042.2, 6042.2, 6042.2], True, cancel_at=2)
    if (last, calls, len(series or [])) != (6042.2, 2, 2):
        bad.append(f"C2 a flag set during the settle (by the second read) takes no third read: want 2 reads and a series of 2, got {calls} reads and {len(series or [])} {err}")
    last, series, calls, err = run([6042.2, 6042.2, 6042.2, 6042.2], True, cancel_at=9)
    if calls != 4:
        bad.append(f"C3 a flag that is never set changes nothing: want 4 reads, got {calls} {err}")
    return bad


def answers_expected() -> dict:
    return {"missing": False, "missing_named": True, "red": False, "green": True, "hang": False}


def stage_runs_probe(ci_source: str) -> bool:
    """True when `check_gateway_pins` (stage 15) holds an `if not _check_bank_cold_encode_probe(): return False` statement, found in the syntax tree."""
    try:
        tree = ast.parse(ci_source)
    except (SyntaxError, ValueError):
        return False
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name == "check_gateway_pins":
            for node in ast.walk(fn):
                if (isinstance(node, ast.If) and isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)
                        and isinstance(node.test.operand, ast.Call) and getattr(node.test.operand.func, "id", "") == "_check_bank_cold_encode_probe"
                        and any(isinstance(s, ast.Return) and isinstance(s.value, ast.Constant) and s.value.value is False for s in node.body)):
                    return True
    return False


def stage_answers(ci_source: str, stand_in: Path) -> dict:
    """What `_check_bank_cold_encode_probe` of the given ci_check text answers for each stand-in tree (its output is held back)."""
    module = types.ModuleType("ci_check_under_test")
    module.__file__ = str(HERE / "ci_check.py")
    exec(compile(ci_source, "ci_check.py", "exec"), module.__dict__)              # noqa: S102 - this repo's own text, possibly edited by a mutant
    answers = {}
    for kind in ("missing", "red", "green", "hang"):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            answers[kind] = bool(module._check_bank_cold_encode_probe(root=stand_in / kind, timeout_s=2 if kind == "hang" else 20))
        if kind == "missing":
            answers["missing_named"] = "probe file missing" in out.getvalue()          # a missing probe is named as missing, not only failed by python's exit 2
    return {key: answers[key] for key in ("missing", "missing_named", "red", "green", "hang")}


def main() -> int:
    if os.name != "nt":
        print("[SKIP] the bank's desktop reading exists on Windows only (_bank_desktop_mb returns None elsewhere)")
        return 0
    from app import config
    from app.engine import encode_child, engine_bridge, rocm_pacing
    from app.engine.ipc import mock_core, routing

    bridge_source = (BACKEND / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8", errors="replace")

    (ROOT / "Temp").mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="z546_", dir=str(ROOT / "Temp")))
    manifest = scratch / "routes.json"
    manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                    "routes": [{"family": FAMILY, "capability_cell": "windows+gfx1100", "qualification": "e2e_verified",
                                                "mode": "hybrid", "hybrid_components": ["text_encoder"],
                                                "reason": "Z-546 probe fixture"}], "diagnostic_routes": []}), encoding="utf-8")
    os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)

    child_script = scratch / "fake_child.py"
    child_script.write_text("import json, sys, time\nfrom pathlib import Path\n"
                            "request = json.loads(Path(sys.argv[1]).read_text())\n"
                            f"time.sleep({CHILD_RUN_S})\n"
                            "Path(request['result_path']).write_text(json.dumps({'staged': {}, 'spill': {}}))\n", encoding="utf-8")

    counter = FakeCounter()
    wrapper_seen: dict = {}

    failing_script = scratch / "fake_child_fail.py"
    failing_script.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")        # a child that dies without a result (Z-556)
    child_mode = {"fails": False}

    def launcher(cmd, **kwargs):
        script = failing_script if child_mode["fails"] else child_script
        return subprocess.Popen([sys.executable, str(script), cmd[-1]], **kwargs)

    real_run_child = encode_child.run_child

    def fake_run_child(*args, **kwargs):
        counter.child_started, counter.child_exited = time.monotonic(), None
        try:
            return real_run_child(*args, popen=launcher, **kwargs)          # the real run_child, the real wait, the real result read
        finally:
            counter.child_exited = time.monotonic()
            wrapper_seen["exited_at"] = counter.child_exited

    state = {"cold": True}
    real_prestage = engine_bridge.hybrid_prestage

    def prestage(job, *, emit, **_kwargs):
        # the real cold path from `_encode_text_hidden_states_worker` on: `_encode_text_via_child`, which spawns and waits for the child
        # (the worker's own entry imports torch; a warm job has the encoder resident and runs no child)
        if state["cold"]:
            engine_bridge._encode_text_via_child(FAMILY, "a harbour", "", None, job_id=job.get("job_id"))
        return {"hybrid_components": ["text_encoder"], "staging": {"dir": str(scratch)}}

    original_reader = rocm_pacing.desktop_dedicated_mb
    original_pinned, original_cap = config.NATIVE_RESIDENT_BUDGET_PINNED, config.VRAM_DEDICATED_CAP_MB
    encode_child.run_child = fake_run_child
    engine_bridge.hybrid_prestage = prestage
    rocm_pacing.desktop_dedicated_mb = counter.read
    config.NATIVE_RESIDENT_BUDGET_PINNED = False
    config.VRAM_DEDICATED_CAP_MB = CARD_CAP_MB
    routing.reset_core_caps_cache()
    from app.engine.ipc import protocol as P
    mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities={f"model.{FAMILY}": "e2e_verified"}, steps=2, step_seconds=0.02)
    mock.start()
    time.sleep(0.2)

    def dispatch(job_id: str, *, cold: bool, plateau_s: float = 0.0, decay_s: float = DECAY_S) -> tuple[dict, int]:
        state["cold"] = cold
        counter.reset()
        counter.plateau_s, counter.decay_s = plateau_s, decay_s
        wrapper_seen.clear()
        routing.connected_core_capabilities(refresh=True)
        result = engine_bridge.dispatch_generate({"job_id": job_id, "model_id": MODEL_ID, "prompt": "p", **JOB}, emit=lambda e: None, hardware=HARDWARE)
        return (result or {}).get("bank_plan") or {}, counter.reads

    try:
        # H1: the fake counter itself
        counter.reset()
        before = counter.value()
        counter.child_started = time.monotonic()
        during = counter.value()
        counter.child_exited = time.monotonic() - DECAY_S - 0.1
        settled = counter.value()
        counter.child_exited = time.monotonic() - DECAY_S / 2
        half = counter.value()
        counter.reset()
        check("H1. the fake counter reads the base before the child, base + child while it lives, about half the child's megabytes half way through the decay, the base after it",
              (before, during, settled) == (BASE_MB, BASE_MB + CHILD_MB, BASE_MB) and abs(half - (BASE_MB + CHILD_MB / 2)) < 120, f"{before} {during} {half} {settled}")

        warm, warm_reads = dispatch("z546_warm", cold=False)
        check("A. a WARM job (no child): the plan's reading is the base, ONE read was made and there is no desktop_series (the control: no added time)",
              abs((warm.get("desktop_mb") or -1) - BASE_MB) <= NOISE_MB and warm.get("rule") == "geometry" and warm_reads == 1 and "desktop_series" not in warm,
              f"plan desktop_mb {warm.get('desktop_mb')} vs base {BASE_MB}; reads {warm_reads}; blocks {warm.get('blocks')} budget {warm.get('budget_mb')} cap {warm.get('cap_mb')}; series {warm.get('desktop_series')}")

        cold, cold_reads = dispatch("z546_cold", cold=True)
        exited = wrapper_seen.get("exited_at")
        check("H2. the fake child really exited before the plan was read (the lag is the counter's, not a live child's)",
              exited is not None and cold.get("desktop_mb") is not None, f"exit seen: {exited is not None}")
        check("B. a COLD job: the plan's reading is the base within the counter's noise (the child's megabytes are not the desktop's)",
              exited is not None and abs((cold.get("desktop_mb") or -1) - BASE_MB) <= NOISE_MB,          # Z-546 read, P3: and a child really ran and exited
              f"plan desktop_mb {cold.get('desktop_mb')} vs base {BASE_MB} ({round((cold.get('desktop_mb') or 0) - BASE_MB, 1):+} MB); child {CHILD_MB}; reads {cold_reads}")
        check("C. a COLD job's bank equals the warm job's on the same family, frames and size",
              exited is not None and (cold.get("blocks"), cold.get("budget_mb"), cold.get("cap_mb")) == (warm.get("blocks"), warm.get("budget_mb"), warm.get("cap_mb")),
              f"cold blocks {cold.get('blocks')} / budget {cold.get('budget_mb')} / cap {cold.get('cap_mb')} vs warm {warm.get('blocks')} / {warm.get('budget_mb')} / {warm.get('cap_mb')}")
        series = cold.get("desktop_series") or []
        check("E. a COLD job's bank_plan carries desktop_series: 2 to 4 reads, one per counter read, the first one high, the last one the plan's reading, seconds ascending",
              2 <= len(series) <= 4 and len(series) == cold_reads and series[0][1] > BASE_MB + CHILD_MB / 4 and series[-1][1] == cold.get("desktop_mb")
              and all(a[0] <= b[0] for a, b in zip(series, series[1:])),
              f"series {series}; reads {cold_reads}; plan {cold.get('desktop_mb')}")

        # P: a PLATEAU (Argon, 05:57): the counter holds base + child flat for two reads and then drops (a leftover the driver books until it releases it);
        # a rule that stops on two equal readings takes the inflated figure
        plateau, plateau_reads = dispatch("z546_plateau", cold=True, plateau_s=PLATEAU_S, decay_s=0.0)
        pseries = plateau.get("desktop_series") or []
        check("P. a COLD job over a PLATEAU (base + child flat for two reads, then the drop): the plan's reading is the base, the bank is the warm job's, and the series shows the "
              "flat pair first and the drop after it",
              abs((plateau.get("desktop_mb") or -1) - BASE_MB) <= NOISE_MB and (plateau.get("blocks"), plateau.get("budget_mb")) == (warm.get("blocks"), warm.get("budget_mb"))
              and len(pseries) >= 3 and pseries[0][1] == pseries[1][1] > BASE_MB + CHILD_MB / 2 and pseries[2][1] <= BASE_MB + NOISE_MB,
              f"series {pseries}; plan {plateau.get('desktop_mb')}; blocks {plateau.get('blocks')} vs warm {warm.get('blocks')}")

        # Z-556 (a): a child that FAILED leaves no stamp, so a later dispatch of the same job id reads once. The stamp function is the bridge's own text
        # (optionally with the stamp put back into a `finally`), run through the real dispatch.
        def stamp_function(mutated: bool):
            match = re.search(r"^def _encode_text_via_child\(.*?(?=^\S)", bridge_source, re.S | re.M)
            if match is None:
                return None
            text = match.group(0)
            if mutated:
                block = re.search(r"^    if job_id:  [^\n]*Z-546[^\n]*\n(?:        [^\n]*\n)+", text, re.M)
                if block is None:
                    raise ValueError("stamp block not found")
                moved = "    finally:\n" + "".join("    " + line + "\n" for line in block.group(0).splitlines())
                text = text.replace(block.group(0), moved, 1)
            namespace = dict(vars(engine_bridge))
            exec(compile(text, "_encode_text_via_child", "exec"), namespace)          # noqa: S102 - this repo's own text, possibly edited by a mutant
            return namespace["_encode_text_via_child"]

        def failed_child_then_retry(fn):
            """(stamp left by the failed child, reads of the retry's dispatch, series of the retry). The retry is a warm dispatch of the same job id."""
            if fn is None:
                return None, -1, None
            original = engine_bridge._encode_text_via_child
            engine_bridge._encode_text_via_child = fn
            child_mode["fails"] = True
            engine_bridge._CHILD_EXITED_AT.clear()
            try:
                try:
                    state["cold"] = True
                    fn(FAMILY, "a harbour", "", None, job_id="z556_retry")
                    return None, -1, None
                except engine_bridge.HybridStagingRefused:
                    pass                                                           # the failed job ended here, as it does for its caller
                stamp = "z556_retry" in engine_bridge._CHILD_EXITED_AT
                child_mode["fails"] = False
                plan, reads = dispatch("z556_retry", cold=False)
                return stamp, reads, plan.get("desktop_series")
            finally:
                engine_bridge._encode_text_via_child = original
                child_mode["fails"] = False
                engine_bridge._CHILD_EXITED_AT.clear()

        fixed_fn = stamp_function(False)
        stamp, retry_reads, retry_series = failed_child_then_retry(fixed_fn)
        check("F1 (Z-556 a). a child that FAILED leaves no stamp, and a later dispatch of the same job id reads the desktop once and records no series",
              stamp is False and retry_reads == 1 and not retry_series, f"stamp left {stamp}; reads {retry_reads}; series {retry_series}")
        try:
            mutant_fn = stamp_function(True)
            m_stamp, m_reads, m_series = failed_child_then_retry(mutant_fn)
        except Exception as exc:                                                      # noqa: BLE001
            m_stamp, m_reads, m_series = None, -1, f"{type(exc).__name__}: {exc}"
        check("F2 MUTANT (Z-556 a): the stamp written in a `finally` again: turns F1 red (a stamp is left and the retry settles, four reads)",
              m_stamp is True and m_reads == 4, f"stamp left {m_stamp}; reads {m_reads}; series {m_series}")
        ok_before = "z556_ok" in engine_bridge._CHILD_EXITED_AT
        engine_bridge._encode_text_via_child(FAMILY, "a harbour", "", None, job_id="z556_ok")
        check("F3 (Z-556 a). a child that ended NORMALLY still leaves its stamp (the cold job's settle is not lost)",
              not ok_before and "z556_ok" in engine_bridge._CHILD_EXITED_AT, f"stamp present {'z556_ok' in engine_bridge._CHILD_EXITED_AT}")
        engine_bridge._CHILD_EXITED_AT.pop("z556_ok", None)

        # Z-556 (b): a cold job whose cancel flag is already set reads once, through the real dispatch (the mock core ends such a job at once)
        cancelled = threading.Event()
        cancelled.set()
        state["cold"] = True
        counter.reset()
        wrapper_seen.clear()
        routing.connected_core_capabilities(refresh=True)
        try:
            engine_bridge.dispatch_generate({"job_id": "z556_cancel", "model_id": MODEL_ID, "prompt": "p", **JOB}, emit=lambda e: None, hardware=HARDWARE, cancel_flag=cancelled)
        except Exception:                                                              # noqa: BLE001 - a cancelled job may end in an exception; the reads are what is measured
            pass
        check("G1 (Z-556 b). a COLD job whose cancel flag is already set reads the desktop once (the settle is skipped, no 4.5 s before the core connects)",
              counter.reads == 1 and wrapper_seen.get("exited_at") is not None, f"reads {counter.reads}")

        # section 2: the function on scripted counters, and the mutants
        failures = scripted_failures(bridge_source)
        check("S. _bank_desktop_reading on scripted counters: falls then settles (4 reads), a flat desktop reads 4 times, a fall then a flat pair settles at 3, a PLATEAU is read through, keeps falling (stops at 4), "
              "rising accepted at once (2), warm reads once with no series, a counter that cannot be read ends it (1), the series records [seconds, MB] per read; "
              "Z-556: an already cancelled job reads once (C1), a flag set during the settle takes no further read (C2), a flag never set changes nothing (C3)",
              not failures, "; ".join(failures[:3]))
        for name, mutate in MUTANTS:
            try:
                mutant_failures = scripted_failures(bridge_source, mutate) if "def _bank_desktop_reading" in bridge_source else ["no function to mutate"]
            except ValueError as exc:
                mutant_failures = [str(exc)]
            check(f"{name}: turns the scripted cases red", bool(mutant_failures) and "no function" not in mutant_failures[0] and "mutant text not found" not in mutant_failures[0]
                  if "def _bank_desktop_reading" in bridge_source else False, "; ".join(mutant_failures[:2]) or "SURVIVED")
        check("the dispatch hands the plan the settled reading (the plan's desktop_mb= comes from _bank_desktop_reading with cold_since for a job that ran a child)",
              re.search(r"_bank_desktop_reading\(family, cold_since=cold_since, cancel_flag=cancel_flag\)", bridge_source) is not None   # Z-556: the job's cancel flag goes in
              and re.search(r"desktop_mb=desktop_mb\)", bridge_source) is not None
              and re.search(r"_CHILD_EXITED_AT\.pop\(", bridge_source) is not None)

        # section 3 (Z-555): ci_check.py runs this probe in stage 15, and a missing, red or hung probe fails the stage
        ci_source = (HERE / "ci_check.py").read_text(encoding="utf-8", errors="replace")
        check("W1. stage 15 (check_gateway_pins) calls _check_bank_cold_encode_probe and returns False when it says False",
              stage_runs_probe(ci_source) and not stage_runs_probe(ci_source.replace("if not _check_bank_cold_encode_probe():", "if False:")),
              "the call in check_gateway_pins, and a copy without it reads red")
        stand_in = scratch / "ci_stand_in"
        kinds = {"missing": None, "red": "import sys\nprint('probe: 1 failed')\nsys.exit(1)\n", "green": "print('probe: GREEN')\n", "hang": "import time\ntime.sleep(60)\n"}
        for kind, body in kinds.items():
            ops = stand_in / kind / "tools" / "ops"
            ops.mkdir(parents=True)
            if body is not None:
                (ops / "probe_bank_desktop_cold_encode.py").write_text(body, encoding="utf-8")
        answers = stage_answers(ci_source, stand_in)
        check("W2. the stage's check answers False for a missing probe (and says it is missing), False for a red one (exit 1), False for one that hangs past its timeout, True for a green one",
              answers == answers_expected(), str(answers))
        for name, old, new in (("W3 MUTANT: the missing-file test removed", "    if not probe.is_file():\n", "    if False:\n"),
                               ("W4 MUTANT: the exit code not judged", "    if res.returncode != 0:\n", "    if False:\n"),
                               ("W5 MUTANT: a timeout read as a pass", "        log(f\"probe_bank_desktop_cold_encode.py: exceeded {timeout_s} s and was killed\", ok=False)\n        return False\n",
                                "        return True\n")):
            head, marker, body = ci_source.partition("def _check_bank_cold_encode_probe(")          # the mutant is applied inside this function only
            seen = body.count(old) if marker and old in body else 0
            mutated = head + marker + body.replace(old, new, 1) if seen else ci_source
            try:
                wrong = stage_answers(mutated, stand_in) if seen else {}
            except Exception as exc:                                              # noqa: BLE001
                wrong = {"error": f"{type(exc).__name__}: {exc}"}
            check(f"{name}: turns W2 red", bool(seen) and wrong != answers_expected(), f"answers {wrong}" if seen else "mutant text not found")
    except Exception as exc:                                                  # noqa: BLE001 - a probe reports, it does not crash
        check("the probe ran through dispatch_generate over the mock core", False, f"{type(exc).__name__}: {exc}")
    finally:
        encode_child.run_child = real_run_child
        engine_bridge.hybrid_prestage = real_prestage
        rocm_pacing.desktop_dedicated_mb = original_reader
        config.NATIVE_RESIDENT_BUDGET_PINNED, config.VRAM_DEDICATED_CAP_MB = original_pinned, original_cap
        os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
        mock.stop()
        shutil.rmtree(scratch, ignore_errors=True)

    failed = [r for r in results if not r["pass"]]
    print(f"probe_bank_desktop_cold_encode: {len(results) - len(failed)} passed, {len(failed)} failed"
          + (" - RED: " + "; ".join(r["check"].split('.')[0].split(':')[0] for r in failed) if failed else " - GREEN"), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
