"""Z-546 probe: the bank plan's 'desktop' reading after a cold text encode.

The cold text encode runs in a child process (Z-343). The bridge reads the desktop's share of the card for the bank plan
(`engine_bridge._bank_desktop_mb` -> `rocm_pacing.desktop_dedicated_mb`) right after `hybrid_prestage` returns, which is within about a
second of the child's exit. On W7 job 1 (the one cold job among 18 receipts with both figures) `bank_plan.desktop_mb_at_plan` read
6,042.2 MB against 2,758.2 at the job's start and 2,585.7 on the next job: the child's 3.3 GB was still on the counter, so the plan cut the
cap from 18,714.3 to 15,257.8 MB and the resident blocks from 39 to 31 on the same family, tokens and reference peak.

CPU only, no torch, no GPU, no model. It runs the REAL `engine_bridge.dispatch_generate` over the Python mock core with:

  * a fake child: a real process, started through the real `encode_child.run_child` and the real `_encode_text_via_child` (the fake-child
    contract of probe_encode_child.py: `popen` replaced by a script that sleeps and writes a result), so the child really exits;
  * a fake counter in place of `rocm_pacing.desktop_dedicated_mb`: the BASE desktop, plus the child's megabytes while the child lives and
    for LINGER_S seconds after it exits (the counter's own lag: the rows of a dead process leave it late).

Checks (the first block is the harness's own honesty; the second is the row's question):

  H1  the fake counter reads base before the child, base + child while it lives, base + child just after the exit, base after the linger
  H2  the fake child really exited before the plan read (the wrapper saw a return code), so the lag is the counter's and not a live child's
  A   a WARM job (no child): the plan's reading equals the base: the control
  B   a COLD job: the plan's reading equals the base within NOISE_MB                      <- RED on today's code
  C   a COLD job's bank (blocks, budget) equals the warm job's, same family, frames and size   <- RED on today's code
  D   the harness can go green: the same cold job with the plan read after the counter has settled (the second of the two fixes the row names,
      modelled by waiting out the linger) reads the base and the warm job's bank. This is not the fix; it is the proof that B and C measure the
      plan's reading and nothing else.

Run:  python tools/ops/probe_bank_desktop_cold_encode.py
Exit: 0 every check passed; 1 a check failed (today's code: B and C).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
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
LINGER_S = 3.0                     # how long the dead child's rows stay on the counter (a few seconds)
CHILD_RUN_S = 0.4                  # the fake child's life
NOISE_MB = 50.0                    # the counter's own noise: two reads of an idle desktop differ by about this much
JOB = {"frames": 721, "resolution": "832x512", "steps": 2}

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


class FakeCounter:
    """The adapter-wide dedicated counter less this process and the core: BASE, plus the child's megabytes while it lives and LINGER_S after."""

    def __init__(self) -> None:
        self.child_started: float | None = None
        self.child_exited: float | None = None

    def reset(self) -> None:
        self.child_started = self.child_exited = None

    def read(self) -> float:
        now = time.monotonic()
        if self.child_started is not None and self.child_exited is None:
            return BASE_MB + CHILD_MB
        if self.child_exited is not None and now - self.child_exited < LINGER_S:
            return BASE_MB + CHILD_MB
        return BASE_MB


def main() -> int:
    if os.name != "nt":
        print("[SKIP] the bank's desktop reading exists on Windows only (_bank_desktop_mb returns None elsewhere)")
        return 0
    from app import config
    from app.engine import encode_child, engine_bridge, rocm_pacing
    from app.engine.ipc import mock_core, routing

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

    def launcher(cmd, **kwargs):
        return subprocess.Popen([sys.executable, str(child_script), cmd[-1]], **kwargs)

    real_run_child = encode_child.run_child

    def fake_run_child(*args, **kwargs):
        counter.child_started, counter.child_exited = time.monotonic(), None
        try:
            return real_run_child(*args, popen=launcher, **kwargs)          # the real run_child, the real wait, the real result read
        finally:
            counter.child_exited = time.monotonic()
            wrapper_seen["exited_at"] = counter.child_exited

    state = {"cold": True, "settle": False}
    real_prestage = engine_bridge.hybrid_prestage

    def prestage(job, *, emit, **_kwargs):
        # the real cold path from `_encode_text_hidden_states_worker` on: `_encode_text_via_child`, which spawns and waits for the child
        # (the worker's own entry imports torch; a warm job has the encoder resident and runs no child)
        if state["cold"]:
            engine_bridge._encode_text_via_child(FAMILY, "a harbour", "", None, job_id=job.get("job_id"))
            if state["settle"]:
                time.sleep(LINGER_S + 0.3)                                  # D: the plan is read after the counter has settled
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

    def dispatch(job_id: str, *, cold: bool, settle: bool = False) -> dict:
        state["cold"], state["settle"] = cold, settle
        counter.reset()
        wrapper_seen.clear()
        routing.connected_core_capabilities(refresh=True)
        result = engine_bridge.dispatch_generate({"job_id": job_id, "model_id": MODEL_ID, "prompt": "p", **JOB}, emit=lambda e: None, hardware=HARDWARE)
        return (result or {}).get("bank_plan") or {}

    try:
        # H1: the fake counter itself
        counter.reset()
        before = counter.read()
        counter.child_started = time.monotonic()
        during = counter.read()
        counter.child_exited = time.monotonic()
        just_after = counter.read()
        counter.child_exited = time.monotonic() - LINGER_S - 0.1
        settled = counter.read()
        counter.reset()
        check("H1. the fake counter reads the base before the child, base + child while it lives and just after its exit, the base after the linger",
              (before, during, just_after, settled) == (BASE_MB, BASE_MB + CHILD_MB, BASE_MB + CHILD_MB, BASE_MB), f"{before} {during} {just_after} {settled}")

        warm = dispatch("z546_warm", cold=False)
        check("A. a WARM job (no child): the plan's reading is the base (the control)",
              abs((warm.get("desktop_mb") or -1) - BASE_MB) <= NOISE_MB and warm.get("rule") == "geometry",
              f"plan desktop_mb {warm.get('desktop_mb')} vs base {BASE_MB}; blocks {warm.get('blocks')} budget {warm.get('budget_mb')} cap {warm.get('cap_mb')}")

        cold = dispatch("z546_cold", cold=True)
        exited = wrapper_seen.get("exited_at")
        check("H2. the fake child really exited before the plan was read (the lag is the counter's, not a live child's)",
              exited is not None and cold.get("desktop_mb") is not None, f"exit seen: {exited is not None}")
        check("B. a COLD job: the plan's reading is the base within the counter's noise (the child's megabytes are not the desktop's)",
              abs((cold.get("desktop_mb") or -1) - BASE_MB) <= NOISE_MB,
              f"plan desktop_mb {cold.get('desktop_mb')} vs base {BASE_MB} (+{round((cold.get('desktop_mb') or 0) - BASE_MB, 1)} MB); child {CHILD_MB}")
        check("C. a COLD job's bank equals the warm job's on the same family, frames and size",
              (cold.get("blocks"), cold.get("budget_mb"), cold.get("cap_mb")) == (warm.get("blocks"), warm.get("budget_mb"), warm.get("cap_mb")),
              f"cold blocks {cold.get('blocks')} / budget {cold.get('budget_mb')} / cap {cold.get('cap_mb')} vs warm {warm.get('blocks')} / {warm.get('budget_mb')} / {warm.get('cap_mb')}")

        settled_cold = dispatch("z546_cold_settled", cold=True, settle=True)
        check("D. the harness can go green: a cold job whose plan is read after the counter has settled reads the base and gets the warm job's bank",
              abs((settled_cold.get("desktop_mb") or -1) - BASE_MB) <= NOISE_MB
              and (settled_cold.get("blocks"), settled_cold.get("budget_mb")) == (warm.get("blocks"), warm.get("budget_mb")),
              f"plan desktop_mb {settled_cold.get('desktop_mb')}; blocks {settled_cold.get('blocks')} vs warm {warm.get('blocks')}")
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
          + (" - RED: " + "; ".join(r["check"].split('.')[0] for r in failed) if failed else " - GREEN"), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
