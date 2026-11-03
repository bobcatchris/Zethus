"""Z-339: drive the generation runner's run() end to end, from the repo root, on canned events.

The 13:36 failure (Z-333's first window start) was a bare ``from app import config`` inside
``run()``: the probe of the day imported the module and pinned the words, so importing never
touched the line and every live job died after the core had finished, before its receipt
existed. This probe starts a FRESH interpreter with the repo root as cwd (where ``app`` is
not importable), points the real runner at a stub gateway that serves the health read, takes
the dispatch and streams canned telemetry, and requires the receipt on disk with the spill
check's line computed. Two mutants of the runner - the bare import put back, and
``backend_config`` with its sys.path insert dropped - must each die with ModuleNotFoundError
and write no receipt. CPU only; nothing on the card.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "tools" / "ops" / "run_generation_test.py"
SCRATCH = ROOT / "Temp" / "qa_z339"
JOB_ID = "z339_stub_job"
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

STEP = {"event": "step_progress", "job_id": JOB_ID, "status": "denoising", "step": 1, "total_steps": 2,
        "step_time_s": 0.1, "step_time_raw_s": 0.1, "vram_dedicated_mb": 1234.0, "vram_shared_mb": 0.0}
CANNED = {
    "complete": [
        {"event": "job_started", "job_id": JOB_ID}, STEP,
        {"event": "job_completed", "job_id": JOB_ID, "result": {}, "wall_s": 0.1},
        {"event": "job_released", "job_id": JOB_ID},
    ],
    "error": [
        {"event": "job_started", "job_id": JOB_ID}, STEP,
        {"event": "job_failed", "job_id": JOB_ID, "error": "Z-339 canned failure: the stub refused the job"},
        {"event": "job_released", "job_id": JOB_ID},
    ],
    "cancel": [  # the tail is sent once the runner's cancel POST lands (see Stub._ws)
        {"event": "job_started", "job_id": JOB_ID}, STEP,
    ],
}
CANCEL_TAIL = [
    {"event": "job_cancelled", "job_id": JOB_ID, "result": {}},
    {"event": "job_released", "job_id": JOB_ID},
]

RESULTS: list[tuple[str, bool, str]] = []



def keep_or_drop(files, ok: bool) -> list[str]:
    """Z-379: a receipt from a case that PASSED is scratch; a receipt from a case that FAILED is evidence.

    The 23:40:32 red left a sentence and no file because this probe deleted its receipts whether the case passed or
    not. A red's receipt is now kept and its path printed, so the next red names its first failing check from the
    artifact rather than from memory. Returns the kept file names.
    """
    kept: list[str] = []
    for f in files:
        if ok:
            f.unlink(missing_ok=True)
        else:
            kept.append(str(f))
    return kept


def _check_keep_rule(tmp: Path) -> bool:
    """The rule's own test: a red keeps its file, a green drops it. Runs on two scratch files, no runner, no card."""
    red = tmp / "keep_rule_red.json"
    green = tmp / "keep_rule_green.json"
    tmp.mkdir(parents=True, exist_ok=True)
    for f in (red, green):
        f.write_text("{}", encoding="utf-8")
    kept = keep_or_drop([red], ok=False)
    dropped = keep_or_drop([green], ok=True)
    red_kept = red.exists()
    green_gone = not green.exists()
    ok = red_kept and green_gone and kept == [str(red)] and dropped == []
    print(f"    keep-rule self-check: red kept {red_kept}, green gone {green_gone} (before the scratch is cleared)")
    red.unlink(missing_ok=True)          # the test's own scratch goes after the check, not before it
    return ok


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


# ------------------------------------------------------------------ the stub gateway
class Stub:
    def __init__(self, scenario: str = "complete") -> None:
        self.scenario = scenario
        self.posted = threading.Event()
        self.cancel_seen = threading.Event()
        self.httpd: ThreadingHTTPServer | None = None

    def start(self) -> str:
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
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
                    self._json({"status": "ok", "gpu": "Z-339 stub", "torch": "stub", "rocm_hip": "stub",
                                "limits": {"vram_dedicated_cap_mb": 20876, "vram_shared_limit_mb": 0.0,
                                           "vram_shared_accounting": "stub", "vram_shared_floor_mb": 256.0,
                                           "vram_shared_allowance_mb": 336.0}})
                elif self.path.startswith("/api/v1/jobs/"):
                    self._json({"status": "running"})
                else:
                    self._json({}, 404)

            def do_POST(self):
                if self.path == "/api/v1/generate":
                    length = int(self.headers.get("Content-Length") or 0)
                    self.rfile.read(length)
                    stub.posted.set()
                    self._json({"job_id": JOB_ID, "status": "queued"})
                elif self.path == "/api/v1/cancel":
                    length = int(self.headers.get("Content-Length") or 0)
                    self.rfile.read(length)
                    stub.cancel_seen.set()
                    self._json({"status": "cancelling"})
                else:
                    self._json({}, 404)

            def _ws(self):
                key = self.headers.get("Sec-WebSocket-Key", "")
                accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
                self.connection.sendall(
                    ("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                     f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode())
                self.close_connection = True
                conn = self.connection
                conn.settimeout(120)
                stub.posted.wait(timeout=60)
                for evt in CANNED[stub.scenario]:
                    self._frame(conn, json.dumps(evt).encode())
                    time.sleep(0.15)
                if stub.scenario == "cancel":
                    stub.cancel_seen.wait(timeout=60)
                    for evt in CANCEL_TAIL:
                        self._frame(conn, json.dumps(evt).encode())
                        time.sleep(0.15)
                try:  # answer pings, leave on close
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
                        payload = b""
                        while len(payload) < ln:
                            chunk = conn.recv(ln - len(payload))
                            if not chunk:
                                return
                            payload += chunk
                        if mask:
                            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
                        if op == 0x8:
                            return
                        if op == 0x9:
                            self._frame(conn, payload, opcode=0xA)
                except (OSError, socket.timeout):
                    return

            @staticmethod
            def _frame(conn, payload: bytes, opcode: int = 0x1) -> None:
                head = bytes([0x80 | opcode])
                if len(payload) < 126:
                    head += bytes([len(payload)])
                elif len(payload) < 65536:
                    head += bytes([126]) + len(payload).to_bytes(2, "big")
                else:
                    head += bytes([127]) + len(payload).to_bytes(8, "big")
                conn.sendall(head + payload)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def stop(self) -> None:
        if self.httpd:
            self.httpd.shutdown()


def drive(runner: Path, tag: str, scenario: str = "complete", extra: tuple = ()) -> tuple[subprocess.CompletedProcess, list[Path]]:
    stub = Stub(scenario)
    base = stub.start()
    try:
        try:
            from tools.ops.gpu_yield import run_command_excluding_yield
        except ImportError:
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from tools.ops.gpu_yield import run_command_excluding_yield
        proc = run_command_excluding_yield(
            [sys.executable, str(runner), "--base", base, "--model", "z339-stub", "--resolution", "256x192",
             "--frames", "17", "--steps", "2", "--tag", tag, "--timeout", "90", "--wait-ready", "30", *extra],
            cwd=ROOT, timeout_s=420, capture_output=True, text=True)
    finally:
        stub.stop()
    return proc, sorted((ROOT / "outputs" / "receipts").glob(f"*_{tag}_*.json"))


def main() -> int:
    print("Z-339: the runner's run() driven from the repo root on canned events")
    # Z-379: the keep rule is itself checked first, because everything below depends on a red keeping its evidence
    check("Z-379: a red's receipt is kept and a green's is dropped (the keep rule)",
          _check_keep_rule(SCRATCH), "the rule that would have saved the 23:40:32 receipt")


    # A: the real runner, fresh interpreter, repo root as cwd
    before = len(RESULTS)
    proc, receipts = drive(RUNNER, "z339live")
    out = proc.stdout + proc.stderr
    check("A: no ModuleNotFoundError on the live path", "ModuleNotFoundError" not in out,
          out.strip().splitlines()[-1][:160] if out.strip() else "no output")
    check("A: the receipt exists", len(receipts) == 1, ", ".join(p.name for p in receipts))
    if receipts:
        receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
        check("A: the receipt records the canned completion", receipt.get("outcome") == "job_completed",
              str(receipt.get("outcome")))
        spill = [c for c in receipt.get("checks", []) if c.get("name") == "shared GPU memory spill == 0.0 MB"]
        check("A: the spill check computed the core's judged figure (backend_config() ran)",
              bool(spill) and "the core's judged figure is" in spill[0].get("detail", ""),
              (spill[0].get("detail", "")[:140] if spill else "check absent"))
    keep_or_drop(receipts, ok=all(ok for _n, ok, _d in RESULTS[before:]))

    # A2: a job that ends in a named error
    before = len(RESULTS)
    proc, receipts = drive(RUNNER, "z339err", scenario="error")
    check("A2: the receipt exists for the failed job", len(receipts) == 1,
          ", ".join(p.name for p in receipts))
    if receipts:
        receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
        check("A2: the outcome is the failure and the error is the canned name",
              receipt.get("outcome") == "job_failed" and "Z-339 canned failure" in str(receipt.get("error")),
              f"outcome={receipt.get('outcome')} error={receipt.get('error')}")
    keep_or_drop(receipts, ok=all(ok for _n, ok, _d in RESULTS[before:]))

    # A3: a job that is cancelled on its first denoise step
    before = len(RESULTS)
    proc, receipts = drive(RUNNER, "z339can", scenario="cancel", extra=("--cancel-at", "denoising:1"))
    check("A3: the receipt exists for the cancelled job", len(receipts) == 1,
          ", ".join(p.name for p in receipts))
    if receipts:
        receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
        cancel = receipt.get("cancel") or {}
        check("A3: the outcome is cancelled and the cancel is on the receipt with its landing",
              receipt.get("outcome") == "job_cancelled" and cancel.get("requested") == "denoising:1"
              and cancel.get("seconds_to_terminal_event") is not None,
              f"outcome={receipt.get('outcome')} cancel={ {k: cancel.get(k) for k in ('requested', 'seconds_to_terminal_event')} }")
    keep_or_drop(receipts, ok=all(ok for _n, ok, _d in RESULTS[before:]))

    # B and C: the two mutants, each in Temp beside an outputs tree of its own
    SCRATCH.mkdir(parents=True, exist_ok=True)
    src = RUNNER.read_text(encoding="utf-8")
    mutants = {
        "bare-import": ("_config = backend_config()", "from app import config as _config"),
        "no-syspath-insert": ("        sys.path.insert(0, str(backend))", "        pass  # mutant: insert dropped"),
    }
    for name, (old, new) in mutants.items():
        assert old in src, f"mutant anchor missing from the runner: {old!r}"
        mpath = SCRATCH / f"runner_{name}.py"
        mpath.write_text(src.replace(old, new, 1), encoding="utf-8")
        before = len(RESULTS)
        proc, receipts = drive(mpath, f"z339{name.replace('-', '')}")
        out = proc.stdout + proc.stderr
        check(f"mutant {name}: dies with the ModuleNotFoundError the live job met",
              "ModuleNotFoundError: No module named 'app'" in out,
              out.strip().splitlines()[-1][:160] if out.strip() else "no output")
        check(f"mutant {name}: writes no receipt", not receipts,
              ", ".join(p.name for p in receipts))
        keep_or_drop(receipts, ok=all(ok for _n, ok, _d in RESULTS[before:]))

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"self-test: {'all caught' if not failed else 'MISSED: ' + ', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
