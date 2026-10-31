#!/usr/bin/env python3
"""Acceptance run for `zethus-core serve`: the native core hosting the gateway's pipes.

It starts the real binary, waits for its one-line ready report, and puts the gateway's own tools to it:

  1. the ready line says what the gateway needs to hear (engine_kind native_core, the gateway's protocol version, the pipes);
  2. tools/ops/probe_core_live.py            handshake both channels, golden frames, ping/pong;
  3. tools/ops/probe_core_live.py --generate the full event stream of one job, to job_released;
  4. a second `serve` on the same names is refused (the first pipe instance is exclusive);
  5. the gateway's own client (backend/app/engine/ipc/native_client.py): handshake, capabilities, a
     generate end to end, a cancel mid-job, a SETTINGS command the one-profile rule refuses;
  6. tools/ops/probe_ipc_protocol.py         the wire differential (its live leg is reported as it is);
  7. SHUTDOWN over the wire: the core stops itself, exit code 0, and the pipe names are gone.

What this proves, and what it does not: the core answers the protocol correctly and runs its conformance
workload (one verified GEMM per step through the backend plugin). It produces no media, and no model family
is routed to it. The receipt says so.

Usage:
    python native/tools/verify_core_serve.py [--preset windows-msvc-release] [--exe PATH]
                                              [--base zethus-core] [--no-receipt]

Exit: 0 every step passed; 1 a step failed; 2 nothing to run (no binary, names already served).
The receipt goes to outputs/receipts/native_core_serve_<stamp>.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
OPS = ROOT / "tools" / "ops"
RECEIPTS = ROOT / "outputs" / "receipts"

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:  # pragma: no cover - a console that cannot be reconfigured keeps its default
    pass


def tail(text: str, lines: int = 25) -> str:
    kept = text.strip().splitlines()[-lines:]
    return "\n".join(kept)


def protocol_text() -> str:
    """The protocol version the gateway's codec speaks (backend/app/engine/ipc/protocol.py). The core must
    advertise the same one: a literal here went stale at 1.3 (Z-175), the constant on the other side cannot."""
    if str(BACKEND) not in sys.path:
        sys.path.insert(0, str(BACKEND))
    from app.engine.ipc import protocol as P
    return f"{P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}"


class Receipt:
    def __init__(self) -> None:
        self.steps: list[dict] = []

    def add(self, name: str, status: str, detail: str = "", **extra) -> bool:
        record = {"name": name, "status": status, "detail": detail}
        record.update(extra)
        self.steps.append(record)
        mark = {"PASS": "PASS", "FAIL": "FAIL", "SKIP": "SKIP"}[status]
        print(f"[{mark}] {name}" + (f": {detail}" if detail else ""))
        return status == "PASS"

    @property
    def failed(self) -> bool:
        return any(s["status"] == "FAIL" for s in self.steps)


def git_state() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ""
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_paths": len([l for l in run("status", "--porcelain").splitlines() if l.strip()])}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_exe(preset: str, explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.is_file() else None
    name = "zethus-core.exe" if os.name == "nt" else "zethus-core"
    path = ROOT / "Temp" / "build" / preset / "bin" / name
    return path if path.is_file() else None


def endpoints(base: str) -> tuple[str, str]:
    if os.name == "nt":
        return rf"\\.\pipe\{base}-control", rf"\\.\pipe\{base}-events"
    return f"/tmp/{base}-control.sock", f"/tmp/{base}-events.sock"


def served(path: str) -> bool:
    """True when something already answers at the endpoint."""
    sys.path.insert(0, str(BACKEND))
    from app.engine.ipc import transport
    try:
        transport.connect(path, 0.3).close()
        return True
    except Exception:
        return False


def run_tool(receipt: Receipt, name: str, argv: list[str], env: dict, timeout: float,
             must_find_pass: bool = True) -> bool:
    started = time.monotonic()
    try:
        done = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout)
        text = (done.stdout or "") + (done.stderr or "")
        code = done.returncode
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return receipt.add(name, "FAIL", f"timed out after {timeout:.0f}s", output_tail=tail(out))
    seconds = round(time.monotonic() - started, 2)
    tags = {tag: sum(1 for line in text.splitlines() if line.lstrip().startswith(f"[{tag}]")) for tag in ("PASS", "FAIL", "SKIP")}
    ok = code == 0 and tags["FAIL"] == 0 and (not must_find_pass or tags["PASS"] > 0) and (not must_find_pass or tags["SKIP"] == 0)
    detail = f"exit {code}, {tags['PASS']} pass, {tags['FAIL']} fail, {tags['SKIP']} skip, {seconds}s"
    return receipt.add(name, "PASS" if ok else "FAIL", detail, command=argv[1:], exit_code=code, seconds=seconds,
                       counts=tags, output_tail=tail(text, 40))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", default="windows-msvc-release", help="build tree to take zethus-core from")
    parser.add_argument("--exe", help="path of zethus-core (overrides --preset)")
    parser.add_argument("--base", default=os.environ.get("ZETHUS_CORE_PIPE_BASE", "zethus-core"),
                        help="pipe base name the core serves on (default zethus-core, the gateway's default)")
    parser.add_argument("--no-receipt", action="store_true", help="do not write a receipt file")
    args = parser.parse_args()

    exe = find_exe(args.preset, args.exe)
    if exe is None:
        print(f"[SETUP] no zethus-core binary for preset {args.preset!r}; build it first: "
              f"pwsh native/tools/build.ps1 -Preset {args.preset}")
        return 2
    control, events = endpoints(args.base)
    if served(control) or served(events):
        print(f"[SETUP] something already serves {control} / {events}; stop it or pass --base")
        return 2

    receipt = Receipt()
    env = dict(os.environ)
    env["ZETHUS_CORE_PIPE_BASE"] = args.base
    env.pop("ZETHUS_CORE_TOKEN", None)
    env["PYTHONIOENCODING"] = "utf-8"
    started_at = dt.datetime.now()
    print(f"== zethus-core serve acceptance ({exe}) ==")

    proc = subprocess.Popen([str(exe), "serve", "--pipe-base", args.base], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    lines: "queue.Queue[str]" = queue.Queue()
    stderr_lines: list[str] = []
    threading.Thread(target=lambda: [lines.put(l) for l in proc.stdout], daemon=True).start()
    threading.Thread(target=lambda: [stderr_lines.append(l.rstrip()) for l in proc.stderr], daemon=True).start()
    ready: dict = {}
    exit_code = None
    try:
        # ---- 1. the ready line ------------------------------------------------------------------
        try:
            first = lines.get(timeout=30)
            ready = json.loads(first)
        except (queue.Empty, ValueError) as exc:
            receipt.add("ready line", "FAIL", f"no usable ready line within 30 s ({type(exc).__name__}); "
                        f"exit={proc.poll()}; stderr: {tail(chr(10).join(stderr_lines), 10)}")
            return finish(receipt, args, exe, ready, None, proc, stderr_lines, started_at)
        problems = []
        want = {"event": "core_ready", "engine_kind": "native_core", "protocol": protocol_text(), "workload": "protocol_conformance",
                "control": control, "events": events, "produces_media": False}
        for key, value in want.items():
            if ready.get(key) != value:
                problems.append(f"{key}={ready.get(key)!r} (wanted {value!r})")
        if ready.get("pid") != proc.pid:
            problems.append(f"pid={ready.get('pid')!r} (the process is {proc.pid})")
        receipt.add("ready line", "FAIL" if problems else "PASS",
                    "; ".join(problems) or f"pid {ready.get('pid')}, backend {ready.get('backend')}, "
                    f"version {ready.get('version')}, commit {ready.get('commit')}, families {ready.get('families')}")
        if problems:
            return finish(receipt, args, exe, ready, None, proc, stderr_lines, started_at)

        # ---- 2/3. the gateway's bring-up walker --------------------------------------------------
        live = [sys.executable, str(OPS / "probe_core_live.py"), "--base", args.base]
        run_tool(receipt, "probe_core_live", live, env, 120)
        run_tool(receipt, "probe_core_live --generate", live + ["--generate"], env, 180)

        # ---- 4. a second core on the same names -------------------------------------------------
        second = subprocess.run([str(exe), "serve", "--pipe-base", args.base], capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=30, cwd=ROOT)
        refused = second.returncode == 1 and "already" in (second.stderr or "")
        receipt.add("second serve on the same names is refused", "PASS" if refused else "FAIL",
                    f"exit {second.returncode}; {tail(second.stderr or '', 3)}")

        # ---- 5. the gateway's own client --------------------------------------------------------
        client_steps(receipt, control, events, ready)

        # ---- 6. the wire differential -----------------------------------------------------------
        run_tool(receipt, "probe_ipc_protocol", [sys.executable, str(OPS / "probe_ipc_protocol.py")], env, 600,
                 must_find_pass=False)

        # ---- 7. SHUTDOWN over the wire ----------------------------------------------------------
        exit_code = shutdown_step(receipt, proc, control, events)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
            receipt.add("cleanup", "FAIL", "the core was still running at the end and was killed")
    return finish(receipt, args, exe, ready, exit_code, proc, stderr_lines, started_at)


def client_steps(receipt: Receipt, control: str, events: str, ready: dict) -> None:
    sys.path.insert(0, str(BACKEND))
    from app.engine.ipc import protocol as P
    from app.engine.ipc.native_client import ZethusCoreClient, JobCancelled
    try:
        client = ZethusCoreClient.connect(control_endpoint=control, event_endpoint=events, timeout_s=10.0)
    except Exception as exc:
        receipt.add("gateway client handshake", "FAIL", f"{type(exc).__name__}: {exc}")
        return
    try:
        caps = client.capabilities
        wanted = {"implementation": "zethus-core", "engine_kind": "native_core", "protocol": protocol_text(), "workload": "protocol_conformance",
                  "produces_media": "false"}
        wrong = [f"{k}={caps.get(k)!r}" for k, v in wanted.items() if caps.get(k) != v]
        overclaim = [f"{k}={v}" for k, v in caps.items() if v in ("e2e_verified", "production_enabled")]
        receipt.add("gateway client handshake", "FAIL" if (wrong or overclaim) else "PASS",
                    "; ".join(wrong + [f"overclaims {o}" for o in overclaim]) or
                    f"epoch {client.capability_epoch}, {len(caps)} capabilities, peer {client.peer}",
                    capabilities=caps)

        try:
            pong = client.send_ping(4242, timeout_s=10.0)
            receipt.add("ping -> pong", "PASS" if pong.get("nonce") == 4242 else "FAIL", f"{pong}")
        except Exception as exc:
            receipt.add("ping -> pong", "FAIL", f"{type(exc).__name__}: {exc}")

        events_seen: list[str] = []
        try:
            result = client.run_generate({"model_id": "conformance", "prompt": "acceptance", "steps": 3, "seed": 11,
                                          "resolution": "640x384", "frames": 17},
                                         emit=lambda e: events_seen.append(str(e.get("event"))), timeout_s=60.0)
            honest = (result.get("workload") == "protocol_conformance" and result.get("produced_media") is False
                      and result.get("qualification") == "build_verified")
            receipt.add("generate end to end", "PASS" if honest else "FAIL",
                        f"events {events_seen}; result workload={result.get('workload')!r} "
                        f"produced_media={result.get('produced_media')!r} qualification={result.get('qualification')!r}",
                        result=result)
        except Exception as exc:
            receipt.add("generate end to end", "FAIL", f"{type(exc).__name__}: {exc}; events {events_seen}")

        # a cancel mid-job: a long job, cancelled once its first step is in
        cancel_flag = threading.Event()
        steps_in = threading.Event()

        def watch(event: dict) -> None:
            if event.get("event") == "step_progress":
                steps_in.set()

        def cancel_soon() -> None:
            if steps_in.wait(30):
                cancel_flag.set()

        threading.Thread(target=cancel_soon, daemon=True).start()
        try:
            client.run_generate({"model_id": "conformance", "prompt": "cancel me", "steps": 500, "seed": 3,
                                 "resolution": "640x384", "frames": 17}, emit=watch, cancel_flag=cancel_flag, timeout_s=60.0)
            receipt.add("cancel mid-job", "FAIL", "a 500-step job ended without being cancelled")
        except JobCancelled as exc:
            latency = getattr(exc, "cancel_latency_ms", None)
            receipt.add("cancel mid-job", "PASS", f"job_cancelled, cancel_latency_ms={latency}", cancel_latency_ms=latency)
        except Exception as exc:
            receipt.add("cancel mid-job", "FAIL", f"{type(exc).__name__}: {exc}")
    finally:
        client.close()

    # SETTINGS for a profile other than the one this core runs is refused, by REJECT, and a REJECT ends the
    # gateway client's session (the gateway treats any control-channel REJECT as fatal): a fresh client for it.
    try:
        probe = ZethusCoreClient.connect(control_endpoint=control, event_endpoint=events, timeout_s=10.0)
    except Exception as exc:
        receipt.add("profile 1 is refused by name", "FAIL", f"could not reconnect: {exc}")
        return
    try:
        probe.send_settings(memory_profile=1)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and probe._control_error is None:  # noqa: SLF001 - reading the client's own flag
            time.sleep(0.05)
        error = probe._control_error  # noqa: SLF001
        refused = error is not None and "CAPABILITY_MISSING" in str(error).upper() and "Profile 4" in str(error)
        receipt.add("profile 1 is refused by name", "PASS" if refused else "FAIL", str(error))
    finally:
        probe.close()


def shutdown_step(receipt: Receipt, proc: subprocess.Popen, control: str, events: str) -> int | None:
    sys.path.insert(0, str(BACKEND))
    from app.engine.ipc.native_client import ZethusCoreClient
    try:
        client = ZethusCoreClient.connect(control_endpoint=control, event_endpoint=events, timeout_s=10.0)
        client.request_shutdown()
        stopped = client.pump_until(lambda e: e.get("event") == "worker_stopped", timeout_s=15.0,
                                    timeout_message="worker_stopped")
        receipt.add("SHUTDOWN is announced as worker_stopped", "PASS", f"{stopped}")
        client.close()
    except Exception as exc:
        receipt.add("SHUTDOWN is announced as worker_stopped", "FAIL", f"{type(exc).__name__}: {exc}")
    try:
        code = proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        receipt.add("core exits after SHUTDOWN", "FAIL", "still running 20 s after SHUTDOWN")
        return None
    receipt.add("core exits after SHUTDOWN", "PASS" if code == 0 else "FAIL", f"exit code {code}")
    gone = not served(control) and not served(events)
    receipt.add("pipe names are free again", "PASS" if gone else "FAIL", f"{control}, {events}")
    return code


def finish(receipt: Receipt, args, exe: Path, ready: dict, exit_code, proc, stderr_lines: list[str], started_at: dt.datetime) -> int:
    result = "FAIL" if receipt.failed or not receipt.steps else "PASS"
    passed = sum(1 for s in receipt.steps if s["status"] == "PASS")
    print(f"\n== {result}: {passed}/{len(receipt.steps)} steps passed ==")
    document = {
        "schema": "zethus.native.core_serve_check/1",
        "created": started_at.isoformat(timespec="seconds"),
        "result": result,
        "what_this_proves": "the native core hosts the gateway's pipes, speaks IPC v1.0 and runs its conformance workload; "
                            "it does not produce media and no model family is routed to it",
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "git": git_state(),
        "binary": {"path": str(exe), "size": exe.stat().st_size, "sha256": sha256_of(exe)},
        "pipe_base": args.base,
        "ready_line": ready,
        "core_exit_code": exit_code,
        "steps": receipt.steps,
        "core_stderr_tail": tail("\n".join(stderr_lines), 40),
    }
    if not args.no_receipt:
        RECEIPTS.mkdir(parents=True, exist_ok=True)
        target = RECEIPTS / f"native_core_serve_{started_at.strftime('%Y%m%d-%H%M%S')}.json"
        target.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        print(f"receipt: {target.relative_to(ROOT)}")
    return 0 if result == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
