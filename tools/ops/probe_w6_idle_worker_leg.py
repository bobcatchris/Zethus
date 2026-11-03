"""Probe (Z-425 / W6 stack B): `tools/ops/w6_idle_worker_leg.py` against a mock gateway, a mutant for each case.

The mock is a real localhost HTTP server (`/api/v1/system/health`, `PUT /api/v1/settings`, `POST /api/v1/generate`, `POST /api/v1/cancel`) and a
real WebSocket server (`/ws/live`) with the gateway's two behaviours the leg depends on: health reads `degraded` with the DEAD worker's pid after
the idle exit and nothing respawns the worker until a PUT settings or a POST generate arrives (`backend/app/main.py` 1146, 1173, 857, 1255, 1480).
Every wait is a few tenths of a second (`poll_s`, the idle exit, the spawn). No gateway, worker or card is touched; receipts go to a scratch
folder under this tree's `Temp/proof/`.

What this proves (CPU):
  A  a healthy replacement: pids chain (load 100, before 100, after 200), `woke_by` reads the PUT, `put_s` holds the spawn time, `start_wait_s` is
     the POST to `job_started` only (about 0.15 s, not the 0.5 s the PUT took), the outcome is `job_completed`, exit 0, the key set is exactly the
     contract's
  B  a deaf worker (the replacement answers the PUT and the POST and never starts): after `--start-timeout-s` the job is cancelled, `outcome`
     is `no_job_started`, `job_started_seen` false, `start_wait_s` is the stop itself (`--start-timeout-s`, 60.0 in a window), `worker_pid_after` is the replacement's, exit 1
  C  an unchanged pid (the "replacement" has the dead worker's pid): the receipt records 100, 100, 100 faithfully and the console chain says
     after != before is false; the job still completes (the judge row decides, not the helper)
  D  a PUT that answers 503: no POST is sent, `woke_by` null, `outcome` `put_failed_http_503`, exit 2, the file is named `_incomplete`
  E  not the leg: a stack that is not idle with a live worker reads exit 2 and sends nothing; a worker that never exits reads exit 2 and sends nothing
  G  the receipt names its helper: `helper_head` is the 40-character HEAD of the tree it runs from, `helper_dirty` is false on a clean tree, true when a
     tracked file differs from HEAD, false again with only an untracked file, null (never false) when git cannot say, and `helper_sha256` is the file's own
  F  mutants turn it red: the start wait taken from the PUT's send (A), the replacement pid read from the pre-PUT health (A), no cancel after the
     deaf stop (B), `after != before` always true (C), the PUT's status ignored and the POST sent anyway (D)

Run with backend/.venv/Scripts/python.exe (needs the `websockets` package, which the runner uses too).
"""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tempfile
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

failures = 0


def check(ok: bool, label: str, detail: str = "", quiet: bool = False) -> bool:
    global failures
    if not quiet:
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


# ------------------------------------------------------------------------------------------------- the mock
class Scenario:
    def __init__(self, **kw):
        self.idle_exit_after = 0.4       # seconds from the mock's start until the idle worker exits
        self.spawn_delay = 0.5           # what ensure_worker waits inside the waking request
        self.put_status = 200
        self.deaf = False
        self.new_pid = 200
        self.start_delay = 0.15          # POST answered to job_started
        self.run_s = 0.3                 # job_started to job_completed
        self.never_exits = False
        self.busy = False                # health shows an active job at the start
        self.worker_ok_at_start = True
        self.__dict__.update(kw)


class Mock:
    def __init__(self, scenario: Scenario):
        self.s = scenario
        self.t_first_health = None
        self.alive_pid = 100 if scenario.worker_ok_at_start else None
        self.exited = False
        self.log: list[tuple[str, str, float]] = []
        self.lock = threading.Lock()
        self.jobs = 0
        self.loop = None
        self.clients: set = set()
        self.ws_port = 0

    # state
    def health(self) -> dict:
        with self.lock:
            if self.t_first_health is None:            # the idle clock starts at the helper's first read (the load job's end)
                self.t_first_health = time.time()
            if self.alive_pid is not None and not self.exited and not self.s.never_exits and time.time() - self.t_first_health >= self.s.idle_exit_after:
                self.exited = True
            dead = self.exited and self.alive_pid is not None and self.alive_pid == 100 and not getattr(self, "woken", False)
            if self.alive_pid is None:
                return {"status": "degraded", "worker_pid": None, "active_job_id": None}
            return {"status": "degraded" if dead else "ok", "worker_pid": self.alive_pid,
                    "active_job_id": "busy_job" if self.s.busy else None}

    def wake(self) -> None:
        time.sleep(self.s.spawn_delay)
        with self.lock:
            self.woken = True
            self.alive_pid = self.s.new_pid

    def emit(self, event: dict) -> None:
        if self.loop is None:
            return
        payload = json.dumps(event)

        async def send_all():
            for ws in list(self.clients):
                try:
                    await ws.send(payload)
                except Exception:
                    self.clients.discard(ws)
        asyncio.run_coroutine_threadsafe(send_all(), self.loop)

    def job_script(self, job_id: str) -> None:
        if self.s.deaf:
            return
        time.sleep(self.s.start_delay)
        self.emit({"event": "job_started", "job_id": job_id})
        time.sleep(self.s.run_s)
        self.emit({"event": "job_completed", "job_id": job_id, "result": {}})


def make_handler(mock: Mock):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def _send(self, status: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def do_GET(self):
            mock.log.append(("GET", self.path, time.time()))
            if self.path == "/api/v1/system/health":
                self._send(200, mock.health())
            else:
                self._send(404, {})

        def do_PUT(self):
            body = self._body()
            mock.log.append(("PUT", self.path, time.time()))
            if mock.s.put_status != 200:
                self._send(mock.s.put_status, {"detail": "engine worker unavailable"})
                return
            if getattr(mock, "woken", False) is False:
                mock.wake()
            self._send(200, {"status": "queued", **body})

        def do_POST(self):
            body = self._body()
            mock.log.append(("POST", self.path, time.time()))
            if self.path == "/api/v1/generate":
                if getattr(mock, "woken", False) is False:
                    mock.wake()
                with mock.lock:
                    mock.jobs += 1
                    job_id = f"mockjob_{mock.jobs}"
                threading.Thread(target=mock.job_script, args=(job_id,), daemon=True).start()
                self._send(200, {"job_id": job_id, "status": "queued", "echo_model": body.get("model_id")})
            elif self.path == "/api/v1/cancel":
                self._send(200, {"status": "cancel_sent"})
            else:
                self._send(404, {})
    return Handler


def start_mock(scenario: Scenario):
    from websockets.asyncio.server import serve
    mock = Mock(scenario)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(mock))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    ready = threading.Event()

    def ws_thread():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        mock.loop = loop

        async def handler(ws):
            mock.clients.add(ws)
            try:
                await ws.wait_closed()
            finally:
                mock.clients.discard(ws)

        async def go():
            mock.stop_event = asyncio.Event()
            server = await serve(handler, "127.0.0.1", 0)
            mock.ws_port = server.sockets[0].getsockname()[1]
            ready.set()
            await mock.stop_event.wait()
            server.close()
            await server.wait_closed()
        try:
            loop.run_until_complete(go())
        except Exception:
            pass
        finally:
            loop.close()

    mock.ws_thread = threading.Thread(target=ws_thread, daemon=True)
    mock.ws_thread.start()
    ready.wait(10)
    mock.base = f"http://127.0.0.1:{httpd.server_address[1]}"
    mock.ws_url = f"ws://127.0.0.1:{mock.ws_port}/ws/live"
    mock.httpd = httpd
    return mock


def stop_mock(mock: Mock) -> None:
    mock.httpd.shutdown()
    mock.httpd.server_close()
    if mock.loop is not None and getattr(mock, "stop_event", None) is not None:
        mock.loop.call_soon_threadsafe(mock.stop_event.set)
        mock.ws_thread.join(timeout=5)


# ------------------------------------------------------------------------------------------------- driving the helper
SOURCE = (HERE / "w6_idle_worker_leg.py").read_text(encoding="utf-8")
CONTRACT_KEYS = {"load_job_id", "idle_job_id", "load_worker_pid", "worker_pid_before", "worker_pid_after", "woke_by", "put_s",
                 "start_wait_s", "outcome", "error"}
REQUEST = {"model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot", "prompt": "a lighthouse on a grey sea", "frames": 17}


def module_from(source: str, name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__file__ = str(HERE / "w6_idle_worker_leg.py")
    exec(compile(source, mod.__file__, "exec"), mod.__dict__)
    return mod


def drive(mod, scenario: Scenario, scratch: Path, *, idle_wait_s=5.0, start_timeout_s=1.5, via_main=True) -> dict:
    """Run the leg against a fresh mock; return the receipt, the exit code, the mock and the file written."""
    mock = start_mock(scenario)
    out = scratch / f"out_{time.time_ns()}"
    try:
        if via_main:
            req_file = scratch / "request.json"
            req_file.write_text(json.dumps(REQUEST), encoding="utf-8")
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                code = mod.main(["--base", mock.base, "--ws-url", mock.ws_url, "--load-job-id", "zethus_job_load", "--request-file", str(req_file),
                                 "--out-dir", str(out), "--idle-wait-s", str(idle_wait_s), "--poll-s", "0.05",
                                 "--start-timeout-s", str(start_timeout_s), "--job-timeout-s", "10"])
            files = sorted(out.glob("*.json"))
            receipt = json.loads(files[0].read_text(encoding="utf-8")) if files else {}
            return {"receipt": receipt, "code": code, "mock": mock, "files": files}
        raise AssertionError("via_main only")
    finally:
        stop_mock(mock)


def seen(mock: Mock, method: str, path: str) -> int:
    return sum(1 for m, p, _t in mock.log if m == method and p == path)


# ------------------------------------------------------------------------------------------------- sections
def section_a(mod, scratch, quiet=False) -> bool:
    r = drive(mod, Scenario(), scratch)
    rc, code = r["receipt"], r["code"]
    ok = check(code == 0 and rc.get("outcome") == "job_completed", "A. a healthy replacement ends job_completed, exit 0", f"exit {code}, {rc.get('outcome')}", quiet)
    ok &= check((rc.get("load_worker_pid"), rc.get("worker_pid_before"), rc.get("worker_pid_after")) == (100, 100, 200),
                "A. the three pids chain: load 100, before 100 (the dead worker's), after 200",
                str((rc.get("load_worker_pid"), rc.get("worker_pid_before"), rc.get("worker_pid_after"))), quiet)
    ok &= check(rc.get("woke_by") == "PUT /api/v1/settings" and isinstance(rc.get("put_s"), float) and 0.4 <= rc["put_s"] <= 2.0,
                "A. woke_by reads the PUT and put_s holds the spawn (about 0.5 s)", f"{rc.get('woke_by')}, put_s {rc.get('put_s')}", quiet)
    sw = rc.get("start_wait_s")
    ok &= check(isinstance(sw, float) and 0.05 <= sw <= 0.4 and rc.get("job_started_seen") is True,
                "A. start_wait_s is POST send to job_started only (about 0.15 s, not the PUT's 0.5 s)", f"start_wait_s {sw}", quiet)
    ok &= check(CONTRACT_KEYS <= set(rc) and rc.get("idle_job_id") == "mockjob_1" and rc.get("load_job_id") == "zethus_job_load",
                "A. every contract key is present, with both job ids", str(sorted(CONTRACT_KEYS - set(rc))), quiet)
    ok &= check(r["files"] and r["files"][0].name.endswith("_w6_b_z425_idle_worker.json"), "A. the file is named for the leg",
                r["files"][0].name if r["files"] else "no file", quiet)
    ok &= check(seen(r["mock"], "PUT", "/api/v1/settings") == 1 and seen(r["mock"], "POST", "/api/v1/generate") == 1,
                "A. one PUT, then one POST", "", quiet)
    puts = [t for m, p, t in r["mock"].log if m == "PUT"]
    posts = [t for m, p, t in r["mock"].log if m == "POST" and p == "/api/v1/generate"]
    ok &= check(puts and posts and puts[0] < posts[0], "A. the PUT came before the POST", "", quiet)
    return bool(ok)


def section_b(mod, scratch, quiet=False) -> bool:
    r = drive(mod, Scenario(deaf=True), scratch, start_timeout_s=1.0)
    rc, code = r["receipt"], r["code"]
    ok = check(code == 1 and rc.get("outcome") == "no_job_started",
               "B. a deaf worker ends no_job_started, exit 1", f"exit {code}, {rc.get('outcome')}", quiet)
    ok &= check(rc.get("job_started_seen") is False and rc.get("start_wait_s") == 1.0 and isinstance(rc.get("waited_s"), float) and rc["waited_s"] >= 1.0,
               "B. job_started_seen is false and start_wait_s is the stop itself (1.0 here, 60.0 in a window), the time actually waited beside it", f"{rc.get('start_wait_s')}, waited {rc.get('waited_s')}", quiet)
    ok &= check(seen(r["mock"], "POST", "/api/v1/cancel") == 1, "B. the job is cancelled once", str(seen(r["mock"], "POST", "/api/v1/cancel")), quiet)
    ok &= check(rc.get("worker_pid_after") == 200 and rc.get("worker_pid_before") == 100, "B. the replacement's pid is still read (200, the dead one 100)",
                str((rc.get("worker_pid_before"), rc.get("worker_pid_after"))), quiet)
    ok &= check(rc.get("woke_by") == "PUT /api/v1/settings" and bool(rc.get("error")), "B. woke_by and an error in words are on the receipt", str(rc.get("error"))[:60], quiet)
    return bool(ok)


def section_c(mod, scratch, quiet=False) -> bool:
    r = drive(mod, Scenario(new_pid=100), scratch)
    rc = r["receipt"]
    pids = (rc.get("load_worker_pid"), rc.get("worker_pid_before"), rc.get("worker_pid_after"))
    chain = mod.pid_chain(rc)
    ok = check(pids == (100, 100, 100) and rc.get("outcome") == "job_completed", "C. an unchanged pid is recorded as it is (100, 100, 100) and the job still ends job_completed",
               str(pids), quiet)
    ok &= check(chain == {"before_equals_load": True, "after_differs": False}, "C. the console chain says after != before is false", str(chain), quiet)
    return bool(ok)


def section_d(mod, scratch, quiet=False) -> bool:
    r = drive(mod, Scenario(put_status=503), scratch)
    rc, code = r["receipt"], r["code"]
    ok = check(code == 2 and rc.get("outcome") == "put_failed_http_503", "D. a PUT that answers 503 ends the leg, exit 2", f"exit {code}, {rc.get('outcome')}", quiet)
    ok &= check(seen(r["mock"], "POST", "/api/v1/generate") == 0, "D. no POST is sent after a failed PUT", str(seen(r["mock"], "POST", "/api/v1/generate")), quiet)
    ok &= check(rc.get("woke_by") is None and rc.get("start_wait_s") is None and rc.get("worker_pid_after") is None,
                "D. woke_by, start_wait_s and worker_pid_after are null", "", quiet)
    ok &= check(r["files"] and r["files"][0].name.endswith("_incomplete.json"), "D. the file is named _incomplete", r["files"][0].name if r["files"] else "no file", quiet)
    return bool(ok)


def section_e(mod, scratch, quiet=False) -> bool:
    busy = drive(mod, Scenario(busy=True), scratch)
    ok = check(busy["code"] == 2 and busy["receipt"].get("outcome") == "not_the_leg" and seen(busy["mock"], "PUT", "/api/v1/settings") == 0
               and seen(busy["mock"], "POST", "/api/v1/generate") == 0,
               "E. a stack with an active job is not the leg (exit 2) and nothing is sent", f"exit {busy['code']}", quiet)
    stay = drive(mod, Scenario(never_exits=True), scratch, idle_wait_s=0.6)
    ok &= check(stay["code"] == 2 and stay["receipt"].get("outcome") == "not_the_leg" and "did not exit" in str(stay["receipt"].get("error"))
                and seen(stay["mock"], "PUT", "/api/v1/settings") == 0 and seen(stay["mock"], "POST", "/api/v1/generate") == 0,
                "E. a worker that never exits is not the leg (exit 2) and nothing is sent", f"exit {stay['code']}", quiet)
    return bool(ok)


def section_g(mod, scratch, quiet=False) -> bool:
    import subprocess
    repo = scratch / f"repo_{time.time_ns()}"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True)
    git("init", "-q")
    (repo / "a.txt").write_text("one\n", encoding="utf-8")
    git("add", "a.txt")
    git("-c", "user.email=p@example.invalid", "-c", "user.name=probe", "commit", "-q", "-m", "first")
    head = git("rev-parse", "HEAD").stdout.strip()
    clean = mod.helper_state(repo)
    ok = check(clean["helper_head"] == head and len(head) == 40 and clean["helper_dirty"] is False,
               "G. a clean tree: helper_head is its 40-character HEAD and helper_dirty is false", str(clean)[:90], quiet)
    (repo / "scratch.bin").write_text("x", encoding="utf-8")
    ok &= check(mod.helper_state(repo)["helper_dirty"] is False, "G. an untracked file does not make the tree dirty (a run tree carries scratch)", "", quiet)
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    dirty = mod.helper_state(repo)
    ok &= check(dirty["helper_dirty"] is True and dirty["helper_head"] == head, "G. a tracked file that differs from HEAD makes it dirty, HEAD unchanged", str(dirty)[:90], quiet)
    nogit = mod.helper_state(scratch / "not_a_repo_at_all")
    ok &= check(nogit["helper_head"] is None and nogit["helper_dirty"] is None, "G. a folder git cannot read says null, never false", str(nogit)[:90], quiet)
    own = mod.helper_state()
    ok &= check(own["helper_sha256"] and len(own["helper_sha256"]) == 64, "G. the helper's own sha256 is recorded", str(own["helper_sha256"])[:16], quiet)
    r = drive(mod, Scenario(), scratch)["receipt"]
    ok &= check(isinstance(r.get("helper_head"), str) and len(r["helper_head"]) == 40 and isinstance(r.get("helper_dirty"), bool) and r.get("helper_sha256"),
                "G. a receipt written through main() carries helper_head, helper_dirty and helper_sha256", f"{str(r.get('helper_head'))[:12]}, dirty {r.get('helper_dirty')}", quiet)
    return bool(ok)


def mutate(old: str, new: str) -> types.ModuleType:
    assert SOURCE.count(old) == 1, (SOURCE.count(old), old[:60])
    return module_from(SOURCE.replace(old, new), "w6_idle_worker_leg_mutant")


scratch_parent = ROOT / "Temp" / "proof"
scratch_parent.mkdir(parents=True, exist_ok=True)
scratch = Path(tempfile.mkdtemp(prefix="z425leg_", dir=str(scratch_parent)))
try:
    real = module_from(SOURCE, "w6_idle_worker_leg_real")
    print("== Z-425 / W6: the idle-worker leg against a mock gateway ==")
    section_a(real, scratch)
    section_b(real, scratch)
    section_c(real, scratch)
    section_d(real, scratch)
    section_e(real, scratch)
    section_g(real, scratch)

    print("-- mutants: each must turn its section red --")
    m1 = mutate("receipt[\"start_wait_s\"] = start_wait\n", "receipt[\"start_wait_s\"] = round(started[\"_t\"] - t_put_send, 3) if started is not None else start_wait\n")
    check(not section_a(m1, scratch, quiet=True), "F. MUTANT [start_wait_s measured from the PUT's send] turns A red")
    m2 = mutate("receipt[\"worker_pid_after\"] = receipt[\"health_after\"][\"worker_pid\"]\n        if started is None:",
                "receipt[\"worker_pid_after\"] = receipt[\"health_idle\"][\"worker_pid\"]\n        if started is None:")
    check(not section_a(m2, scratch, quiet=True), "F. MUTANT [the replacement's pid read from the pre-PUT health] turns A red")
    m3 = mutate("cancel_status, cancel_body = await asyncio.to_thread(http, \"POST\", f\"{base}/api/v1/cancel\", {\"job_id\": job_id}, 30.0)",
                "cancel_status, cancel_body = 200, {}")
    check(not section_b(m3, scratch, quiet=True), "F. MUTANT [no cancel after the deaf stop] turns B red")
    m4 = mutate("\"after_differs\": bool(after) and bool(before) and after != before", "\"after_differs\": True")
    check(not section_c(m4, scratch, quiet=True), "F. MUTANT [after != before always true] turns C red")
    m5 = mutate("if not 200 <= put_status < 300:", "if False:")
    check(not section_d(m5, scratch, quiet=True), "F. MUTANT [the PUT's status ignored, the POST sent anyway] turns D red")
    m6 = mutate("state[\"helper_dirty\"] = bool((changed.stdout or \"\").strip())", "state[\"helper_dirty\"] = False")
    check(not section_g(m6, scratch, quiet=True), "F. MUTANT [helper_dirty always false] turns G red")
    m7 = mutate("state[\"helper_head\"] = head.stdout.strip()", "state[\"helper_head\"] = None")
    check(not section_g(m7, scratch, quiet=True), "F. MUTANT [helper_head not recorded] turns G red")
    m8 = mutate("\"--porcelain\", \"--untracked-files=no\"", "\"--porcelain\"")
    check(not section_g(m8, scratch, quiet=True), "F. MUTANT [untracked files counted as dirty] turns G red")
finally:
    shutil.rmtree(scratch, ignore_errors=True)
    if scratch_parent.is_dir() and not any(scratch_parent.iterdir()):
        scratch_parent.rmdir()

print("ALL PASS" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
