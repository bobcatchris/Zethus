"""Z-378: the Studio-ready read - four facts, each with the timestamp it was taken; the verdict is the reader's.

This is a **read**, not a gate (Argon, msg-185 item 2): it prints what it found and **exits 0 whatever it finds**, so a
smoke's reads and a later identical read can be compared by a human rather than by a red exit. It writes no verdict
line, because a tool that says "ready" would be a gate in disguise. The four facts:

  1. `frontend/dist` newer than the newest `frontend/src` (the Studio build is the night's tree), the source file named;
  2. the launcher's port, **read from `tools/ops/start_zethus.ps1`'s `-Port` default** (31100 today) - not guessed: this
     lane read "not serving" against three ports it had guessed at 23:00, and a guessed port cannot tell "not serving"
     from "wrong port";
  3. `GET /` on that port: status, bytes, and whether the body is the Studio's index;
  4. the gateway's health at **`/api/v1/system/health`**, the route main.py's own docstring documents. The first cut of
     this tool read `/api/health`, printed **404 on a serving Studio**, and would have had this lane report a working
     smoke as down - the same shape as the guessed ports above, and the reason the route is now taken from the source
     and pinned in `HEALTH_PATH` rather than typed into a fetch.

`--root` names the tree being smoked; a worktree must pass the shared checkout, because a worktree has no built `dist`.
`--self-test` runs the reader against a local stub server (no Studio, no card) and proves it can see a 200 index, a
404 and the documented health path, and that it reads a port from a launcher snippet.

Usage:
  python tools/ops/studio_ready_check.py
  python tools/ops/studio_ready_check.py --root S:\Zethus          # from a worktree
  python tools/ops/studio_ready_check.py --port 31100
  python tools/ops/studio_ready_check.py --self-test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# the gateway's documented health route (main.py's own docstring), not a guess: /api/health is a 404
HEALTH_PATH = "/api/v1/system/health"
FRONTEND = ROOT / "frontend"
LAUNCHER = ROOT / "tools" / "ops" / "start_zethus.ps1"


def newest(root: Path) -> tuple[datetime | None, Path | None]:
    best, where = None, None
    for p in root.rglob("*"):
        if p.is_file():
            m = datetime.fromtimestamp(p.stat().st_mtime)
            if best is None or m > best:
                best, where = m, p
    return best, where


def launcher_port(text: str) -> int | None:
    """The launcher's default port: `[int]$Port = <n>` (the -Port parameter's default)."""
    m = re.search(r"\$Port\s*=\s*(\d+)", text)
    return int(m.group(1)) if m else None


def fetch(url: str, timeout: float = 3.0) -> tuple[int | None, int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = r.read()
            return r.status, len(body), body[:400].decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, 0, ""
    except Exception as exc:                                   # noqa: BLE001 - "not serving" is a fact, not a crash
        return None, 0, str(exc)[:200]


def self_test() -> int:
    failures = 0

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        failures += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))

    class Stub(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - the http.server API
            if self.path == "/":
                body = b'<!doctype html><div id="root"></div>'
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/v1/system/health":
                body = json.dumps({"ok": True}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *_a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Stub)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.1)
    try:
        status, size, body = fetch(f"http://127.0.0.1:{port}/")
        check("a 200 index is read as serving, with its size", status == 200 and size > 0 and "root" in body, f"{status} {size}B")
        status404, _, _ = fetch(f"http://127.0.0.1:{port}/nope")
        check("a 404 is read as answered but not the index", status404 == 404, str(status404))
        health, _, hbody = fetch(f"http://127.0.0.1:{port}/api/v1/system/health")
        check("the health path is read", health == 200 and '"ok"' in hbody, str(health))
    finally:
        server.shutdown()

    check("the launcher's port is read from the -Port default", launcher_port("[int]$Port = 30144,") == 30144)
    check("a launcher with no -Port default reads None", launcher_port("param([string]$X)") is None)
    print(f"\n[VERDICT: {'GREEN' if failures == 0 else 'RED'}] {failures} failure(s)")
    return 0 if failures == 0 else 1


def main() -> int:
    global ROOT, FRONTEND, LAUNCHER
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(ROOT), help="the tree being smoked (default: this checkout; a worktree must pass the shared checkout)")
    ap.add_argument("--port", type=int, default=None, help="override the launcher's port")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    ROOT = Path(args.root).resolve()
    FRONTEND = ROOT / "frontend"
    LAUNCHER = ROOT / "tools" / "ops" / "start_zethus.ps1"

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"=== Studio-ready read at {stamp} ===")

    # fact 1: the build is newer than the source
    dist = FRONTEND / "dist"
    if dist.is_dir():
        dist_changed = datetime.fromtimestamp(dist.stat().st_mtime)
        src_newest, src_where = newest(FRONTEND / "src")
        print(f"1. dist: {dist_changed:%Y-%m-%d %H:%M:%S} | newest src: "
              f"{src_newest:%Y-%m-%d %H:%M:%S} {src_where.relative_to(ROOT) if src_where else ''} | "
              f"newer: {dist_changed > src_newest if src_newest else 'n/a'}")
    else:
        print("1. dist: MISSING - the Studio is not built")

    # fact 2: the port the launcher uses
    port = args.port
    if port is None and LAUNCHER.is_file():
        port = launcher_port(LAUNCHER.read_text(encoding="utf-8", errors="replace"))
        print(f"2. launcher: {port} (from {LAUNCHER.name}'s -Port default)" if port else "2. launcher: no -Port default found")
    elif port is not None:
        print(f"2. launcher: {port} (given on the command line)")

    # fact 3: GET / on that port
    if port:
        status, size, body = fetch(f"http://127.0.0.1:{port}/")
        if status is None:
            print(f"3. GET /:{port} - not serving ({body})")
        else:
            index = "<div id=\"root\"" in body or "<!doctype html" in body.lower()
            print(f"3. GET /:{port} - {status}, {size} B, index: {index}")
        hstatus, _, hbody = fetch(f"http://127.0.0.1:{port}{HEALTH_PATH}")
        print(f"4. GET /:{port}{HEALTH_PATH} - {'not answering' if hstatus is None else f'{hstatus} {hbody.strip()[:80]}'}")
    else:
        print("3. GET / - no port known, nothing read")
        print("4. health - no port known, nothing read")

    print(f"=== end of read at {datetime.now():%H:%M:%S} (a read, not a gate: exit 0 whatever it found) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
