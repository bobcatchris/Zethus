"""Probe of tools/ops/capture_ws_events.py on a mock gateway (Z-725). CPU only, no GPU, no lease, no torch, no gateway: the mock is a WebSocket server
this script starts on an ephemeral 127.0.0.1 port and stops.

    python tools/ops/probe_capture_ws_events.py [--tool PATH] [--keep]

Cases (each runs the tool as a subprocess, the way the card window does):
  A  events: the mock sends route_selected (with the routing decision under `route`), a vram event the filter must drop, job_started and job_completed.
     The file must hold exactly the three wanted events, each WHOLE: route_selected carries manifest_name and manifest_sha256 as sent.
  B  the ws path answers HTTP 404 twice (a gateway still coming up), then accepts: the tool must survive, say so by status on stderr, and capture afterwards.
  C  the ws path answers HTTP 404 for the whole window: the tool must not crash (no traceback), must say HTTP 404 on stderr, and must exit 0 when the window ends.
  D  nothing listens (connection refused): the tool keeps retrying and exits 0 (this was already so; kept as a regression guard).
  E  static: the tool imports the standard library and websockets only (no torch).

Exit 0 when every case holds, 1 otherwise. Run it against the old tool (`git show HEAD:tools/ops/capture_ws_events.py > old.py`, `--tool old.py`) to see A and C go red.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response

ROUTE = {"mode": "hybrid", "reason": "floor copy", "manifest_name": "native_routes.floor.json",
         "manifest_sha256": "fdca34ab43da9a633cae207bc13afbd7402c4a3df84029a741ce48d19a848d1d"}
WANTED = "route_selected,job_started,job_completed"
results: list[tuple[bool, str]] = []


def check(ok: bool, what: str) -> None:
    results.append((ok, what))
    print(("[PASS] " if ok else "[FAIL] ") + what, flush=True)


class Gateway:
    """A mock gateway: refuses the first `refuse` upgrade requests with HTTP 404 (-1: all of them), then serves the events."""

    def __init__(self, refuse: int) -> None:
        self.refuse = refuse
        self.upgrades = 0

    def process_request(self, connection, request):
        self.upgrades += 1
        if self.refuse < 0 or self.upgrades <= self.refuse:
            return Response(404, "Not Found", Headers([("Content-Type", "text/plain")]), b"no websocket here\n")
        return None

    async def handler(self, ws) -> None:
        await asyncio.sleep(0.5)
        await ws.send(json.dumps({"event": "route_selected", "job_id": "zj1", "route": ROUTE}))
        await ws.send(json.dumps({"event": "vram", "job_id": "zj1", "vram_dedicated_mb": 100}))   # the filter must drop it
        await ws.send(json.dumps({"event": "job_started", "job_id": "zj1", "family": "h3_fasth3_omni_w4a8"}))
        await ws.send(json.dumps({"event": "job_completed", "job_id": "zj1", "family": "h3_fasth3_omni_w4a8"}))
        try:
            await ws.wait_closed()
        except Exception:
            pass


def run_tool(tool: Path, url: str, out: Path, duration: float) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-u", str(tool), "--url", url, "--events", WANTED, "--out", str(out), "--duration", str(duration)],
                          capture_output=True, text=True, timeout=duration + 60)


def lines_of(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


async def case_with_gateway(tool: Path, refuse: int, duration: float, out: Path) -> tuple[subprocess.CompletedProcess, Gateway]:
    gw = Gateway(refuse)
    async with serve(gw.handler, "127.0.0.1", 0, process_request=gw.process_request) as server:
        port = server.sockets[0].getsockname()[1]
        done = await asyncio.to_thread(run_tool, tool, f"ws://127.0.0.1:{port}/ws/live", out, duration)
    return done, gw


def unused_port() -> int:
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


async def main_async(tool: Path) -> None:
    pinned = Path(__file__).resolve().parents[2] / "Temp"   # AGENTS.md rule 2: scratch goes under <repo>/Temp, not the system drive
    work = Path(tempfile.mkdtemp(prefix="probe_capture_ws_", dir=str(pinned) if pinned.is_dir() else None))
    print(f"tool {tool}\nwork {work}", flush=True)

    # A
    done, _ = await case_with_gateway(tool, 0, 6, work / "a.jsonl")
    got = lines_of(work / "a.jsonl")
    names = [x.get("event") for x in got]
    check(done.returncode == 0, f"A  the tool exits 0 when the window ends (exit {done.returncode})")
    check(names == ["route_selected", "job_started", "job_completed"], f"A  the file holds the three wanted events in order and the vram event is dropped (got {names})")
    route = (got[0].get("route") if got else None)
    check(route == ROUTE, f"A  route_selected is written WHOLE: manifest_name and manifest_sha256 are in the file (got route {route})")
    check(all("ts" in x for x in got) and all(x.get("job_id") == "zj1" for x in got), "A  every line carries job_id and ts")

    # B
    done, gw = await case_with_gateway(tool, 2, 12, work / "b.jsonl")
    got = lines_of(work / "b.jsonl")
    check(done.returncode == 0 and "Traceback" not in done.stderr, f"B  a 404 that clears: no crash, exit {done.returncode}")
    check(done.stderr.count("HTTP 404") >= 2, f"B  stderr names the status (HTTP 404 lines: {done.stderr.count('HTTP 404')})")
    check([x.get("event") for x in got] == ["route_selected", "job_started", "job_completed"] and gw.upgrades >= 3,
          f"B  after the third attempt the events arrive ({len(got)} lines, {gw.upgrades} upgrade attempts)")

    # C
    done, gw = await case_with_gateway(tool, -1, 6, work / "c.jsonl")
    check(done.returncode == 0 and "Traceback" not in done.stderr, f"C  a 404 for the whole window: no traceback, exit {done.returncode}")
    check(done.stderr.count("HTTP 404") >= 2, f"C  stderr says HTTP 404 on each attempt (lines: {done.stderr.count('HTTP 404')}, upgrade attempts {gw.upgrades})")
    check("0 events" in done.stdout, f"C  the summary line says 0 events (stdout: {done.stdout.strip()[:100]})")

    # D
    done = await asyncio.to_thread(run_tool, tool, f"ws://127.0.0.1:{unused_port()}/ws/live", work / "d.jsonl", 5)
    check(done.returncode == 0 and "Traceback" not in done.stderr, f"D  connection refused: keeps retrying, exit {done.returncode}")

    # E
    tree = ast.parse(tool.read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    other = sorted(r for r in roots if r not in stdlib)
    check(other == ["websockets"], f"E  the tool imports the standard library and websockets only (non-stdlib roots: {other})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe tools/ops/capture_ws_events.py on a mock gateway")
    parser.add_argument("--tool", default=str(Path(__file__).with_name("capture_ws_events.py")))
    args = parser.parse_args()
    asyncio.run(main_async(Path(args.tool)))
    failed = [w for ok, w in results if not ok]
    print(f"\nPROBE capture_ws_events: {len(results) - len(failed)} of {len(results)} checks hold" + ("" if not failed else "; FAILED: " + "; ".join(failed)))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
