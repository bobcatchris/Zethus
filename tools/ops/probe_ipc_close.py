"""Probe: closing a gateway <-> core stream while another thread is blocked reading it ends the connection.

The defect this guards (found on Linux/NVIDIA, 2026-11-03): ``ZethusCoreClient`` runs two pump threads that sit in ``recv`` for the life of a
session. On a unix-domain socket, ``close()`` from another thread does not end the connection while a ``recv`` is in flight (the system call
keeps the file description alive), so the core never saw an EOF and counted the session as open until the whole gateway process died. The
gateway's health probe connects and closes on a TTL; eight of them left the core "full" ("control connection refused: 8 sessions are already
open"), the gateway then reported no core and the next job went to the Python worker. transport._uds_closer shuts the socket down before it
closes it, which wakes the reader and sends the FIN.

What this runs (CPU only, no core, no GPU; the transport's own serve() and connect() over a unix-domain socket, or a named pipe on Windows):

  1. a client stream closed while a thread blocks reading it is seen by the server as end-of-stream within 1.5 s
  2. the control, POSIX only: the same close done the old way (plain socket.close) is NOT seen, so that this probe fails on the defect
     and not only on a changed timing

Run:  python tools/ops/probe_ipc_close.py            exit 0 when every check passes
"""
from __future__ import annotations

import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.engine.ipc import transport  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def scenario(connect_client, endpoint: str) -> tuple[bool, str]:
    """Server accepts one client; the client has a thread blocked in read_some; the client closes; does the server see end-of-stream?"""
    stop = threading.Event()
    accepted: list = []

    def acceptor() -> None:
        for stream in transport.serve(endpoint, lambda: not stop.is_set(), 0.2):
            accepted.append(stream)
            break

    threading.Thread(target=acceptor, daemon=True).start()
    client = None
    began = time.monotonic()
    while client is None and time.monotonic() - began < 10:
        try:
            client = connect_client(endpoint)
        except (FileNotFoundError, OSError):
            time.sleep(0.05)
    if client is None:
        stop.set()
        return False, "could not connect to the probe's own server"
    while not accepted and time.monotonic() - began < 10:
        time.sleep(0.01)
    if not accepted:
        stop.set()
        return False, "the server never accepted"
    reading = threading.Event()

    def reader() -> None:
        reading.set()
        try:
            client.read_some(4096)
        except Exception:  # noqa: BLE001 - the reader ends however it ends
            pass

    threading.Thread(target=reader, daemon=True).start()
    reading.wait(5)
    time.sleep(0.3)                           # the reader is inside recv now
    client.close()
    seen: list = []

    def server_side() -> None:
        try:
            seen.append(accepted[0].read_some(1))
        except Exception as exc:  # noqa: BLE001 - a reset is also an end
            seen.append(exc)

    t0 = time.monotonic()
    th = threading.Thread(target=server_side, daemon=True)
    th.start()
    th.join(1.5)
    waited = time.monotonic() - t0
    ended = (not th.is_alive()) and bool(seen) and (seen[0] == b"" or isinstance(seen[0], Exception))
    stop.set()
    try:
        accepted[0].close()
    except Exception:  # noqa: BLE001
        pass
    return ended, f"server read ended after {waited:.2f} s" if ended else "the server's read was still blocked after 1.5 s: the connection is not closed"


def main() -> int:
    scratch = None
    if sys.platform == "win32":
        base = rf"\\.\pipe\zethus-probe-close-{os.getpid()}-{os.urandom(3).hex()}"
        ep_real, ep_control = base + "-a", base + "-b"
    else:
        parent = ROOT / "Temp"
        parent.mkdir(exist_ok=True)           # AGENTS.md rule 2: scratch under this tree's Temp
        scratch = Path(tempfile.mkdtemp(prefix="zc-", dir=parent))
        ep_real, ep_control = str(scratch / "a.sock"), str(scratch / "b.sock")
    try:
        ok, detail = scenario(lambda ep: transport.connect(ep, 2.0), ep_real)
        check("a client closed while a thread is blocked reading it is seen by the server as end-of-stream", ok, detail)
        if sys.platform != "win32":
            def legacy(ep: str):
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(ep)
                return transport._Stream(sock, sock.recv, sock.sendall, sock.close)   # the close this probe's fix replaced

            ok2, detail2 = scenario(legacy, ep_control)
            check("control: the same close done with a plain socket.close() is NOT seen (so this probe fails on the defect)", not ok2, detail2)
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS" + (f"; FAILED: {[r[0] for r in failed]}" if failed else ""))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
