"""Capture Zethus WebSocket events to a JSONL file, surviving for the whole capture window.

Born from a real harness failure (Z-099): a WebSocket listener launched inside a shell call dies
when that call completes, so the `idle_unload` event fired by the Z-034 idle unload was never
captured. This tool is a standalone process meant to be started with `run_in_background` (or any
mechanism that outlives the starting shell) and to run for the whole capture window.

    python tools/ops/capture_ws_events.py --url ws://127.0.0.1:31100/ws/live \
        --out Temp/idle_events.jsonl --duration 900 \
        [--events idle_unload,vram_violation,job_started]

Every matching event is appended as one JSON line the moment it arrives (flushed), so a later crash
loses nothing already seen. `--events` filters by event name; without it everything is captured.
A dropped socket (a gateway restart, for instance) is reconnected through until the window ends.
Exit code 0 when the window elapsed.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus


async def capture(url: str, out_path: Path, duration_s: float, wanted: set[str] | None) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + duration_s
    count = 0
    attempts = 0
    while time.time() < deadline:
        attempts += 1
        try:
            async with connect(url, max_size=None, open_timeout=15) as ws:
                with open(out_path, "a", encoding="utf-8") as fh:
                    while time.time() < deadline:
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=min(15, max(0.5, deadline - time.time())))
                        except asyncio.TimeoutError:
                            continue
                        evt = json.loads(msg) if isinstance(msg, str) else {}
                        kind = evt.get("event")
                        if wanted is not None and kind not in wanted:
                            continue
                        fh.write(json.dumps({**evt, "ts": evt.get("ts", time.time())}, default=str) + "\n")  # the whole event (Z-725: route_selected carries its decision under `route`)
                        fh.flush()
                        count += 1
        except InvalidStatus as exc:      # the server answered the upgrade with an HTTP status (404: the path is not the socket, or the gateway is not up yet)
            print(f"[capture] attempt {attempts}: {url} answered HTTP {exc.response.status_code} instead of a WebSocket; "
                  f"retrying in 2 s until the window ends ({count} events so far)", file=sys.stderr)
            time.sleep(2)
        except (ConnectionClosed, OSError, asyncio.InvalidStateError) as exc:
            print(f"[capture] attempt {attempts}: disconnected after {count} events ({exc}); reconnecting",
                  file=sys.stderr)
            time.sleep(2)          # a gateway restart closes the socket; the capture rides through it
    print(f"[capture] {count} events across {attempts} connection(s) -> {out_path}")
    return 0


def main() -> int:
    import sys
    parser = argparse.ArgumentParser(description="Capture Zethus WebSocket events to JSONL")
    parser.add_argument("--url", default="ws://127.0.0.1:31100/ws/live")
    parser.add_argument("--out", required=True)
    parser.add_argument("--duration", type=float, required=True, help="capture window in seconds")
    parser.add_argument("--events", default="", help="comma-separated event names (default: all)")
    args = parser.parse_args()
    wanted = {e.strip() for e in args.events.split(",") if e.strip()} or None
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    return asyncio.run(capture(args.url, Path(args.out), args.duration, wanted))


if __name__ == "__main__":
    sys.exit(main())
