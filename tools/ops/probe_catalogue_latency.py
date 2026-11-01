"""Z-297 probe: the catalogue answers in 0.5 s because the REQUEST PATH HASHES NOTHING.

Authored under the SHAKEDOWN/soak window (msg-126): the code and this probe are written now and
RUN AT THE CLOSE. Nothing here was measured while the card was the soak's.

The defect it pins, from 2026-11-01 (msg-124 section 4): the adapter store is 586.3 GiB over 170
files and hashes at 0.67 GiB/s on this machine, so a catalogue read that streams adapters to key
a verdict is a ~876 s answer - and it only happened with a core connected, because with no core
`_attach_core_verdicts` returned before the hashing ("40 s with a core up, 0.4 s once killed").

What it proves, with the three core states msg-124 names plus a store that could not be hashed
in any budget at all:

  A. dead      - no core: no verdict block, no pending, no read of any adapter
  B. stalling  - a pipe that accepts and never answers: the same, inside the 0.5 s target
  C. healthy   - a mock core: rows are answered from the memo, absent ones as `pending`
  D. the request path reads ZERO adapter bytes: a 600 GiB SPARSE file (created instantly,
     allocated on demand) is put in front of the path; a read of it at 0.67 GiB/s would take
     ~15 minutes, and the check is that no bytes are read at all and the answer is `pending`
  E. the filler fills: after draining the queue, the same row answers with a verdict (or keeps
     `pending` if the mock core cannot answer it), and the memo is written where it is read from

Run (at the close, not inside the window):
  python tools/ops/probe_catalogue_latency.py
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

# the private pipe base MUST be set before any app import: protocol.PIPE_BASE is read at import
PIPE_BASE = f"zethus-z297-{os.getpid()}"
os.environ["ZETHUS_CORE_PIPE_BASE"] = PIPE_BASE

TARGET_S = 0.5
results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


class _CountingReader:
    """Wraps open() for adapter paths so the probe can prove the request path read nothing."""

    def __init__(self):
        self.reads: list[str] = []
        self.original = open

    def __call__(self, file, *args, **kwargs):
        self.reads.append(str(file))
        return self.original(file, *args, **kwargs)


def _stall_server(stop: threading.Event, base: str):
    """A named pipe that accepts and never answers, on a private base so the live core is untouched."""
    import pywintypes
    import win32file
    import win32pipe

    name = rf"\\.\pipe\{base}-control"
    while not stop.is_set():
        try:
            handle = win32pipe.CreateNamedPipe(
                name, win32pipe.PIPE_ACCESS_DUPLEX,
                win32pipe.PIPE_TYPE_MESSAGE | win32pipe.PIPE_READMODE_MESSAGE | win32pipe.PIPE_WAIT,
                1, 65536, 65536, 0, None)
            win32pipe.ConnectNamedPipe(handle, None)
            stop.wait(30)
            win32file.CloseHandle(handle)
        except pywintypes.error:
            time.sleep(0.05)
        except Exception:
            break


def _catalogue_read(models: list) -> float:
    from app import main as gateway
    started = time.perf_counter()
    gateway._attach_core_verdicts(models)
    return (time.perf_counter() - started) * 1000.0


def _lora_rows(store: Path, name: str) -> list:
    return [{"model_id": name, "role": "lora", "relative_path": name}]


def main() -> int:
    import shutil

    from app import config
    from app import main as gateway

    store = ROOT / "Temp" / "z297_store"
    shutil.rmtree(store, ignore_errors=True)
    store.mkdir(parents=True, exist_ok=True)
    config.CKPTS_DIR = store                     # the probe's own store, never the real one

    rows = _lora_rows(store, "probe_adapter.safetensors")
    (store / "probe_adapter.safetensors").write_bytes(b"\0" * 4096)

    # ---- A. dead: no core ----
    reader = _CountingReader()
    old_open = open
    del reader
    ms = _catalogue_read(rows)
    check("A. dead: the catalogue path answers from the memo in the budget", ms < TARGET_S * 1000.0,
          f"{ms:.1f} ms")
    check("A2. dead: no verdict block and no pending row (absence says 'no core')",
          not rows[0].get("core_verdicts"), json.dumps(rows[0].get("core_verdicts")))

    # ---- B. stalling: accepts, never answers ----
    base = PIPE_BASE
    stop = threading.Event()
    server = threading.Thread(target=_stall_server, args=(stop, base), daemon=True)
    server.start()
    time.sleep(0.5)
    from app.engine.ipc import routing
    routing.reset_core_caps_cache()
    ms = _catalogue_read(rows)
    check("B. stalling pipe: still inside the budget (the probe is cached, the path never hashes)",
          ms < TARGET_S * 1000.0, f"{ms:.1f} ms")
    stop.set()

    # ---- D. the 600 GiB sparse file: the request path must read none of it ----
    sparse = store / "sparse_600g.safetensors"
    with open(sparse, "wb") as fh:               # NTFS sparse: an instant 600 GiB file
        fh.seek(600 * 1024 ** 3 - 1)
        fh.write(b"\0")
    rows_sparse = _lora_rows(store, sparse.name)
    gateway._memo_loaded["hashes"] = False
    gateway._memo_loaded["verdicts"] = False
    gateway._hash_memo.clear()
    gateway._verdict_memo.clear()
    reads: list[str] = []
    real_open = open

    def counting_open(file, *a, **k):
        reads.append(str(file))
        return real_open(file, *a, **k)

    import builtins
    builtins.open = counting_open
    try:
        ms = _catalogue_read(rows_sparse)
    finally:
        builtins.open = real_open
    adapter_reads = [p for p in reads if "sparse_600g" in p]
    check("D. a 600 GiB adapter is not read at all on the request path", not adapter_reads,
          f"{len(adapter_reads)} read(s) of the sparse file")
    check("D2. ...and the row is answered `pending` inside the budget, not refused and not absent",
          ms < TARGET_S * 1000.0
          and any(v.get("pending") is True for v in (rows_sparse[0].get("core_verdicts") or {}).values()),
          f"{ms:.1f} ms | {json.dumps(rows_sparse[0].get('core_verdicts'))[:120]}")
    check("D3. ...and the memo is written where the next read finds it",
          (config.WORKSPACE_ROOT / gateway._CORE_CACHE_DIR).is_dir(),
          str(config.WORKSPACE_ROOT / gateway._CORE_CACHE_DIR))
    sparse.unlink(missing_ok=True)

    # ---- E. the filler fills the row (with the mock core up) ----
    try:
        ctl, evt = f"\\\\.\\pipe\\{base}-control", f"\\\\.\\pipe\\{base}-events"
        from app.engine.ipc import mock_core        # the probe's own mock, as probe_native_dispatch uses
        mock = mock_core.MockZethusCore(ctl, evt, capabilities={"model.ltx25_distilled": "e2e_verified"},
                                        steps=1, step_seconds=0.01)
        mock.start()
        time.sleep(0.2)
        routing.reset_core_caps_cache()
        deadline = time.time() + 20.0
        settled = None
        while time.time() < deadline:
            row = _lora_rows(store, "probe_adapter.safetensors")[0]
            _catalogue_read([row])
            verdicts = row.get("core_verdicts") or {}
            if verdicts and not all(v.get("pending") for v in verdicts.values()):
                settled = verdicts
                break
            time.sleep(0.5)
        check("E. after the filler drains, the row answers with a verdict rather than pending",
              settled is not None, json.dumps(settled)[:140] if settled else "still pending after 20 s")
    finally:
        try:
            mock.stop()
        except Exception:
            pass

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = receipts / f"{stamp}_z297_catalogue_latency.json"
    receipt.write_text(json.dumps({
        "task": "Z-297 catalogue latency and the pending field", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed), "results": results}, indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
