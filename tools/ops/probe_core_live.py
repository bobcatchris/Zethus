"""Bring-up probe for the native zethus-core named-pipe server (Z-073).

Walks the protocol exactly the way the gateway's client does, one bounded step
at a time, and at the first divergence prints what was expected and what
arrived (hex) so the C++ side can pinpoint the broken layer:

  step 0  both endpoints accept a connection and complete HELLO/HELLO_OK
  step 1  control: the golden command_ping frame is accepted (no REJECT)
  step 2  control ping -> events EVENT pong (nonce echoed, bounded 5 s)
  step 3  (--generate) a small generate -> the preserved event stream

Exit 0 = the core speaks protocol v1.0 well enough for the gateway's dispatch;
exit 1 = the first failed step, with the conformance section that fixes it.
Every wait is bounded; safe to run while the server is being built.

Run:  python tools/ops/probe_core_live.py [--generate] [--base <pipe base>]
"""
from __future__ import annotations

import argparse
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

from app.engine.ipc import messages, protocol as P, transport, wire   # noqa: E402
from app.engine.ipc.native_client import ZethusCoreClient             # noqa: E402

GOLDEN = BACKEND / "app" / "engine" / "ipc" / "proto" / "golden_frames.json"


def load_golden() -> dict:
    try:
        return json.loads(GOLDEN.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class _Timeout:
    """Sentinel for a bounded read that saw no frame in time."""


def bounded_read(channel, timeout_s: float):
    """One envelope or _Timeout; the worker thread stays daemon (the process
    exits after the verdict, and a core that never answers has failed anyway)."""
    box: dict = {}

    def run():
        try:
            box["env"] = channel.read_envelope()
        except BaseException as exc:                       # closed, protocol, OSError
            box["err"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        return _Timeout
    return box.get("env", box.get("err"))


def endpoints(base: str) -> tuple[str, str]:
    if sys.platform == "win32":
        return rf"\\.\pipe\{base}-control", rf"\\.\pipe\{base}-events"
    # The gateway's own rule (protocol.control_endpoint): ZETHUS_CORE_SOCK_DIR, else the temp directory. It is not always /tmp (TMPDIR).
    import tempfile
    directory = P.SOCK_DIR or tempfile.gettempdir()
    return os.path.join(directory, f"{base}-control.sock"), os.path.join(directory, f"{base}-events.sock")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true",
                        help="after the handshake, send a small generate and dump the event stream")
    parser.add_argument("--base", default=os.environ.get("ZETHUS_CORE_PIPE_BASE", "zethus-core"),
                        help="pipe base name (default zethus-core)")
    parser.add_argument("--selftest", action="store_true",
                        help="prove this harness against the in-process conformance mock "
                             "(no real core needed); also the sweep-safe mode")
    args = parser.parse_args()

    ctl, evt = endpoints(args.base)
    golden = load_golden()
    failures: list[str] = []
    mock = None
    if args.selftest:
        from app.engine.ipc import mock_core
        mock = mock_core.MockZethusCore(ctl, evt,
                                        capabilities={"implementation": "zethus-core",
                                                      "protocol": "1.0",
                                                      "model.ltx25_distilled": "e2e_verified"},
                                        steps=2, step_seconds=0.03)
        mock.start()
        time.sleep(0.3)
        print("[INFO] selftest: in-process conformance mock hosting the endpoints")
    print(f"== zethus-core live bring-up ({ctl}) ==")

    # ---- step 0: endpoints accept + handshake both channels ------------------------------
    channels: dict = {}
    absent: list[str] = []
    for role, endpoint in (("control", ctl), ("events", evt)):
        try:
            channels[role] = ZethusCoreClient._handshake(          # noqa: SLF001 - bring-up harness
                transport.connect(endpoint, 3.0), role,
                capabilities={"protocol": "1.0"}, request_capabilities=None)
            print(f"[PASS] step 0/{role}: connected, HELLO -> HELLO_OK at {endpoint}")
        except FileNotFoundError:
            absent.append(role)
            print(f"[SKIP] step 0/{role}: no server on {endpoint}")
        except Exception as exc:
            failures.append(f"step 0/{role}: {type(exc).__name__}: {exc}")
            print(f"[FAIL] step 0/{role}: {type(exc).__name__}: {exc}")
    # nothing listening at all is a documented SKIP (sweep-safe until Z-074 lands);
    # a core that listens on one channel only, or that answers badly, is a failure
    if not channels and absent and mock is None:
        print(f"\n[SKIP] no native core is listening on {ctl} / {evt}; nothing to verify.")
        print("       start zethus-core.exe serving its pipes, or run --selftest to prove "
              "this harness against the in-process mock.")
        return 0
    if absent and channels:
        failures.append(f"step 0: half-hosted core — {', '.join(absent)} has no server while "
                        "the other channel answered; host both pipes (CONFORMANCE.md §1)")
        print(f"[FAIL] step 0: half-hosted core ({', '.join(absent)} missing)")
    if failures:
        print("\nfirst failure:", failures[0])
        print("reference: backend/app/engine/ipc/CONFORMANCE.md §1-§6; golden vectors in "
              "ipc/proto/golden_frames.json; executable reference ipc/mock_core.py")
        if mock is not None:
            mock.stop()
        return 1

    control_ch, events_ch = channels["control"], channels["events"]
    got_caps = control_ch.peer_capabilities
    print(f"       peer capabilities: {json.dumps(got_caps, sort_keys=True)}")
    if got_caps.get("implementation") != "zethus-core":
        print("[WARN] capability implementation != 'zethus-core' (gateway bookkeeping expects it)")
    if not any(key.startswith("model.") for key in got_caps):
        print("[WARN] no model.* capability advertised: production routing keeps every family "
              "on the Python worker unless ZETHUS_FORCE_ROUTE=native is set")

    # ---- step 1: the golden command_ping is accepted verbatim -----------------------------
    vec = golden.get("command_ping")
    if vec:
        frame = bytes.fromhex(vec["frame_hex"])
        print(f"[INFO] golden command_ping: {len(frame) - 4} B envelope, payload crc {vec['payload_crc32']}")
        control_ch.stream.write_all(frame)
        # the golden frame carries its own sequence number: resync this client's
        # counter past it, or the next send replays and is REJECTed (CONFORMANCE.md §5)
        control_ch.seq = max(control_ch.seq, int(vec["envelope_fields"]["sequence"]))
        env = bounded_read(control_ch, 3.0)
        if env is _Timeout:
            print("[PASS] step 1: golden ping accepted without a REJECT (silence is the "
                  "expected ack; pings answer on the events channel)")
        elif isinstance(env, Exception):
            failures.append(f"step 1: control channel failed on the known-good golden frame: {env}")
            print(f"[FAIL] step 1: control failed on the golden ping: {env}")
        elif env.get("kind") == P.MESSAGE_KIND_REJECT:
            rej = wire.decode_message(messages.REGISTRY, "Reject", env.get("payload", b""))
            failures.append("step 1: the core REJECTed the golden ping frame — decoder bug "
                            f"({P.REJECT_NAMES.get(rej.get('code', 0))}: {rej.get('detail')})")
            print(f"[FAIL] step 1: golden ping REJECTed: {rej.get('code')} {rej.get('detail')}")
        else:
            print(f"[PASS] step 1: golden ping accepted (core replied kind {env.get('kind')})")

    # ---- step 2: ping -> pong on the events channel ----------------------------------------
    if not failures:
        nonce = 4242
        payload = wire.encode_message(messages.REGISTRY, "Command", {"ping": {"nonce": nonce}})
        control_ch.send_envelope(kind=P.MESSAGE_KIND_COMMAND, payload=payload)
        deadline = time.monotonic() + 5.0
        pong = None
        stale = []
        while time.monotonic() < deadline and pong is None:
            env = bounded_read(events_ch, 1.0)
            if env is _Timeout or isinstance(env, Exception):
                continue
            if env.get("kind") != P.MESSAGE_KIND_EVENT:
                continue
            event = wire.decode_message(messages.REGISTRY, "Event", env.get("payload", b""))
            if event.get("name") != "pong":
                continue
            try:
                extra = json.loads(bytes(event.get("generic", {}).get("json", b"")) or b"{}")
            except ValueError:
                extra = {}
            if extra.get("nonce") == nonce:
                pong = event
            else:
                stale.append(extra.get("nonce"))       # e.g. step 1's golden ping (nonce 7)
        if stale:
            print(f"[INFO] skipped pong(s) for earlier ping(s): nonces {stale}")
        if pong is None:
            failures.append("step 2: no pong event on the events channel within 5 s "
                            "(a ping is answered by an EVENT named 'pong', nonce inside)")
            print("[FAIL] step 2: no pong within 5 s")
        else:
            extra = {}
            if pong.get("generic"):
                try:
                    extra = json.loads(bytes(pong["generic"].get("json", b"")) or b"{}")
                except ValueError:
                    pass
            if extra.get("nonce") != nonce:
                failures.append(f"step 2: pong nonce {extra.get('nonce')!r} != {nonce}")
                print(f"[FAIL] step 2: pong nonce mismatch: {extra}")
            else:
                print(f"[PASS] step 2: pong echoed nonce {nonce}")

    # ---- step 3 (--generate): a small real generate -----------------------------------------
    if args.generate and not failures:
        print("[INFO] reconnecting through the client for a small generate…")
        try:
            control_ch.close()
            events_ch.close()
            client = ZethusCoreClient.connect(control_endpoint=ctl, event_endpoint=evt, timeout_s=5.0)   # the endpoints under test, not the default base
            seen: list[str] = []
            result = client.run_generate({"job_id": "bringup_gen", "model_id": "mock",
                                          "prompt": "bring-up", "resolution": "320x320",
                                          "steps": 2},
                                         emit=lambda e: seen.append(e.get("event", "")),
                                         timeout_s=60)
            print(f"[PASS] step 3: generate finished; events {seen}")
            print(f"       receipt keys: {sorted(result.keys())[:14]}")
            if result.get("execution_mode") != "native":
                print("[WARN] receipt execution_mode != 'native' (every receipt must name the mode)")
            client.close()
        except Exception as exc:
            failures.append(f"step 3: generate failed: {type(exc).__name__}: {exc}")
            print(f"[FAIL] step 3: generate: {exc}")

    # ---- verdict ------------------------------------------------------------------------------
    if failures:
        print(f"\n{len(failures)} failure(s); first: {failures[0]}")
        print("conformance guide: backend/app/engine/ipc/CONFORMANCE.md")
        return 1
    peer_protocol = (channels["control"].peer_capabilities or {}).get("protocol", "unknown")
    print(f"\nCORE LIVE: protocol v{peer_protocol} verified through handshake, golden-frame "
          "acceptance, ping/pong" + (", and a full generate." if args.generate else "."))
    print("next: section G of tools/ops/probe_ipc_protocol.py runs the mock-vs-core differential.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
