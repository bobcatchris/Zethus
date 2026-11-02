"""Inspect one IPC frame byte-for-byte (Z-073 bring-up assistance).

The message-boundary microscope for the C++ pipe server: point it at hex, a
file, a golden vector, or a live endpoint and it reports the framing verdict
(declared length vs bytes actually present), the envelope field table, the
payload CRC, the sequence and the decoded payload — naming the CONFORMANCE.md
section for anything wrong.

    python tools/ops/inspect_ipc_frame.py --golden hello_ok_core
    python tools/ops/inspect_ipc_frame.py --hex 410000001801...
    python tools/ops/inspect_ipc_frame.py --file frame.bin
    python tools/ops/inspect_ipc_frame.py --read \\\\.\\pipe\\zethus-core-events --timeout 5

Exit 0 when the frame conforms; exit 1 with the first violation otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import threading
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine.ipc import messages, protocol as P, wire      # noqa: E402

GOLDEN = BACKEND / "app" / "engine" / "ipc" / "proto" / "golden_frames.json"

# which conformance section owns which complaint
_SECTION = {
    "frame": "CONFORMANCE.md \u00a72 (framing)",
    "envelope": "CONFORMANCE.md \u00a73 (envelope fields)",
    "crc": "CONFORMANCE.md \u00a74 (CRC-32/ISO-HDLC)",
    "sequence": "CONFORMANCE.md \u00a75 (sequence monotonicity)",
    "schema": "CONFORMANCE.md \u00a77 (commands and events)",
}


def inspect(raw: bytes, *, expect_hello_ok: bool = False) -> int:
    print(f"bytes: {len(raw)}")
    if len(raw) < 4:
        print(f"[FAIL] shorter than a 4-byte length prefix — {_SECTION['frame']}")
        return 1
    (declared,) = struct.unpack("<I", raw[:4])
    body = raw[4:]
    print(f"prefix: {declared} (little-endian uint32)  body present: {len(body)}")
    if declared != len(body):
        verdict = "truncated" if len(body) < declared else "trailing bytes"
        print(f"[FAIL] boundary mismatch: declared {declared}, present {len(body)} ({verdict}) "
              f"— {_SECTION['frame']}")
        if len(body) < declared:
            return 1
        body = body[:declared]          # inspect the announced frame; extra bytes are a stream bug
        print(f"       inspecting the announced {declared} bytes; {len(raw) - 4 - declared} extra follow")
    try:
        env = wire.decode_message(messages.REGISTRY, "Envelope", body)
    except ValueError as exc:
        print(f"[FAIL] envelope does not decode: {exc} — {_SECTION['envelope']}")
        return 1

    payload = env.get("payload", b"")
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    major = env.get("protocol_major", 0)
    kind = env.get("kind", 0)
    print("\nenvelope:")
    for field in ("protocol_major", "protocol_minor", "kind", "schema_revision",
                  "request_id", "job_id", "sequence", "monotonic_ns", "capability_epoch",
                  "payload_length", "payload_crc32"):
        print(f"  {field:18s} {env.get(field, 0)}")
    print(f"  {'kind_name':18s} {P.KIND_NAMES.get(kind, '?')}")
    print(f"  {'payload_bytes':18s} {len(payload)}")

    problems = []
    if major != P.PROTOCOL_MAJOR:
        problems.append(f"protocol_major {major} != {P.PROTOCOL_MAJOR} (a mismatch fails the "
                        f"handshake) — {_SECTION['envelope']}")
    if env.get("payload_length", 0) != len(payload):
        problems.append(f"payload_length {env.get('payload_length')} != {len(payload)} actual "
                        f"— {_SECTION['envelope']}")
    if env.get("payload_crc32", 0) != crc:
        problems.append(f"payload_crc32 {env.get('payload_crc32'):#010x} != {crc:#010x} "
                        f"(CRC-32/ISO-HDLC over the payload bytes) — {_SECTION['crc']}")
    if env.get("sequence", 0) == 0:
        problems.append(f"sequence 0: sequences start at 1 and strictly increase per sender per "
                        f"channel — {_SECTION['sequence']}")

    # decode the payload by its declared kind
    payload_msg = {P.MESSAGE_KIND_HELLO: "Hello", P.MESSAGE_KIND_HELLO_OK: "HelloOk",
                   P.MESSAGE_KIND_COMMAND: "Command", P.MESSAGE_KIND_EVENT: "Event",
                   P.MESSAGE_KIND_REJECT: "Reject"}.get(kind)
    if payload_msg is None:
        print("\n[WARN] unknown kind: cannot decode the payload (forward compatibility skips it)")
    else:
        try:
            decoded = wire.decode_message(messages.REGISTRY, payload_msg, payload)
        except ValueError as exc:
            problems.append(f"payload does not decode as {payload_msg}: {exc} — {_SECTION['schema']}")
            decoded = None
        if decoded is not None:
            print(f"\npayload ({payload_msg}):")
            print("  " + json.dumps(_plain(decoded), indent=2).replace("\n", "\n  "))
            if payload_msg == "Event" and not decoded.get("mode"):
                problems.append("Event.mode is empty: every event must name its execution mode "
                                f"(native|legacy) — {_SECTION['schema']}")
            if payload_msg == "HelloOk" and expect_hello_ok:
                caps = {c["key"]: c.get("value", "") for c in decoded.get("capabilities", [])}
                print(f"  capabilities: {json.dumps(caps, sort_keys=True)}")

    if problems:
        print()
        for problem in problems:
            print(f"[FAIL] {problem}")
        return 1
    print("\n[PASS] the frame is protocol v1.0 conformant.")
    return 0


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, bytes):
        return {"hex": value.hex()[:64], "bytes": len(value)}
    return value


def read_one(endpoint: str, timeout_s: float, *, hello: bool = False,
             role: str = "control", on_ready=None) -> bytes | None:
    """Read exactly one framed message off ``endpoint`` (bounded).

    ``hello`` performs the gateway handshake on the channel first: both core
    channels wait for the client's HELLO before answering, so an events-pipe
    read would otherwise sit until the timeout."""
    from app.engine.ipc import transport

    box: dict = {}

    def run():
        try:
            stream, channel, _capabilities = _connect_channel(endpoint, timeout_s, hello, role)
            if on_ready is not None:
                on_ready()      # e.g. send the ping now, so the pong finds us listening
            box["frame"] = None
            read_some = channel.stream.read_some if channel is not None else stream.read_some
            stream = channel.stream if channel is not None else stream
            # read the prefix, then exactly that many bytes (the boundary contract)
            prefix = b""
            while len(prefix) < 4:
                chunk = read_some(4 - len(prefix))
                if not chunk:
                    box["err"] = "channel closed before the length prefix completed"
                    return
                prefix += chunk
            (declared,) = struct.unpack("<I", prefix)
            body = b""
            while len(body) < declared:
                chunk = read_some(declared - len(body))
                if not chunk:
                    box["err"] = (f"channel closed after {len(body)} of {declared} announced "
                                  "bytes (message boundary violated)")
                    return
                body += chunk
            box["frame"] = prefix + body
        except Exception as exc:
            box["err"] = f"{type(exc).__name__}: {exc}"

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout_s * 2 + 1)
    if thread.is_alive():
        print(f"[FAIL] no complete frame on {endpoint} within {timeout_s}s "
              "(a silent channel is fine if nothing was sent; a partial prefix is not)")
        return None
    if "err" in box:
        print(f"[FAIL] {box['err']} — {_SECTION['frame']}")
        return None
    return box.get("frame")


def _connect_channel(endpoint: str, timeout_s: float, hello: bool, role: str):
    """(stream, channel, capabilities): the raw stream, plus a handshaken _Channel
    when ``hello`` is set (its read path enforces the envelope rules)."""
    from app.engine.ipc import transport
    from app.engine.ipc.native_client import ZethusCoreClient

    stream = transport.connect(endpoint, timeout_s)
    if not hello:
        return stream, None, None
    channel = ZethusCoreClient._handshake(stream, role, capabilities={"protocol": "1.0"},
                                          request_capabilities=None)
    print(f"handshake OK on {endpoint} ({role}); peer capabilities: "
          f"{json.dumps(channel.peer_capabilities, sort_keys=True)}")
    return channel.stream, channel, channel.peer_capabilities


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hex", help="frame bytes as hex (prefix included)")
    source.add_argument("--file", help="binary file holding one frame")
    source.add_argument("--golden", help="a vector name from ipc/proto/golden_frames.json")
    source.add_argument("--read", help="read one frame from a live endpoint (pipe path or socket)")
    source.add_argument("--base", help="read one frame from a channel of this pipe base "
                                       "(e.g. --base zethus-core with --channel events; avoids "
                                       "backslashes in argv, which Git Bash rewrites)")
    source.add_argument("--list-golden", action="store_true", help="list the golden vector names")
    parser.add_argument("--channel", choices=("control", "events"), default="events",
                        help="which channel --base names (default events)")
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--hello", action="store_true",
                        help="with --read: perform the gateway HELLO handshake first "
                             "(both core channels wait for the client's HELLO, so the "
                             "events pipe sends nothing without it)")
    parser.add_argument("--ping", type=int, metavar="NONCE",
                        help="with --read: send a ping on the control channel first, so "
                             "the events channel has a pong frame to inspect")
    args = parser.parse_args()

    if args.list_golden:
        try:
            vectors = json.loads(GOLDEN.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"golden file unreadable: {exc}")
            return 1
        for name, vec in vectors.items():
            if name.startswith("_"):
                continue
            print(f"  {name:28s} {vec['payload_message']:16s} {len(vec['frame_hex']) // 2:4d} B")
        return 0

    if args.base:
        base = args.base
        if sys.platform == "win32":
            args.read = "\\\\.\\pipe\\" + base + "-" + args.channel
        else:
            import tempfile
            args.read = f"{tempfile.gettempdir()}/{base}-{args.channel}.sock"
        print(f"endpoint: {args.read}")

    if args.hex:
        try:
            raw = bytes.fromhex(args.hex)
        except ValueError as exc:
            print(f"[FAIL] not valid hex: {exc}")
            return 1
    elif args.file:
        raw = Path(args.file).read_bytes()
    elif args.golden:
        vectors = json.loads(GOLDEN.read_text(encoding="utf-8"))
        vec = vectors.get(args.golden)
        if vec is None:
            print(f"[FAIL] unknown golden vector {args.golden!r}; --list-golden shows the names")
            return 1
        print(f"golden vector: {args.golden}")
        raw = bytes.fromhex(vec["frame_hex"])
    else:
        if args.hello or args.ping is not None:
            role = "events" if "events" in args.read else "control"

            def _send_ping():
                # the ping leaves only after the reader's handshake: the pong must
                # find us listening, or it flies past (Z-078 finding)
                from app.engine.ipc import messages as _messages, protocol as _P, transport as _transport
                from app.engine.ipc import wire as _wire
                from app.engine.ipc.native_client import ZethusCoreClient as _Client
                base = args.base or os.environ.get("ZETHUS_CORE_PIPE_BASE", "zethus-core")
                if sys.platform == "win32":
                    ctl = "\\\\.\\pipe\\" + base + "-control"
                else:
                    import tempfile
                    ctl = f"{tempfile.gettempdir()}/{base}-control.sock"
                channel = _Client._handshake(_transport.connect(ctl, args.timeout), "control",
                                             capabilities={"protocol": "1.0"},
                                             request_capabilities=None)
                channel.send_envelope(kind=_P.MESSAGE_KIND_COMMAND,
                                      payload=_wire.encode_message(_messages.REGISTRY, "Command",
                                                                   {"ping": {"nonce": args.ping}}))
                print(f"ping {args.ping} sent on {ctl}")
                channel.close()

            raw = read_one(args.read, max(args.timeout, 5.0),
                           hello=args.hello or args.ping is not None,
                           role=role, on_ready=_send_ping if args.ping is not None else None)
        else:
            raw = read_one(args.read, args.timeout)
        if raw is None:
            return 1
    return inspect(raw, expect_hello_ok=args.golden == "hello_ok_core")


if __name__ == "__main__":
    sys.exit(main())
