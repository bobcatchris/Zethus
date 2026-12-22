"""Z-060 probe: the gateway <-> native-core IPC protocol, end to end, CPU only.

Proof for BOARD row Z-060 (docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md sections 3 and 4):

  A. wire codec      — golden protobuf vectors, round-trips, int64 seed, unknown-field
                       skip, and (when the protobuf runtime is installed) a real
                       cross-check against google.protobuf serialization
  B. framing         — length-prefixed frames over real pipe handles, oversize refused
                       before allocation, truncated stream refused
  C. live session    — a full mock-core session over real Windows named pipes:
                       handshake + capabilities, generate with the preserved event
                       stream (job_started / step_progress / vram / latent_frame /
                       job_completed / job_released), cancel under the 250 ms budget,
                       ping, settings, spec fidelity
  C2. ack order      — a cancel_ack that lands between job_cancelled and job_released
                       (a reordering mock subclass in this file, nothing changed in
                       mock_core.py) is relayed by the leg, which ends at job_released;
                       a client whose leg ends at the first lifecycle event loses it
                       (mutant M_R1) (Z808-2b)
  C3. stale ack      — a cancel_ack that comes AFTER job_released names a job that is gone
                       and no leg of that job collects it; the next job's pump must not
                       relay it (the client counts and logs it instead), and the same arm
                       through a client with the filter removed does relay it (Z808-2c)
  D. guard rails     — wrong protocol major REJECTed, replayed sequence REJECTed,
                       foreign kind on the control channel REJECTed, payload CRC
                       refused, no-core connect raises NativeCoreUnavailable
  E. shared regions  — descriptor read-back with CRC, out-of-range and checksum
                       failures refused
  F. routing         — capability cells, the qualification manifest matrix, route +
                       reason in the model catalogue, dispatch_generate (a decision the
                       core cannot take ends the job by its reason, the native happy path,
                       native-without-core failing explicitly), torch-free import scan
  G. forced A/B      — ZETHUS_FORCE_ROUTE=native differential (Z-072): the manifest's
                       diagnostic route is inert without the env; with it the same job
                       dispatches through the IPC bridge (execution_mode native, the
                       legacy generator never invoked) and fails explicitly with no
                       core; the real zethus-core.exe is probed informationally

Run:  python tools/ops/probe_ipc_protocol.py
Exit 0 with every check PASS; a receipt lands in outputs/receipts/.
"""
from __future__ import annotations

import json
import os
import sys
import time
import threading
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

# unique pipe namespace for this run, BEFORE importing the ipc package. The pid alone is
# not enough under parallel sweeps (pids can repeat quickly in containers/CI and two runs
# of this file must never collide): add a per-run nonce (Z-116).
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-probe-{os.getpid()}-{os.urandom(3).hex()}"
RECEIPTS = ROOT / "outputs" / "receipts"

# the wire exercises unicode strings; a cp1252 console must never kill the probe
try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


# ---------------------------------------------------------------- A. wire codec
def section_wire() -> None:
    from app.engine.ipc import wire

    registry = {
        "Outer": {1: ("a", "v"), 2: ("b", "s"), 3: ("c", "m:Inner"), 4: ("d", "i"),
                  5: ("e", "d"), 7: ("g", "*v")},
        "Inner": {1: ("x", "v")},
    }
    # golden vector 1: varint 150 (protobuf spec example)
    got = wire.encode_message(registry, "Outer", {"a": 150})
    check("wire golden varint 150", got == b"\x08\x96\x01", repr(got))
    # golden vector 2: string "testing" (spec example)
    got = wire.encode_message(registry, "Outer", {"b": "testing"})
    check("wire golden string", got == b"\x12\x07testing", repr(got))
    # golden vector 3: embedded message (spec example)
    got = wire.encode_message(registry, "Outer", {"c": {"x": 150}})
    check("wire golden nested", got == b"\x1a\x03\x08\x96\x01", repr(got))
    # golden vector 4: negative int64 seed -5 -> 10-byte two's complement varint
    # (0xFFFFFFFFFFFFFFFB: 7-bit groups LSB first -> fb, ff*8, 01 — not little-endian)
    got = wire.encode_message(registry, "Outer", {"d": -5})
    check("wire golden int64 -5", got == b" \xfb" + b"\xff" * 8 + b"\x01", repr(got))

    # round-trip of a full envelope-like payload
    value = {"a": 2 ** 32, "b": "héllo — üncode ✓", "c": {"x": 7},
             "d": -(2 ** 42), "e": 3.5, "g": [1, 2, 2 ** 40]}
    data = wire.encode_message(registry, "Outer", value)
    back = wire.decode_message(registry, "Outer", data)
    ok = (back["a"] == 2 ** 32 and back["b"] == value["b"] and back["c"] == {"x": 7}
          and back["d"] == -(2 ** 42) and abs(back["e"] - 3.5) < 1e-15 and back["g"] == [1, 2, 2 ** 40])
    check("wire full round-trip", ok, repr(back))
    # proto3 defaults: zeros and empties are not serialized
    data = wire.encode_message(registry, "Outer", {"a": 0, "b": ""})
    check("wire proto3 default elision", data == b"", repr(data))
    # unknown fields are skipped
    data = wire.encode_message(registry, "Outer", {"a": 1}) + b"\xf8\x06\x01" + b"\x82\x07\x03abc"
    back = wire.decode_message(registry, "Outer", data)
    check("wire unknown fields skipped", back == {"a": 1}, repr(back))
    # malformed input is refused, not guessed
    for name, blob in (("truncated varint", b"\x08"),
                       ("field number 0", b"\x00\x01"),
                       ("truncated length field", b"\x12\x05ab"),
                       ("bad wire type", b"\x0f\x01")):
        try:
            wire.decode_message(registry, "Outer", blob)
            check(f"wire refuses {name}", False, "no error raised")
        except ValueError as exc:
            check(f"wire refuses {name}", True, str(exc))

    # a wire type that contradicts the field's declared kind is refused, not
    # reinterpreted (parity with the core's decoder): a length-delimited payload
    # under a varint tag used to decode as raw bytes, silently
    for name, blob in (("length-delimited under a varint tag", b"\x0a\x02hi"),
                       ("length-delimited under a double tag", b"\x2a\x02hi"),
                       ("fixed64 under a string tag", b"\x11" + b"\x00" * 8),
                       ("varint under a message tag", b"\x18\x01"),
                       ("length-delimited under a nested varint tag",
                        b"\x1a\x03\x0a\x01!")):
        try:
            wire.decode_message(registry, "Outer", blob)
            check(f"wire refuses {name}", False, "no error raised")
        except ValueError as exc:
            check(f"wire refuses {name}", True, str(exc)[:100])
    # the well-formed forms of the same fields still decode
    back = wire.decode_message(registry, "Outer",
                               wire.encode_message(registry, "Outer", {"a": 1, "e": 2.5,
                                                                      "c": {"x": 3}}))
    check("wire kind-matched fields still decode after the strictness",
          back.get("a") == 1 and abs(back.get("e", 0.0) - 2.5) < 1e-12
          and back.get("c") == {"x": 3}, repr(back))

    # cross-check against the real protobuf runtime when it is installed
    try:
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    except Exception as exc:                                # pragma: no cover
        check("wire protobuf-runtime cross-check", True, f"skipped: {exc}")
        return
    fdp = descriptor_pb2.FileDescriptorProto()
    fdp.name, fdp.package = "probe_cross.proto", "probe_cross"
    outer = fdp.message_type.add()
    outer.name = "Outer"
    field = outer.field.add()
    field.name, field.number = "a", 1
    field.type = descriptor_pb2.FieldDescriptorProto.TYPE_UINT64
    field = outer.field.add()
    field.name, field.number, field.type = "b", 2, descriptor_pb2.FieldDescriptorProto.TYPE_STRING
    field = outer.field.add()
    field.name, field.number = "g", 7
    field.type = descriptor_pb2.FieldDescriptorProto.TYPE_UINT64
    field.label = descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
    pool = descriptor_pool.DescriptorPool()
    desc = pool.Add(fdp)
    cls = message_factory.GetMessageClass(desc.message_types_by_name["Outer"])
    obj = cls(a=2 ** 32, b="héllo — üncode ✓")
    obj.g.extend([1, 2])
    reference = obj.SerializeToString()
    mine = wire.encode_message(registry, "Outer",
                               {"a": 2 ** 32, "b": "héllo — üncode ✓", "g": [1, 2]})
    check("wire protobuf-runtime cross-check (bytes equal)", mine == reference,
          f"mine {len(mine)}B vs protobuf {len(reference)}B")
    reparsed = cls.FromString(mine)
    check("wire protobuf-runtime parses our bytes",
          reparsed.a == 2 ** 32 and reparsed.b == "héllo — üncode ✓" and list(reparsed.g) == [1, 2])


# ---------------------------------------------------------------- B. framing
def section_framing() -> None:
    from app.engine.ipc import framing

    r, w = os.pipe()
    try:
        writer = lambda blob: os.write(w, blob)
        reader = lambda count: os.read(r, count)
        payload = os.urandom(70000)
        # the writer runs beside the reader, as both ends of a real channel do
        # (the OS pipe buffer is smaller than the frame)
        pump = threading.Thread(target=framing.write_frame, args=(writer, payload), daemon=True)
        pump.start()
        got = framing.read_frame(reader)
        pump.join(timeout=10)
        check("framing round-trip 70 KB over a real pipe", got == payload and not pump.is_alive())
    finally:
        os.close(r)
        os.close(w)
    # oversize refused before any payload byte is read: prefix plus a marked payload
    r, w = os.pipe()
    try:
        os.write(w, (100 * 1024 * 1024).to_bytes(4, "little") + b"PAYLOAD-MARKER")
        try:
            framing.read_frame(lambda count: os.read(r, count), max_frame=64 * 1024 * 1024)
            check("framing oversize refused before allocation", False, "no error raised")
        except framing.FrameTooLarge as exc:
            check("framing oversize refused before allocation", True, str(exc))
        # only the 4-byte prefix was consumed: the payload bytes are still in the pipe
        os.close(w)
        drained = b""
        while True:
            chunk = os.read(r, 4096)
            if not chunk:
                break
            drained += chunk
        check("framing oversize left payload unread", drained == b"PAYLOAD-MARKER", repr(drained))
    finally:
        try:
            os.close(r)
        except OSError:
            pass
    r, w = os.pipe()
    try:
        os.write(w, (10).to_bytes(4, "little") + b"12345")
        os.close(w)                      # the stream ends mid-frame
        try:
            framing.read_frame(lambda count: os.read(r, count))
            check("framing truncated stream refused", False, "no error raised")
        except framing.ConnectionClosed:
            check("framing truncated stream refused", True)
    finally:
        try:
            os.close(r)
        except OSError:
            pass


# ---------------------------------------------------------------- Cb. bounded send (Z-068)
def section_send_bound() -> None:
    """A send against a peer that never reads must raise TimeoutError within the write
    bound instead of blocking the writer forever (plan section 4.1; QA's Z-068 stack
    evidence: the client sat in an unbounded pipe write while the mock sat in ReadFile)."""
    if sys.platform != "win32":
        print("       (bounded send: windows named-pipe case, skipped off-windows)")
        return
    from app.engine.ipc import transport

    ctl, _evt = fresh_endpoints("sendbound")
    held: list = []
    gen = transport.serve(ctl, lambda: True)       # held reference: the instance stays open
    def _server():
        for stream in gen:
            held.append(stream)                    # accept the client, then never read a byte
            return
    threading.Thread(target=_server, daemon=True).start()
    time.sleep(0.2)
    try:
        stream = transport.connect(ctl, timeout_s=5, write_timeout_ms=750)
    except OSError as exc:
        check("send bound stalled-peer setup", False, str(exc))
        return
    t0 = time.perf_counter()
    try:
        stream.write_all(b"x" * (200 * 1024))      # 200 KB into a 64 KB buffer nobody drains
        check("send bound: stalled peer raises TimeoutError", False, "the write completed")
    except TimeoutError as exc:
        dt_ms = (time.perf_counter() - t0) * 1000
        check("send bound: stalled peer raises TimeoutError", "timed out" in str(exc), str(exc))
        check("send bound: raise lands on the configured bound",
              dt_ms < 2000.0, f"{dt_ms:.0f} ms against the 750 ms bound")
    except OSError as exc:
        check("send bound: stalled peer raises TimeoutError", False, f"OSError instead: {exc}")
    finally:
        stream.close()
        if held:
            held[0].close()


# ---------------------------------------------------------------- shared helpers
def fresh_endpoints(tag: str) -> tuple[str, str]:
    base = os.environ["ZETHUS_CORE_PIPE_BASE"]
    return (f"\\\\.\\pipe\\{base}-{tag}-ctl", f"\\\\.\\pipe\\{base}-{tag}-evt")


def section_session() -> dict:
    from app.engine.ipc import mock_core
    from app.engine.ipc.native_client import ZethusCoreClient
    from app.engine.ipc import protocol as P

    ctl, evt = fresh_endpoints("session")
    caps = {"model.ltx25_distilled": "e2e_verified",
            "model.qwen21_turbo": "build_verified",
            "cancel.granularity_ms": "12"}
    mock = mock_core.MockZethusCore(ctl, evt, capabilities=caps, steps=4, step_seconds=0.05)
    mock.start()
    time.sleep(0.2)
    try:
        client = ZethusCoreClient.connect(control_endpoint=ctl, event_endpoint=evt)
        check("session handshake + capabilities", client.capabilities.get("implementation") == "zethus-core"
              and client.capabilities.get("model.ltx25_distilled") == "e2e_verified",
              json.dumps(client.capabilities, sort_keys=True))

        seen: list[dict] = []
        job = {"job_id": "probe_job_1", "model_id": "ltx25_distilled",
               "prompt": "a lighthouse in fog", "negative_prompt": "blurry",
               "resolution": "640x384", "steps": 4, "seed": -1, "frames": 17,
               "image_b64": "data:image/png;base64,AQID",
               "mask_png": "data:image/png;base64,BAUF",
               "guide_frames": ["data:image/png;base64,Ag==", "data:image/png;base64,Cg=="],
               "guide_mode": "V", "cfg": 3.5, "denoising_strength": 0.75, "rgba": False,
               "prompt_enhancer": "", "teacache": True}
        result = client.run_generate(job, emit=seen.append, timeout_s=30)
        names = [e.get("event") for e in seen]
        expected = ["job_started", "step_progress", "vram", "step_progress", "latent_frame",
                    "step_progress", "step_progress", "job_completed", "job_released"]
        check("session preserved event stream", names == expected, str(names))
        sp = next(e for e in seen if e.get("event") == "step_progress")
        check("session step_progress shape",
              sp.get("step") == 1 and sp.get("total_steps") == 4
              and "step_time_s" in sp and "eta_seconds" in sp
              and sp.get("vram_dedicated_mb") == 4097.0 and sp.get("vram_shared_mb") == 0.0
              and sp.get("tflops_sustained") == 91.9, json.dumps(sp, default=str)[:160])
        vram = next(e for e in seen if e.get("event") == "vram")
        check("session vram shape (pinned + allowance ride along)",
              vram.get("vram_shared_mb") == 0.0 and "vram_pinned_allocator_mb" in vram
              and "vram_shared_allowance_mb" in vram, json.dumps(vram)[:160])
        frame = next(e for e in seen if e.get("event") == "latent_frame")
        check("session latent_frame webp relayed",
              isinstance(frame.get("webp"), bytes) and frame["webp"].startswith(b"RIFF")
              and frame.get("step") == 2 and frame.get("frame_idx") == 1)
        started = seen[0]
        check("session job_started carries hardware",
              started.get("gpu") == "Mock Core (conformance)" and started.get("execution_mode") == "native")
        check("session result is the core's receipt",
              result.get("execution_mode") == "native"
              and result.get("video_url") == "/outputs/videos/mock.mp4"
              and isinstance(result.get("seed"), int) and result["seed"] >= 0
              and result.get("component_routes", {}).get("denoise") == "native"
              and result.get("kernel_ids") == ["mock.gemm.v1"],
              json.dumps(result, default=str)[:200])
        spec = mock.received_specs[-1]
        import base64 as _b64
        spec_ok = {
            "width": spec.get("width") == 640, "height": spec.get("height") == 384,
            "seed stays negative for the core to resolve": spec.get("seed") == -1,
            "teacache is a real bool": spec.get("teacache") is True,
            "image_start inline bytes": spec.get("image_start", {}).get("inline_bytes") == _b64.b64decode("AQID"),
            "mask inline bytes": spec.get("mask", {}).get("inline_bytes") == _b64.b64decode("BAUF"),
            "two guide frames": len(spec.get("guide_frames", [])) == 2,
            "guide mode": spec.get("guide_mode") == "V",
            "cfg": spec.get("cfg") == 3.5,
        }
        check("session spec fidelity (resolution split, payload bytes, negative seed)",
              all(spec_ok.values()),
              "; ".join(f"{k}: {v}" for k, v in spec_ok.items()))

        pong = client.send_ping(4242, timeout_s=10)
        check("session ping/pong nonce", pong.get("nonce") == 4242)

        client.send_settings(memory_profile=4, attention="veda")
        time.sleep(0.2)
        check("session settings accepted", any(
            e.get("event") == "settings_queued" for e in _drain(client)))

        # cancel under the 250 ms budget: flag set mid-run, cancel_ack observed
        import threading as _th
        cancel_flag = _th.Event()
        seen2: list[dict] = []
        t_start = time.perf_counter()

        def _cancel_later():
            cancel_flag.set()
            nonlocal t_cancel
            t_cancel = time.perf_counter()

        t_cancel = t_start
        timer = _th.Timer(0.06, _cancel_later)
        timer.start()
        from app.engine.ipc.native_client import JobCancelled
        try:
            client.run_generate({"job_id": "probe_job_2", "model_id": "ltx25_distilled",
                                 "steps": 40, "resolution": "640x384"},
                                emit=seen2.append, cancel_flag=cancel_flag, timeout_s=30)
            check("session cancel surfaces", False, "run_generate returned normally")
        except JobCancelled as exc:
            ack = next((e for e in seen2 if e.get("event") == "cancel_ack"), None)
            terminated = next((e for e in seen2 if e.get("event") == "job_cancelled"), None)
            latency_ms = (time.perf_counter() - t_cancel) * 1000
            check("session cancel surfaces with ack + terminal",
                  ack is not None and terminated is not None,
                  f"events {len(seen2)}, cancel->terminal {latency_ms:.1f} ms (budget 250)")
            check("session cancel under the 250 ms budget", latency_ms < 250.0,
                  f"{latency_ms:.1f} ms")
        finally:
            timer.cancel()

        client.close()

        # required capability missing -> explicit refusal, no half session
        # (the main client is closed: the mock's control pipe serves one session at a time)
        try:
            ZethusCoreClient.connect(control_endpoint=ctl, event_endpoint=evt,
                                     request_capabilities=["model.does_not_exist"])
            check("session missing capability refused", False, "connected anyway")
        except P.ProtocolError as exc:
            check("session missing capability refused", "required capabilities" in str(exc),
                  str(exc)[:120])
    finally:
        mock.stop()

    # no core on the endpoint -> NativeCoreUnavailable (the explicit no-silent-fallback error)
    ctl2, evt2 = fresh_endpoints("absent")
    try:
        ZethusCoreClient.connect(control_endpoint=ctl2, event_endpoint=evt2, timeout_s=2.0)
        check("session absent core -> NativeCoreUnavailable", False, "connected?!")
    except P.NativeCoreUnavailable as exc:
        check("session absent core -> NativeCoreUnavailable", True, str(exc)[:120])
    return {}


# ---------------------------------------------------------------- C2. the ack between the terminal event and job_released (Z808-2b)
def _reordering_mock_class():
    """The mock core with its cancel_ack held until one job event is out and then published at once. By default that event is the job's
    terminal one, so the order on the event channel is job_cancelled, cancel_ack, job_released (Z808-2b); with ``after_release=True``
    it is job_released, so the order is job_cancelled, job_released, cancel_ack: the late ack of Z-808, which no leg of the finished
    job sees (Z808-2c). The real core's late ack lands in either place.

    The seam is this subclass, not a change to mock_core.py: the control thread's cancel_ack and the job thread's events all go through
    ``_emit_event`` (mock_core.py), so one override orders them. The job thread waits (5 s at most) for the ack to be held before it
    sends the event the ack follows, so which thread is ahead cannot change the order. A job's length is its own spec's ``steps``
    (the mock takes one length per core), so a cancelled first job can be long and the job after it short."""
    from app.engine.ipc import mock_core

    class ReorderingMock(mock_core.MockZethusCore):
        def __init__(self, *args, after_release: bool = False, **kwargs):
            super().__init__(*args, **kwargs)
            self._after_release = after_release
            self._held_acks: list[dict] = []
            self._ack_held = threading.Event()
            self.acks_published = threading.Event()

        def _on_generate(self, spec: dict, env: dict):
            self.steps = int(spec.get("steps") or self.steps)
            super()._on_generate(spec, env)

        def _emit_event(self, event: dict):
            kind = event.get("event")
            if kind == "cancel_ack":
                self._held_acks.append(event)
                self._ack_held.set()
                return
            # the event the ack follows; a job that was not cancelled has no ack to wait for
            if kind == ("job_released" if self._after_release else "job_cancelled") and self._cancel.is_set():
                self._ack_held.wait(5.0)
                super()._emit_event(event)
                held, self._held_acks = self._held_acks, []
                for ack in held:
                    super()._emit_event(ack)
                self.acks_published.set()
                return
            super()._emit_event(event)

    return ReorderingMock


def _client_copy_with_one_edit(tag: str, old: str, new: str):
    """native_client.py with ONE counted text edit inside ``ZethusCoreClient.run_generate``, loaded as a sibling of the real module
    (its relative imports resolve through the real package); returns the copy's ZethusCoreClient.

    The anchor must occur exactly once in that method, else this raises: a moved line is a red check, not a skip. It is counted
    inside ``run_generate`` and not over the whole module, because the relay's lines are now also the standalone Prompt+ and
    upscale routes' (``run_enhance_prompt``, ``run_upscale``): these mutants are about the generate relay, and the same edit
    somewhere else in the module would not be the mutant its name says."""
    import importlib.util
    from app.engine.ipc import native_client
    src = Path(native_client.__file__).read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)
    first = next((i for i, line in enumerate(lines) if line.startswith("    def run_generate(")), None)
    if first is None:
        raise AssertionError(f"mutant {tag}: ZethusCoreClient.run_generate was not found in native_client.py")
    # the method runs to the next method, decorator or top-level statement (anything indented four or fewer, or a def)
    last = next((i for i in range(first + 1, len(lines))
                 if lines[i].strip() and (not lines[i].startswith("     ") or lines[i].startswith("    def ")
                                          or lines[i].startswith("    async def ") or lines[i].startswith("    @"))), len(lines))
    start, end = sum(len(line) for line in lines[:first]), sum(len(line) for line in lines[:last])
    body = src[start:end]
    found = body.count(old)
    if found != 1:
        raise AssertionError(f"mutant {tag}: anchor {old!r} found {found} times inside run_generate "
                             f"({src.count(old) - found} more elsewhere in native_client.py), not once")
    changed = src[:start] + body.replace(old, new) + src[end:]
    name = f"{native_client.__name__}_{tag}"
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    mod.__package__ = native_client.__package__
    sys.modules[name] = mod
    exec(compile(changed, f"<{name}>", "exec"), mod.__dict__)
    return mod.ZethusCoreClient


def _mutant_client_m_r1():
    """Mutant M_R1 of Z808-2b: terminal() is true on the first lifecycle event, so the leg ends before job_released (the documented
    end, run_generate)."""
    return _client_copy_with_one_edit(
        "m_r1", 'return evt.get("job_id") == job_id and evt.get("event") == "job_released"',
        'return evt.get("job_id") == job_id and evt.get("event") in (\n'
        '                "job_completed", "job_failed", "job_cancelled", "job_rejected", "job_released")')


def _mutant_client_no_filter():
    """Mutant of Z808-2c: the job-id test of run_generate's relay is replaced by ``False``, so the next job's pump relays whatever is
    first in the queue again. It needs the filter: on a client without it the anchor is not there and this raises."""
    return _client_copy_with_one_edit("no_filter", "if other and other != job_id:", "if False:")


def _ack_between_facts(client_cls, tag: str) -> dict:
    """One job cancelled mid-run against the reordering mock, through ``client_cls``: the events its leg relayed, in order, and how
    run_generate ended."""
    ctl, evt = fresh_endpoints(tag)
    mock = _reordering_mock_class()(ctl, evt, capabilities={"model.ltx25_distilled": "e2e_verified"}, steps=40, step_seconds=0.05)
    mock.start()
    time.sleep(0.2)
    seen: list[dict] = []
    ended = "returned normally"
    client = None
    cancel_flag = threading.Event()
    timer = threading.Timer(0.06, cancel_flag.set)
    try:
        client = client_cls.connect(control_endpoint=ctl, event_endpoint=evt)
        timer.start()
        try:
            client.run_generate({"job_id": "probe_ack_order", "model_id": "ltx25_distilled", "steps": 40, "resolution": "640x384"},
                                emit=seen.append, cancel_flag=cancel_flag, timeout_s=30)
        except Exception as exc:                       # JobCancelled is the expected end (the mutant's class carries the same name)
            ended = type(exc).__name__
    finally:
        timer.cancel()
        if client is not None:
            client.close()
        mock.stop()
    return {"names": [e.get("event") for e in seen], "ended": ended}


def _ack_between_ok(names: list) -> bool:
    """job_cancelled, cancel_ack and job_released, each once and in that order: the leg relayed the ack that landed before its end."""
    want = ("job_cancelled", "cancel_ack", "job_released")
    return all(names.count(k) == 1 for k in want) and names.index(want[0]) < names.index(want[1]) < names.index(want[2])


def section_ack_order() -> None:
    """Z808-2b: a cancel_ack that lands between job_cancelled and job_released is relayed by the leg, which ends at job_released;
    the arm goes red when the leg ends at the first lifecycle event instead (M_R1). The ack that lands AFTER job_released is the next
    job's concern (Z808-2c), not this arm's."""
    from app.engine.ipc.native_client import ZethusCoreClient
    real = _ack_between_facts(ZethusCoreClient, "ackorder")
    check("ack order: the cancelled leg ends in JobCancelled", real["ended"] == "JobCancelled", real["ended"])
    check("ack order: cancel_ack between job_cancelled and job_released is relayed by the leg",
          _ack_between_ok(real["names"]), "last events: " + ", ".join(str(n) for n in real["names"][-4:]))
    mutant = _ack_between_facts(_mutant_client_m_r1(), "ackm1")
    check("ack order mutant M_R1 (the leg ends at the first lifecycle event): the arm goes red",
          mutant["names"][-1:] == ["job_cancelled"] and not _ack_between_ok(mutant["names"]),
          "last events: " + ", ".join(str(n) for n in mutant["names"][-4:]))


# ---------------------------------------------------------------- C3. a late ack of a finished job does not reach the next job (Z808-2c)
def _stale_ack_facts(client_cls, tag: str) -> dict:
    """Job 1 cancelled mid-run against the mock that publishes the ack AFTER job_released, then job 2 run to its end on the SAME client,
    through ``client_cls``: what each job's emit callback was handed, whether the stale ack was waiting in the client's queue when
    job 2 started, the client's count of dropped events, and what the client logged."""
    import logging
    first_id, next_id = "probe_stale_first", "probe_stale_next"

    class Capture(logging.Handler):
        def __init__(self):
            super().__init__(logging.WARNING)
            self.messages: list[str] = []

        def emit(self, record):
            self.messages.append(record.getMessage())

    capture = Capture()
    ipc_logger = logging.getLogger("app.engine.ipc")        # the real client's logger and the mutant copy's both sit below it
    old_level = ipc_logger.level
    ipc_logger.setLevel(logging.WARNING)
    ipc_logger.addHandler(capture)
    ctl, evt = fresh_endpoints(tag)
    mock = _reordering_mock_class()(ctl, evt, capabilities={"model.ltx25_distilled": "e2e_verified"}, steps=40, step_seconds=0.05,
                                    after_release=True)
    mock.start()
    time.sleep(0.2)
    seen_first: list[dict] = []
    seen_next: list[dict] = []
    ended = {"first": "returned normally", "next": "returned normally"}
    queued = False
    dropped = None
    client = None
    cancel_flag = threading.Event()
    timer = threading.Timer(0.06, cancel_flag.set)
    try:
        client = client_cls.connect(control_endpoint=ctl, event_endpoint=evt)
        timer.start()
        try:
            client.run_generate({"job_id": first_id, "model_id": "ltx25_distilled", "steps": 40, "resolution": "640x384"},
                                emit=seen_first.append, cancel_flag=cancel_flag, timeout_s=30)
        except Exception as exc:                       # JobCancelled is the expected end (the mutant's class carries the same name)
            ended["first"] = type(exc).__name__
        # the ack follows job_released on the wire: wait until the mock has sent it and the client's reader has queued it, which is the
        # state the next job's pump starts from
        mock.acks_published.wait(5.0)
        deadline = time.monotonic() + 5.0
        while client._events.qsize() < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        queued = client._events.qsize() >= 1
        try:
            client.run_generate({"job_id": next_id, "model_id": "ltx25_distilled", "steps": 2, "resolution": "640x384"},
                                emit=seen_next.append, timeout_s=30)
        except Exception as exc:
            ended["next"] = type(exc).__name__
        dropped = getattr(client, "dropped_foreign_events", None)
    finally:
        timer.cancel()
        if client is not None:
            client.close()
        mock.stop()
        ipc_logger.removeHandler(capture)
        ipc_logger.setLevel(old_level)
    return {"first_id": first_id, "next_id": next_id, "first": seen_first, "next": seen_next, "ended": ended, "queued": queued,
            "dropped": dropped, "logged": list(capture.messages)}


def _stale_ack_in(events: list, first_id: str) -> bool:
    """True when the next job's stream carries the previous job's late ack: a cancel_ack, or any event that names the previous job."""
    return any(e.get("event") == "cancel_ack" or e.get("job_id") == first_id for e in events)


def section_stale_ack() -> None:
    """Z808-2c: a cancel_ack that follows job_released names a job that is gone, and no leg of that job collects it; it waits in the
    client's queue, and the NEXT job's pump would relay it into that job's stream. The pump drops it instead (counted, logged); the same
    arm through a client with that filter removed relays it (the mutant). Needs the filter in native_client.py."""
    from app.engine.ipc.native_client import ZethusCoreClient
    real = _stale_ack_facts(ZethusCoreClient, "stale")
    first_names = [e.get("event") for e in real["first"]]
    next_names = [e.get("event") for e in real["next"]]
    check("stale ack: job 1 is cancelled and its late cancel_ack waits in the client's queue when job 2 starts",
          real["ended"]["first"] == "JobCancelled" and first_names[-1:] == ["job_released"] and "cancel_ack" not in first_names
          and real["queued"],
          f"job 1 ended {real['ended']['first']}, last events {first_names[-3:]}, queued {real['queued']}")
    check("stale ack: job 2 runs to its end on the same client with only its own events",
          real["ended"]["next"] == "returned normally" and next_names[-1:] == ["job_released"] and "job_completed" in next_names
          and all(e.get("job_id") == real["next_id"] for e in real["next"]),
          f"job 2 ended {real['ended']['next']}, {len(next_names)} events, last {next_names[-2:]}")
    check("a_stale_cancel_ack_of_the_previous_job_is_not_relayed_into_the_next_job",
          not _stale_ack_in(real["next"], real["first_id"]), f"job 2's events: {sorted(set(map(str, next_names)))}")
    named = [m for m in real["logged"] if real["first_id"] in m]
    check("stale ack: the client counted the drop once and logged it once, naming the event and both jobs",
          real["dropped"] == 1 and len(named) == 1 and "cancel_ack" in named[0] and real["next_id"] in named[0],
          f"dropped {real['dropped']}, logged {named}")
    mutant = _stale_ack_facts(_mutant_client_no_filter(), "stalem")
    check("stale ack mutant (the job-id filter removed): the stale ack reaches job 2 and nothing is counted",
          mutant["queued"] and mutant["ended"]["next"] == "returned normally" and _stale_ack_in(mutant["next"], mutant["first_id"])
          and not mutant["dropped"],
          f"job 2's events: {sorted(set(str(e.get('event')) for e in mutant['next']))}, dropped {mutant['dropped']}")


class _ReadTimeout(Exception):
    pass


def read_frame_bounded(stream, timeout_s: float = 10.0):
    """One frame, or _ReadTimeout: under parallel load a stalled peer must fail the check,
    not hang the sweep (a raw channel read has no deadline of its own) - Z-116."""
    import threading as _threading
    from app.engine.ipc import framing as _framing
    box: dict = {}

    def run():
        try:
            box["frame"] = _framing.read_frame(stream.read_some)
        except BaseException as exc:                 # closed peer, protocol error, ...
            box["err"] = exc

    thread = _threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        raise _ReadTimeout(f"no frame within {timeout_s}s")
    if "err" in box:
        raise box["err"]
    return box["frame"]


def _drain(client) -> list[dict]:
    out = []
    while True:
        try:
            out.append(client._events.get_nowait())
        except Exception:
            return out


# ---------------------------------------------------------------- D. guard rails
def section_guards() -> None:
    from app.engine.ipc import framing, messages, mock_core, protocol as P, wire
    from app.engine.ipc.native_client import _Channel
    from app.engine.ipc import transport

    ctl, evt = fresh_endpoints("guards")
    mock = mock_core.MockZethusCore(ctl, evt, steps=1)
    mock.start()
    time.sleep(0.2)
    stream = None
    try:
        # wrong protocol major -> REJECT before anything else happens
        stream = transport.connect(ctl, 5.0)
        ch = _Channel(stream, "control")
        hello = wire.encode_message(messages.REGISTRY, "Hello",
                                    {"implementation": "zethus-gateway", "major": 2, "minor": 0})
        ch.send_envelope(kind=P.MESSAGE_KIND_HELLO, payload=hello)
        env = ch.read_envelope()
        rej = wire.decode_message(messages.REGISTRY, "Reject", env.get("payload", b""))
        check("guards wrong major REJECTed",
              env.get("kind") == P.MESSAGE_KIND_REJECT
              and rej.get("code") == P.REJECT_CODE_PROTOCOL_MAJOR_MISMATCH,
              f"code {rej.get('code')} ({P.REJECT_NAMES.get(rej.get('code'))})")
        stream.close()
        stream = None

        # handshake, then replay a sequence -> REJECT_SEQUENCE_REPLAYED
        stream = transport.connect(ctl, 5.0)
        ch = _Channel(stream, "control")
        hello = wire.encode_message(messages.REGISTRY, "Hello",
                                    {"implementation": "zethus-gateway",
                                     "major": P.PROTOCOL_MAJOR, "minor": P.PROTOCOL_MINOR})
        ch.send_envelope(kind=P.MESSAGE_KIND_HELLO, payload=hello)
        env = ch.read_envelope()
        assert env.get("kind") == P.MESSAGE_KIND_HELLO_OK
        payload = wire.encode_message(messages.REGISTRY, "Command", {"ping": {"nonce": 1}})
        # the handshake consumed sequence 1, so the first command is sequence 2;
        # sending sequence 2 again is the replay under test. Both frames leave
        # back to back: the accepted ping answers on the events channel (not
        # open here), so nothing on control answers the first frame.
        env1 = messages.encode_envelope(kind=P.MESSAGE_KIND_COMMAND, payload=payload, sequence=2)
        env_dup = messages.encode_envelope(kind=P.MESSAGE_KIND_COMMAND, payload=payload, sequence=2)
        stream.write_all(framing._LEN.pack(len(env1)) + env1)
        stream.write_all(framing._LEN.pack(len(env_dup)) + env_dup)
        frame = read_frame_bounded(stream, 10.0)
        rej_env = messages.decode_envelope(frame)
        rej = wire.decode_message(messages.REGISTRY, "Reject", rej_env.get("payload", b""))
        check("guards replayed sequence REJECTed",
              rej.get("code") == P.REJECT_CODE_SEQUENCE_REPLAYED,
              f"code {P.REJECT_NAMES.get(rej.get('code'))}")
        # foreign kind on the control channel -> REJECT_SCHEMA_UNKNOWN
        bogus = messages.encode_envelope(kind=P.MESSAGE_KIND_EVENT, payload=b"\x08\x01", sequence=3)
        stream.write_all(framing._LEN.pack(len(bogus)) + bogus)
        frame = read_frame_bounded(stream, 10.0)
        rej_env = messages.decode_envelope(frame)
        rej = wire.decode_message(messages.REGISTRY, "Reject", rej_env.get("payload", b""))
        check("guards foreign kind on control REJECTed",
              rej.get("code") == P.REJECT_CODE_SCHEMA_UNKNOWN,
              f"code {P.REJECT_NAMES.get(rej.get('code'))}")
        # corrupted payload CRC never reaches a handler
        good = messages.encode_envelope(kind=P.MESSAGE_KIND_COMMAND, payload=payload, sequence=3)
        corrupted = bytearray(good)
        corrupted[-1] ^= 0xFF
        try:
            messages.decode_envelope(bytes(corrupted))
            check("guards corrupted CRC refused", False, "no error raised")
        except P.ProtocolError as exc:
            check("guards corrupted CRC refused", True, str(exc)[:100])
        check("guards mock accepted exactly the one valid command",
              len(mock.received_commands) == 1 and mock.received_commands[0]["cmd"] == "ping",
              str(mock.received_commands))
    finally:
        if stream is not None:
            stream.close()
        mock.stop()


# ---------------------------------------------------------------- E. shared regions
def section_regions() -> None:
    from app.engine.ipc.native_client import read_shared_region, RegionOutOfRange
    from app.engine.ipc import protocol as P

    from multiprocessing.shared_memory import SharedMemory
    region_id = f"zethus-probe-region-{os.getpid()}"
    shm = SharedMemory(name=region_id, create=True, size=4096)
    try:
        payload = b"mock preview bytes" * 10
        shm.buf[0:len(payload)] = payload
        got = read_shared_region({"region_id": region_id, "offset": 0, "length": len(payload),
                                  "media_type": "application/octet-stream",
                                  "crc32": zlib.crc32(payload) & 0xFFFFFFFF})
        check("regions descriptor read-back with crc", got == payload)
        # out-of-range window refused without touching memory
        try:
            read_shared_region({"region_id": region_id, "offset": 4000, "length": 200})
            check("regions out-of-range refused", False, "read anyway")
        except RegionOutOfRange as exc:
            check("regions out-of-range refused", True, str(exc)[:120])
        # checksum mismatch refused
        try:
            read_shared_region({"region_id": region_id, "offset": 0, "length": len(payload),
                                "crc32": 0xDEADBEEF})
            check("regions bad crc refused", False, "accepted")
        except P.ProtocolError as exc:
            check("regions bad crc refused", True, str(exc)[:100])
        # a window outside any mapping is refused
        try:
            read_shared_region({"region_id": f"zethus-does-not-exist-{os.getpid()}",
                                "offset": 0, "length": 8})
            check("regions unknown region refused", False, "accepted")
        except P.ProtocolError as exc:
            check("regions unknown region refused", True, str(exc)[:100])
    finally:
        try:
            shm.close()
            shm.unlink()
        except Exception:
            pass


# ---------------------------------------------------------------- F. routing + dispatch
def section_routing() -> None:
    from app.engine.ipc import routing
    from app.engine.ipc.protocol import NativeCoreUnavailable

    gfx = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}
    nv = {"vendor": "NVIDIA", "backend": "cuda", "device": "NVIDIA GeForce RTX 5060 Ti"}
    nv_tp2 = {**nv, "world_size": 2}
    cells = (routing.capability_cell(gfx), routing.capability_cell(nv),
             routing.capability_cell(nv_tp2), routing.capability_cell(None),
             routing.capability_cell({}))
    check("routing capability cells",
          cells == ("windows+gfx1100", "windows+sm120+single", "windows+sm120+tp2",
                    "unknown", "unknown"),
          ", ".join(str(c) for c in cells))

    manifest = {"version": 1, "minimum_qualification": "e2e_verified",
                "routes": [
                    {"family": "ltx25_distilled", "capability_cell": "windows+gfx1100",
                     "qualification": "e2e_verified", "reason": "probe route"},
                    {"family": "h3_eros", "capability_cell": "windows+gfx1100",
                     "qualification": "build_verified", "reason": "not far enough"},
                ]}
    path = ROOT / "Temp" / f"probe_routes_{os.getpid()}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(manifest), encoding="utf-8")

    d = routing.route_for("ltx", "ltx25_distilled", hardware=gfx,
                          core_capabilities=None, manifest_path=str(path))
    check("routing qualified family, no core -> legacy with reason",
          d.mode == "legacy" and "no connected core advertises it" in d.reason, d.reason)
    d = routing.route_for("ltx", "ltx25_distilled", hardware=gfx,
                          core_capabilities={"model.ltx25_distilled": "e2e_verified"},
                          manifest_path=str(path))
    check("routing qualified family + core agreement -> native",
          d.mode == "native" and d.cell == "windows+gfx1100"
          and d.qualification == "e2e_verified", d.reason)
    d = routing.route_for("ltx", "ltx25_distilled", hardware=gfx,
                          core_capabilities={"model.ltx2_5_distilled": "e2e_verified"},
                          manifest_path=str(path))
    check("routing accepts the core's family alias spelling, naming it in the reason",
          d.mode == "native" and "(core advertises it as ltx2_5_distilled)" in d.reason,
          d.reason)
    d = routing.route_for("h3", "h3_eros", hardware=gfx,
                          core_capabilities={"model.h3_eros": "build_verified"},
                          manifest_path=str(path))
    check("routing below-minimum qualification -> legacy with reason",
          d.mode == "legacy" and "below the required" in d.reason, d.reason)
    d = routing.route_for("h3", "h3_eros", hardware={"vendor": "NVIDIA", "backend": "cuda",
                                                     "device": "RTX 5060 Ti"},
                          core_capabilities={"model.h3_eros": "production_enabled"},
                          manifest_path=str(path))
    check("routing foreign cell -> legacy with reason",
          d.mode == "legacy" and "no native qualification" in d.reason, d.reason)
    d = routing.route_for("mystery", None, hardware=gfx, manifest_path=str(path))
    check("routing unknown checkpoint -> legacy naming the model",
          d.mode == "legacy" and "mystery" in d.reason, d.reason)
    d = routing.route_for("wan22", "wan22", hardware=gfx,
                          core_capabilities={"model.wan22": "production_enabled"},
                          manifest_path=str(path))
    check("routing unlisted family -> legacy with reason",
          d.mode == "legacy" and "no native qualification" in d.reason, d.reason)

    # ---- dispatch_generate: the three modes ----
    from app.engine import engine_bridge
    events: list[dict] = []
    emit = events.append
    # the Z-094 promotion put ltx25_distilled on the shipped manifest (windows+gfx1100,
    # e2e_verified, hybrid): with no core advertising it the core cannot take the job, and
    # the reason must name the unavailability explicitly - a promoted family never silently
    # looks unqualified (route-promotion gate, Z-129 era). The job ends at the dispatch by
    # that reason: the core is the only executor.
    from app.engine.ipc import routing as _routing
    _routing.reset_core_caps_cache()
    ended = ""
    try:
        engine_bridge.dispatch_generate(
            {"job_id": "d1", "model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
             "prompt": "p", "resolution": "640x384", "steps": 4},
            emit=emit, hardware=gfx)
    except NativeCoreUnavailable as exc:
        ended = str(exc)
    check("dispatch default manifest -> promoted but unconnected ends the job at the dispatch, "
          "naming the unavailability (NativeCoreUnavailable carries the route's reason)",
          bool(ended) and ended == events[0]["route"]["reason"]
          and events[0]["event"] == "route_selected"
          and events[0]["route"]["mode"] == "legacy"
          and "no connected core advertises it" in events[0]["route"]["reason"],
          events[0]["route"]["reason"])

    # the dispatch tests route through the temp manifest (ZETHUS_NATIVE_ROUTES),
    # exactly the env the gateway would set to point at a promoted policy file
    os.environ["ZETHUS_NATIVE_ROUTES"] = str(path)
    try:
        # native route + no listening core -> the job FAILS, never downgrades
        events.clear()
        try:
            engine_bridge.dispatch_generate(
                {"job_id": "d2", "model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
                 "prompt": "p", "resolution": "640x384", "steps": 4},
                emit=emit, hardware=gfx,
                core_capabilities={"model.ltx25_distilled": "e2e_verified"})
            check("dispatch native without core fails explicitly", False, "returned")
        except NativeCoreUnavailable as exc:
            check("dispatch native without core fails explicitly", True, str(exc)[:130])

        # native route + live mock on the default endpoints -> a real native run through dispatch
        from app.engine.ipc import mock_core
        from app.engine.ipc import protocol as P
        ctl, evt = P.control_endpoint(), P.event_endpoint()
        mock = mock_core.MockZethusCore(ctl, evt, capabilities={"model.ltx25_distilled": "e2e_verified"},
                                        steps=2, step_seconds=0.03)
        mock.start()
        time.sleep(0.2)
        events.clear()
        try:
            result = engine_bridge.dispatch_generate(
                {"job_id": "d3", "model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
                 "prompt": "p", "resolution": "640x384", "steps": 2},
                emit=emit, hardware=gfx,
                core_capabilities={"model.ltx25_distilled": "e2e_verified"})
            names = [e.get("event") for e in events]
            check("dispatch native happy path end to end",
                  result is not None and result.get("execution_mode") == "native"
                  and "route_selected" in names and names.count("step_progress") == 2
                  and "job_completed" in names and "job_released" in names,
                  str(names))
        finally:
            mock.stop()
    finally:
        os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
    path.unlink(missing_ok=True)

    # ---- catalogue exposure ----
    route = engine_bridge.describe_model("ltx-2.5-22b-distilled_diffusion_model_int8_convrot", "ltx")["route"]
    check("catalogue carries route + reason for every family",
          isinstance(route, dict) and route.get("mode") in ("native", "legacy")
          and bool(route.get("reason")), json.dumps(route))
    raw = engine_bridge.describe_model("some-raw-encoder-file", "qwen_2_1")
    check("catalogue raw files carry no route", raw.get("route") is None)

    # ---- torch-free scan ----
    import ast
    targets = sorted((BACKEND / "app" / "engine" / "ipc").glob("*.py")) + [
        BACKEND / "app" / "main.py", BACKEND / "app" / "ws" / "telemetry.py"]
    banned = {"torch", "torchvision", "torchaudio", "rocm", "hip"}
    offenders = []
    for file in targets:
        tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0].lower()
                    if root in banned:
                        offenders.append(f"{file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0].lower()
                if root in banned:
                    offenders.append(f"{file.name}: from {node.module}")
    check("torch-free gateway + ipc (AST import scan)", not offenders, "; ".join(offenders))


# ---------------------------------------------------------------- G. forced A/B differential
def section_force_differential() -> None:
    """Z-072: ZETHUS_FORCE_ROUTE=native dispatches through the IPC bridge.

    The diagnostic override is inert without the env (the production route decides
    for the same job), and the env alone decides when it is set: native, forced,
    carrying the diagnostic route's own identity. The forced leg returns a finished
    native receipt from the mock core. There is no second executor any more: the
    gateway has no Python generator to fall back to, so the same job without a core
    on the endpoint fails explicitly (NativeCoreUnavailable) on either leg, and the
    worker's run_job maps that to job_failed.
    """
    from app.engine.ipc import mock_core, routing
    from app.engine.ipc.protocol import NativeCoreUnavailable
    from app.engine import engine_bridge, worker

    gfx = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}
    job = {"job_id": "ab_differential", "model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
           "prompt": "a lighthouse in fog", "negative_prompt": "blurry",
           "resolution": "640x384", "steps": 3, "seed": -1, "frames": 17}

    env_key = "ZETHUS_FORCE_ROUTE"
    saved = os.environ.get(env_key)

    try:
        # 0. this section used to arm a tripwire on the Python generator. Its subject is gone: the core is the only executor, and
        #    nothing under the gateway can run a job behind its back.
        check("force: the gateway has no Python generator to fall back to (no bridge.generate, no worker's real-generate body)",
              not hasattr(engine_bridge, "generate") and not hasattr(worker, "_real_generate_job")
              and not hasattr(worker, "_synthetic_pipeline"))

        # 1. inert without the env: the diagnostic route must not promote anything
        os.environ.pop(env_key, None)
        d = routing.route_for(job["model_id"], "ltx25_distilled", hardware=gfx,
                              core_capabilities={"model.ltx25_distilled": "production_enabled"})
        # the family's production route is native on its own proof; the diagnostic route stays inert - the decision
        # carries the production reason, never the diagnostic one or the override's
        check("force: diagnostic route is inert without the env (the production route decides, with its own reason)",
              d.mode == "native" and d.forced is False
              and "diagnostic" not in d.reason.lower() and "force_route" not in d.reason.lower(), d.reason)

        # 2. the env alone decides: native, forced, carrying the diagnostic route's
        #    own reason and qualification in the receipt
        os.environ[env_key] = "native"
        d = routing.route_for(job["model_id"], "ltx25_distilled", hardware=gfx,
                              core_capabilities=None)
        check("force: env routes native with the diagnostic route's identity",
              d.mode == "native" and d.forced is True
              and d.qualification == "build_verified" and "mock-core differential" in d.reason,
              d.reason)

        # 3. the A/B: same job, both legs. The control leg runs with the env OFF
        #    (the override decides per dispatch, so sequencing is part of the proof).
        #    With no core on the endpoint it ends at the dispatch by name: there is no
        #    other executor to hand it to.
        events: list[dict] = []
        os.environ.pop(env_key, None)
        control = None
        try:
            control = engine_bridge.dispatch_generate(job, emit=events.append, hardware=gfx)
        except NativeCoreUnavailable:
            pass                        # no core to take the job: it ends there, by name
        control_route = events[-1]["route"]
        os.environ[env_key] = "native"
        # the route record still names its non-native mode "legacy" (routing.py's own word for it); what matters is that the leg is
        # unforced, that the job ends at the dispatch by name, and why
        check("force A/B control leg: unforced, and the job ends at the dispatch by name (no core; there is no other executor)",
              control is None and control_route["forced"] is False
              and "no connected core" in control_route.get("reason", "").lower(),
              control_route["reason"][:110])

        from app.engine.ipc import protocol as P
        ctl, evt = P.control_endpoint(), P.event_endpoint()
        mock = mock_core.MockZethusCore(ctl, evt,
                                        capabilities={"model.ltx25_distilled": "build_verified"},
                                        steps=3, step_seconds=0.03)
        mock.start()
        time.sleep(0.2)
        events.clear()
        try:
            native = engine_bridge.dispatch_generate(job, emit=events.append, hardware=gfx)
            names = [e.get("event") for e in events]
            route_evt = next((e for e in events if e.get("event") == "route_selected"), {})
            check("force A/B native leg: dispatched through the bridge with a finished receipt",
                  native is not None and native.get("execution_mode") == "native"
                  and native.get("component_routes", {}).get("denoise") == "native"
                  and "job_completed" in names and "job_released" in names,
                  str(names))
            check("force A/B native leg: route event names the forced diagnostic route",
                  route_evt.get("route", {}).get("mode") == "native"
                  and route_evt.get("route", {}).get("forced") is True
                  and "mock-core differential" in route_evt.get("route", {}).get("reason", ""),
                  json.dumps(route_evt.get("route", {}))[:140])
            # the A/B pairing on the shared fields the two decisions agree on
            check("force A/B: both legs decided for the same job identity",
                  control_route.get("family") == route_evt.get("route", {}).get("family")
                  == "ltx25_distilled",
                  f"control {control_route.get('family')} vs native {route_evt.get('route', {}).get('family')}")
        finally:
            mock.stop()

        # 4. forced native with no core on the endpoint: the job fails explicitly.
        #    worker.run_job wraps every dispatch in except Exception -> job_failed,
        #    so this exception IS the job_failed path; there is no other path.
        events.clear()
        try:
            engine_bridge.dispatch_generate(job, emit=events.append, hardware=gfx)
            check("force with no core fails explicitly", False, "dispatch returned")
        except NativeCoreUnavailable as exc:
            check("force with no core fails explicitly", True, str(exc)[:120])

        # 5. the real zethus-core.exe: when it hosts the protocol (Z-054 process
        #    boundary), the same forced dispatch runs against the live binary and
        #    this becomes a real differential check; until then it is a skip.
        from app.engine.ipc.native_client import ZethusCoreClient
        from app.engine.ipc.protocol import NativeCoreUnavailable
        # this probe runs its mock sessions on a private pipe base; the live leg must
        # look at the REAL core instead (ZETHUS_REAL_CORE_BASE, default "zethus-core"),
        # or it can never see it (Cursor finding 1). Restored in the outer finally.
        forced_base = P.PIPE_BASE
        P.PIPE_BASE = os.environ.get("ZETHUS_REAL_CORE_BASE", "zethus-core")
        print(f"[INFO] live leg: looking for the real core on pipe base {P.PIPE_BASE!r}", flush=True)
        real = None
        real_error = None
        try:
            real = ZethusCoreClient.connect(timeout_s=5.0)
        except NativeCoreUnavailable as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                real = None                  # nothing listens: documented skip
            else:
                real_error = exc             # could not connect for another reason
        except Exception as exc:
            real_error = exc                 # listening but not conforming: a real failure
        if real_error is not None:
            check("live differential vs the real core: handshake", False,
                  f"a core answered but the handshake failed: "
                  f"{type(real_error).__name__}: {real_error}")
        elif real is None:
            print("[SKIP] live differential: no real core on the default endpoints "
                  "(zethus-core.exe does not host the pipes yet); the differential "
                  "ran against the conformance mock core", flush=True)
        else:
            print(f"[INFO] real core live: {json.dumps(real.capabilities, sort_keys=True)}", flush=True)
            events.clear()
            try:
                live = engine_bridge.dispatch_generate(job, emit=events.append, hardware=gfx)
                names = [e.get("event") for e in events]
                check("live differential vs the real core: forced dispatch returns a receipt",
                      isinstance(live, dict) and live.get("execution_mode") == "native"
                      and "job_released" in names and "route_selected" in names,
                      str(names))
            except Exception as exc:
                # The core runs the real LTX pipeline for this family (Z-111) and requires the
                # staged text states: the plain job is correctly refused. The probe answers the
                # contract the way Cursor's own proof run did - with a well-formed synthetic
                # block - and reports both halves, so the requirement is documented rather
                # than worked around silently.
                message = str(exc)
                if "text_hidden_states" not in message:
                    check("live differential vs the real core", False,
                          f"{type(exc).__name__}: {exc}")
                else:
                    check("the core requires staged text states for ltx25_distilled (Z-111 contract)",
                          "must name the staged file" in message, message[:130])
                    # The core now runs the REAL LTX pipeline for this family, so a
                    # compliant job is a full 8+3-step inference (minutes, real weights) -
                    # not a conformance job, and not something a sweep should start. The
                    # full run belongs to Z-094's gateway run with real staged states; here
                    # the contract is asserted and the full attempt is opt-in.
                    if os.environ.get("ZETHUS_PROBE_LIVE_FULL") == "1":
                        import numpy as np
                        from app.engine.ipc import staging as _staging
                        staged_dir = _staging.stage_dir(ROOT, "probe_live_synthetic")
                        staged = _staging.write_safetensors(
                            staged_dir / "text_hidden_states.safetensors",
                            {"hidden_states": np.zeros((8, 3840, 49), dtype="<f4"),
                             "attention_mask": np.ones((8,), dtype="<f4")})
                        events.clear()
                        try:
                            # the family's schedule is locked (LTX 2.5 distilled: 8 + 3):
                            # 0 means "use the locked schedule", any other count is refused
                            live = engine_bridge.dispatch_generate(
                                {**job, "steps": 0, "text_hidden_states_path": staged["path"],
                                 "hybrid_components": ["text_encoder"]},
                                emit=events.append, hardware=gfx, )
                            names = [e.get("event") for e in events]
                            check("the full native pipeline completes with staged states "
                                  "(opt-in, ZETHUS_PROBE_LIVE_FULL=1)",
                                  isinstance(live, dict) and "job_released" in names
                                  and "route_selected" in names, str(names))
                        except Exception as inner:
                            check("the full native pipeline completes with staged states "
                                  "(opt-in, ZETHUS_PROBE_LIVE_FULL=1)", False,
                                  f"{type(inner).__name__}: {inner}")
                        finally:
                            for leftover in staged_dir.glob("*"):
                                leftover.unlink()
                            staged_dir.rmdir()
                    else:
                        print("[INFO] the core runs the real LTX pipeline for this family: a "
                              "compliant job is a full 8+3-step inference with real weights, "
                              "which belongs to Z-094's gateway run. Set ZETHUS_PROBE_LIVE_FULL=1 "
                              "to attempt it here with synthetic states (minutes).", flush=True)
            finally:
                real.close()
    finally:
        if "forced_base" in locals():
            P.PIPE_BASE = forced_base          # restore the probe's private namespace
        if saved is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = saved


def main() -> int:
    started = time.time()
    print(f"== Z-060 IPC protocol probe (pipe base {os.environ['ZETHUS_CORE_PIPE_BASE']}) ==")
    failures_before = len(results)
    section_wire()
    section_framing()
    section_send_bound()
    section_session()
    section_ack_order()
    section_stale_ack()
    section_guards()
    section_regions()
    section_routing()
    section_force_differential()
    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_z060_ipc_protocol_probe.json"
    receipt.write_text(json.dumps({
        "task": "Z-060", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2),
        "results": results,
    }, indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS"
          f" -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
