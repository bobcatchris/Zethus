# zethus-core IPC conformance — implementing the gateway wire protocol in C++

This is the implementation contract for the native core's named-pipe server so
that `zethus-core.exe` and the FastAPI gateway interop on the first try.
Everything here is enforced by the gateway client
(`backend/app/engine/ipc/native_client.py`) and exercised end to end by
`tools/ops/probe_core_live.py` (bring-up) and section G of
`tools/ops/probe_ipc_protocol.py` (live differential). Authority:

* schema: `ipc/proto/zethus_ipc.proto` (this directory)
* byte vectors: `ipc/proto/golden_frames.json` (generated — see below)
* executable reference: `ipc/mock_core.py` accepts/answers/emits exactly this
* plan: `docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md` §3.1, §4

Endpoints (byte-mode, duplex, one connection per channel, both hosted by the
core):

```
\\.\pipe\zethus-core-control   gateway -> core: HELLO then COMMAND frames
\\.\pipe\zethus-core-events    core   -> gateway: HELLO then EVENT frames
```

Both names are overridable via `ZETHUS_CORE_PIPE_BASE` (default
`zethus-core`; channels get `-control` / `-events` suffixes).

## 1. Transport

* Byte-mode (`PIPE_TYPE_BYTE | PIPE_READMODE_BYTE`), duplex, overlapped I/O.
  Synchronous handles serialize I/O on the handle: a blocking read in flight
  starves every write. The gateway's Python client uses kernel32 overlapped
  I/O for exactly this reason — do the same (`FILE_FLAG_OVERLAPPED` on both
  `CreateNamedPipeW` and the client's `CreateFileW`).
* Loop serving instances: one single-instance pipe per yield, recreate for the
  next client; a client arriving between `CreateNamedPipe` and
  `ConnectNamedPipe` surfaces as `ERROR_PIPE_CONNECTED` (535) — treat as
  connected.
* Reads return `ERROR_MORE_DATA` (234) when a chunked fill leaves bytes
  queued: that is a partial success — return the transferred bytes and read
  again. It is not an error.
* Bound every write: a full 64 KiB buffer with a stalled peer must raise/timeout,
  not block forever (the gateway bounds sends at 5 s).

## 2. Framing (message boundaries)

```
frame := uint32_le byte_count, envelope[byte_count]
```

* The length prefix is a 4-byte **little-endian unsigned** count of the
  *envelope* bytes that follow (the envelope contains the payload — the prefix
  never describes the payload separately).
* Refuse `byte_count > max_frame` (default 64 MiB, `ZETHUS_CORE_MAX_FRAME_MB`)
  **before reading or allocating the payload**; answer
  `REJECT_CODE_FRAME_TOO_LARGE` on the channel you received it on.
* `byte_count == 0` is invalid (an envelope is never empty).
* A length-prefix stream stays aligned across rejections: a REJECT never ends
  the session. Only a closed peer ends it.

## 3. Envelope (one protobuf message, field numbers ARE the contract)

| # | field | wire type | notes |
|---|-------|-----------|-------|
| 1 | protocol_major | varint | 1; mismatch ⇒ refuse the handshake |
| 2 | protocol_minor | varint | 0; additive changes only |
| 3 | kind | varint | MessageKind enum |
| 4 | schema_revision | varint | 1 |
| 5 | request_id | string | uuid4 hex, "" allowed |
| 6 | job_id | string | |
| 7 | sequence | varint | see §5 |
| 8 | monotonic_ns | varint | sender `steady_clock` ns, sender-local |
| 9 | capability_epoch | varint | |
| 10 | payload_length | varint | must equal `payload.size()` |
| 11 | payload_crc32 | varint | CRC of the payload bytes (§4) |
| 12 | trace_id | string | optional |
| 13 | parent_span_id | string | optional |
| 14 | payload | bytes | the decoded message per `kind` |

Wire format is standard protobuf proto3: `tag = (field << 3) | wire_type`,
varints are base-128 little-endian groups, strings/bytes/messages are
length-delimited, **default-valued scalars are not serialized** — with the
single exception of the measurement doubles declared `optional` in the .proto
(`step_time_s`, `eta_seconds`, `tflops_sustained`, `vram_dedicated_mb`,
`vram_shared_mb`, and every `VramSample` field). Those carry explicit
presence: **a shared-memory spill of exactly 0.0 must reach the wire**; eliding
it makes the gateway report a missing reading instead of a clean zero.
Unknown fields: skip them, never fail.

## 4. CRC-32

`payload_crc32` is **CRC-32/ISO-HDLC** over the payload bytes only: reflected
polynomial `0xEDB88320`, init `0xFFFFFFFF`, final xor `0xFFFFFFFF`. Any
standard implementation matches — zlib's `crc32()`, `boost::crc<...>()`, Python
`zlib.crc32`. Validate on receive; a mismatch is
`REJECT_CODE_PAYLOAD_CRC_MISMATCH` (frame-level: REJECT and continue).

## 5. Sequence monotonicity

* Counted **per sender, per channel**. Your HELLO is sequence 1 on its
  channel; every later frame you send on that channel increments by ≥ 1.
* On receive: the first observed sequence sets the floor; any frame with
  `sequence <= floor` is rejected with `REJECT_CODE_SEQUENCE_REPLAYED` and the
  session **continues** (the frame is still well-framed).
* The control and event channels have independent counters in each direction.

## 6. Handshake (both channels, before anything else)

```
gateway -> HELLO  {implementation "zethus-gateway", major 1, minor 0,
                   capabilities[protocol=1.0], auth_token from env or ""}
core    -> HELLO_OK {major 1, minor 0, capability_epoch n, capabilities[...]}
```

* Do this on the control **and** the events channel; the gateway handshakes
  control first, then events, and only then speaks commands / pumps events.
* Wrong `major` in the peer's HELLO ⇒ `REJECT_CODE_PROTOCOL_MAJOR_MISMATCH`
  and close (a handshake failure is terminal, unlike frame-level REJECTs).
* Capabilities are `key=value` string pairs. Name yourself with
  `implementation=zethus-core` (alternatively `engine_kind=native_core`; the
  gateway accepts either). The gateway's router requires a
  `model.<family>` capability (value = a qualification state:
  `build_verified` … `production_enabled`) before it will route that family
  natively without the `ZETHUS_FORCE_ROUTE` diagnostic override. Advertise
  `implementation=zethus-core` and `protocol=1.0` too.
* Optional `auth_token`: compare against `ZETHUS_CORE_TOKEN` when the gateway
  sends one; an unexpected token ⇒ `REJECT_CODE_CAPABILITY_MISSING`.

## 7. Commands and events

Commands arrive as `Envelope{kind=COMMAND, job_id=…}` on the control channel;
dispatch on the `Command` oneof — the eight preserved semantics:
`generate, cancel, settings, upscale, enhance_prompt, benchmark, shutdown,
ping`. Unknown/empty oneof ⇒ `REJECT_CODE_SCHEMA_UNKNOWN`.

Events leave as `Envelope{kind=EVENT}` on the events channel with `name` set
to the preserved names (`worker_ready, job_started, step_progress, vram,
vram_violation, latent_frame, job_completed, job_failed, job_cancelled,
cancel_ack, job_released`):

* `step_progress` and `vram` are typed (see the .proto); everything else rides
  `JobOutcome` (lifecycle, `result_json` = the remaining fields as compact
  JSON) or `GenericEvent` (`json`).
* Set `Event.mode = "native"` on every event — job receipts must name the
  execution mode.
* A generation is finished only when `job_released` is emitted; the gateway's
  pump waits for it (plan §4.4).
* `cancel` goes to the head of the control channel and must reach
  scratch-release + `job_released` inside 250 ms. Owner amendment of 2026-11-02 (long clips,
  `docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md` section 4.4): that bound stays for a job of 241 frames or
  fewer and, for every job, for the unwind once the core has seen the stop (the stop token seen to
  `job_released`). For a job of more than 241 frames the longest stretch between two cancel polls, in any
  phase, may be as long as 5 s, and the cancel's total is that stretch plus the 250 ms unwind. The core's
  poll gauge (`ZETHUS_POLL_GAUGE`) records the longest stretch per phase; a stretch over 5 s on a
  long-clip receipt is a finding, not a pass.
* Frames on the *events* channel in the gateway→core direction are a mistake:
  `REJECT_CODE_SCHEMA_UNKNOWN`.
* `settings` queues values for the **next job start only**: the core takes them when the next `generate`
  starts (`job_started` carries what it took as `settings_applied`) and forgets them, so a sender repeats them
  before every job. A field left 0 / empty is "not given". The answer is a `settings_queued` event (`settings` =
  everything pending, `applied_at: "next job start"`). `resident_budget_mb` (tag 3, additive within 1.3) is the
  device memory, in MB, the next job's transformer may spend on keeping its first blocks resident between its
  passes (the block bank, Z-188); the job's result says what ran (`resident_budget_mb`, `blocks_resident`,
  `vram_resident_blocks_mb`). A core that does not know the tag skips it. The gateway sends it before every native
  `generate`: the figure `config.native_resident_budget_plan` works out for that job (Z-330: for a family with a measured
  demand curve, the job's frames and served size against the card's cap; otherwise, or when `ZETHUS_NATIVE_RESIDENT_BUDGET_MB`
  is set, the flat `config.NATIVE_RESIDENT_BUDGET_MB`; 0 = never). The plan rides on the job's result as `bank_plan`.

## 8. Vectors and bring-up

* `proto/golden_frames.json` — six complete frames as hex (prefix + envelope +
  payload) with every field decoded: `hello_gateway`, `hello_ok_core`,
  `command_ping`, `event_pong`, `event_step_progress` (note the serialized
  `vram_shared_mb: 0.0`), `reject_sequence_replayed`. Unit-test your encoder
  and decoder against these byte-for-byte; regenerate with
  `python tools/ops/make_ipc_golden_frames.py`.
* `python tools/ops/probe_core_live.py` — walk your server exactly like the
  gateway does (connect, handshake both channels, ping/pong, optional
  `--generate`), printing expected-vs-actual hex at the first divergence.
* Section G of `python tools/ops/probe_ipc_protocol.py` auto-detects a live
  core and runs the full differential against it (same job through the legacy
  control leg and the forced native leg).
