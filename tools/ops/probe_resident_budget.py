"""Z-188 probe (the Python half): the resident block bank's budget, from the gateway's config to the core's job.

CPU only (Strict Rule 1): no torch, no GPU, no model file. The native leg starts `zethus-core serve --backend mock`, whose
conformance workload runs on the host and produces no media.

  A. the contract agrees with itself - zethus_ipc.proto, the Python registry (messages.py) and the C++ codec
     (ipc_messages.cpp) carry SettingsCmd.resident_budget_mb at tag 3 as a uint32, beside memory_profile 1 and attention 2
  B. the Python codec - the field's bytes; a default is not written; a codec that knows only tags 1 and 2 (a core built
     before the field) skips tag 3 and keeps what it knows
  C. the client - send_settings leaves a field it is not given off the wire and refuses a budget that is not a uint32;
     run_generate sends the budget as a settings command right before the generate, in that order, and only when asked
  D. the gateway's side - config.NATIVE_RESIDENT_BUDGET_MB (10500 by default, ZETHUS_NATIVE_RESIDENT_BUDGET_MB overrides, never
     below 0 or above a uint32, importable without torch) and the one place that sends a native job, engine_bridge.dispatch_generate,
     which hands the client that number
  E. the Python mock core over its pipes, through dispatch_generate - the budget arrives before the job, the job takes it
     (job_started.settings_applied, result.resident_budget_mb) and the next job starts from nothing, so a sender repeats it for
     every job; a budget of 0 sends no command at all
  F. the mock core's pipes (Windows) - a session closes each handle once. This probe opens a dozen sessions on the mock, and the mock's
     server used to close every pipe handle twice: the second close of a handle value can land on a handle another thread was given
     in between, and about one run in thirty hung on it
  G. the native core over real pipes with the gateway's client - the same echo and the same application from the other
     implementation: settings_queued names the budget, job_started.settings_applied carries it, the next job carries none.
     Needs a zethus-core built from a tree that has the Z-188 native half; reported SKIP when there is none

What this does not prove: that a bank holds anything. That is the job-level session under a lease (Z-188's row: latents byte-identical
with the bank on and off through the gateway, blocks_resident and vram_resident_blocks_mb in the result, spill 0.0).

Run:  python tools/ops/probe_resident_budget.py [--core PATH | --preset windows-msvc-hip-release] [--no-native] [--no-receipt]
Exit: 0 every check passed (SKIPs are reported, not failures); 1 a check failed.
The receipt goes to outputs/receipts/<stamp>_resident_budget.json.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

# the pipe names are read from the environment when protocol.py is imported; a per-run nonce keeps parallel runs apart
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-budget-{os.getpid()}-{os.urandom(3).hex()}"
os.environ.pop("ZETHUS_FORCE_ROUTE", None)
os.environ.pop("ZETHUS_NATIVE_RESIDENT_BUDGET_MB", None)       # the default is part of what is under test

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:  # pragma: no cover - a console that cannot be reconfigured keeps its default
    pass

from app.engine.ipc import messages, protocol as P, wire  # noqa: E402
from app.engine.ipc.native_client import ZethusCoreClient  # noqa: E402

IPC_DIR = BACKEND / "app" / "engine" / "ipc"
PROTO = IPC_DIR / "proto" / "zethus_ipc.proto"
CORE_MESSAGES_CPP = ROOT / "native" / "core" / "src" / "ipc_messages.cpp"
ENGINE_BRIDGE = BACKEND / "app" / "engine" / "engine_bridge.py"
RECEIPTS = ROOT / "outputs" / "receipts"

FAMILY = "ltx25_distilled"
MODEL_ID = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
HARDWARE = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}
DEFAULT_BUDGET = 10500
HARD_LIMIT_S = 180
results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def skip(name: str, why: str) -> None:
    results.append({"check": name, "pass": None, "detail": why})
    print(f"[SKIP] {name} - {why}", flush=True)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def encode(type_name: str, values: dict, registry: dict | None = None) -> bytes:
    return wire.encode_message(registry or messages.REGISTRY, type_name, values)


def decode(type_name: str, buf: bytes, registry: dict | None = None) -> dict:
    return wire.decode_message(registry or messages.REGISTRY, type_name, buf)


# ------------------------------------------------------------------------------------------------ A. the contract
_MESSAGE = re.compile(r"message\s+(\w+)\s*\{([^{}]*)\}")
_FIELD = re.compile(r"^\s*(repeated\s+|optional\s+)?([\w.]+)\s+(\w+)\s*=\s*(\d+)\s*;", re.M)


def proto_messages(text: str) -> dict[str, list[dict]]:
    """message name -> its fields, for the flat messages."""
    text = re.sub(r"//[^\n]*", "", text)
    return {m.group(1): [{"type": f.group(2), "name": f.group(3), "tag": int(f.group(4))} for f in _FIELD.finditer(m.group(2))]
            for m in _MESSAGE.finditer(text)}


def function_text(source: str, signature: str) -> str:
    """The text of one top-level function: from its signature to the first line that is a lone closing brace."""
    start = source.find(signature)
    if start < 0:
        return ""
    end = source.find("\n}\n", start)
    return source[start:end if end > 0 else len(source)]


def section_contract() -> None:
    declared = proto_messages(read(PROTO)).get("SettingsCmd")
    check("zethus_ipc.proto declares SettingsCmd", declared is not None)
    if declared is None:
        return
    by_tag = {f["tag"]: f for f in declared}
    registry = messages.REGISTRY["SettingsCmd"]
    check("SettingsCmd: the proto and the Python registry name the same fields at the same tags",
          {t: f["name"] for t, f in by_tag.items()} == {t: name for t, (name, _) in registry.items()},
          f"proto {sorted((t, f['name']) for t, f in by_tag.items())} / registry {sorted((t, n) for t, (n, _) in registry.items())}")
    check("SettingsCmd carries memory_profile 1, attention 2 and resident_budget_mb 3, the last a uint32 on the wire as 'v'",
          {t: f["name"] for t, f in by_tag.items()} == {1: "memory_profile", 2: "attention", 3: "resident_budget_mb"}
          and by_tag.get(3, {}).get("type") == "uint32" and registry.get(3) == ("resident_budget_mb", "v"),
          json.dumps({t: [f["name"], f["type"]] for t, f in sorted(by_tag.items())}))
    cpp = read(CORE_MESSAGES_CPP)
    encoder = function_text(cpp, "std::vector<std::uint8_t> encode_settings(")
    decoder = function_text(cpp, "Result<SettingsCmd> decode_settings(")
    put = sorted((int(tag), member) for _, tag, member in re.findall(r"put_(string|uint)\((\d+),\s*c\.(\w+)\)", encoder))
    take = sorted((int(tag), member) for tag, _, member in
                  re.findall(r"case (\d+):\s*return take\(wire::as_(\w+)\(f\),\s*&out\.(\w+)\)", decoder))
    wanted = [(1, "memory_profile"), (2, "attention"), (3, "resident_budget_mb")]
    check("the C++ encoder writes SettingsCmd's three fields at the proto's tags", put == wanted, f"found {put}")
    check("the C++ decoder reads SettingsCmd's three fields from the proto's tags", take == wanted, f"found {take}")
    check("the field is additive: the protocol minor is the one the adapters (1.3) froze, not a new one",
          (P.PROTOCOL_MAJOR, P.PROTOCOL_MINOR) == (1, 3), f"{P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}")


# ------------------------------------------------------------------------------------------------ B. the Python codec
def section_codec() -> None:
    only_budget = encode("SettingsCmd", {"resident_budget_mb": DEFAULT_BUDGET})
    check("10500 MB is tag 3, varint: 18 84 52", only_budget == bytes.fromhex("188452"), only_budget.hex())
    check("it decodes back to the same number", decode("SettingsCmd", only_budget) == {"resident_budget_mb": DEFAULT_BUDGET})
    biggest = encode("SettingsCmd", {"resident_budget_mb": 0xFFFFFFFF})
    check("the largest uint32 round-trips (18 ff ff ff ff 0f)",
          biggest == bytes.fromhex("18ffffffff0f") and decode("SettingsCmd", biggest) == {"resident_budget_mb": 0xFFFFFFFF}, biggest.hex())
    check("0 is not written: a sender that gives no budget looks exactly like one from before the field",
          encode("SettingsCmd", {"memory_profile": 4, "resident_budget_mb": 0}) == encode("SettingsCmd", {"memory_profile": 4}) == b"\x08\x04")
    both = encode("SettingsCmd", {"memory_profile": 4, "attention": "auto", "resident_budget_mb": DEFAULT_BUDGET})
    check("all three fields are written in tag order and read back",
          both == b"\x08\x04" + b"\x12\x04auto" + b"\x18\x84\x52"
          and decode("SettingsCmd", both) == {"memory_profile": 4, "attention": "auto", "resident_budget_mb": DEFAULT_BUDGET}, both.hex())
    settings_tag = next(t for t, (name, _) in messages.REGISTRY["Command"].items() if name == "settings")
    command = encode("Command", {"settings": {"resident_budget_mb": DEFAULT_BUDGET}})
    check("inside a Command the settings message is length-delimited at its own tag",
          command == bytes([(settings_tag << 3) | 2, 3]) + bytes.fromhex("188452")
          and decode("Command", command) == {"settings": {"resident_budget_mb": DEFAULT_BUDGET}}, f"settings is tag {settings_tag}: {command.hex()}")

    # a core built before the field knows tags 1 and 2 only: it reads the frame, skips tag 3 and keeps what it knows
    old = copy.deepcopy(messages.REGISTRY)
    old["SettingsCmd"] = {1: ("memory_profile", "v"), 2: ("attention", "s")}
    seen = decode("SettingsCmd", both, registry=old)
    check("a codec from before the field decodes the new frame: tag 3 is skipped, memory_profile and attention survive",
          seen == {"memory_profile": 4, "attention": "auto"}, json.dumps(seen))
    bare = decode("SettingsCmd", only_budget, registry=old)
    check("...and a frame that carries only the budget reads as an empty settings message there (nothing to apply, nothing refused)",
          bare == {}, json.dumps(bare))


# ------------------------------------------------------------------------------------------------ C. the client
class _ScriptedClient(ZethusCoreClient):
    """The command surface of the gateway's client with no pipes: commands are recorded, the event pump replays a script."""

    def __init__(self) -> None:                                           # noqa: D107 - no channels on purpose
        self.sent: list[tuple[str, dict, str]] = []
        self._control_error = None
        self.script: list[dict] = []

    def _send_command(self, body_field: str, body: dict, job_id: str = "") -> None:
        self.sent.append((body_field, dict(body), job_id))

    def pump_until(self, predicate, *, emit=None, timeout_s, timeout_message):
        for event in self.script:
            if emit is not None:
                emit(event)
            if predicate(event):
                return event
        raise AssertionError("the script ended without job_released")


def _scripted_run(job_id: str, **kwargs) -> tuple[_ScriptedClient, dict]:
    client = _ScriptedClient()
    client.script = [{"event": "job_started", "job_id": job_id},
                     {"event": "job_completed", "job_id": job_id, "result": {"ok": True}},
                     {"event": "job_released", "job_id": job_id}]
    return client, client.run_generate({"job_id": job_id, "model_id": MODEL_ID, "steps": 2}, **kwargs)


def section_client() -> None:
    def settings_body(**kwargs) -> dict:
        client = _ScriptedClient()
        client.send_settings(**kwargs)
        return client.sent[-1][1]

    check("send_settings(resident_budget_mb=10500) puts the budget in the body", settings_body(resident_budget_mb=DEFAULT_BUDGET) == {"resident_budget_mb": DEFAULT_BUDGET})
    check("a budget left None or 0 is not in the body (not given)",
          settings_body() == {} and settings_body(resident_budget_mb=None) == {} and settings_body(resident_budget_mb=0) == {})
    check("the three fields travel together and each is left off when it is not given",
          settings_body(memory_profile=4, attention="auto", resident_budget_mb=1) == {"memory_profile": 4, "attention": "auto", "resident_budget_mb": 1}
          and settings_body(memory_profile=4) == {"memory_profile": 4})
    refused = []
    for bad in (-1, 0xFFFFFFFF + 1, "lots", 1.5e12):
        try:
            settings_body(resident_budget_mb=bad)
            refused.append(f"{bad!r} was accepted")
        except (ValueError, TypeError, OverflowError):
            pass
    check("a budget that is not a whole uint32 number of MB is refused before anything is sent", not refused, "; ".join(refused))

    client, result = _scripted_run("c_with", resident_budget_mb=DEFAULT_BUDGET)
    check("run_generate with a budget sends settings and then generate, in that order, and nothing else",
          [(name, job) for name, _, job in client.sent] == [("settings", ""), ("generate", "c_with")]
          and client.sent[0][1] == {"resident_budget_mb": DEFAULT_BUDGET}, json.dumps([(n, b, j) for n, b, j in client.sent])[:200])
    check("...and still returns the job's result", result == {"ok": True}, json.dumps(result))
    for label, kwargs in (("no budget given", {}), ("a budget of None", {"resident_budget_mb": None}), ("a budget of 0", {"resident_budget_mb": 0})):
        client, _ = _scripted_run("c_without", **kwargs)
        check(f"run_generate with {label} sends the generate alone", [name for name, _, _ in client.sent] == ["generate"],
              json.dumps([n for n, _, _ in client.sent]))
    spec_with = _scripted_run("c_same", resident_budget_mb=DEFAULT_BUDGET)[0].sent[-1][1]
    spec_without = _scripted_run("c_same")[0].sent[-1][1]
    check("the generate spec is the same with and without a budget (the budget is a setting, not a spec field)", spec_with == spec_without)


# ------------------------------------------------------------------------------------------------ D. the gateway's side
def config_probe(value: str | None) -> tuple[int | None, bool | None, str]:
    """NATIVE_RESIDENT_BUDGET_MB in a fresh interpreter under ZETHUS_NATIVE_RESIDENT_BUDGET_MB=value (unset when None), and
    whether importing the config pulled torch in."""
    env = {k: v for k, v in os.environ.items() if k != "ZETHUS_NATIVE_RESIDENT_BUDGET_MB"}
    if value is not None:
        env["ZETHUS_NATIVE_RESIDENT_BUDGET_MB"] = value
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from app import config; "
            "print(config.NATIVE_RESIDENT_BUDGET_MB, 'torch' in sys.modules)")
    proc = subprocess.run([sys.executable, "-c", code, str(BACKEND)], env=env, capture_output=True, text=True, timeout=120, cwd=ROOT)
    parts = proc.stdout.split()
    if proc.returncode != 0 or len(parts) != 2:
        return None, None, (proc.stderr or proc.stdout).strip()[-200:]
    return int(parts[0]), parts[1] == "True", ""


def section_gateway() -> None:
    value, torch_loaded, error = config_probe(None)
    check(f"config.NATIVE_RESIDENT_BUDGET_MB defaults to {DEFAULT_BUDGET}", value == DEFAULT_BUDGET, error or str(value))
    check("importing the config pulls no torch in (AGENTS rule 3: the gateway stays torch-free)", torch_loaded is False, error or str(torch_loaded))
    for env_value, wanted, why in (("0", 0, "0 turns the bank off"), ("12000", 12000, "an override is taken as given"),
                                   ("-5", 0, "a negative number is 0"), ("99999999999", 0xFFFFFFFF, "a number past a uint32 is the largest uint32")):
        value, _, error = config_probe(env_value)
        check(f"ZETHUS_NATIVE_RESIDENT_BUDGET_MB={env_value}: {why}", value == wanted, error or str(value))

    source = read(ENGINE_BRIDGE)
    calls = re.findall(r"\.run_generate\(([^)]*)\)", source, re.S)
    sites = [c for c in calls if "job" in c]
    check("engine_bridge has one place that sends a native job, and it hands the client config.NATIVE_RESIDENT_BUDGET_MB",
          len(sites) == 1 and re.search(r"resident_budget_mb\s*=\s*config\.NATIVE_RESIDENT_BUDGET_MB", sites[0]) is not None, json.dumps(sites)[:240])
    others = []
    for path in sorted((BACKEND / "app").rglob("*.py")):
        if path.name in ("native_client.py", "engine_bridge.py"):
            continue
        if ".run_generate(" in read(path):
            others.append(str(path.relative_to(ROOT)))
    check("no other module under backend/app sends a native job (a second sender would have to remember the budget)", not others, ", ".join(others))


# ------------------------------------------------------------------------------------------------ E. the Python mock core
def endpoints(base: str) -> tuple[str, str]:
    if os.name == "nt":
        return rf"\\.\pipe\{base}-control", rf"\\.\pipe\{base}-events"
    return f"/tmp/{base}-control.sock", f"/tmp/{base}-events.sock"


def section_mock_core() -> None:
    from app import config
    from app.engine import engine_bridge
    from app.engine.ipc import mock_core, routing

    scratch = Path(tempfile.mkdtemp(prefix="resident_budget_", dir=str(ROOT / "Temp")))
    manifest = scratch / "routes.json"
    manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                    "routes": [{"family": FAMILY, "capability_cell": "windows+gfx1100", "qualification": "e2e_verified",
                                                "reason": "resident budget probe fixture"}], "diagnostic_routes": []}), encoding="utf-8")
    os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
    legacy_calls: list = []
    original_generate = engine_bridge.generate
    engine_bridge.generate = lambda *a, **k: legacy_calls.append(1) or {"legacy": True}
    original_budget = config.NATIVE_RESIDENT_BUDGET_MB
    mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities={f"model.{FAMILY}": "e2e_verified"},
                                    steps=2, step_seconds=0.02)
    mock.start()
    time.sleep(0.2)

    def dispatch(job_id: str) -> tuple[dict | None, list[dict], list[str]]:
        routing.connected_core_capabilities(refresh=True)
        before = len(mock.received_commands)
        events: list[dict] = []
        result = engine_bridge.dispatch_generate({"job_id": job_id, "model_id": MODEL_ID, "prompt": "p", "resolution": "640x384", "steps": 2},
                                                 emit=events.append, hardware=HARDWARE)
        sent = [c["cmd"] for c in mock.received_commands[before:]]
        return result, events, sent

    try:
        config.NATIVE_RESIDENT_BUDGET_MB = DEFAULT_BUDGET
        result, events, sent = dispatch("e_one")
        names = [e.get("event") for e in events]
        started = next((e for e in events if e.get("event") == "job_started"), {})
        queued = next((e for e in events if e.get("event") == "settings_queued"), {})
        check("a native job through dispatch_generate: the core hears settings and then generate",
              result is not None and result.get("execution_mode") == "native" and sent == ["settings", "generate"], f"{sent}; legacy calls {len(legacy_calls)}")
        check("...the budget it heard is config.NATIVE_RESIDENT_BUDGET_MB, as the only thing the command carries",
              mock.received_settings == [{"resident_budget_mb": DEFAULT_BUDGET}], json.dumps(mock.received_settings))
        check("...settings_queued is answered and relayed before the job starts, and says when it applies",
              queued.get("settings") == {"resident_budget_mb": DEFAULT_BUDGET} and queued.get("applied_at") == "next job start"
              and names.index("settings_queued") < names.index("job_started"), json.dumps(queued))
        check("...job_started says the job took it (settings_applied) and the result carries the budget the job ran with",
              started.get("settings_applied") == {"resident_budget_mb": DEFAULT_BUDGET}
              and result.get("resident_budget_mb") == DEFAULT_BUDGET
              and result.get("blocks_resident") == 0 and result.get("vram_resident_blocks_mb") == 0.0,
              json.dumps({k: result.get(k) for k in ("resident_budget_mb", "blocks_resident", "vram_resident_blocks_mb")}))

        _, events2, sent2 = dispatch("e_two")
        started2 = next((e for e in events2 if e.get("event") == "job_started"), {})
        check("the next job sends it again (the core applies a setting to one job start only) and takes it again",
              sent2 == ["settings", "generate"] and started2.get("settings_applied") == {"resident_budget_mb": DEFAULT_BUDGET},
              f"{sent2}; {started2.get('settings_applied')}")

        config.NATIVE_RESIDENT_BUDGET_MB = 0
        result3, events3, sent3 = dispatch("e_off")
        started3 = next((e for e in events3 if e.get("event") == "job_started"), {})
        check("a budget of 0 sends no settings command at all: the generate goes out alone, the job applies nothing and says 0",
              sent3 == ["generate"] and "settings_applied" not in started3 and result3.get("resident_budget_mb") == 0
              and not any(e.get("event") == "settings_queued" for e in events3), f"{sent3}; {result3.get('resident_budget_mb')}")
        config.NATIVE_RESIDENT_BUDGET_MB = DEFAULT_BUDGET

        # the client alone: a budget queued ahead of a job is taken by that job only
        ctl, evt = P.control_endpoint(), P.event_endpoint()
        client = ZethusCoreClient.connect(control_endpoint=ctl, event_endpoint=evt)
        try:
            queued_events: list[dict] = []
            client.send_settings(resident_budget_mb=7000)
            first = client.run_generate({"job_id": "e_client_1", "model_id": MODEL_ID, "steps": 2}, emit=queued_events.append, timeout_s=30)
            second_events: list[dict] = []
            second = client.run_generate({"job_id": "e_client_2", "model_id": MODEL_ID, "steps": 2}, emit=second_events.append, timeout_s=30)
            check("a budget queued ahead of a job is taken by that job and by no other",
                  first.get("resident_budget_mb") == 7000 and second.get("resident_budget_mb") == 0
                  and not any("settings_applied" in e for e in second_events if e.get("event") == "job_started"),
                  f"first {first.get('resident_budget_mb')} / second {second.get('resident_budget_mb')}")
        finally:
            client.close()
    except Exception as exc:                                              # noqa: BLE001 - a probe reports, it does not crash
        check("mock core over its pipes", False, f"{type(exc).__name__}: {exc}")
    finally:
        config.NATIVE_RESIDENT_BUDGET_MB = original_budget
        engine_bridge.generate = original_generate
        os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
        mock.stop()
        shutil.rmtree(scratch, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ F. the mock core's pipes
# A fresh interpreter hosts one mock core and walks a client through three sessions while every kernel32 call that makes or closes a
# handle is recorded: a handle closed that is not open (closed already, and not made again since) is a double close.
_HANDLE_TRACE = r"""
import json, os, sys, threading, time
sys.path.insert(0, sys.argv[1])
os.environ["ZETHUS_CORE_PIPE_BASE"] = sys.argv[2]
from app.engine.ipc import mock_core, protocol as P, transport
from app.engine.ipc.native_client import ZethusCoreClient

k32 = transport._win()[0]
live, twice, lock = set(), [], threading.Lock()
real = {name: getattr(k32, name) for name in ("CreateEventW", "CreateNamedPipeW", "CreateFileW", "CloseHandle")}

def made(name):
    def call(*args):
        handle = real[name](*args)
        if handle not in (None, 0, 0xFFFFFFFFFFFFFFFF):
            with lock:
                live.add(handle)
        return handle
    return call

def closed(handle):
    value = handle.value if hasattr(handle, "value") else handle
    with lock:
        if value in live:
            live.discard(value)
        else:
            twice.append(value)
    return real["CloseHandle"](handle)

for name in ("CreateEventW", "CreateNamedPipeW", "CreateFileW"):
    setattr(k32, name, made(name))
setattr(k32, "CloseHandle", closed)

ctl, evt = P.control_endpoint(), P.event_endpoint()
mock = mock_core.MockZethusCore(ctl, evt, steps=1, step_seconds=0.01)
mock.start()
time.sleep(0.3)
pongs = 0
for nonce in (1, 2, 3):
    client = ZethusCoreClient.connect(control_endpoint=ctl, event_endpoint=evt, timeout_s=10)
    pongs += client.send_ping(nonce, timeout_s=10).get("nonce") == nonce
    client.close()
    time.sleep(0.2)
mock.stop()
time.sleep(0.5)
print(json.dumps({"closed_twice": twice, "sessions": pongs}))
"""


def section_mock_pipes() -> None:
    from app.engine.ipc import transport

    calls: list[int] = []
    stream = transport._Stream(1, None, None, lambda: calls.append(1))
    stream.close()
    stream.close()
    check("a transport stream closes once, however often it is closed", calls == [1], f"the close ran {len(calls)} times")
    if os.name != "nt":
        skip("the mock core's pipes close each handle once", "Windows named pipes only: a unix-domain socket is a file object, closed once")
        return
    try:
        proc = subprocess.run([sys.executable, "-c", _HANDLE_TRACE, str(BACKEND), f"{os.environ['ZETHUS_CORE_PIPE_BASE']}-trace"],
                              capture_output=True, text=True, timeout=90, cwd=ROOT)
    except subprocess.TimeoutExpired:
        check("the mock core's pipes close each handle once", False, "the traced session hung for 90 s")
        return
    try:
        traced = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        check("the mock core's pipes close each handle once", False, (proc.stderr or proc.stdout).strip()[-300:])
        return
    check("three client sessions against the mock core all get their pong", traced.get("sessions") == 3, json.dumps(traced))
    check("the mock core's pipes close each handle once: no handle is closed that is not open", not traced.get("closed_twice"),
          f"closed twice: {traced.get('closed_twice')}")


# ------------------------------------------------------------------------------------------------ G. the native core
def find_core(explicit: str | None, preset: str) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.is_file() else None
    name = "zethus-core.exe" if os.name == "nt" else "zethus-core"
    path = ROOT / "Temp" / "build" / preset / "bin" / name
    return path if path.is_file() else None


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def section_native(core: Path | None) -> dict:
    info: dict = {}
    if core is None:
        skip("native core", "no zethus-core binary found (build one, or pass --core PATH / --preset NAME)")
        return info
    base = f"{os.environ['ZETHUS_CORE_PIPE_BASE']}-native"
    ctl, evt = endpoints(base)
    env = dict(os.environ)
    env["ZETHUS_CORE_PIPE_BASE"] = base
    env.pop("ZETHUS_CORE_TOKEN", None)
    proc = subprocess.Popen([str(core), "serve", "--pipe-base", base, "--backend", "mock"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace", cwd=ROOT, env=env)
    lines: "queue.Queue[str]" = queue.Queue()
    errors: list[str] = []
    threading.Thread(target=lambda: [lines.put(line) for line in proc.stdout], daemon=True).start()
    threading.Thread(target=lambda: [errors.append(line.rstrip()) for line in proc.stderr], daemon=True).start()
    client = None
    try:
        try:
            ready = json.loads(lines.get(timeout=30))
        except (queue.Empty, ValueError) as exc:
            check("native core: serve prints its ready line", False,
                  f"{type(exc).__name__}; exit {proc.poll()}; stderr: {' | '.join(errors[-5:])}")
            return info
        info = {"exe": str(core), "sha256": sha256_of(core), "version": ready.get("version"), "commit": ready.get("commit"),
                "protocol": ready.get("protocol")}
        if ready.get("protocol") != f"{P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}":
            skip("native core", f"{core.name} speaks {ready.get('protocol')}, this tree is at {P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}: rebuild the core")
            return info

        client = ZethusCoreClient.connect(control_endpoint=ctl, event_endpoint=evt, timeout_s=10.0)
        spec = {"model_id": "conformance", "prompt": "a lighthouse in fog", "steps": 2, "width": 64, "height": 64, "seed": 7}
        client._generate_spec = lambda _job: spec                          # noqa: SLF001 - the conformance workload's own spec

        def run(job_id: str, budget: int | None) -> tuple[dict, list[dict]]:
            events: list[dict] = []
            result = client.run_generate({"job_id": job_id}, emit=events.append, timeout_s=60.0, resident_budget_mb=budget)
            return result, events

        _, with_budget = run("z188_native_with", DEFAULT_BUDGET)
        queued = next((e for e in with_budget if e.get("event") == "settings_queued"), {})
        started = next((e for e in with_budget if e.get("event") == "job_started"), {})
        names = [e.get("event") for e in with_budget]
        check("native core: settings_queued names the budget the gateway sent (the field arrived from Python's bytes) and says when it applies",
              queued.get("settings") == {"resident_budget_mb": DEFAULT_BUDGET} and queued.get("applied_at") == "next job start", json.dumps(queued))
        check("native core: job_started says the job took it (settings_applied), after settings_queued",
              started.get("settings_applied") == {"resident_budget_mb": DEFAULT_BUDGET}
              and "settings_queued" in names and names.index("settings_queued") < names.index("job_started"), json.dumps(started.get("settings_applied")))
        _, repeat = run("z188_native_repeat", DEFAULT_BUDGET)
        started_repeat = next((e for e in repeat if e.get("event") == "job_started"), {})
        check("native core: the next job needs the budget sent again, and takes it again",
              started_repeat.get("settings_applied") == {"resident_budget_mb": DEFAULT_BUDGET})
        _, without = run("z188_native_without", None)
        started_without = next((e for e in without if e.get("event") == "job_started"), {})
        check("native core: a job sent with no budget applies none (the one before it was not carried over)",
              "settings_applied" not in started_without and not any(e.get("event") == "settings_queued" for e in without),
              json.dumps(started_without.get("settings_applied")))
        _, zero = run("z188_native_zero", 0)
        started_zero = next((e for e in zero if e.get("event") == "job_started"), {})
        check("native core: a budget of 0 sends nothing, and the job applies nothing",
              "settings_applied" not in started_zero and not any(e.get("event") == "settings_queued" for e in zero))

        del client._generate_spec
        client.request_shutdown()
        client.pump_until(lambda e: e.get("event") == "worker_stopped", timeout_s=15.0, timeout_message="worker_stopped")
        try:
            code = proc.wait(timeout=20)
            check("native core: SHUTDOWN stops it cleanly", code == 0, f"exit code {code}")
        except subprocess.TimeoutExpired:
            check("native core: SHUTDOWN stops it cleanly", False, "still running 20 s after SHUTDOWN")
    except Exception as exc:                                              # noqa: BLE001
        check("native core over its pipes", False, f"{type(exc).__name__}: {exc}; stderr: {' | '.join(errors[-5:])}")
    finally:
        if client is not None:
            client.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    return info


# ------------------------------------------------------------------------------------------------ main
def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--core", help="path of a zethus-core built from a tree that has the Z-188 native half (overrides --preset)")
    parser.add_argument("--preset", default="windows-msvc-release", help="build tree under Temp/build to take zethus-core from")
    parser.add_argument("--no-native", action="store_true", help="skip the native-core leg")
    parser.add_argument("--no-receipt", action="store_true", help="do not write a receipt file")
    args = parser.parse_args()

    def hung() -> None:
        print(f"[FAIL] the probe did not finish in {HARD_LIMIT_S} s: a session is stuck; the checks above are all it got to", flush=True)
        os._exit(1)

    watchdog = threading.Timer(HARD_LIMIT_S, hung)       # a stuck pipe must end this run, not the caller's patience
    watchdog.daemon = True
    watchdog.start()
    started = dt.datetime.now()
    print(f"== Z-188 resident budget probe, Python half (protocol {P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}) ==")
    for name, section in (("A. contract", section_contract), ("B. codec", section_codec), ("C. client", section_client),
                          ("D. the gateway's side", section_gateway), ("E. mock core", section_mock_core),
                          ("F. the mock core's pipes", section_mock_pipes)):
        print(f"-- {name}")
        try:
            section()
        except Exception as exc:                                          # noqa: BLE001 - a section that cannot run is a failure, not a crash
            check(f"{name}: the section ran to its end", False, f"{type(exc).__name__}: {exc}")
    print("-- G. native core")
    native: dict = {}
    if args.no_native:
        skip("native core", "--no-native")
    else:
        try:
            native = section_native(find_core(args.core, args.preset))
        except Exception as exc:                                          # noqa: BLE001
            check("G. native core: the section ran to its end", False, f"{type(exc).__name__}: {exc}")

    watchdog.cancel()
    passed = sum(1 for r in results if r["pass"] is True)
    failed = sum(1 for r in results if r["pass"] is False)
    skipped = sum(1 for r in results if r["pass"] is None)
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    if not args.no_receipt:
        RECEIPTS.mkdir(parents=True, exist_ok=True)
        out = RECEIPTS / f"{started.strftime('%Y%m%d-%H%M%S')}_resident_budget.json"
        out.write_text(json.dumps({"probe": "probe_resident_budget", "task": "Z-188", "protocol": f"{P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}",
                                   "git_head": git_head(), "started": started.isoformat(timespec="seconds"), "passed": passed,
                                   "failed": failed, "skipped": skipped, "native_core": native, "results": results}, indent=2),
                       encoding="utf-8")
        print(f"receipt: {out.relative_to(ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
