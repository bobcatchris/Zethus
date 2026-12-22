"""Z-175 probe: the adapter descriptor of IPC v1.3 and what each family declares about the adapters it can take.

CPU only (Strict Rule 1): no torch, no GPU, no model file. The native leg starts `zethus-core serve --backend mock`, whose
conformance workload runs one verified GEMM per step on the host and produces no media.

  A. the contract agrees with itself - zethus_ipc.proto, the Python registry (messages.py) and the C++ codec
     (ipc_messages.cpp, messages.hpp) name the same LoraSpec fields at the same tags with the same wire types;
     GenerateSpec.loras stays tag 24 with no second carrier (no tag 32, no second field called `loras`); the
     three agree on the protocol minor
  B. the Python codec - a descriptor round-trips field for field and in order; proto3 defaults stay off the wire
     (empty path, rank 0, alpha 0); a 1.2-shaped entry (name and strength only) decodes with the new fields absent;
     a codec that knows only 1.2's two fields decodes a 1.3 frame, skips the new tags and keeps every field after
     the list; a descriptor cut short is an error, not a shorter list
  C. the golden frame `command_generate_adapters`, which the C++ suite (ipc_wire_test) decodes byte for byte too
  D. the declarations, native/manifests/adapters/<family>.json: one per family the manifests carry, each saying
     lora_compatible and taking any rank (no list of ranks: the store's adapters run from rank 1 to 384, Z-179), and
     the strength range and stack depth the gateway enforces (engine_bridge LORA_STRENGTH_RANGE, MAX_LORAS); the
     descriptor limits (rank 1..512, alpha 0..1024) stated in models/adapters.hpp, kept by every rank a declaration
     lists, and the same ones the adapter fixture (Z-176) pins
  E. the Python mock core - descriptors acknowledged, every field kept, none applied (called directly, and over its
     own pipes with the gateway's client)
  F. the native core over real pipes with the gateway's client - the same acknowledgement from the other
     implementation, and refusals that name the first fault (a fourth adapter, a rank the conformance workload does
     not declare or above 512, an alpha above 1024, a strength outside the range). Needs a zethus-core built at this protocol;
     reported SKIP when there is none

What this does not prove: that any family applies an adapter. This probe runs the conformance workload, whose receipt
says "received and not applied". LTX 2.5 distilled's route applies the adapters a job names (ipc_engine_test and
ipc_adapters_test pin its door and its receipt; the device arm is measured under a lease) and every other family's
route still refuses them by name.

Run:  python tools/ops/probe_ipc_adapters.py [--core PATH | --preset windows-msvc-release] [--no-native] [--no-receipt]
Exit: 0 every check passed (SKIPs are reported, not failures); 1 a check failed.
The receipt goes to outputs/receipts/<stamp>_ipc_adapters.json.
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
import struct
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

# the pipe names are read from the environment when protocol.py is imported
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-adapters-{os.getpid()}"
os.environ.pop("ZETHUS_FORCE_ROUTE", None)

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:  # pragma: no cover - a console that cannot be reconfigured keeps its default
    pass

from app.engine.ipc import messages, protocol as P, wire  # noqa: E402

IPC_DIR = BACKEND / "app" / "engine" / "ipc"
PROTO = IPC_DIR / "proto" / "zethus_ipc.proto"
GOLDEN = IPC_DIR / "proto" / "golden_frames.json"
CORE_MESSAGES_HPP = ROOT / "native" / "core" / "include" / "zethus" / "core" / "ipc" / "messages.hpp"
CORE_MESSAGES_CPP = ROOT / "native" / "core" / "src" / "ipc_messages.cpp"
MANIFESTS = ROOT / "native" / "manifests"
ADAPTERS = MANIFESTS / "adapters"
ADAPTERS_HPP = ROOT / "native" / "models" / "include" / "zethus" / "models" / "adapters.hpp"
LORA_FIXTURE = ROOT / "native" / "tests" / "data" / "lora_fixture.json"
ENGINE_BRIDGE = BACKEND / "app" / "engine" / "engine_bridge.py"
RECEIPTS = ROOT / "outputs" / "receipts"

# the ranks the conformance workload declares (a list, so that judging a rank against a list stays exercised); the three
# families of this build declare none and take any rank up to the descriptor limit (Z-179)
CONFORMANCE_RANKS = [8, 16, 32, 64]
results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def skip(name: str, why: str) -> None:
    results.append({"check": name, "pass": None, "detail": why})
    print(f"[SKIP] {name} - {why}", flush=True)


def protocol_text() -> str:
    return f"{P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def reads(entry: dict) -> dict:
    """A descriptor the way a reader takes it: an absent field is its proto3 default."""
    return {"name": entry.get("name", ""), "strength": float(entry.get("strength", 0.0)), "path": entry.get("path", ""),
            "rank": int(entry.get("rank", 0)), "alpha": float(entry.get("alpha", 0.0))}


def encode(type_name: str, values: dict, registry: dict | None = None) -> bytes:
    return wire.encode_message(registry or messages.REGISTRY, type_name, values)


def decode(type_name: str, buf: bytes, registry: dict | None = None) -> dict:
    return wire.decode_message(registry or messages.REGISTRY, type_name, buf)


# ------------------------------------------------------------------------------------------------ A. the contract
_MESSAGE = re.compile(r"message\s+(\w+)\s*\{([^{}]*)\}")
_FIELD = re.compile(r"^\s*(repeated\s+|optional\s+)?([\w.]+)\s+(\w+)\s*=\s*(\d+)\s*;", re.M)
_SCALAR_KINDS = {"string": {"s"}, "double": {"d", "D"}, "uint32": {"v"}, "uint64": {"v"}, "bool": {"v"},
                 "int64": {"i", "I"}, "int32": {"i"}, "bytes": {"b"}}  # "I": an integer with explicit presence, the twin of "D"
# proto type -> (the C++ Writer call, the C++ wire:: reader) that carries it
_CPP_CARRIER = {"string": ("string", "string"), "double": ("double", "double"), "uint32": ("uint", "u32")}


def proto_messages(text: str) -> dict[str, list[dict]]:
    """message name -> its fields, for the flat messages (a message with a nested block is not matched, and is not asked for)."""
    text = re.sub(r"//[^\n]*", "", text)
    out: dict[str, list[dict]] = {}
    for message in _MESSAGE.finditer(text):
        out[message.group(1)] = [{"qualifier": (f.group(1) or "").strip(), "type": f.group(2), "name": f.group(3), "tag": int(f.group(4))}
                                 for f in _FIELD.finditer(message.group(2))]
    return out


def kind_matches(proto_type: str, repeated: bool, kind: str) -> bool:
    starred = kind.startswith("*")
    base = kind[1:] if starred else kind
    if starred != repeated:
        return False
    if base.startswith("m:"):
        return base[2:] == proto_type
    return base in _SCALAR_KINDS.get(proto_type, set())


def function_text(source: str, signature: str) -> str:
    """The text of one top-level function: from its signature to the first line that is a lone closing brace."""
    start = source.find(signature)
    if start < 0:
        return ""
    end = source.find("\n}\n", start)
    return source[start:end if end > 0 else len(source)]


def section_contract() -> None:
    proto_text = read(PROTO)
    declared = proto_messages(proto_text)
    lora = declared.get("LoraSpec")
    check("zethus_ipc.proto declares LoraSpec", lora is not None)
    if lora is None:
        return
    registry = messages.REGISTRY["LoraSpec"]
    proto_by_tag = {f["tag"]: f for f in lora}
    registry_names = {tag: name for tag, (name, _) in registry.items()}
    check("LoraSpec: the proto and the Python registry name the same fields at the same tags",
          {tag: f["name"] for tag, f in proto_by_tag.items()} == registry_names,
          f"proto {sorted((t, f['name']) for t, f in proto_by_tag.items())} / registry {sorted(registry_names.items())}")
    mismatched = [f["name"] for f in lora if f["tag"] in registry
                  and not kind_matches(f["type"], f["qualifier"] == "repeated", registry[f["tag"]][1])]
    check("LoraSpec: the registry's wire kinds are the ones the proto types call for", not mismatched,
          ", ".join(f"{name} is {registry[next(t for t, f in proto_by_tag.items() if f['name'] == name)][1]}" for name in mismatched))
    frozen = {1: "name", 2: "strength", 3: "path", 4: "rank", 5: "alpha"}
    check("LoraSpec carries the frozen 1.3 layout (name 1, strength 2, path 3, rank 4, alpha 5)",
          registry_names == frozen and {t: f["type"] for t, f in proto_by_tag.items()}.get(4) == "uint32",
          json.dumps(registry_names))

    generate = declared.get("GenerateSpec", [])
    generate_by_tag = {f["tag"]: f for f in generate}
    loras_field = generate_by_tag.get(24)
    check("GenerateSpec.loras is tag 24, repeated LoraSpec, in the proto and in the registry",
          bool(loras_field) and loras_field["name"] == "loras" and loras_field["type"] == "LoraSpec"
          and loras_field["qualifier"] == "repeated" and messages.REGISTRY["GenerateSpec"].get(24) == ("loras", "*m:LoraSpec"),
          json.dumps(loras_field))
    check("GenerateSpec has one carrier for the adapters: a single field called loras and no tag 32",
          [f["name"] for f in generate].count("loras") == 1 and 32 not in generate_by_tag
          and 32 not in messages.REGISTRY["GenerateSpec"])
    check("GenerateSpec: the proto and the registry agree tag for tag",
          {t: f["name"] for t, f in generate_by_tag.items()} == {t: name for t, (name, _) in messages.REGISTRY["GenerateSpec"].items()})

    # the C++ side: the same tags carried by the same members, in the encoder and in the decoder
    cpp = read(CORE_MESSAGES_CPP)
    encoder = function_text(cpp, "std::vector<std::uint8_t> encode_lora_spec(")
    decoder = function_text(cpp, "Result<LoraSpec> decode_lora_spec(")
    put = {(int(tag), member): carrier for carrier, tag, member in re.findall(r"put_(string|uint|double)\((\d+),\s*lora\.(\w+)\)", encoder)}
    take = {(int(tag), member): carrier for tag, carrier, member in
            re.findall(r"case (\d+):\s*return take\(wire::as_(\w+)\(f\),\s*&out\.(\w+)\)", decoder)}
    wanted_put = {(t, f["name"]): _CPP_CARRIER[f["type"]][0] for t, f in proto_by_tag.items() if f["type"] in _CPP_CARRIER}
    wanted_take = {(t, f["name"]): _CPP_CARRIER[f["type"]][1] for t, f in proto_by_tag.items() if f["type"] in _CPP_CARRIER}
    check("the C++ encoder writes LoraSpec's five fields at the proto's tags", put == wanted_put, f"found {sorted(put.items())}")
    check("the C++ decoder reads LoraSpec's five fields from the proto's tags", take == wanted_take, f"found {sorted(take.items())}")

    # one minor, three places: the proto's header, the Python constant, the C++ constant, and the golden file's tag
    header = re.search(r"version (\d+)\.(\d+)", proto_text)
    cpp_minor = re.search(r"kProtocolMinor\s*=\s*(\d+)", read(CORE_MESSAGES_HPP))
    cpp_major = re.search(r"kProtocolMajor\s*=\s*(\d+)", read(CORE_MESSAGES_HPP))
    versions = {"proto header": f"{header.group(1)}.{header.group(2)}" if header else "?",
                "protocol.py": protocol_text(),
                "messages.hpp": f"{cpp_major.group(1)}.{cpp_minor.group(1)}" if cpp_major and cpp_minor else "?",
                "golden_frames.json": json.loads(read(GOLDEN))["_meta"]["protocol"]}
    check("the proto header, protocol.py, messages.hpp and golden_frames.json speak one version", len(set(versions.values())) == 1,
          json.dumps(versions))
    check("the adapter descriptor exists from protocol minor 3 on", P.PROTOCOL_MAJOR == 1 and P.PROTOCOL_MINOR >= 3, protocol_text())


# ------------------------------------------------------------------------------------------------ B. the Python codec
STACK = [
    {"name": "style.safetensors", "strength": 0.8, "path": "S:/Zethus/ckpts/loras/ltx2/style.safetensors", "rank": 32, "alpha": 16.0},
    {"name": "plain.safetensors", "strength": -0.25},                                  # what a 1.2 gateway sends
    {"name": "", "strength": 2.0, "path": "S:/Zethus/ckpts/loras/ltx2/by_path.safetensors", "rank": 64, "alpha": 0.5},
]


def section_codec() -> None:
    tags = {name: tag for tag, (name, _) in messages.REGISTRY["GenerateSpec"].items()}
    spec = {"model_id": "conformance", "prompt": "p", "steps": 2, "camera_motion": "zoomin", "loras": STACK,
            "attention_mode": "veda", "end_frame_latent": {"path": "S:/staged/end.safetensors"}}
    frame = encode("GenerateSpec", spec)
    back = decode("GenerateSpec", frame)
    check("a stack of three descriptors round-trips field for field and in order",
          [reads(e) for e in back.get("loras", [])] == [reads(e) for e in STACK], json.dumps(back.get("loras"), default=str)[:200])
    check("the fields around the list are untouched by it",
          back.get("camera_motion") == "zoomin" and back.get("attention_mode") == "veda"
          and back.get("end_frame_latent", {}).get("path") == "S:/staged/end.safetensors" and back.get("steps") == 2)

    # proto3: a default is not written, so a 1.3 sender that declares nothing looks exactly like a 1.2 sender
    bare = {"name": "a", "strength": 0.5}
    spelled_out = {"name": "a", "strength": 0.5, "path": "", "rank": 0, "alpha": 0.0}
    check("path '', rank 0 and alpha 0.0 add nothing to the wire",
          encode("LoraSpec", bare) == encode("LoraSpec", spelled_out) == b"\x0a\x01a\x11" + struct.pack("<d", 0.5),
          encode("LoraSpec", spelled_out).hex())
    full = encode("LoraSpec", {"name": "s", "strength": 1.0, "path": "p", "rank": 8, "alpha": 4.0})
    independent = (b"\x0a\x01s" + b"\x11" + struct.pack("<d", 1.0) + b"\x1a\x01p" + b"\x20\x08" + b"\x29" + struct.pack("<d", 4.0))
    check("a full descriptor is name, strength, path, rank, alpha in tag order, byte for byte", full == independent, full.hex())
    check("a descriptor decodes to what was declared (rank an int, alpha a float)",
          decode("LoraSpec", full) == {"name": "s", "strength": 1.0, "path": "p", "rank": 8, "alpha": 4.0})

    # 1.2-shaped entry: the new fields are absent on decode and read as 'not declared'
    plain = decode("LoraSpec", encode("LoraSpec", bare))
    check("a 1.2-shaped entry decodes with the new fields absent, read as not declared",
          "path" not in plain and "rank" not in plain and "alpha" not in plain and reads(plain)["rank"] == 0
          and reads(plain)["alpha"] == 0.0 and reads(plain)["path"] == "", json.dumps(plain))

    # a codec that knows only what 1.2 knew (name, strength) reads a 1.3 frame and keeps every field after the list
    old = copy.deepcopy(messages.REGISTRY)
    old["LoraSpec"] = {1: ("name", "s"), 2: ("strength", "D")}
    after = [n for n in ("attention_mode", "end_frame_latent") if tags.get(n, 0) > 24]
    seen = decode("GenerateSpec", frame, registry=old)
    check("a 1.2 codec decodes a 1.3 frame: the new inner tags are skipped, the fields after the list survive",
          [(reads(e)["name"], reads(e)["strength"]) for e in seen.get("loras", [])] == [(reads(e)["name"], reads(e)["strength"]) for e in STACK]
          and all("path" not in e and "rank" not in e and "alpha" not in e for e in seen.get("loras", []))
          and seen.get("attention_mode") == "veda" and seen.get("end_frame_latent", {}).get("path") == "S:/staged/end.safetensors"
          and len(after) == 2, f"fields after the list checked: {after}")

    # a truncated descriptor inside the list is an error, not a shorter list. (A wrong wire type on a new tag is the
    # C++ decoder's to refuse and it does - ipc_wire_test; this Python decoder reads a field by its tag and does not
    # check the wire type against the kind, which only matters for frames from a core that is not conforming.)
    try:
        value = decode("GenerateSpec", b"\xc2\x01\x20" + b"\x0a\x01a")      # tag 24, claims 32 bytes, carries 3
        check("a descriptor cut short inside GenerateSpec is refused", False, f"decoded as {value}")
    except ValueError as exc:
        check("a descriptor cut short inside GenerateSpec is refused", True, str(exc)[:100])


# ------------------------------------------------------------------------------------------------ C. the golden frame
def golden_vector() -> dict:
    return json.loads(read(GOLDEN))["command_generate_adapters"]


def section_golden() -> None:
    vector = golden_vector()
    payload = bytes.fromhex(vector["payload_hex"])
    recorded = vector["payload_fields"]["generate"]["loras"]
    decoded = decode("Command", payload)
    got = decoded.get("generate", {}).get("loras", [])
    check("golden command_generate_adapters decodes to its recorded descriptors",
          [reads(e) for e in got] == [reads(e) for e in recorded] and len(got) == 2, json.dumps(got, default=str)[:200])
    check("...and its recorded fields encode back to its recorded bytes", encode("Command", vector["payload_fields"]) == payload)
    check("...carrying path, rank and alpha on the first entry and neither on the 1.2-shaped second",
          got[0].get("rank") == 32 and got[0].get("alpha") == 16.0 and got[0].get("path", "").endswith("style.safetensors")
          and "rank" not in got[1] and "path" not in got[1] and "alpha" not in got[1])
    envelope = vector["envelope_fields"]
    check("...inside an envelope that names this protocol",
          (envelope["protocol_major"], envelope["protocol_minor"]) == (P.PROTOCOL_MAJOR, P.PROTOCOL_MINOR), json.dumps(envelope))


# ------------------------------------------------------------------------------------------------ D. the declarations
def section_declarations() -> None:
    bridge = read(ENGINE_BRIDGE)
    stack_limit = re.search(r"^MAX_LORAS\s*=\s*(\d+)", bridge, re.M)
    strength = re.search(r"^LORA_STRENGTH_RANGE\s*=\s*\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)", bridge, re.M)
    check("the gateway's own limits can be read (MAX_LORAS, LORA_STRENGTH_RANGE)", bool(stack_limit and strength))
    if not (stack_limit and strength):
        return
    max_stack, low, high = int(stack_limit.group(1)), float(strength.group(1)), float(strength.group(2))

    carried = {}
    for path in sorted(MANIFESTS.glob("*.json")):
        carried[json.loads(read(path)).get("family")] = path.name
    declared = {}
    for path in sorted(ADAPTERS.glob("*.json")):
        declared[path.stem] = json.loads(read(path))
    check("every family the manifests carry has a declaration, and no declaration names a family that is not carried",
          set(declared) == set(carried), f"manifests {sorted(carried)} / declarations {sorted(declared)}")
    allowed = {"schema", "family", "lora_compatible", "supported_ranks", "strength_range", "max_stack", "note"}
    for family, doc in sorted(declared.items()):
        problems = []
        if doc.get("schema") != "zethus.native.adapters/1":
            problems.append(f"schema {doc.get('schema')!r}")
        if doc.get("family") != family:
            problems.append(f"family {doc.get('family')!r} in {family}.json")
        if doc.get("lora_compatible") is not True:
            problems.append(f"lora_compatible {doc.get('lora_compatible')!r}")
        if "supported_ranks" in doc:
            problems.append(f"supported_ranks {doc.get('supported_ranks')!r} (no list: any rank up to the descriptor limit)")
        if doc.get("strength_range") != [low, high]:
            problems.append(f"strength_range {doc.get('strength_range')!r} (the gateway enforces {[low, high]})")
        if doc.get("max_stack") != max_stack:
            problems.append(f"max_stack {doc.get('max_stack')!r} (the gateway enforces {max_stack})")
        if set(doc) - allowed:
            problems.append(f"unknown keys {sorted(set(doc) - allowed)}")
        check(f"{family}: lora_compatible, any rank, strength {low:g}..{high:g}, at most {max_stack} stacked",
              not problems, "; ".join(problems))

    # the descriptor limits (rank 1..R, alpha 0..A): stated once in the library, kept by every rank a family lists, and pinned by the fixture
    header = read(ADAPTERS_HPP)
    rank_limit = re.search(r"kAdapterRankMax\s*=\s*(\d+)", header)
    alpha_limit = re.search(r"kAdapterAlphaMax\s*=\s*([\d.]+)", header)
    check("the library states the descriptor limits (kAdapterRankMax, kAdapterAlphaMax)", bool(rank_limit and alpha_limit))
    if not (rank_limit and alpha_limit):
        return
    rank_max, alpha_max = int(rank_limit.group(1)), float(alpha_limit.group(1))
    check(f"every rank a family lists (none do) lies inside the descriptor limit 1..{rank_max}",
          all(1 <= rank <= rank_max for doc in declared.values() for rank in doc.get("supported_ranks", [])),
          json.dumps({family: doc.get("supported_ranks", "any") for family, doc in sorted(declared.items())}))
    if not LORA_FIXTURE.is_file():
        skip("the adapter fixture states the limits the core enforces", f"{LORA_FIXTURE.relative_to(ROOT)} is not in this tree")
        return
    schema = json.loads(read(LORA_FIXTURE)).get("schema", {})
    descriptor = schema.get("adapter", {})
    check(f"the adapter fixture (Z-176) states what the core enforces: rank 1..{rank_max}, alpha 0..{alpha_max:g}, "
          f"strength {low:g}..{high:g}, at most {max_stack} stacked",
          schema.get("rank_range") == [1, rank_max] and schema.get("strength_range") == [low, high]
          and schema.get("max_stack") == max_stack and f"(1..{rank_max})" in descriptor.get("rank", "")
          and f"(0..{alpha_max:g})" in descriptor.get("alpha", ""),
          json.dumps({key: schema.get(key) for key in ("adapter", "rank_range", "strength_range", "max_stack")})[:300])


# ------------------------------------------------------------------------------------------------ E. the Python mock core
def endpoints(base: str) -> tuple[str, str]:
    if os.name == "nt":
        return rf"\\.\pipe\{base}-control", rf"\\.\pipe\{base}-events"
    return f"/tmp/{base}-control.sock", f"/tmp/{base}-events.sock"


def expected_receipt(entries: list[dict]) -> list[dict]:
    return [{**reads(e), "applied": False} for e in entries]


def generate_spec_from_golden() -> dict:
    return decode("Command", bytes.fromhex(golden_vector()["payload_hex"]))["generate"]


def section_mock_core() -> None:
    from app.engine.ipc import mock_core
    from app.engine.ipc.native_client import ZethusCoreClient

    spec = generate_spec_from_golden()
    direct = mock_core.MockZethusCore._adapter_receipt(spec)
    check("mock core: every descriptor is echoed field for field, in order, none applied",
          direct == expected_receipt(spec["loras"]), json.dumps(direct)[:240])
    check("mock core: a job that names none gets an empty list, not a missing key",
          mock_core.MockZethusCore._adapter_receipt({"model_id": "x"}) == [])
    notes = mock_core.MockZethusCore._adapter_notes(direct)
    check("mock core: the note says received and not applied, and counts them",
          len(notes) == 1 and "2 adapter descriptors received and not applied" in notes[0], json.dumps(notes))
    check("mock core: one descriptor reads in the singular, none adds no note",
          "1 adapter descriptor received" in mock_core.MockZethusCore._adapter_notes(direct[:1])[0]
          and mock_core.MockZethusCore._adapter_notes([]) == [])

    ctl, evt = endpoints(f"{os.environ['ZETHUS_CORE_PIPE_BASE']}-mock")
    mock = mock_core.MockZethusCore(ctl, evt, steps=2, step_seconds=0.01)
    mock.start()
    time.sleep(0.2)
    client = None
    try:
        client = ZethusCoreClient.connect(control_endpoint=ctl, event_endpoint=evt)
        # the gateway's client sends {name, strength, path} and leaves rank and alpha 0 for the core to read from the file
        # (native_client._generate_spec is the Bridge lane's, Z-181): hand it a spec that carries a non-zero rank and alpha
        # as well, so the value of every 1.3 field crosses the pipes, not only its absence
        spec_13 = copy.deepcopy(spec)
        spec_13["loras"] = copy.deepcopy(STACK)
        client._generate_spec = lambda _job: spec_13                       # noqa: SLF001 - an instance attribute, not a patch of the class
        result = client.run_generate({"job_id": "z175_mock_13"}, timeout_s=30)
        arrived = mock.received_specs[-1].get("loras", [])
        check("mock core over its pipes: the descriptors arrive with every 1.3 field intact",
              [reads(e) for e in arrived] == [reads(e) for e in STACK], json.dumps(arrived, default=str)[:240])
        check("mock core over its pipes: the receipt echoes them (result.adapters), none applied, loras_applied empty",
              result.get("adapters") == expected_receipt(STACK) and result.get("features", {}).get("loras_applied") == [],
              json.dumps(result.get("adapters"))[:240])
        check("mock core over its pipes: the receipt's notes say received and not applied",
              any("3 adapter descriptors received and not applied" in n for n in result.get("features", {}).get("notes", [])))

        # what the gateway sends today, through the client's own conversion: nothing dropped, nothing invented. Since Z-181 the client
        # resolves each name inside the LoRA store (engine_bridge.resolve_loras, the resolver dispatch_generate validated the set with)
        # and sends the absolute file with rank and alpha left 0 for the core to read from the file, so the name has to exist: a
        # temporary store holds a stub of it.
        del client._generate_spec
        from app.engine import engine_bridge
        store = Path(tempfile.mkdtemp(prefix="adapters_probe_", dir=str(ROOT / "Temp")))
        (store / "style.safetensors").write_bytes(b"stub")
        original_lora_dir = engine_bridge.lora_dir
        engine_bridge.lora_dir = lambda: store
        try:
            today = client.run_generate({"job_id": "z175_mock_12", "model_id": "ltx25_distilled", "steps": 2,
                                         "loras": [{"id": "style.safetensors", "weight": 0.8}]}, timeout_s=30)
        finally:
            engine_bridge.lora_dir = original_lora_dir
            shutil.rmtree(store, ignore_errors=True)
        check("mock core over its pipes: what the gateway sends today (name, strength, the resolved path; rank and alpha left to the file) "
              "is acknowledged field for field",
              today.get("adapters") == [{"name": "style.safetensors", "strength": 0.8, "path": str(store / "style.safetensors"),
                                         "rank": 0, "alpha": 0.0, "applied": False}],
              json.dumps(today.get("adapters")))
        none = client.run_generate({"job_id": "z175_mock_none", "model_id": "ltx25_distilled", "steps": 2}, timeout_s=30)
        check("mock core over its pipes: a job without adapters says so (adapters [], no adapter note)",
              none.get("adapters") == [] and not any("adapter" in n for n in none.get("features", {}).get("notes", [])))
    except Exception as exc:                                              # noqa: BLE001 - a probe reports, it does not crash
        check("mock core over its pipes", False, f"{type(exc).__name__}: {exc}")
    finally:
        if client is not None:
            client.close()
        mock.stop()


# ------------------------------------------------------------------------------------------------ F. the native core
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
    from app.engine.ipc.native_client import JobRejected, ZethusCoreClient

    base = f"{os.environ['ZETHUS_CORE_PIPE_BASE']}-native"
    ctl, evt = endpoints(base)
    env = dict(os.environ)
    env["ZETHUS_CORE_PIPE_BASE"] = base
    env.pop("ZETHUS_CORE_TOKEN", None)
    proc = subprocess.Popen([str(core), "serve", "--pipe-base", base, "--backend", "mock"], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", cwd=ROOT, env=env)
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
                "protocol": ready.get("protocol"), "adapter_families": ready.get("adapter_families")}
        if ready.get("protocol") != protocol_text():
            skip("native core", f"{core.name} speaks {ready.get('protocol')}, this tree is at {protocol_text()}: "
                                "rebuild the core to check the adapter descriptor against it")
            return info
        # the ready line lists the families whose declaration says lora_compatible (cli.cpp): the three image families carry a
        # declaration that says false, so they are not in it
        declared = sorted(p.stem for p in ADAPTERS.glob("*.json")
                          if json.loads(p.read_text(encoding="utf-8")).get("lora_compatible"))
        check("native core: the ready line names the families whose declaration says lora_compatible",
              sorted(ready.get("adapter_families") or []) == declared, f"{ready.get('adapter_families')} / {declared}")

        client = ZethusCoreClient.connect(control_endpoint=ctl, event_endpoint=evt, timeout_s=10.0)
        base_spec = generate_spec_from_golden()

        def run(loras: list[dict], job_id: str) -> dict:
            spec = copy.deepcopy(base_spec)
            spec["loras"] = copy.deepcopy(loras)
            client._generate_spec = lambda _job: spec                      # noqa: SLF001
            return client.run_generate({"job_id": job_id}, timeout_s=60.0)

        result = run(STACK, "z175_native_ok")
        check("native core: three descriptors come back, every field as sent, in order, none applied",
              result.get("adapters") == expected_receipt(STACK), json.dumps(result.get("adapters"))[:300])
        check("native core: loras_applied is the gateway receipt's own type (a list) and empty; the note says received and not applied",
              result.get("features", {}).get("loras_applied") == []
              and any("3 adapter descriptors received and not applied" in n for n in result.get("features", {}).get("notes", [])),
              json.dumps(result.get("features"))[:300])
        check("native core: the conformance workload still says it produced nothing",
              result.get("produced_media") is False and result.get("workload") == "protocol_conformance")
        bare = run([], "z175_native_none")
        check("native core: a job without adapters says so (adapters [], no adapter note)",
              bare.get("adapters") == [] and not any("adapter" in n for n in bare.get("features", {}).get("notes", [])))
        edge = run([{"name": "lo", "strength": -1.0, "rank": 8, "alpha": 8.0}, {"name": "hi", "strength": 2.0, "rank": 64, "alpha": 1024.0},
                    {"name": "mid", "strength": 0.0, "rank": 32}], "z175_native_edge")
        check("native core: the range's own ends are inside (-1, 2, ranks 8 and 64, alpha 1024, three stacked)",
              [e["name"] for e in edge.get("adapters", [])] == ["lo", "hi", "mid"]
              and [e.get("alpha") for e in edge.get("adapters", [])] == [8.0, 1024.0, 0.0])

        refusals = [
            ("a fourth adapter", [{"name": n, "strength": 1.0} for n in "abcd"], ("4 adapters are stacked", "at most 3")),
            ("a rank the conformance workload does not declare", [{"name": "a.safetensors", "strength": 1.0, "rank": 7}],
             ("rank 7 is not one that", ", ".join(str(r) for r in CONFORMANCE_RANKS))),
            ("a rank above the descriptor limit", [{"name": "a.safetensors", "strength": 1.0, "rank": 1024}],
             ("rank 1024 is above the 512 an adapter descriptor may carry",)),
            ("an alpha above the descriptor limit", [{"name": "a.safetensors", "strength": 1.0, "rank": 16, "alpha": 1100.0}],
             ("alpha must be a finite number from 0 (not declared) to 1024",)),
            ("a strength above the range", [{"name": "a.safetensors", "strength": 2.5}], ("strength 2.5 is outside",)),
            ("a descriptor that names no file", [{"name": "", "strength": 1.0}], ("names no file",)),
        ]
        for label, loras, wanted in refusals:
            try:
                run(loras, "z175_native_" + re.sub(r"\W+", "_", label))
                check(f"native core: {label} is refused at the door", False, "the job ran")
            except JobRejected as exc:
                text = str(exc)
                check(f"native core: {label} is refused at the door, naming the first fault",
                      all(part in text for part in wanted), text[:160])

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
    parser.add_argument("--core", help="path of a zethus-core built at this protocol (overrides --preset)")
    parser.add_argument("--preset", default="windows-msvc-release", help="build tree under Temp/build to take zethus-core from")
    parser.add_argument("--no-native", action="store_true", help="skip the native-core leg")
    parser.add_argument("--no-receipt", action="store_true", help="do not write a receipt file")
    args = parser.parse_args()

    started = dt.datetime.now()
    print(f"== Z-175 adapter descriptor probe (protocol {protocol_text()}) ==")
    for name, section in (("A. contract", section_contract), ("B. codec", section_codec), ("C. golden frame", section_golden),
                          ("D. declarations", section_declarations), ("E. mock core", section_mock_core)):
        print(f"-- {name}")
        try:
            section()
        except Exception as exc:                                          # noqa: BLE001 - a section that cannot run is a failure, not a crash
            check(f"{name}: the section ran to its end", False, f"{type(exc).__name__}: {exc}")
    print("-- F. native core")
    native: dict = {}
    if args.no_native:
        skip("native core", "--no-native")
    else:
        try:
            native = section_native(find_core(args.core, args.preset))
        except Exception as exc:                                          # noqa: BLE001
            check("F. native core: the section ran to its end", False, f"{type(exc).__name__}: {exc}")

    passed = sum(1 for r in results if r["pass"] is True)
    failed = sum(1 for r in results if r["pass"] is False)
    skipped = sum(1 for r in results if r["pass"] is None)
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    if not args.no_receipt:
        RECEIPTS.mkdir(parents=True, exist_ok=True)
        stamp = started.strftime("%Y%m%d-%H%M%S")
        out = RECEIPTS / f"{stamp}_ipc_adapters.json"
        out.write_text(json.dumps({"probe": "probe_ipc_adapters", "task": "Z-175", "protocol": protocol_text(), "git_head": git_head(),
                                   "started": started.isoformat(timespec="seconds"), "passed": passed, "failed": failed,
                                   "skipped": skipped, "native_core": native, "results": results}, indent=2), encoding="utf-8")
        print(f"receipt: {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
