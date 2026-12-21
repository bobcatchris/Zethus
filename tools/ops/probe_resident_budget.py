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
     which hands the client the budget the rule worked out for that job
  D2. the bank follows the job's geometry (Z-330) - config.native_resident_budget_plan answers a table of literal rows (frames, the
     size the core serves, adapters -> blocks and MB at the card's cap), never gives a longer clip a bigger bank, falls back to the
     flat figure for a family with no demand curve, is pinned by an explicit ZETHUS_NATIVE_RESIDENT_BUDGET_MB, and eleven mutants of
     the rule's real text (one decision undone each) all fail the table
  E. the Python mock core over its pipes, through dispatch_generate - the budget arrives before the job, the job takes it
     (job_started.settings_applied, result.resident_budget_mb) and the next job starts from nothing, so a sender repeats it for
     every job; a budget of 0 sends no command at all; unpinned, a 17-frame job is sent the ceiling and a 601-frame job 8,513 MB,
     and the result carries the plan (result.bank_plan)
  F. the mock core's pipes (Windows) - a session closes each handle once. This probe opens a dozen sessions on the mock, and the mock's
     server used to close every pipe handle twice: the second close of a handle value can land on a handle another thread was given
     in between, and about one run in thirty hung on it
  G. the native core over real pipes with the gateway's client - the same echo and the same application from the other
     implementation: settings_queued names the budget, job_started.settings_applied carries it, the next job carries none.
     Needs a zethus-core built from a tree that has the Z-188 native half; reported SKIP, naming the core and the commit, when there
     is none or when the binary was built from a commit that does not hold it. A core that is only behind the tree (any later
     native commit) still runs: the machine's build state decides nothing here (Z-237)
  H. which cores G runs on, asked of fake cores no build can change (a script that prints the version line): the repository's
     first commit predates the native half, the half's own commit and HEAD hold it, modified sources give no verdict, and
     section_native itself skips the old core with one SKIP and no check

What this does not prove: that a bank holds anything. That is the job-level session under a lease (Z-188's row: latents byte-identical
with the bank on and off through the gateway, blocks_resident and vram_resident_blocks_mb in the result, spill 0.0).

Run:  python tools/ops/probe_resident_budget.py [--core PATH | --preset windows-msvc-hip-release] [--no-native] [--no-receipt]
Exit: 0 every check passed (SKIPs are reported, not failures); 1 a check failed.
The receipt goes to outputs/receipts/<stamp>_resident_budget.json.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as dt
import hashlib
import io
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

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# the pipe names are read from the environment when protocol.py is imported; a per-run nonce keeps parallel runs apart
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-budget-{os.getpid()}-{os.urandom(3).hex()}"
os.environ.pop("ZETHUS_FORCE_ROUTE", None)
os.environ.pop("ZETHUS_NATIVE_RESIDENT_BUDGET_MB", None)       # the default is part of what is under test

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:  # pragma: no cover - a console that cannot be reconfigured keeps its default
    pass

import core_freshness  # noqa: E402 - reads the binary's version line, the way the launcher and the freshness probes do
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
# What the Z-188 native half (commit cf17480b) put into native/core/src: the field the gateway sends. A core built from a tree whose core sources do
# not mention it cannot echo the budget: that is an old core and not a broken one, and the machine's build state decides nothing here (Z-237, the
# same lesson). The test is the tree's content and not the commit's ancestry, because a lane that rebased or cherry-picked the half carries it
# under another sha (the native-core lane's own core, 9206d0b6cfa7, passes this leg and does not descend from cf17480b).
NATIVE_HALF_FIELD = "resident_budget_mb"
NATIVE_HALF_COMMIT = "cf17480b"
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
    check("the field is additive: it needed no minor of its own (the protocol is at the adapters' 1.3 or later, and every minor since came with another feature)",
          P.PROTOCOL_MAJOR == 1 and P.PROTOCOL_MINOR >= 3, f"{P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}")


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
    planned = re.search(r"bank_plan\s*=\s*config\.native_resident_budget_plan\(\s*family\s*,\s*frames=job\.get\(\"frames\"\)\s*,\s*"
                        r"resolution=job\.get\(\"resolution\"\)\s*,\s*adapters=bool\(job\.get\(\"loras\"\)\)\s*(?:,\s*desktop_mb=(?:desktop_mb|_bank_desktop_mb\(family\))\s*)?\)", source)
    check("engine_bridge has one place that sends a native job, and it hands the client the budget config.native_resident_budget_plan worked out "
          "for that job (Z-330: the family, the job's frames, its served size and whether it carries adapters)",
          len(sites) == 1 and re.search(r"resident_budget_mb\s*=\s*bank_plan\[\"budget_mb\"\]", sites[0]) is not None and planned is not None,
          json.dumps(sites)[:240] + ("" if planned else " | no bank_plan = config.native_resident_budget_plan(family, frames, resolution, adapters) before the connect"))
    check("...and the plan is put on the job's result (result.bank_plan) beside what the core says it ran with",
          re.search(r"result\[\"bank_plan\"\]\s*=\s*bank_plan", source) is not None)
    others = []
    for path in sorted((BACKEND / "app").rglob("*.py")):
        if path.name in ("native_client.py", "engine_bridge.py"):
            continue
        if ".run_generate(" in read(path):
            others.append(str(path.relative_to(ROOT)))
    check("no other module under backend/app sends a native job (a second sender would have to remember the budget)", not others, ", ".join(others))


# ------------------------------------------------------------------------------------------------ D2. the rule (Z-330)
# The bank follows the job's geometry: what the card can keep is what the job's working set leaves, and stage 2's working set grows with the video
# tokens. config.native_resident_budget_plan holds the rule; these rows pin its answers as LITERALS (a probe that recomputed them with the rule's own
# arithmetic would pass any rule). Every row is a job on the family with a demand curve, at the card's cap of 20,876 MB:
#   (frames, size the core serves, carries adapters, blocks held, budget MB the core is sent, why the row is here)
RULE_CAP_MB = 20876
RULE_ROWS = (
    (0, "832x512", False, 41, 15273, "a job that names no frames is given the ceiling (the owner's 15,273)"),
    (17, "832x512", False, 41, 15273, "the cell's short clip: the owner's figure (W5(b)'s raised arm, where the core's own free-memory stop held 38 of the 41)"),
    (17, "832x512", True, 28, 10500, "the same clip carrying an adapter: never above the flat 10,500 (28 blocks)"),
    (121, "832x512", False, 40, 14804, "a longer clip gives up a block for every 6,656 tokens it adds: 40 blocks at 121 frames"),
    (241, "832x512", False, 36, 13324, "36 blocks at 241 frames: the interior of the curve, between W5(b)'s 17-frame and 481-frame readings"),
    (481, "832x512", False, 27, 9993, "481 frames at 832x512: one under the 28 W5(b) proved (peak 20,780.4 MB, 95.6 MB under the cap; the 28 read a 548 MB ramp at stage 2 in the first window): 9,993 holds 27 and not a 28th"),
    (481, "832x480", False, 27, 9993, "the size is the one the core serves: 832x480 is 832x512 (rounded up to 64 on both axes), the same tokens, the same bank"),
    (497, "640x640", False, 27, 9993, "a square size, 25,200 tokens: just under the 481-frame demand, 107 MB over the line (cap less the 256 MB margin): the same 27 blocks"),
    (505, "640x640", False, 27, 9993, "25,600 tokens: 218 MB over the line (the 256 MB margin below the cap): still one block fewer than the 28, not two"),
    (601, "832x512", False, 23, 8513, "601 frames: W7 ran this with 28 blocks held and stage 2 went through 1.1 to 1.9 GB of shared memory; 23 blocks plan to fit"),
    (601, "832x512", True, 23, 8513, "adapters never raise a budget the rule has already cut"),
    (721, "832x512", False, 18, 6663, "721 frames: 18 blocks"),
    (721, "640x640", False, 19, 7033, "721 frames at 640x640 (36,400 tokens): 19 blocks"),
    (721, "768x576", False, 16, 5923, "721 frames at 768x576 (39,312 tokens): 16 blocks (17 at the 64 MB margin: this row sits 4,099 MB over the line, 11.1 blocks)"),
    (1441, "832x512", False, 0, 0, "far past anything measured the plan is no bank at all (0 sends nothing), not a negative figure"),
)


def rule_rows_failures(config_module) -> list[str]:
    """The rows RULE_ROWS that `config_module`'s rule does not answer as written, and the invariants it breaks. [] when the rule holds."""
    bad: list[str] = []
    for frames, size, adapters, blocks, budget, why in RULE_ROWS:
        plan = config_module.native_resident_budget_plan(FAMILY, frames=frames, resolution=size, adapters=adapters, cap_mb=RULE_CAP_MB)
        if (plan.get("blocks"), plan.get("budget_mb")) != (blocks, budget) or plan.get("rule") != "geometry":
            bad.append(f"{frames} frames at {size}{' with an adapter' if adapters else ''}: wanted {blocks} blocks / {budget} MB, the rule says "
                       f"{plan.get('blocks')} / {plan.get('budget_mb')} ({plan.get('rule')})")
        if config_module.native_resident_budget_mb(FAMILY, frames=frames, resolution=size, adapters=adapters, cap_mb=RULE_CAP_MB) != budget:
            bad.append(f"{frames} frames at {size}: native_resident_budget_mb is not the plan's budget")
    # the curve only ever gives blocks up as the clip grows, never past the owner's figure, and a family it has no curve for gets the flat figure
    previous = None
    for frames in range(1, 1500, 8):
        plan = config_module.native_resident_budget_plan(FAMILY, frames=frames, resolution="832x512", cap_mb=RULE_CAP_MB)
        if previous is not None and plan["budget_mb"] > previous:
            bad.append(f"at {frames} frames the budget ({plan['budget_mb']}) is above the shorter clip's ({previous}): a longer clip never gets a bigger bank")
            break
        if not 0 <= plan["budget_mb"] <= config_module.NATIVE_BANK_CEILING_MB:
            bad.append(f"at {frames} frames the budget {plan['budget_mb']} is outside 0..{config_module.NATIVE_BANK_CEILING_MB}")
            break
        previous = plan["budget_mb"]
    other = config_module.native_resident_budget_plan("ltx25_uncensored", frames=601, resolution="832x512", cap_mb=RULE_CAP_MB)
    if (other.get("rule"), other.get("budget_mb")) != ("flat", config_module.NATIVE_RESIDENT_BUDGET_MB):
        bad.append(f"a family with no demand curve is not given the flat figure: {other}")
    tight = config_module.native_resident_budget_plan(FAMILY, frames=601, resolution="832x512", cap_mb=21280)
    if (tight.get("blocks"), tight.get("budget_mb")) != (24, 8883):
        bad.append(f"the cap is not what the plan is held under: 601 frames at a 21,280 MB cap should be 24 blocks / 8,883 MB, it is {tight.get('blocks')} / {tight.get('budget_mb')}")
    return bad


# What the rule's source is mutated into to prove the rows above would notice: (name, text to find, text to put in its place)
RULE_MUTANTS = (
    ("the adapters guard is gone", "if adapters and budget > flat:", "if False and budget > flat:"),
    ("the size is not rounded up to the core's 64 (480 stays 480)", "-(-height // 64) * 2", "(height // 32)"),
    ("a latent frame is counted short (frames // 8)", "(frames - 1) // 8 + 1", "frames // 8"),
    ("the ceiling does not clamp the blocks", "blocks = max(0, min(blocks, ceiling_blocks))", "blocks = max(0, blocks)"),
    ("the budget is cut a whole MB short of its blocks", "// 1)) + 1     # whole MB", "// 1))     # whole MB"),
    ("a block added costs what a block dropped saves", "NATIVE_BANK_COST_UP_MB = 444.0", "NATIVE_BANK_COST_UP_MB = 370.0714"),
    ("a block dropped saves what a block added costs", "NATIVE_BANK_SAVING_DOWN_MB = NATIVE_BANK_BLOCK_MB", "NATIVE_BANK_SAVING_DOWN_MB = 444.0"),
    ("no margin is kept below the cap", "NATIVE_BANK_MARGIN_MB = 256.0", "NATIVE_BANK_MARGIN_MB = 0.0"),
    ("the margin is the 64 MB of the first window (481 frames keeps its 28 blocks)", "NATIVE_BANK_MARGIN_MB = 256.0", "NATIVE_BANK_MARGIN_MB = 64.0"),
    ("the 601-frame demand point is read 1.4 GB low", "(31616, 22386.1)", "(31616, 21000.0)"),
    ("the family's curve is not applied", 'NATIVE_BANK_FAMILIES = ("ltx25_distilled",)', "NATIVE_BANK_FAMILIES = ()"),
    ("the ceiling is the flat figure", "NATIVE_BANK_CEILING_MB = 15273 ", "NATIVE_BANK_CEILING_MB = 10500 "),
)


def load_rule_variant(source: str, environ: dict | None = None):
    """config.py's text, executed as a throwaway module (under `environ` when given) - what a mutant is made of. Nothing it does touches the real module."""
    import types
    module = types.ModuleType("config_variant")
    module.__file__ = str(BACKEND / "app" / "config.py")
    saved = {k: os.environ.get(k) for k in (environ or {})}
    os.environ.update(environ or {})
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)          # noqa: S102 - the repository's own config text
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return module


def section_rule() -> None:
    from app import config
    check("the rule is in config.py: native_resident_budget_plan / native_resident_budget_mb, NATIVE_BANK_FAMILIES = ltx25_distilled only",
          callable(getattr(config, "native_resident_budget_plan", None)) and callable(getattr(config, "native_resident_budget_mb", None))
          and tuple(getattr(config, "NATIVE_BANK_FAMILIES", ())) == ("ltx25_distilled",), str(getattr(config, "NATIVE_BANK_FAMILIES", None)))
    check("the flat figure is still 10,500 and the owner's ceiling 15,273 (the rule moves neither; the flat figure is the baseline arm and the fallback)",
          config.NATIVE_RESIDENT_BUDGET_MB == DEFAULT_BUDGET and config.NATIVE_BANK_CEILING_MB == 15273,
          f"flat {config.NATIVE_RESIDENT_BUDGET_MB}, ceiling {config.NATIVE_BANK_CEILING_MB}")
    bad = rule_rows_failures(config)
    check(f"the rule answers all {len(RULE_ROWS)} rows of its table as written (frames, served size, adapters -> blocks and MB) at the {RULE_CAP_MB} MB cap, "
          "never gives a longer clip a bigger bank, falls back to the flat figure for a family it has no curve for and is held under the cap it is given",
          not bad, "; ".join(bad[:3]))
    plan = config.native_resident_budget_plan(FAMILY, frames=601, resolution="832x512", cap_mb=RULE_CAP_MB)
    check("the plan says what it did: rule, family, tokens, reference peak, cap, blocks, budget and why",
          all(k in plan for k in ("rule", "family", "tokens", "reference_peak_mb", "cap_mb", "blocks", "budget_mb", "why")) and plan["tokens"] == 31616
          and plan["cap_mb"] == RULE_CAP_MB, json.dumps(plan)[:300])
    # an explicit environment value is the owner's word: it pins every job, for every family, and 0 still turns the bank off
    source = read(BACKEND / "app" / "config.py")
    for env_value, wanted in (("7777", 7777), ("0", 0)):
        pinned = load_rule_variant(source, {"ZETHUS_NATIVE_RESIDENT_BUDGET_MB": env_value})
        plans = [pinned.native_resident_budget_plan(FAMILY, frames=f, resolution="832x512", cap_mb=RULE_CAP_MB) for f in (17, 481, 601)]
        check(f"ZETHUS_NATIVE_RESIDENT_BUDGET_MB={env_value} pins every job to {wanted} whatever its geometry (the owner's explicit figure always wins)",
              pinned.NATIVE_RESIDENT_BUDGET_PINNED is True and all(p["budget_mb"] == wanted and p["rule"] == "flat" for p in plans), json.dumps([p["budget_mb"] for p in plans]))
    unpinned = load_rule_variant(source, {})
    check("with the variable unset nothing is pinned", unpinned.NATIVE_RESIDENT_BUDGET_PINNED is False)
    # the table has to notice a wrong rule: each mutant is the real text with one decision undone, and each must fail the rows
    survivors, missing = [], []
    for name, old, new in RULE_MUTANTS:
        if source.count(old) != 1:
            missing.append(name)
            continue
        try:
            failures = rule_rows_failures(load_rule_variant(source.replace(old, new)))
        except Exception as exc:                                            # noqa: BLE001 - a mutant that cannot run is caught as much as one that is wrong
            failures = [f"{type(exc).__name__}: {exc}"]
        if not failures:
            survivors.append(name)
    check(f"each of the {len(RULE_MUTANTS)} mutants of the rule (one decision undone in the real text) fails the table", not survivors and not missing,
          ("survived: " + "; ".join(survivors) if survivors else "") + (" | text not found (the mutant is stale): " + "; ".join(missing) if missing else ""))
    # the margin is a choice with a range, and the range is pinned: the four geometries the card measured (z330_win_1345: 17, 241, 481 and 601 frames at 832x512) keep their
    # blocks (41, 36, 27, 23) for every margin from 96 to 327 MB; 64 MB leaves 481 frames on the 28 that read a 548 MB ramp at stage 2, 328 MB takes 241 frames down a block
    measured = (17, 241, 481, 601)

    def blocks_at(margin: float) -> list[int]:
        variant = load_rule_variant(source.replace("NATIVE_BANK_MARGIN_MB = 256.0", f"NATIVE_BANK_MARGIN_MB = {margin}"))
        return [variant.native_resident_budget_plan(FAMILY, frames=f, resolution="832x512", cap_mb=RULE_CAP_MB)["blocks"] for f in measured]

    held = {m: blocks_at(m) for m in (96.0, 128.0, 200.0, 256.0, 327.0)}
    check("the margin keeps the four measured geometries at 41, 36, 27 and 23 blocks anywhere from 96 to 327 MB (the shipped 256 is inside that range)",
          all(blocks == [41, 36, 27, 23] for blocks in held.values()) and 96.0 <= config.NATIVE_BANK_MARGIN_MB <= 327.0, json.dumps(held))
    below, above = blocks_at(64.0), blocks_at(328.0)
    check("the range's edges are where the card put them: 64 MB leaves 481 frames at 28 blocks, 328 MB takes 241 frames to 35",
          below == [41, 36, 28, 23] and above == [41, 35, 27, 23], f"64 MB: {below}; 328 MB: {above}")
    pin_mutant = source.replace('NATIVE_RESIDENT_BUDGET_PINNED = "ZETHUS_NATIVE_RESIDENT_BUDGET_MB" in os.environ', "NATIVE_RESIDENT_BUDGET_PINNED = False")
    if pin_mutant == source:
        check("the pin mutant (an explicit figure ignored) is still made from the real text", False, "the pin line is not where the mutant looks")
    else:
        ignored = load_rule_variant(pin_mutant, {"ZETHUS_NATIVE_RESIDENT_BUDGET_MB": "7777"})
        check("a rule that ignored the explicit figure would be caught (mutant: the pin line made False)",
              ignored.native_resident_budget_plan(FAMILY, frames=601, resolution="832x512", cap_mb=RULE_CAP_MB)["budget_mb"] != 7777)


# ------------------------------------------------------------------------------------------------ D3. the bank follows the desktop (Z-478)
# The plan sizes the bank against the card's fixed cap; the OS gives a job the card less what the desktop holds. W4 (desktop 3,231.8 MB) and A1 (3,834.1 MB) read the same
# core total (19,518.9 MB) and the second spilled further, so the plan takes the desktop's live share at job start and plans against min(cap, 21,300 - desktop). 21,300 is
# Argon's ruling (msg-279): A1d (nine blocks, desktop 3,548 MB, total 19.5 GB, shared at its 93.7 floor) is the one point run quiet, and the rule plans those nine there.
# Rows are LITERALS, 721 frames at 832x512, the card's cap of 20,876 MB: (desktop MB, blocks held, budget MB the core is sent).
DESKTOP_ROWS = (
    (None, 18, 6663),      # no reading: exactly today's plan
    (0, 18, 6663),
    (424, 18, 6663),       # 21,300 - 424 = 20,876: the live cap is still the card's cap, so not one block moves
    (1500, 15, 5553),
    (2000, 13, 4812),
    (2500, 12, 4442),
    (2990, 11, 4072),      # W3's desktop (passed at 18 blocks, core shared peak 389.4 MB)
    (3232, 10, 3702),      # W4's (cancelled at 18 blocks, 645.4 MB)
    (3548, 9, 3332),       # A1d's (nine blocks pinned: guard quiet, core shared 93.7 MB): the one point run quiet
    (3834, 8, 2962),       # A1's (cancelled at 18 blocks, 921.3 MB)
    (4000, 8, 2962),       # the fail-closed figure
    (4500, 7, 2592),
    (50000, 0, 0),         # absurd reading: no bank, not a negative figure
)


def desktop_rows_failures(config_module) -> list[str]:
    bad: list[str] = []
    for desktop, blocks, budget in DESKTOP_ROWS:
        plan = config_module.native_resident_budget_plan(FAMILY, frames=721, resolution="832x512", cap_mb=RULE_CAP_MB, desktop_mb=desktop)
        if (plan.get("blocks"), plan.get("budget_mb")) != (blocks, budget):
            bad.append(f"desktop {desktop}: wanted {blocks} blocks / {budget} MB, the rule says {plan.get('blocks')} / {plan.get('budget_mb')}")
    never_raised = config_module.native_resident_budget_plan(FAMILY, frames=721, resolution="832x512", cap_mb=18000, desktop_mb=0)
    if never_raised.get("cap_mb") != 18000.0 or never_raised.get("blocks") != 10:
        bad.append(f"a desktop of 0 on an 18,000 MB cap must leave the cap at 18,000 (blocks 10): the plan says cap {never_raised.get('cap_mb')}, {never_raised.get('blocks')} blocks")
    counts = [config_module.native_resident_budget_plan(FAMILY, frames=721, resolution="832x512", cap_mb=RULE_CAP_MB, desktop_mb=d)["blocks"] for d in range(0, 6001, 250)]
    if any(later > earlier for earlier, later in zip(counts, counts[1:])):
        bad.append(f"a larger desktop gave a bigger bank somewhere between 0 and 6,000 MB: {counts}")
    return bad


def bridge_passes_desktop(source: str) -> bool:
    # the reading is one read of the desktop at the job's start (the cold-encode settle of Z-546 went with the encode child, handoff 2026-12-20) and
    # the plan is handed what it answered
    return (re.search(r"desktop_mb = _bank_desktop_mb\(family\)", source) is not None
            and re.search(r"native_resident_budget_plan\(\s*family\s*,\s*frames=job\.get\(\"frames\"\)\s*,\s*resolution=job\.get\(\"resolution\"\)\s*,\s*"
                          r"adapters=bool\(job\.get\(\"loras\"\)\)\s*,\s*desktop_mb=desktop_mb\s*\)", source) is not None)


def bank_reader_answer(bridge_source: str, engine_bridge, rocm_pacing, reading):
    """What `_bank_desktop_mb` (taken from `bridge_source`, so a mutant can be run) answers for the demand-curve family when the counter reads `reading`."""
    from app import config
    match = re.search(r"^def _bank_desktop_mb\(family: str\):.*?(?=^\S)", bridge_source, re.S | re.M)
    if match is None:
        return "no function"
    namespace = {"__name__": "app.engine._probe", "__package__": "app.engine", "config": config, "os": os}
    exec(compile(match.group(0), "_bank_desktop_mb", "exec"), namespace)          # noqa: S102 - the function text is this repo's own, possibly edited by a mutant
    real_read, real_pinned = rocm_pacing.desktop_dedicated_mb, config.NATIVE_RESIDENT_BUDGET_PINNED
    try:
        rocm_pacing.desktop_dedicated_mb = lambda: reading
        config.NATIVE_RESIDENT_BUDGET_PINNED = False
        return namespace["_bank_desktop_mb"](FAMILY)
    finally:
        rocm_pacing.desktop_dedicated_mb, config.NATIVE_RESIDENT_BUDGET_PINNED = real_read, real_pinned


def section_desktop() -> None:
    from app import config
    source = read(BACKEND / "app" / "config.py")
    bad = desktop_rows_failures(config)
    check(f"the plan answers all {len(DESKTOP_ROWS)} desktop rows as written (721 frames at 832x512, cap {RULE_CAP_MB}: fewer blocks as the desktop grows, today's 18 up to 424 MB "
          "of desktop), never raises the card's cap and never gives a bigger bank to a bigger desktop", not bad, "; ".join(bad[:3]))
    plan = config.native_resident_budget_plan(FAMILY, frames=721, resolution="832x512", cap_mb=RULE_CAP_MB, desktop_mb=3834)
    check("the plan says what it did: the desktop reading, the card's cap, the cap it planned against, and the sentence naming them",
          plan.get("desktop_mb") == 3834.0 and plan.get("card_cap_mb") == float(RULE_CAP_MB) and plan.get("cap_mb") == 17466.0 and "3834.0" in plan.get("why", ""), json.dumps(plan)[:320])
    same = config.native_resident_budget_plan(FAMILY, frames=721, resolution="832x512", cap_mb=RULE_CAP_MB)
    check("with no reading the plan carries desktop_mb null and the card's cap as its cap (what it was before the reading existed)",
          same.get("desktop_mb") is None and same.get("cap_mb") == float(RULE_CAP_MB) and (same["blocks"], same["budget_mb"]) == (18, 6663), json.dumps(same)[:240])
    flat = config.native_resident_budget_plan("ltx25_uncensored", frames=721, resolution="832x512", cap_mb=RULE_CAP_MB, desktop_mb=3834)
    check("a family with no demand curve keeps the flat figure whatever the desktop holds", flat["rule"] == "flat" and flat["budget_mb"] == config.NATIVE_RESIDENT_BUDGET_MB, json.dumps(flat))
    pinned = load_rule_variant(source, {"ZETHUS_NATIVE_RESIDENT_BUDGET_MB": "7777"})
    check("an explicit ZETHUS_NATIVE_RESIDENT_BUDGET_MB still wins over the desktop's reading",
          pinned.native_resident_budget_plan(FAMILY, frames=721, resolution="832x512", cap_mb=RULE_CAP_MB, desktop_mb=3834)["budget_mb"] == 7777)
    adapters = config.native_resident_budget_plan(FAMILY, frames=17, resolution="832x512", adapters=True, cap_mb=RULE_CAP_MB, desktop_mb=3834)
    check("a job with adapters is still never given more than the flat figure, with a reading as without", adapters["budget_mb"] <= config.NATIVE_RESIDENT_BUDGET_MB, json.dumps(adapters)[:200])
    # the reading itself (rocm_pacing.desktop_dedicated_mb): None for anything that is not a reading, adapter total less this process's and the core's own otherwise
    from app.engine import rocm_pacing
    import subprocess

    class Answer:
        def __init__(self, text: str) -> None:
            self.stdout = text

    real_run, real_core = subprocess.run, rocm_pacing.core_pid
    gib = 1024 ** 3
    try:
        rocm_pacing.core_pid = lambda: None
        subprocess.run = lambda *a, **k: Answer(f"{8 * gib} {int(4.5 * gib)}")
        read_ok = rocm_pacing.desktop_dedicated_mb()
        subprocess.run = lambda *a, **k: Answer(f"0 {gib}")
        read_zero = rocm_pacing.desktop_dedicated_mb()
        subprocess.run = lambda *a, **k: Answer("")
        read_empty = rocm_pacing.desktop_dedicated_mb()

        def boom(*a, **k):
            raise OSError("no powershell")
        subprocess.run = boom
        read_fail = rocm_pacing.desktop_dedicated_mb()
        subprocess.run = lambda *a, **k: Answer(f"{2 * gib} {3 * gib}")
        read_neg = rocm_pacing.desktop_dedicated_mb()
    finally:
        subprocess.run, rocm_pacing.core_pid = real_run, real_core
    check("desktop_dedicated_mb is the adapter total less this process's and the core's own (8 GiB less 4.5 GiB reads 3,584.0), never below 0",
          (read_ok, read_neg) == (3584.0, 0.0) if os.name == "nt" else True, f"{read_ok} {read_neg}")
    check("...and is None, not a number, when the counter answers nothing, answers 0 for the adapter or fails (the plan then falls back to the card's cap)",
          (read_zero, read_empty, read_fail) == (None, None, None) if os.name == "nt" else True, f"{read_zero} {read_empty} {read_fail}")
    bridge = read(BACKEND / "app" / "engine" / "engine_bridge.py")
    check("engine_bridge hands the plan the reading (desktop_mb from _bank_desktop_reading, Z-546) and reads it only for a family with a demand curve, unless the owner pinned a figure",
          bridge_passes_desktop(bridge) and re.search(r"def _bank_desktop_mb\(family[^)]*\):.*?NATIVE_RESIDENT_BUDGET_PINNED or family not in config\.NATIVE_BANK_FAMILIES.*?return None", bridge, re.S) is not None)
    # the bridge's reader fails closed (Argon msg-279): a failed or zero read on Windows is planned as a desktop of NATIVE_BANK_DESKTOP_FAILCLOSED_MB, never as no desktop
    from app.engine import engine_bridge
    check("the fail-closed desktop is a named constant above the 3,834 MB seen (4,000 MB)", config.NATIVE_BANK_DESKTOP_FAILCLOSED_MB == 4000.0)
    for name, reading, wanted in (("a good reading is passed through", 3548.0, 3548.0), ("a failed or zero reading plans as the fail-closed desktop", None, 4000.0)):
        got = bank_reader_answer(bridge, engine_bridge, rocm_pacing, reading)
        check(f"engine_bridge._bank_desktop_mb: {name} (reading {reading} -> {wanted}) on Windows", got == wanted if os.name == "nt" else True, f"{got}")
    fc_plan = config.native_resident_budget_plan(FAMILY, frames=721, resolution="832x512", cap_mb=RULE_CAP_MB, desktop_mb=config.NATIVE_BANK_DESKTOP_FAILCLOSED_MB)
    check("...and a plan made on the fail-closed desktop is never bigger than the plan at A1d's desktop (8 blocks against nine)", fc_plan["blocks"] == 8, json.dumps(fc_plan)[:200])
    real_pinned, real_pacing_read = config.NATIVE_RESIDENT_BUDGET_PINNED, rocm_pacing.desktop_dedicated_mb
    try:
        rocm_pacing.desktop_dedicated_mb = lambda: None
        config.NATIVE_RESIDENT_BUDGET_PINNED = True
        pinned_read = engine_bridge._bank_desktop_mb(FAMILY)
        config.NATIVE_RESIDENT_BUDGET_PINNED = False
        flat_read = engine_bridge._bank_desktop_mb("ltx25_uncensored")
    finally:
        config.NATIVE_RESIDENT_BUDGET_PINNED, rocm_pacing.desktop_dedicated_mb = real_pinned, real_pacing_read
    check("a pinned budget and a family with no demand curve read no desktop at all (None: the rule does not apply to them, so a failed read does not close anything)",
          pinned_read is None and flat_read is None, f"{pinned_read} {flat_read}")
    open_read = bank_reader_answer(bridge.replace("return config.NATIVE_BANK_DESKTOP_FAILCLOSED_MB", "return None"), engine_bridge, rocm_pacing, None)
    check("a bridge that restored the open read (a failed counter plans as no desktop) is caught (mutant: the fail-closed return made None)",
          open_read is None if os.name == "nt" else True, f"{open_read}")
    zero_closed = bank_reader_answer(bridge.replace("if read is None:", "if read is None and False:"), engine_bridge, rocm_pacing, None)
    check("a bridge that let the failed read through unchanged is caught (mutant: the None test disabled)", zero_closed is None if os.name == "nt" else True, f"{zero_closed}")
    # the pins have to notice a wrong rule
    survivors, missing = [], []
    for name, old, new in DESKTOP_MUTANTS:
        if source.count(old) != 1:
            missing.append(name)
            continue
        try:
            failures = desktop_rows_failures(load_rule_variant(source.replace(old, new)))
        except Exception as exc:                                            # noqa: BLE001
            failures = [f"{type(exc).__name__}: {exc}"]
        if not failures:
            survivors.append(name)
    check(f"each of the {len(DESKTOP_MUTANTS)} mutants of the desktop rule turns the desktop rows red", not survivors and not missing,
          ("survived: " + "; ".join(survivors) if survivors else "") + (" | text not found: " + "; ".join(missing) if missing else ""))
    check("a bridge that did not hand the plan the reading is caught (mutant: the call without desktop_mb)",
          not bridge_passes_desktop(bridge.replace(", desktop_mb=desktop_mb)", ")")))


DESKTOP_MUTANTS = (
    ("the desktop is ignored (the plan uses the card's cap)", "cap = native_bank_live_cap_mb(card_cap, desktop_mb)", "cap = card_cap"),
    ("the live cap can raise the card's cap", "return max(0.0, min(cap, NATIVE_BANK_LOCAL_TOTAL_MB - max(0.0, float(desktop_mb))))", "return max(0.0, NATIVE_BANK_LOCAL_TOTAL_MB - max(0.0, float(desktop_mb)))"),
    ("the local total is the retired 22,100 instead of 21,300", "NATIVE_BANK_LOCAL_TOTAL_MB = 21300.0", "NATIVE_BANK_LOCAL_TOTAL_MB = 22100.0"),
    ("the local total is 23,333 instead of 21,300", "NATIVE_BANK_LOCAL_TOTAL_MB = 21300.0", "NATIVE_BANK_LOCAL_TOTAL_MB = 23333.0"),
    ("the desktop is added to the cap instead of taken off", "NATIVE_BANK_LOCAL_TOTAL_MB - max(0.0, float(desktop_mb))", "NATIVE_BANK_LOCAL_TOTAL_MB + max(0.0, float(desktop_mb))"),
)


# ------------------------------------------------------------------------------------------------ E. the Python mock core
def endpoints(base: str) -> tuple[str, str]:
    if os.name == "nt":
        return rf"\\.\pipe\{base}-control", rf"\\.\pipe\{base}-events"
    return f"/tmp/{base}-control.sock", f"/tmp/{base}-events.sock"


def section_mock_core() -> None:
    from app import config
    from app.engine import engine_bridge
    from app.engine.ipc import mock_core, routing

    (ROOT / "Temp").mkdir(exist_ok=True)       # scratch never goes to the system drive (AGENTS.md rule 2); a fresh worktree has no Temp/ yet
    scratch = Path(tempfile.mkdtemp(prefix="resident_budget_", dir=str(ROOT / "Temp")))
    manifest = scratch / "routes.json"
    manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                    "routes": [{"family": FAMILY, "capability_cell": routing.capability_cell(HARDWARE), "qualification": "e2e_verified",
                                                "reason": "resident budget probe fixture"}], "diagnostic_routes": []}), encoding="utf-8")
    os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
    legacy_calls: list = []
    # the Python generator is deleted (handoff 2026-12-20): the bridge has no ``generate`` to call. The name is planted as a tripwire all the
    # same, so every "the legacy generator was never invoked" check below keeps its meaning and a returning call site would trip it.
    check("E the bridge carries no Python generator (engine_bridge.generate is deleted)", not hasattr(engine_bridge, "generate"))
    planted = [name for name in ("generate", "_bank_desktop_mb") if not hasattr(engine_bridge, name)]
    engine_bridge.generate = lambda *a, **k: legacy_calls.append(1) or {"legacy": True}
    original_budget = config.NATIVE_RESIDENT_BUDGET_MB
    original_pinned, original_cap = config.NATIVE_RESIDENT_BUDGET_PINNED, config.VRAM_DEDICATED_CAP_MB
    mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities={f"model.{FAMILY}": "e2e_verified"},
                                    steps=2, step_seconds=0.02)
    mock.start()
    time.sleep(0.2)

    def dispatch(job_id: str, **extra) -> tuple[dict | None, list[dict], list[str]]:
        routing.connected_core_capabilities(refresh=True)
        before = len(mock.received_commands)
        events: list[dict] = []
        result = engine_bridge.dispatch_generate({"job_id": job_id, "model_id": MODEL_ID, "prompt": "p", "resolution": "640x384", "steps": 2, **extra},
                                                 emit=events.append, hardware=HARDWARE)
        sent = [c["cmd"] for c in mock.received_commands[before:]]
        return result, events, sent

    try:
        # the flat checks below are about the wire (what a budget does between the gateway and the core), so the figure is pinned: the rule
        # (Z-330) would otherwise give this family's jobs their own, and the rule has its own checks at the end of this section
        config.NATIVE_RESIDENT_BUDGET_PINNED = True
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

        # Z-330: not pinned, the budget is the rule's, worked out per job from what the job names (frames and the size the core serves)
        config.NATIVE_RESIDENT_BUDGET_PINNED = False
        config.VRAM_DEDICATED_CAP_MB = RULE_CAP_MB
        engine_bridge._bank_desktop_mb = lambda family: None          # Z-478: the live desktop reading is injected, never read from this machine's counters
        for job_id, frames, wanted_blocks, wanted_budget in (("e_rule_short", 17, 41, 15273), ("e_rule_long", 601, 23, 8513)):
            heard_before = len(mock.received_settings)
            result_r, events_r, sent_r = dispatch(job_id, frames=frames, resolution="832x512")
            plan = (result_r or {}).get("bank_plan") or {}
            started_r = next((e for e in events_r if e.get("event") == "job_started"), {})
            check(f"the rule through dispatch_generate, {frames} frames at 832x512: the core hears {wanted_budget} MB, the job takes it and the result carries the plan ({wanted_blocks} blocks)",
                  sent_r == ["settings", "generate"] and mock.received_settings[heard_before:] == [{"resident_budget_mb": wanted_budget}]
                  and started_r.get("settings_applied") == {"resident_budget_mb": wanted_budget} and result_r.get("resident_budget_mb") == wanted_budget
                  and plan.get("budget_mb") == wanted_budget and plan.get("blocks") == wanted_blocks and plan.get("rule") == "geometry",
                  f"{sent_r}; heard {mock.received_settings[heard_before:]}; plan {json.dumps(plan)[:200]}")
        # Z-478: with a desktop reading the bridge hands the plan, the core hears the smaller bank, and the plan on the result names the reading
        for job_id, desktop, wanted_blocks, wanted_budget in (("e_desk_3834", 3834.0, 8, 2962), ("e_desk_2990", 2990.0, 11, 4072), ("e_desk_none", None, 18, 6663)):
            engine_bridge._bank_desktop_mb = lambda family, _d=desktop: _d
            heard_before = len(mock.received_settings)
            result_d, _, sent_d = dispatch(job_id, frames=721, resolution="832x512")
            plan_d = (result_d or {}).get("bank_plan") or {}
            check(f"the desktop's reading reaches the core through dispatch_generate: 721 frames at 832x512 with the desktop at {desktop} MB: the core hears {wanted_budget} MB "
                  f"({wanted_blocks} blocks) and result.bank_plan names the reading",
                  mock.received_settings[heard_before:] == [{"resident_budget_mb": wanted_budget}] and plan_d.get("blocks") == wanted_blocks
                  and plan_d.get("desktop_mb") == desktop, f"{sent_d}; heard {mock.received_settings[heard_before:]}; plan {json.dumps(plan_d)[:200]}")
        engine_bridge._bank_desktop_mb = lambda family: None
        config.NATIVE_RESIDENT_BUDGET_PINNED = True
        pinned_result, _, _ = dispatch("e_pinned", frames=601, resolution="832x512")
        check("a pinned figure keeps its job's budget whatever the geometry (601 frames with the figure pinned: the flat figure, rule 'flat')",
              (pinned_result or {}).get("resident_budget_mb") == DEFAULT_BUDGET and ((pinned_result or {}).get("bank_plan") or {}).get("rule") == "flat",
              json.dumps({k: (pinned_result or {}).get(k) for k in ("resident_budget_mb", "bank_plan")})[:240])
        config.NATIVE_RESIDENT_BUDGET_PINNED = True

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
        config.NATIVE_RESIDENT_BUDGET_PINNED, config.VRAM_DEDICATED_CAP_MB = original_pinned, original_cap
        for name in planted:
            delattr(engine_bridge, name)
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


def core_predates_native_half(core: Path, repo: Path = ROOT) -> tuple[bool | None, str]:
    """True when the binary was built from a tree whose native/core/src does not carry the Z-188 native half, False when it does, None when that
    cannot be told (no readable version line, native sources modified so no commit names the build, or the commit is not in the repository). It
    reads the binary the way core_freshness.py does and asks git whether the source tree it names mentions NATIVE_HALF_FIELD."""
    seen = core_freshness.check(core, repo)
    if not seen.built_from:
        return None, seen.reason
    if seen.sources != "clean":
        return None, f"built from {seen.sources} native sources, so no commit names the build"
    found = subprocess.run(["git", "-C", str(repo), "grep", "-q", "-e", NATIVE_HALF_FIELD, seen.built_from, "--", "native/core/src"],
                           capture_output=True).returncode
    if found == 0:
        return False, f"built from {seen.built_from}, whose native/core/src carries {NATIVE_HALF_FIELD}"
    if found == 1:
        return True, (f"was built from {seen.built_from}, whose native/core/src has no {NATIVE_HALF_FIELD}: "
                      f"it predates the Z-188 native half ({NATIVE_HALF_COMMIT})")
    return None, f"git could not read native/core/src at {seen.built_from} (is that commit in this repository?)"


def native_leg_skip_reason(core: Path | None) -> str | None:
    """Why the native leg does not run on this core, or None when it does. A core that is merely behind the tree (any later native commit) still
    runs: only a core that cannot have the feature under test is a SKIP, and the reason names what to rebuild."""
    if core is None:
        return "no zethus-core binary found (build one, or pass --core PATH / --preset NAME)"
    predates, why = core_predates_native_half(core)
    if predates:
        return f"{core} {why}; rebuild it (powershell -File native\\tools\\build.ps1) or pass --core of a newer one"
    return None


def section_native(core: Path | None) -> dict:
    info: dict = {}
    reason = native_leg_skip_reason(core)
    if reason:
        skip("native core", reason)
        return {"exe": str(core), "skipped": reason} if core is not None else info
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


# ------------------------------------------------------------------------------------------------ H. which cores the native leg runs on
def git_out(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def fake_core(directory: Path, name: str, built_from: str, sources: str = "clean") -> Path:
    """A fake zethus-core: `<exe> version` prints the real version line, which is all core_freshness.py reads (the technique
    probe_core_freshness.py and probe_core_supervisor.py use). Windows runs a .cmd where a real core would be an .exe."""
    line = f"zethus-core 0.1.0 (git {built_from[:12]}, native sources {sources})"
    if os.name == "nt":
        exe = directory / f"{name}.cmd"
        exe.write_bytes(f"@echo off\r\necho {line}\r\n".encode("ascii"))
    else:
        exe = directory / name
        exe.write_text(f"#!/bin/sh\necho '{line}'\n", encoding="ascii")
        exe.chmod(0o755)
    return exe


def lab_repo(lab: Path) -> dict[str, str]:
    """A throwaway repository holding the shapes a core's source tree can have. A: no field. B: A plus the field. C: a sibling of B (it descends from
    A, not from B) that writes the same field again, the way a lane that rebased or cherry-picked the half carries it under another sha.
    D: A plus an unrelated file. Returns the shas by letter and the repository's path."""
    repo = lab / "repo"
    src = repo / "native" / "core" / "src"
    src.mkdir(parents=True)
    env = dict(os.environ, GIT_AUTHOR_NAME="probe", GIT_AUTHOR_EMAIL="probe@example.invalid",
               GIT_COMMITTER_NAME="probe", GIT_COMMITTER_EMAIL="probe@example.invalid")

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args], capture_output=True, text=True, env=env).stdout.strip()

    def commit(message: str) -> str:
        git("add", "-A")
        git("commit", "-q", "-m", message)
        return git("rev-parse", "HEAD")

    git("init", "-q")
    codec = src / "codec.cpp"
    codec.write_text("// settings: memory_profile, attention\n", encoding="utf-8")
    a = commit("A: no field")
    git("checkout", "-q", "-b", "with-field")
    codec.write_text(f"// settings: memory_profile, attention, {NATIVE_HALF_FIELD}\n", encoding="utf-8")
    b = commit("B: the field")
    git("checkout", "-q", a)
    git("checkout", "-q", "-b", "written-again")
    codec.write_text(f"// settings: memory_profile, attention, {NATIVE_HALF_FIELD}\n", encoding="utf-8")
    c = commit("C: the same field, written again")
    git("checkout", "-q", a)
    git("checkout", "-q", "-b", "unrelated")
    (src / "other.cpp").write_text("// nothing to do with settings\n", encoding="utf-8")
    d = commit("D: an unrelated file")
    return {"a": a, "b": b, "c": c, "d": d, "repo": str(repo)}


def section_native_premise() -> None:
    """Which cores the native leg runs on, asked of cores no build can change. The default core goes stale with every native commit (Z-237),
    and a probe that turns red for that reason says nothing about the code: this one read 45 passed, 3 failed on an old core. The cases are fake
    cores (a script that prints the version line) built from a throwaway repository's shapes, and from this repository's history."""
    (ROOT / "Temp").mkdir(exist_ok=True)                           # scratch never goes to the system drive (AGENTS.md rule 2)
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as lab_name:
        lab = Path(lab_name)
        shape = lab_repo(lab)
        repo = Path(shape["repo"])
        if not all(len(shape[k]) == 40 for k in "abcd"):
            skip("native leg's premise", "git could not build the throwaway repository the cases need")
            return
        sibling = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", shape["b"], shape["c"]], capture_output=True).returncode
        check("the fixture holds: the commit with the field is not an ancestor of the sibling that wrote it again", sibling == 1,
              f"git merge-base --is-ancestor exit {sibling}")
        cases = (("a core built from a tree without the field predates the half", "a", True),
                 ("a core built from a tree with the field does not", "b", False),
                 ("a core built from a sibling line that wrote the field again does not either, though the half's commit is not its ancestor", "c", False),
                 ("a core built from an unrelated change on the old tree still predates it", "d", True))
        for label, key, expected in cases:
            core = fake_core(lab, f"core_{key}", shape[key])
            verdict, why = core_predates_native_half(core, repo)
            check(label, verdict is expected, why)
        gone = fake_core(lab, "core_gone", "0123456789abcdef0123456789abcdef01234567")
        verdict, why = core_predates_native_half(gone, repo)
        check("a core built from a commit this repository does not hold gets no verdict", verdict is None, why)
        verdict, why = core_predates_native_half(fake_core(lab, "core_dirty", shape["a"], sources="modified"), repo)
        check("a core built from modified native sources cannot be placed in the history: no verdict", verdict is None, why)

        half = git_out("rev-parse", NATIVE_HALF_COMMIT)
        oldest = (git_out("rev-list", "--max-parents=0", "HEAD").splitlines() or [""])[-1]
        head = git_out("rev-parse", "HEAD")
        if not (half and oldest and head):
            skip("native leg's premise against this repository's history", f"no first commit, HEAD or {NATIVE_HALF_COMMIT} here (a shallow checkout)")
            return
        old, holds, new = fake_core(lab, "old_core", oldest), fake_core(lab, "half_core", half), fake_core(lab, "head_core", head)
        dirty = fake_core(lab, "dirty_core", oldest, sources="modified")
        check("this repository's first commit predates the half", core_predates_native_half(old)[0] is True, core_predates_native_half(old)[1])
        check("the half's own commit and HEAD carry it", core_predates_native_half(holds)[0] is False and core_predates_native_half(new)[0] is False)
        reason = native_leg_skip_reason(old)
        check("the leg skips a core that predates the half, and the reason names the core, the field, the commit and the rebuild",
              bool(reason) and old.name in reason and NATIVE_HALF_FIELD in reason and NATIVE_HALF_COMMIT in reason and "build.ps1" in reason,
              reason or "no reason")
        check("the leg runs on every core that carries the half, however far behind the tree it is (the half's own commit is many commits back)",
              native_leg_skip_reason(holds) is None and native_leg_skip_reason(new) is None)
        check("the leg runs on a core whose lineage cannot be told, and judges what it sees", native_leg_skip_reason(dirty) is None)
        check("with no core at all the reason is find_core's: build one or pass --core",
              "no zethus-core binary found" in (native_leg_skip_reason(None) or ""))
        before = len(results)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):                  # its SKIP line is this test's, not a skip of the run's own native leg
            info = section_native(old)                             # nothing may start on a core that cannot have the field
        mine = results[before:]
        del results[before:]                                       # and it does not count in the run's totals either
        check("section_native applies it: one SKIP and no check on the old core, and the receipt's native_core says why",
              len(mine) == 1 and mine[0]["pass"] is None and info.get("skipped") == mine[0]["detail"] and printed.getvalue().startswith("[SKIP] native core"),
              json.dumps(info)[:160])


# ------------------------------------------------------------------------------------------------ main
def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


# The bank follows the card's free memory (owner msg-55 and msg-57, M1-043): on a Linux host that read the card before the job, a card with LESS free than the
# rule's cap assumed gets a smaller bank (the rule's cap stays the ceiling, so an idle desktop plans exactly as before). The rows are literals at the 16 GB
# card's rule cap of 13,458 MB, the shape of the Linux cells; the function's text is taken from the bridge so a mutant of it can be run.
LIVE_RULE_CAP_MB = 13458
LIVE_ROWS = (
    # (the card's free memory for the engine, blocks held for a 481-frame clip at 832x512, budget MB sent)
    (14848.0, 7, 2592, "a card with more free than the rule assumed plans as the rule does"),
    (13458.0, 7, 2592, "a card with exactly the rule's cap free plans as the rule does"),
    (13000.0, 6, 2222, "a little less free: one block fewer"),
    (12000.0, 3, 1112, "a busier desktop: three blocks"),
    (11008.0, 0, 0, "a much busier desktop: no resident blocks (0 sends the core nothing, the bank is off)"),
    (0.0, 0, 0, "nothing free: no bank"),
)


def live_bank_plan(bridge_source: str, plan: dict, family: str, job: dict, hardware):
    """What `_bank_plan_on_live_card` (taken from `bridge_source`, so a mutant can be run) answers."""
    from app import config
    match = re.search(r"^def _bank_plan_on_live_card\(.*?(?=^\S)", bridge_source, re.S | re.M)
    if match is None:
        raise RuntimeError("engine_bridge has no _bank_plan_on_live_card")
    namespace = {"config": config, "_bank_desktop_mb": lambda family: None}
    exec(compile(match.group(0), "_bank_plan_on_live_card", "exec"), namespace)          # noqa: S102 - the function text is this repo's own, possibly edited by a mutant
    return namespace["_bank_plan_on_live_card"](plan, family, job, hardware)


def live_bank_failures(bridge_source: str) -> list[str]:
    """Every way a copy of the bridge's live-bank rule differs from what the rows say; empty when it is right."""
    from app import config
    bad: list[str] = []
    family, job = FAMILY, {"frames": 481, "resolution": "832x512"}
    rule_cap = config.VRAM_DEDICATED_CAP_MB
    config.VRAM_DEDICATED_CAP_MB = float(LIVE_RULE_CAP_MB)
    try:
        def plan_for():
            return config.native_resident_budget_plan(family, frames=481, resolution="832x512")

        def live(free):
            return {"vram_live": {"free_mb": free}, "vram_budget_mb": free}
        for free, blocks, budget, why in LIVE_ROWS:
            base = plan_for()
            got = live_bank_plan(bridge_source, base, family, job, live(free))
            if (got["blocks"], got["budget_mb"]) != (blocks, budget):
                bad.append(f"{free:,.0f} MB free ({why}): {got['blocks']} blocks and {got['budget_mb']} MB, wanted {blocks} and {budget}")
            if free >= LIVE_RULE_CAP_MB and got is not base:
                bad.append(f"{free:,.0f} MB free is not under the rule's cap: the plan must be the rule's own, untouched")
            if free < LIVE_RULE_CAP_MB and (got.get("cap_mb") != free or "under the rule" not in str(got.get("why"))):
                bad.append(f"{free:,.0f} MB free: the plan names cap {got.get('cap_mb')} and why {got.get('why')!r}")
        base = plan_for()
        for name, hardware in (("no reading (Windows, an unreadable card)", {}), ("a reading that is not live", {"vram_budget_mb": 5000.0}),
                               ("no hardware block at all", None), ("a budget that is not a number", {"vram_live": {"x": 1}, "vram_budget_mb": "x"}),
                               ("a negative budget", {"vram_live": {"x": 1}, "vram_budget_mb": -5.0})):
            if live_bank_plan(bridge_source, base, family, job, hardware) is not base:
                bad.append(f"{name}: the plan must be the rule's own")
        flat = config.native_resident_budget_plan("ltx25_uncensored", frames=481, resolution="832x512")
        if live_bank_plan(bridge_source, flat, "ltx25_uncensored", job, live(5000.0)) is not flat:
            bad.append("a family with no demand curve (a flat figure) must keep its plan on a busy card")
        counts = [live_bank_plan(bridge_source, plan_for(), family, job, live(float(free)))["blocks"] for free in range(0, 15001, 250)]
        if any(b < a for a, b in zip(counts, counts[1:])) or max(counts) != 7:
            bad.append(f"more free memory gave a smaller bank, or the bank rose above the rule's 7 blocks: {counts}")
    finally:
        config.VRAM_DEDICATED_CAP_MB = rule_cap
    return bad


LIVE_BANK_MUTANTS = (
    ("a card with more free than the rule assumed may raise the bank", "if not 0.0 <= budget < rule:", "if not 0.0 <= budget:"),
    ("the bank ignores the card's free memory (the rule's cap is planned again)", "cap_mb=budget, desktop_mb=_bank_desktop_mb(family))", "cap_mb=rule, desktop_mb=_bank_desktop_mb(family))"),
    ("a reading that is not live is believed", "or not hardware.get(\"vram_live\"):", ":"),
    ("the busy card's plan forgets the clip's frames (it plans the ceiling)", "frames=job.get(\"frames\"), resolution=job.get(\"resolution\"), adapters=bool(job.get(\"loras\")), cap_mb=budget",
     "frames=0, resolution=job.get(\"resolution\"), adapters=bool(job.get(\"loras\")), cap_mb=budget"),
    ("a card with nothing free keeps the rule's bank", "if not 0.0 <= budget < rule:", "if not 0.0 < budget < rule:"),
    ("the busy card's plan does not say why", "again[\"why\"] = ", "_ = "),
)


def section_live_bank() -> None:
    bridge = read(BACKEND / "app" / "engine" / "engine_bridge.py")
    bad = live_bank_failures(bridge)
    check("the bank follows the card's free memory: the rows (7 blocks with room, fewer as the desktop takes the card, none at 11,008 MB or less), the plan untouched with no live reading, "
          "a flat family or a card with room, and never a bigger bank for more free memory", not bad, "; ".join(bad)[:400])
    survivors, missing = [], []
    for name, old, new in LIVE_BANK_MUTANTS:
        if bridge.count(old) < 1:
            missing.append(name)
            continue
        try:
            failures = live_bank_failures(bridge.replace(old, new, 1))
        except Exception as exc:                                              # noqa: BLE001
            failures = [f"{type(exc).__name__}: {exc}"]
        if not failures:
            survivors.append(name)
    check(f"each of the {len(LIVE_BANK_MUTANTS)} mutants of the live-bank rule turns its rows red", not survivors and not missing,
          ("survived: " + "; ".join(survivors) if survivors else "") + (" | text not found: " + "; ".join(missing) if missing else ""))
    check("the dispatch plans the bank, then hands that plan to the live-card rule before the connect (the plan the core is sent is the one the rule answered)",
          re.search(r"bank_plan = config\.native_resident_budget_plan\(.*?\n\s*bank_plan = _bank_plan_on_live_card\(bank_plan, family, job, hardware\)[^\n]*\n.*?ZethusCoreClient\.connect\(\)",
                    bridge, re.S) is not None)
    check("a dispatch that skipped the live-card rule is caught (mutant: the call removed)",
          re.search(r"bank_plan = _bank_plan_on_live_card\(bank_plan, family, job, hardware\)", bridge.replace("bank_plan = _bank_plan_on_live_card(bank_plan, family, job, hardware)", "pass")) is None)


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
                          ("D. the gateway's side", section_gateway), ("D2. the bank follows the job's geometry (Z-330)", section_rule),
                          ("D3. the bank follows the desktop (Z-478)", section_desktop),
                          ("D4. the bank follows the card's free memory (M1-043)", section_live_bank),
                          ("E. mock core", section_mock_core),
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
    print("-- H. which cores the native leg runs on")
    try:
        section_native_premise()
    except Exception as exc:                                              # noqa: BLE001
        check("H. which cores the native leg runs on: the section ran to its end", False, f"{type(exc).__name__}: {exc}")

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
