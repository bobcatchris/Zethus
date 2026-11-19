"""IPC 1.4 and the gateway's half of the core's own text encoder (ZETHUS_GEMMA_CORE), on the CPU with no model, no card and no core.

The core can encode a prompt itself (native/core/src/ltx25_gemma.cpp). The gateway then sends the prompt's token ids instead of staging the
worker encoder's hidden states, and this probe holds the contract that makes that safe:

  A. the protocol: the proto, protocol.py, messages.hpp and the golden frames speak one version (1.4); GenerateSpec.text_token_ids is tag 33 in
     the proto, the Python registry and both halves of the C++ codec (tag 32 stays unassigned: probe_ipc_adapters asserts it); the golden
     frame `command_generate_core_text` decodes to the ids it carries and encodes back to its bytes; a 1.3 codec (no tag 33) decodes it and
     keeps every other field (minor-additive);
  B. the spec the client builds: the ids go inline as int32 little endian and nothing else about the text moves; a job with staged states
     carries no ids;
  C. who gets ids: an LTX family, a route that keeps nothing but the text encoder here, and a core that advertised text.gemma4 (a core that did not is
     sent the old staged states: it would refuse the ids by name). Then ZETHUS_GEMMA_CORE decides: 0 is off, 1 is on whatever the core claims, and
     when it says nothing the core's own claim for the stage decides: ids only to a core that claims it at the route table's minimum (e2e_verified), so
     a build that carries the stage with no judged claim (the AMD cell's) keeps the worker's encoder;
  D. the pre-stage: core_text_prestage tokenises (the tokenizer injected here), releases the worker's warm encoder and flushes the card AFTER it
     has the ids, keeps no component (hybrid_components empty, so the receipt's component_routes are the core's own words), stages nothing, and
     refuses a benchmark/strict run as the hybrid pre-stage does;
  E. with the real tokenizer file (skipped without it), the ids the pre-stage hands the core are the engine tokenizer's (probe_gemma_tokens.py
     is the parity proof; this only checks the pre-stage calls it).

Run:  python tools/ops/probe_core_text.py        (stdlib only; the tokenizer legs need `tokenizers` and are skipped without it)
Exit: 0 every check passed, 1 one failed.
"""
from __future__ import annotations

import json
import os
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import engine_bridge as bridge                      # noqa: E402
from app.engine.ipc import messages, native_client, wire            # noqa: E402
from app.engine.ipc import protocol as P                            # noqa: E402

PROTO = ROOT / "backend/app/engine/ipc/proto/zethus_ipc.proto"
GOLDEN = ROOT / "backend/app/engine/ipc/proto/golden_frames.json"
CORE_HPP = ROOT / "native/core/include/zethus/core/ipc/messages.hpp"
CORE_CPP = ROOT / "native/core/src/ipc_messages.cpp"

CHECKS = {"pass": 0, "fail": 0}


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""))


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def ids_bytes(ids) -> bytes:
    return struct.pack(f"<{len(ids)}i", *ids)


def unplain(value):
    """The golden file's JSON view of a decoded message back to what the codec takes: {"hex": ...} is bytes."""
    if isinstance(value, dict):
        if set(value) == {"hex"}:
            return bytes.fromhex(value["hex"])
        return {key: unplain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [unplain(item) for item in value]
    return value


# ------------------------------------------------------------------------------------------------ A. the protocol
def section_protocol() -> None:
    proto = read(PROTO)
    header = re.search(r"version (\d+)\.(\d+)", proto)
    hpp = read(CORE_HPP)
    minor = re.search(r"kProtocolMinor\s*=\s*(\d+)", hpp)
    golden = json.loads(read(GOLDEN))
    versions = {"proto": f"{header.group(1)}.{header.group(2)}" if header else "?", "protocol.py": f"{P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}",
                "messages.hpp": f"1.{minor.group(1)}" if minor else "?", "golden": golden["_meta"]["protocol"]}
    check("the proto, protocol.py, messages.hpp and the golden frames speak one version, 1.4 or later",
          len(set(versions.values())) == 1 and P.PROTOCOL_MINOR >= 4, json.dumps(versions))

    field = re.search(r"PayloadRef\s+text_token_ids\s*=\s*(\d+)\s*;", proto)
    check("the proto gives GenerateSpec.text_token_ids tag 33", bool(field) and int(field.group(1)) == 33, str(field and field.group(0)))
    registry = messages.REGISTRY["GenerateSpec"]
    check("the Python registry has it at tag 33 as a PayloadRef", registry.get(33) == ("text_token_ids", "m:PayloadRef"), str(registry.get(33)))
    check("tag 32 stays unassigned (the adapter list has one carrier, tag 24)", 32 not in registry)
    cpp = read(CORE_CPP)
    check("the C++ encoder writes it at tag 33", "put_message(33, encode_payload_ref(*s.text_token_ids))" in cpp)
    check("the C++ decoder reads it from tag 33", "case 33: return take_message(f, decode_payload_ref, &out.text_token_ids);" in cpp)
    check("messages.hpp declares it as an optional PayloadRef", "std::optional<PayloadRef> text_token_ids;" in hpp)

    vector = golden["command_generate_core_text"]
    payload = bytes.fromhex(vector["payload_hex"])
    decoded = wire.decode_message(messages.REGISTRY, "Command", payload)
    spec = decoded.get("generate", {})
    carried = spec.get("text_token_ids", {}).get("inline_bytes", b"")
    check("the golden core-text frame carries the ids inline", carried == ids_bytes([2, 1000, 258884, 7]), repr(carried))
    check("...and no staged states", "text_hidden_states" not in spec and "negative_text_hidden_states" not in spec)
    check("...and encodes back to its recorded bytes", wire.encode_message(messages.REGISTRY, "Command", unplain(vector["payload_fields"])) == payload)

    older = dict(messages.REGISTRY)
    older["GenerateSpec"] = {tag: spec_ for tag, spec_ in registry.items() if tag != 33}
    seen = wire.decode_message(older, "Command", payload).get("generate", {})
    check("a 1.3 codec (no tag 33) decodes the frame and keeps every other field",
          "text_token_ids" not in seen and seen.get("model_id") == "ltx25_distilled" and seen.get("steps") == 8 and seen.get("width") == 640
          and seen.get("prompt") == "a lighthouse in fog", json.dumps(seen, default=str)[:200])


# ------------------------------------------------------------------------------------------------ B. the spec
def section_spec() -> None:
    ids = [2, 1000, 258884, 7]
    spec = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "ltx25_distilled", "prompt": "p", "text_token_ids": ids})
    check("the client sends the ids inline as int32 little endian", spec.get("text_token_ids") == {"inline_bytes": ids_bytes(ids)}, str(spec.get("text_token_ids")))
    check("...and stages no text states beside them", "text_hidden_states" not in spec and "negative_text_hidden_states" not in spec)
    frame = wire.encode_message(messages.REGISTRY, "GenerateSpec", spec)
    back = wire.decode_message(messages.REGISTRY, "GenerateSpec", frame)
    check("the spec survives the codec", back.get("text_token_ids", {}).get("inline_bytes") == ids_bytes(ids))

    staged = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "ltx25_distilled", "text_hidden_states_path": "S:/staged/text.safetensors"})
    check("a job with staged states carries the file and no ids", staged.get("text_hidden_states") == {"path": "S:/staged/text.safetensors"} and "text_token_ids" not in staged)
    bare = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "ltx25_distilled"})
    check("a job with neither carries neither", "text_token_ids" not in bare and "text_hidden_states" not in bare)


# ------------------------------------------------------------------------------------------------ C. who gets ids
class _Env:
    """ZETHUS_GEMMA_CORE set to a value (or removed) for a block."""

    def __init__(self, value):
        self.value, self.saved = value, os.environ.get("ZETHUS_GEMMA_CORE")

    def __enter__(self):
        if self.value is None:
            os.environ.pop("ZETHUS_GEMMA_CORE", None)
        else:
            os.environ["ZETHUS_GEMMA_CORE"] = self.value

    def __exit__(self, *exc):
        if self.saved is None:
            os.environ.pop("ZETHUS_GEMMA_CORE", None)
        else:
            os.environ["ZETHUS_GEMMA_CORE"] = self.saved


def section_who() -> None:
    text_only = (bridge.HYBRID_TEXT_ENCODER,)
    caps = {"model.ltx25_distilled": "e2e_verified", bridge.CORE_TEXT_CAPABILITY: "build_verified"}   # a core that carries the stage and has no claim for it
    claimed = {"model.ltx25_distilled": "e2e_verified", bridge.CORE_TEXT_CAPABILITY: "e2e_verified"}  # one whose claim for it reaches the minimum
    higher = {"model.ltx25_distilled": "e2e_verified", bridge.CORE_TEXT_CAPABILITY: "production_enabled"}
    with _Env(None):
        check("no word, no claim: the worker's encoder (the stage stays opt-in until it is claimed)", not bridge.core_text_wanted("ltx25_distilled", text_only, caps))
        check("no word, a claim at the minimum: the core's own stage is the default", bridge.core_text_wanted("ltx25_distilled", text_only, claimed))
        check("no word, a claim above the minimum: the default too", bridge.core_text_wanted("ltx25_distilled", text_only, higher))
        check("no word, an unknown state is below the minimum", not bridge.core_text_wanted("ltx25_distilled", text_only, {bridge.CORE_TEXT_CAPABILITY: "verified-ish"}))
        check("no word, a claim one rung short (graph_verified) is not enough", not bridge.core_text_wanted("ltx25_distilled", text_only, {bridge.CORE_TEXT_CAPABILITY: "graph_verified"}))
        check("the default is for the uncensored LTX family too", bridge.core_text_wanted("ltx25_uncensored", text_only, claimed))
        check("a family that is not LTX never gets ids by default", not bridge.core_text_wanted("h3_fl2va", text_only, claimed) and not bridge.core_text_wanted("h3_fasth3_omni", text_only, claimed))
        check("a core that did not advertise the stage is sent the staged states by default", not bridge.core_text_wanted("ltx25_distilled", text_only, {"model.ltx25_distilled": "e2e_verified"}))
        check("core_text_requested is the word 'on' and nothing else", not bridge.core_text_requested() and bridge.core_text_setting() is None)
    for word in ("0", "false", "no", "OFF", " off "):
        with _Env(word):
            check(f"ZETHUS_GEMMA_CORE={word!r} is off, even for a core that claims the stage", not bridge.core_text_wanted("ltx25_distilled", text_only, claimed) and bridge.core_text_setting() == "off")
    for word in ("1", "true", "Yes", "ON"):
        with _Env(word):
            check(f"ZETHUS_GEMMA_CORE={word!r} is on", bridge.core_text_wanted("ltx25_distilled", text_only, caps) and bridge.core_text_requested() and bridge.core_text_setting() == "on")
    with _Env("maybe"):
        check("a word that is neither says nothing: the default decides", bridge.core_text_setting() is None and not bridge.core_text_wanted("ltx25_distilled", text_only, caps)
              and bridge.core_text_wanted("ltx25_distilled", text_only, claimed))
    with _Env("1"):
        check("on: an LTX family, a text-only route, a core that advertised the capability (claimed or not)", bridge.core_text_wanted("ltx25_distilled", text_only, caps)
              and bridge.core_text_wanted("ltx25_distilled", text_only, claimed))
        check("on for the uncensored LTX family too", bridge.core_text_wanted("ltx25_uncensored", text_only, caps))
        check("a core that did not advertise text.gemma4 is sent the staged states", not bridge.core_text_wanted("ltx25_distilled", text_only, {"model.ltx25_distilled": "e2e_verified"}))
        check("an empty capability value is not an advertisement", not bridge.core_text_wanted("ltx25_distilled", text_only, {bridge.CORE_TEXT_CAPABILITY: ""}))
        check("a family that is not LTX never gets ids", not bridge.core_text_wanted("h3_fl2va", text_only, caps) and not bridge.core_text_wanted("wan22", text_only, caps))
        check("a route that keeps more than the text encoder here does not", not bridge.core_text_wanted("ltx25_distilled", ("text_encoder", "video_vae"), caps))
        check("a route that keeps nothing here is not the text-only hybrid route either", not bridge.core_text_wanted("ltx25_distilled", (), caps))
    with _Env(None):
        check("a route that keeps more than the text encoder here does not, by default either", not bridge.core_text_wanted("ltx25_distilled", ("text_encoder", "video_vae"), claimed)
              and not bridge.core_text_wanted("ltx25_distilled", (), claimed))
        # the minimum is the route table's own: a table that asks for more than the core claims keeps the worker's encoder
        from app.engine.ipc import routing
        minimum = routing.load_manifest().get("minimum_qualification", routing.DEFAULT_MINIMUM_QUALIFICATION)
        check("qualification_at_least reads the route table's minimum when none is given", minimum == "e2e_verified" and routing.qualification_at_least("e2e_verified")
              and not routing.qualification_at_least("graph_verified") and not routing.qualification_at_least(None))
        check("qualification_at_least with an explicit minimum", routing.qualification_at_least("graph_verified", "e2e_verified") is False and routing.qualification_at_least("e2e_verified", "e2e_verified") is True
              and routing.qualification_at_least("production_enabled", "e2e_verified") is True and routing.qualification_at_least(None, "build_verified") is False and routing.qualification_at_least("", "build_verified") is False)
        # no capabilities given: the connected core is asked (a cached read); none connected means no ids
        import app.engine.ipc as ipc_package
        real = ipc_package.connected_core_capabilities
        try:
            ipc_package.connected_core_capabilities = lambda *a, **k: None
            check("no core to ask: no ids", not bridge.core_text_wanted("ltx25_distilled", text_only))
            ipc_package.connected_core_capabilities = lambda *a, **k: dict(claimed)
            check("no capabilities given: the connected core is asked and its answer decides (by default, a claimed stage)", bridge.core_text_wanted("ltx25_distilled", text_only))
            ipc_package.connected_core_capabilities = lambda *a, **k: dict(caps)
            check("... and an unclaimed stage is not used by default", not bridge.core_text_wanted("ltx25_distilled", text_only))
        finally:
            ipc_package.connected_core_capabilities = real


# ------------------------------------------------------------------------------------------------ D. the pre-stage
def section_prestage() -> None:
    from app.engine import gemma_tokens

    calls = []
    real_tokens, real_release = gemma_tokens.prompt_token_ids, bridge.release_warm_encoders
    gemma_tokens.prompt_token_ids = lambda encoder, prompt, window=gemma_tokens.WINDOW: (calls.append(("tokenize", str(encoder), prompt)) or [2, 11, 12])
    bridge.release_warm_encoders = lambda *a, **k: (calls.append(("release_warm",)) or 0)
    try:
        events = []
        flushed = []

        def flush(note):
            calls.append(("flush",))
            flushed.append(note)
            return {"policy": "injected"}

        job = {"model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot", "job_id": "job-core-text", "prompt": "a lighthouse in fog"}
        out = bridge.core_text_prestage(job, emit=events.append, flush=flush, encoder_file="S:/ckpts/encoders/gemma4/enc.safetensors")
        check("the pre-stage hands over the ids and nothing staged", out["text_token_ids"] == [2, 11, 12]
              and not any(key in out for key in ("text_hidden_states_path", "negative_text_hidden_states_path")))
        check("it tokenises the job's prompt against the encoder's checkpoint", calls[0] == ("tokenize", "S:/ckpts/encoders/gemma4/enc.safetensors", "a lighthouse in fog"), str(calls))
        check("it releases the worker's warm encoder and flushes the card after the ids are made",
              [c[0] for c in calls] == ["tokenize", "release_warm", "flush"], str(calls))
        check("it keeps no component here, so the receipt names the core's own routes", out["hybrid_components"] == [])
        check("the flush facts and the breakdown ride the result", out["flush"] == {"policy": "injected"}
              and {"tokenize_ms", "flush_ms"} <= set(out["prestage_breakdown"]["phases_ms"]), str(out.get("prestage_breakdown")))
        check("the receipt's staging block names the text stage and the token count", out["staging"]["text_stage"] == "core_gemma4" and out["staging"]["tokens"] == 3
              and out["staging"]["family"] == "ltx25_distilled", str(out["staging"]))
        check("it announces itself through the job's model_load events", any(e.get("event") == "model_load" and "core text" in str(e.get("phase")) for e in events), str(events)[:200])

        # the digest the receipts name the prompt by: pinned here and in the C++ tests (ltx25_pipeline_test) to the same bytes' SHA-256
        check("text_token_ids_digest is the SHA-256 of the ids as int32 little endian (the figure the core and the direct drive give)",
              bridge.text_token_ids_digest([2, 1000, 258884, 7]) == "1556bf4235e5dc358918e343bbe42758579fce260cb310f6bddf2874d60e3f01"
              and bridge.text_token_ids_digest([2]) == "26b25d457597a7b0463f9620f666dd10aa2c4373a505967c7c8d70922a2d6ece")
        check("...and the receipt's staging block carries it", out["staging"]["token_ids_sha256"] == bridge.text_token_ids_digest([2, 11, 12]), str(out["staging"]))

        # a camera move chosen in the Studio is conditioning that the worker's encoder reads out of the prompt: the ids are made from the same words
        encoder_path = "S:/ckpts/encoders/gemma4/enc.safetensors"
        calls.clear()
        moving = bridge.core_text_prestage({**job, "camera_motion": "roll_cw"}, emit=None, flush=flush, encoder_file=encoder_path)
        check("a camera move is appended to the prompt the ids are made from, as the worker's encoder appends it",
              calls[0] == ("tokenize", encoder_path, "a lighthouse in fog, camera rolls clockwise"), str(calls))
        check("...and the receipt's staging block names the move and the words that were encoded",
              moving["staging"]["camera_motion"] == "roll_cw" and moving["staging"]["encoded_prompt"] == "a lighthouse in fog, camera rolls clockwise"
              and moving["staging"]["prompt"] == "a lighthouse in fog", str(moving["staging"]))
        for motion in ("static", "", None, "no_such_move"):
            calls.clear()
            bridge.core_text_prestage({**job, "camera_motion": motion}, emit=None, flush=flush, encoder_file=encoder_path)
            check(f"camera_motion {motion!r} leaves the prompt as the user wrote it (no move to make)", calls[0][2] == "a lighthouse in fog", str(calls))
        calls.clear()
        again = bridge.core_text_prestage({**job, "prompt": "a lighthouse in fog, camera rolls clockwise", "camera_motion": "roll_cw"}, emit=None, flush=flush, encoder_file=encoder_path)
        check("a prompt that already ends with the move's words is not given it twice (a Regenerate)",
              calls[0][2] == "a lighthouse in fog, camera rolls clockwise" and again["staging"]["encoded_prompt"] == "a lighthouse in fog, camera rolls clockwise", str(calls))

        refused = False
        try:
            bridge.core_text_prestage({**job, "benchmark": True}, emit=None, flush=flush, encoder_file="x")
        except bridge.HybridStagingRefused:
            refused = True
        check("a benchmark/strict run is refused, as the hybrid pre-stage refuses it", refused)
        unknown = ""
        try:
            bridge.core_text_prestage({"model_id": "no-such-model", "prompt": "p"}, emit=None, flush=flush)
        except bridge.HybridStagingRefused as exc:
            unknown = str(exc)
        check("a model with no known text encoder is refused by name, not with a KeyError", "no text encoder is known" in unknown, unknown)

        # the dispatch's reading of the result: no components -> the core's own routes and an honest execution mode
        routes = bridge.hybrid_component_routes({"component_routes": {"text_encoder": "native", "transformer": "native"}}, out["hybrid_components"])
        check("hybrid_component_routes leaves the core's words alone when no component stayed here", routes == {"text_encoder": "native", "transformer": "native"}, str(routes))
        staged_routes = bridge.hybrid_component_routes({"component_routes": {"transformer": "native"}}, [bridge.HYBRID_TEXT_ENCODER])
        check("...and marks the text encoder python_compatibility when the worker ran it", staged_routes.get("text_encoder") == "python_compatibility", str(staged_routes))
    finally:
        gemma_tokens.prompt_token_ids, bridge.release_warm_encoders = real_tokens, real_release


# ------------------------------------------------------------------------------------------------ E. the real tokenizer
def section_real_tokenizer() -> None:
    root = os.environ.get("ZETHUS_CKPTS_DIR", "").strip() or str(Path.home() / "zethus-ckpts")
    directory = Path(root) / "encoders" / "gemma4-12b-ltx-v1"
    try:
        import tokenizers                                              # noqa: F401, PLC0415
    except ImportError:
        print("[SKIP] the real tokenizer legs: the `tokenizers` package is not installed in this interpreter")
        return
    if not (directory / "tokenizer.json").is_file():
        print(f"[SKIP] the real tokenizer legs: {directory / 'tokenizer.json'} is not on this machine")
        return
    from app.engine import gemma_tokens

    out = bridge.core_text_prestage({"model_id": "ltx25_distilled", "job_id": "job-real", "prompt": "  a red fox runs through the snow  "}, emit=None,
                                    flush=lambda note: {"policy": "injected"}, encoder_file=directory / "gemma4-12b-ltx-v1_int8_convrot.safetensors")
    expected = gemma_tokens.prompt_token_ids(directory / "gemma4-12b-ltx-v1_int8_convrot.safetensors", "a red fox runs through the snow")
    check("with the real tokenizer the pre-stage's ids are <bos> and the stripped prompt's tokens", out["text_token_ids"] == expected and expected[0] == 2 and len(expected) > 5,
          str(out["text_token_ids"]))


def main() -> int:
    for section in (section_protocol, section_spec, section_who, section_prestage, section_real_tokenizer):
        print(f"-- {section.__name__.removeprefix('section_')}")
        section()
    print(f"{CHECKS['pass']} passed, {CHECKS['fail']} failed")
    return 1 if CHECKS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
