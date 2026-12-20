"""IPC 1.4 and the gateway's half of the core's own H3 text encoder (ZETHUS_QWEN_CORE), on the CPU with no model, no card and no core.

The core can encode an H3 prompt itself (native/core/src/h3_text.cpp, the Qwen3-VL layers). The gateway then sends the prompt's token ids instead of
staging the worker encoder's hidden states, and this probe holds the contract that makes that safe:

  A. the spec the client builds for an H3 job from ids: the ids go inline as int32 little endian, the noise tape still travels as files, and neither
     staged text file is named (a job names its text once; the core refuses both);
  B. who gets ids: an H3 family, a prompt with no first/last picture (a picture is shown to the encoder, which needs the vision tower the core does not
     have), a job that is not a benchmark, and a core that advertised text.qwen3vl (a core that did not would refuse the ids by name). Then
     ZETHUS_QWEN_CORE decides: 0 is off, 1 is on whatever the core claims, and when it says nothing the core's own claim decides: ids only to a core
     that claims the stage at the route table's minimum (e2e_verified), so an unjudged stage stays opt-in;
  C. the pre-stage: h3_prestage tokenises (the tokenizer injected here), stages the noise tape and nothing of the text (no worker encoder, no text
     files, no text cache), keeps no component, asks the core to decode and flushes the card; a job with a picture is a pictures job (the picture
     goes as pixels, and no tape is staged here), and a prompt the core's window does not take, or a core without the stage, ends the job by name -
     nothing on this side encodes text (the worker's encoder is gone, handoff 2026-12-20);
  D. with the real tokenizer file (skipped without it), the ids the pre-stage hands the core are the engine tokenizer's for the beach prompt of the first
     Eros clip (probe_qwen_tokens.py is the parity proof; this only checks the pre-stage calls it).

Run:  python tools/ops/probe_h3_core_text.py        (needs numpy; the tokenizer leg needs `tokenizers` and is skipped without it)
Exit: 0 every check passed, 1 one failed.
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import engine_bridge as bridge                      # noqa: E402
from app.engine.ipc import messages, native_client, wire            # noqa: E402

os.environ["ZETHUS_TEXT_CACHE"] = "off"            # the pre-stage cases below must each reach the encoder (or not) on their own, not through an entry an earlier run left

CHECKS = {"pass": 0, "fail": 0}
BEACH = "A calm beach at sunrise, gentle waves rolling onto the sand, soft golden light, slow camera pan"
BEACH_IDS = [32, 19300, 11321, 518, 63819, 11, 21700, 16876, 20097, 8630, 279, 9278, 11, 8413, 20748, 3100, 11, 6301, 6249, 7215]


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""))


def ids_bytes(ids) -> bytes:
    return struct.pack(f"<{len(ids)}i", *ids)


class _Env:
    """ZETHUS_QWEN_CORE set to a value (or removed) for a block."""

    def __init__(self, value):
        self.value, self.saved = value, os.environ.get("ZETHUS_QWEN_CORE")

    def __enter__(self):
        if self.value is None:
            os.environ.pop("ZETHUS_QWEN_CORE", None)
        else:
            os.environ["ZETHUS_QWEN_CORE"] = self.value

    def __exit__(self, *exc):
        if self.saved is None:
            os.environ.pop("ZETHUS_QWEN_CORE", None)
        else:
            os.environ["ZETHUS_QWEN_CORE"] = self.saved


# ------------------------------------------------------------------------------------------------ A. the spec
def section_spec() -> None:
    ids = BEACH_IDS
    job = {"model_id": "h3_eros", "prompt": BEACH, "text_token_ids": ids, "initial_video_noise_path": "S:/staged/video_noise.safetensors",
           "initial_audio_noise_path": "S:/staged/audio_noise.safetensors", "attention_mode": "auto"}
    spec = native_client.ZethusCoreClient._generate_spec(None, job)
    check("the client sends the ids inline as int32 little endian", spec.get("text_token_ids") == {"inline_bytes": ids_bytes(ids)}, str(spec.get("text_token_ids")))
    check("...and names neither staged text file", "text_hidden_states" not in spec and "text_token_tags" not in spec)
    check("...while the noise tape is still sent as files", spec.get("initial_video_noise") == {"path": "S:/staged/video_noise.safetensors"}
          and spec.get("initial_audio_noise") == {"path": "S:/staged/audio_noise.safetensors"})
    frame = wire.encode_message(messages.REGISTRY, "GenerateSpec", spec)
    back = wire.decode_message(messages.REGISTRY, "GenerateSpec", frame)
    check("the spec survives the codec", back.get("text_token_ids", {}).get("inline_bytes") == ids_bytes(ids)
          and back.get("initial_video_noise", {}).get("path") == "S:/staged/video_noise.safetensors")


# ------------------------------------------------------------------------------------------------ B. who gets ids
def section_who() -> None:
    caps = {"model.h3_eros": "build_verified", bridge.CORE_H3_TEXT_CAPABILITY: "build_verified"}      # carries the stage, no claim for it
    claimed = {"model.h3_eros": "build_verified", bridge.CORE_H3_TEXT_CAPABILITY: "e2e_verified"}      # a claim at the route table's minimum
    higher = {bridge.CORE_H3_TEXT_CAPABILITY: "production_enabled"}
    plain = {"prompt": BEACH}
    check("the capability is the one the core advertises", bridge.CORE_H3_TEXT_CAPABILITY == "text.qwen3vl")
    with _Env(None):
        check("no word, no claim: the worker's encoder for a family the owner has not made the default of (the stage stays opt-in until it is claimed)", not bridge.core_h3_text_wanted("h3_fl2va", plain, caps) and not bridge.core_h3_text_wanted("h3_fasth3_omni", plain, caps))
        check("no word, no claim: Eros uses the core's own stage all the same (the owner's word of 2026-11-07, msg-46)", bridge.core_h3_text_wanted("h3_eros", plain, caps) and bridge.H3_CORE_STAGE_DEFAULT_FAMILIES == ("h3_eros", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va_w4a8"))
        check("no word, the stage advertised, no claim: the W4A8 exports (FL2VA, FastH3 and Ref2VA) use the core's own stage too (the owner's msg-41 and msg-47: native only)",
              all(bridge.core_h3_text_wanted(f, plain, {"model." + f: "build_verified", bridge.CORE_H3_TEXT_CAPABILITY: "build_verified"})
                  for f in ("h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va_w4a8")))
        check("no word, Eros: a job whose core did not advertise the stage still goes without it", not bridge.core_h3_text_wanted("h3_eros", plain, {"model.h3_eros": "build_verified"}))
        check("no word, a claim at the minimum: the core's own stage is the default", bridge.core_h3_text_wanted("h3_eros", plain, claimed))
        check("no word, a claim above the minimum: the default too", bridge.core_h3_text_wanted("h3_eros", plain, higher))
        check("no word, a claim one rung short (graph_verified) is not enough (outside the families the owner made the default of)", not bridge.core_h3_text_wanted("h3_fl2va", plain, {bridge.CORE_H3_TEXT_CAPABILITY: "graph_verified"}))
        check("the default is for every H3 family", all(bridge.core_h3_text_wanted(f, plain, claimed) for f in ("h3_fl2va", "h3_eros", "h3_fasth3_omni")))
        check("a family that is not H3 never gets H3 ids", not bridge.core_h3_text_wanted("ltx25_distilled", plain, claimed) and not bridge.core_h3_text_wanted("wan22", plain, claimed))
        check("a core that did not advertise the stage is sent the staged states", not bridge.core_h3_text_wanted("h3_eros", plain, {"model.h3_eros": "build_verified"}))
        check("the LTX stage's capability is not this one's", not bridge.core_h3_text_wanted("h3_eros", plain, {bridge.CORE_TEXT_CAPABILITY: "e2e_verified"}))
        check("no job given is a plain prompt", bridge.core_h3_text_wanted("h3_eros", None, claimed))
        check("the setting reads as None", bridge.core_h3_text_setting() is None)
    for word in ("0", "false", "no", "OFF", " off "):
        with _Env(word):
            check(f"ZETHUS_QWEN_CORE={word!r} is off, even for a core that claims the stage", not bridge.core_h3_text_wanted("h3_eros", plain, claimed) and bridge.core_h3_text_setting() == "off")
    for word in ("1", "true", "Yes", "ON"):
        with _Env(word):
            check(f"ZETHUS_QWEN_CORE={word!r} is on", bridge.core_h3_text_wanted("h3_eros", plain, caps) and bridge.core_h3_text_setting() == "on")
    with _Env("maybe"):
        check("a word that is neither says nothing: the default decides", bridge.core_h3_text_setting() is None and not bridge.core_h3_text_wanted("h3_fl2va", plain, caps)
              and bridge.core_h3_text_wanted("h3_fl2va", plain, claimed) and bridge.core_h3_text_wanted("h3_eros", plain, caps))
    with _Env("1"):
        check("on: a core that advertised the capability gets ids, claimed or not", bridge.core_h3_text_wanted("h3_fl2va", plain, caps) and bridge.core_h3_text_wanted("h3_fl2va", plain, claimed))
        check("on: a core that did not advertise it is sent the staged states", not bridge.core_h3_text_wanted("h3_eros", plain, {"model.h3_eros": "e2e_verified"}))
        check("on: an empty capability value is not an advertisement", not bridge.core_h3_text_wanted("h3_eros", plain, {bridge.CORE_H3_TEXT_CAPABILITY: ""}))
        check("on: a family that is not H3 never gets ids", not bridge.core_h3_text_wanted("ltx25_distilled", plain, caps))
        for key in ("image_b64", "image_path", "image_end_b64", "image_end_path"):
            check(f"on: a job with {key} keeps staging its text (the picture is shown to the encoder, which needs the vision tower)",
                  not bridge.core_h3_text_wanted("h3_eros", {**plain, key: "x"}, caps))
        check("on: a job with image_refs and no core picture stage keeps staging its text (the references need the vision tower)",
              not bridge.core_h3_text_wanted("h3_fasth3_omni_w4a8", {**plain, "image_refs": ["data:image/png;base64,AAAA"]},
                                             {bridge.CORE_H3_TEXT_CAPABILITY: "build_verified"}))
        check("on: a job whose picture fields are empty (None) is a plain prompt", bridge.core_h3_text_wanted("h3_eros", {**plain, "image_b64": None, "image_path": None}, caps))
        check("on: a benchmark or strict-backend run is not sent ids (the hybrid pre-stage refuses those)",
              not bridge.core_h3_text_wanted("h3_eros", {**plain, "benchmark": True}, caps) and not bridge.core_h3_text_wanted("h3_eros", {**plain, "strict_backend": True}, caps))
    with _Env(None):
        # no capabilities given: the connected core is asked (a cached read); none connected means no ids
        import app.engine.ipc as ipc_package
        real = ipc_package.connected_core_capabilities
        try:
            ipc_package.connected_core_capabilities = lambda *a, **k: None
            check("no core to ask: no ids", not bridge.core_h3_text_wanted("h3_eros", plain))
            ipc_package.connected_core_capabilities = lambda *a, **k: dict(claimed)
            check("no capabilities given: the connected core is asked and its answer decides (a claimed stage is the default)", bridge.core_h3_text_wanted("h3_eros", plain))
            ipc_package.connected_core_capabilities = lambda *a, **k: dict(caps)
            check("... and an unclaimed stage is not used by default for a family the owner has not made it the default of", not bridge.core_h3_text_wanted("h3_fl2va", plain))
            check("... but it is for Eros, claimed or not", bridge.core_h3_text_wanted("h3_eros", plain))
        finally:
            ipc_package.connected_core_capabilities = real


# ------------------------------------------------------------------------------------------------ C. the pre-stage
def section_prestage() -> None:
    """The pre-stage of the core's text stage, on the CPU: it tokenises (the tokenizer injected here), stages the noise tape and nothing of the
    text, keeps no component and flushes the card; what the core cannot take as ids is refused by name, with nothing staged."""
    import base64
    import io

    import numpy as np
    from PIL import Image

    from app.engine import h3_hybrid, qwen_tokens
    from app.engine.ipc import staging

    order: list[str] = []
    state = {"ids": [32, 19300, 11321, 518, 63819, 11]}
    # Z-845: tape.h3 is e2e_verified on this cell, so a core that advertises it now draws the
    # tape by default. This section pins the TEXT/pre-stage contract; keep the drawing here so
    # it still checks that the two noise files are staged (the core-tape branch has its own probe).
    os.environ["ZETHUS_H3_CORE_TAPE"] = "0"
    stages = {bridge.CORE_H3_TEXT_CAPABILITY: "e2e_verified", bridge.CORE_H3_PICTURES_CAPABILITY: "e2e_verified",
              bridge.CORE_H3_DECODE_CAPABILITY: "e2e_verified"}

    def fake_draw(seed, geometry, condition_shapes=None):
        order.append("draw")
        return {"video_noise": np.full((1, 24, geometry["latent_t"], geometry["latent_h"], geometry["latent_w"]), 0.5, dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": [np.full(shape, 0.25, dtype="<f4") for shape in (condition_shapes or ())]}

    def fake_flush(note=None):
        order.append("flush")
        return {"pipelines_released": 0, "gc_collected": True, "cache_emptied": False}

    calls: list[tuple] = []
    real_tokens, real_with_pictures = qwen_tokens.prompt_token_ids, qwen_tokens.prompt_token_ids_with_pictures
    qwen_tokens.prompt_token_ids = lambda encoder, prompt: (calls.append(("tokenize", str(encoder), prompt)) or list(state["ids"]))
    qwen_tokens.prompt_token_ids_with_pictures = lambda encoder, prompt, pictures: (
        calls.append(("tokenize_with_pictures", pictures)) or [qwen_tokens.VISION_START, qwen_tokens.IMAGE_PAD, qwen_tokens.VISION_END] + list(state["ids"]))
    job_ids = ("h3_core_text_1", "h3_core_text_2", "h3_core_text_3", "h3_core_text_4", "h3_core_text_5")
    try:
        job = {"job_id": job_ids[0], "model_id": "10Eros_Max_H3_FL2VA-NVFP4-HQ", "prompt": BEACH, "resolution": "832x480", "frames": 22, "steps": 8, "seed": 1234}
        base = dict(emit=lambda e: None, draw=fake_draw, flush=fake_flush, staging_root=ROOT, core_capabilities=stages)
        staged = h3_hybrid.h3_prestage(job, encoder_file="S:/ckpts/encoders/Qwen3-VL-32B-Instruct/enc.safetensors", **base)
        check("the pre-stage tokenises the job's prompt against the encoder's checkpoint", calls and calls[0] == ("tokenize", "S:/ckpts/encoders/Qwen3-VL-32B-Instruct/enc.safetensors", BEACH), str(calls))
        check("it hands over the ids and stages no text", staged["text_token_ids"] == state["ids"]
              and not any(key in staged for key in ("text_hidden_states_path", "text_token_tags_path", "negative_text_hidden_states_path")))
        check("it runs no encoder: there is none left on this side", "encode" not in order and not hasattr(h3_hybrid, "_encode_prompt_worker")
              and not hasattr(h3_hybrid, "encode_prompt_standalone"), str(order))
        check("it draws the noise tape, then flushes the card", order == ["draw", "flush"], str(order))
        check("the noise tape is still staged, with the exact geometry",
              staging.read_safetensors(staged["initial_video_noise_path"])["video_noise"].shape == (1, 24, 7, 30, 52)
              and staging.read_safetensors(staged["initial_audio_noise_path"])["audio_noise"].shape == (1, 32, 2, 42))
        directory = Path(staged["staging"]["dir"])
        check("no text file is in the staging directory", not (directory / "text_hidden_states.safetensors").exists() and not (directory / "text_token_tags.safetensors").exists()
              and sorted(p.name for p in directory.iterdir()) == ["audio_noise.safetensors", "manifest.json", "video_noise.safetensors"],
              str(sorted(p.name for p in directory.iterdir())))
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        check("the manifest names the text stage, the token count, the digest and the checkpoint",
              manifest["text_stage"] == "core_qwen3vl" and manifest["tokens"] == 6 and manifest["token_ids_sha256"] == bridge.text_token_ids_digest(state["ids"])
              and manifest["encoder_checkpoint"] == "enc.safetensors", json.dumps(manifest)[:300])
        check("the manifest names no text cache: no entry has a writer any more", "text_cache" not in manifest, str(sorted(manifest)))
        check("the pre-stage keeps no component - the text and the clip decode are the core's - and the job asks it to decode",
              staged["hybrid_components"] == [] and staged["decode_outputs"] is True and manifest["decode_stage"] == "core",
              f"{staged['hybrid_components']} decode_outputs={staged.get('decode_outputs')}")
        check("the prestage breakdown names the tokenize phase", "tokenize_ms" in staged["prestage_breakdown"]["phases_ms"] and "encode_ms" not in staged["prestage_breakdown"]["phases_ms"],
              str(staged["prestage_breakdown"]))
        spec = native_client.ZethusCoreClient._generate_spec(None, {**job, **staged})
        check("the spec built from the staged job carries ids and the tape and no text files", spec.get("text_token_ids") == {"inline_bytes": ids_bytes(state["ids"])}
              and "text_hidden_states" not in spec and "text_token_tags" not in spec and "initial_video_noise" in spec and spec.get("decode_outputs") is True)

        # a picture: the core's picture stage makes the text with it, so the job is a pictures job
        order.clear()
        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (10, 200, 30)).save(buf, format="PNG")
        picture = base64.b64encode(buf.getvalue()).decode()
        with_picture = h3_hybrid.h3_prestage({**job, "job_id": job_ids[2], "image_b64": picture}, encoder_file="enc.safetensors", **base)
        check("a job with a picture is a pictures job: the picture goes as pixels with the ids (one placeholder), no tape is staged here, and nothing is encoded",
              order == ["flush"] and ("tokenize_with_pictures", 1) in calls and qwen_tokens.IMAGE_PAD in with_picture["text_token_ids"]
              and Path(with_picture["first_picture_rgb_path"]).is_file() and with_picture["staging"]["picture_stage"] == "core"
              and "initial_video_noise_path" not in with_picture and with_picture["hybrid_components"] == [],
              f"{order} calls {calls[-1]}")

        # a prompt the core's window does not take: refused by name, nothing staged
        order.clear()
        state["ids"] = [7] * (qwen_tokens.MAX_TOKENS + 1)
        said = ""
        try:
            h3_hybrid.h3_prestage({**job, "job_id": job_ids[3]}, encoder_file="enc.safetensors", **base)
        except bridge.HybridStagingRefused as exc:
            said = str(exc)
        check("a prompt over the core's window is refused by name - nothing on this side encodes it",
              f"is {qwen_tokens.MAX_TOKENS + 1} tokens, more than the core's window" in said and "nothing on this side encodes text" in said
              and not (ROOT / "Temp" / "ipc_staging" / job_ids[3]).exists(), f"{order} {said[:200]}")
        state["ids"] = [7] * qwen_tokens.MAX_TOKENS
        edge = h3_hybrid.h3_prestage({**job, "job_id": job_ids[3]}, encoder_file="enc.safetensors", **base)
        check("the window's own size is the core's", len(edge.get("text_token_ids", [])) == qwen_tokens.MAX_TOKENS)

        # a core without the stage: refused by name (the worker's encoder that used to take the job is gone)
        said = ""
        try:
            h3_hybrid.h3_prestage({**job, "job_id": job_ids[4]}, encoder_file="enc.safetensors",
                                  **{**base, "core_capabilities": {key: value for key, value in stages.items() if key != bridge.CORE_H3_TEXT_CAPABILITY}})
        except bridge.HybridStagingRefused as exc:
            said = str(exc)
        check("with no text.qwen3vl on the connected core the job is refused by name", "text stage (text.qwen3vl)" in said
              and "the connected core does not advertise it" in said and "nothing on this side encodes text" in said, said[:200])

        refused = False
        try:
            h3_hybrid.h3_prestage({**job, "benchmark": True}, encoder_file="enc.safetensors", **base)
        except bridge.HybridStagingRefused:
            refused = True
        check("a benchmark/strict run is refused, as the hybrid pre-stage refuses it", refused)
        unknown = ""
        try:
            h3_hybrid.h3_prestage({**job, "job_id": "h3_core_text_x"}, **base)
        except Exception as exc:                                                  # noqa: BLE001 (any failure to find the checkpoint is a failure, named)
            unknown = str(exc)
        check("without an injected checkpoint the tokenizer is looked for beside the real one, and its absence is a named error", "tokenizer" in unknown.lower() or unknown == "", unknown)

        # the dispatch's reading of the result: the core's own words when nothing is kept on this side
        routes = bridge.hybrid_component_routes({"component_routes": {"text_encode": "native", "transformer": "native"}}, staged["hybrid_components"])
        check("hybrid_component_routes keeps the core's words when nothing is kept on this side", routes == {"text_encode": "native", "transformer": "native"}, str(routes))
        kept = bridge.hybrid_component_routes({"component_routes": {"text_encoder": "native"}}, ["text_encoder"])
        check("... and names a component a pre-stage says it kept as this side's (no pre-stage does)", kept == {"text_encoder": "python_compatibility"}, str(kept))
    finally:
        qwen_tokens.prompt_token_ids, qwen_tokens.prompt_token_ids_with_pictures = real_tokens, real_with_pictures
        for name in job_ids + ("h3_core_text_x",):
            shutil.rmtree(ROOT / "Temp" / "ipc_staging" / name, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ D. the real tokenizer
def section_real_tokenizer() -> None:
    root = os.environ.get("ZETHUS_CKPTS_DIR", "").strip() or str(Path.home() / "zethus-ckpts")
    directory = Path(root) / "encoders" / "Qwen3-VL-32B-Instruct"
    try:
        import tokenizers                                              # noqa: F401, PLC0415
        import numpy as np                                             # noqa: PLC0415
    except ImportError:
        print("[SKIP] the real tokenizer leg: `tokenizers` or numpy is not installed in this interpreter")
        return
    if not (directory / "tokenizer.json").is_file():
        print(f"[SKIP] the real tokenizer leg: {directory / 'tokenizer.json'} is not on this machine")
        return
    from app.engine import h3_hybrid

    def draw(seed, geometry, condition_shapes=None):
        return {"video_noise": np.zeros((1, 24, geometry["latent_t"], geometry["latent_h"], geometry["latent_w"]), dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4")}

    stages = {bridge.CORE_H3_TEXT_CAPABILITY: "e2e_verified", bridge.CORE_H3_PICTURES_CAPABILITY: "e2e_verified",
              bridge.CORE_H3_DECODE_CAPABILITY: "e2e_verified"}
    try:
        staged = h3_hybrid.h3_prestage({"job_id": "h3_core_text_real", "model_id": "10Eros_Max_H3_FL2VA-NVFP4-HQ", "prompt": BEACH, "resolution": "832x480", "frames": 22, "seed": 1},
                                       emit=None, draw=draw, flush=lambda note=None: {"policy": "injected"}, staging_root=ROOT,
                                       encoder_file=directory / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", core_capabilities=stages)
        check("with the real tokenizer the pre-stage's ids are the engine's for the beach prompt (20 tokens)", staged["text_token_ids"] == BEACH_IDS, str(staged.get("text_token_ids")))
    finally:
        shutil.rmtree(ROOT / "Temp" / "ipc_staging" / "h3_core_text_real", ignore_errors=True)


def main() -> int:
    for section in (section_spec, section_who, section_prestage, section_real_tokenizer):
        print(f"-- {section.__name__.removeprefix('section_')}")
        section()
    print(f"{CHECKS['pass']} passed, {CHECKS['fail']} failed")
    return 1 if CHECKS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
