"""IPC 1.5 and the gateway's half of the core's own H3 clip decode (ZETHUS_H3_CORE_DECODE), on the CPU with no model, no card and no core.

The core can decode an H3 clip itself (native/core/src/h3_clip_decode.cpp: the video VAE and the audio VAE on the job's own context once the denoise is done).
The gateway then asks for it (GenerateSpec.decode_outputs, tag 34), the worker's two VAEs are not loaded, and what is left on this side is reading the two files
the core wrote and muxing them. This probe holds the contract that makes that safe:

  A. the protocol: the proto, protocol.py, messages.hpp and the golden frames speak one version (1.5); GenerateSpec.decode_outputs is tag 34 in all four places
     (the proto, the Python registry, the C++ encoder and decoder); the golden frame `command_generate_core_decode` decodes to a job that asks for it and
     encodes back to its bytes; a 1.4 codec (no tag 34) skips the field and reads the rest; the client sends it only for a job that asks;
  B. who gets the core's decode: an H3 family, a job that is not a benchmark, and a core that advertised decode.h3 (a core that did not would answer with the
     latents alone, and the job would have nothing to mux). Then ZETHUS_H3_CORE_DECODE decides: 0 is off, 1 is on whatever the core claims, and when it says
     nothing the core's own claim decides: only a core that claims the stage at the route table's minimum (e2e_verified), so an unjudged stage stays opt-in;
  C. the pre-stage: h3_prestage puts decode_outputs on the job and keeps no component (the text and the two VAEs are the core's); a connected core without
     decode.h3, or ZETHUS_H3_CORE_DECODE=0, ends the job by name - the worker's two VAEs that used to take it are gone (handoff 2026-12-20);
  D. the post-stage: h3_poststage_core reads the frames and the waveform files the core wrote, checks each against the file and the job's geometry (a short
     file, a foreign sample rate, a frame count the job did not ask for fail the job by name), hands the mux the frames and the interleaved stereo it expects,
     keeps the latents' digests, drops the file refs from the receipt, says "native" for both VAEs and cleans the job's staging directory.

Run:  python tools/ops/probe_h3_core_decode.py        (needs numpy)
Exit: 0 every check passed, 1 one failed.
"""
from __future__ import annotations

import os
import re
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import engine_bridge as bridge                      # noqa: E402
from app.engine.ipc import messages, native_client, wire            # noqa: E402
from app.engine.ipc import protocol as P                            # noqa: E402

os.environ["ZETHUS_TEXT_CACHE"] = "off"

CHECKS = {"pass": 0, "fail": 0}
BEACH = "A calm beach at sunrise, gentle waves rolling onto the sand, soft golden light, slow camera pan"
COMPONENTS = ("text_encoder", "video_vae", "audio_vae")


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""))


class _Env:
    """ZETHUS_H3_CORE_DECODE set to a value (or removed) for a block."""

    def __init__(self, value):
        self.value, self.saved = value, os.environ.get("ZETHUS_H3_CORE_DECODE")

    def __enter__(self):
        if self.value is None:
            os.environ.pop("ZETHUS_H3_CORE_DECODE", None)
        else:
            os.environ["ZETHUS_H3_CORE_DECODE"] = self.value

    def __exit__(self, *exc):
        if self.saved is None:
            os.environ.pop("ZETHUS_H3_CORE_DECODE", None)
        else:
            os.environ["ZETHUS_H3_CORE_DECODE"] = self.saved


# ------------------------------------------------------------------------------------------------ A. the protocol
def section_protocol() -> None:
    proto = (ROOT / "backend/app/engine/ipc/proto/zethus_ipc.proto").read_text(encoding="utf-8")
    hpp = (ROOT / "native/core/include/zethus/core/ipc/messages.hpp").read_text(encoding="utf-8")
    cpp = (ROOT / "native/core/src/ipc_messages.cpp").read_text(encoding="utf-8")
    import json
    golden = json.loads((ROOT / "backend/app/engine/ipc/proto/golden_frames.json").read_text(encoding="utf-8"))

    header = re.search(r"wire contract, version (\d+)\.(\d+)", proto)
    minor = re.search(r"kProtocolMinor\s*=\s*(\d+)", hpp)
    versions = {"proto": f"{header.group(1)}.{header.group(2)}" if header else "?", "protocol.py": f"{P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}",
                "messages.hpp": f"1.{minor.group(1)}" if minor else "?", "golden": golden["_meta"]["protocol"]}
    check("the proto, protocol.py, messages.hpp and the golden frames speak one version, 1.5 or later",
          len(set(versions.values())) == 1 and P.PROTOCOL_MINOR >= 5, json.dumps(versions))
    field = re.search(r"bool\s+decode_outputs\s*=\s*(\d+)\s*;", proto)
    check("the proto gives GenerateSpec.decode_outputs tag 34", bool(field) and int(field.group(1)) == 34, str(field and field.group(0)))
    registry = messages.REGISTRY["GenerateSpec"]
    check("the Python registry has it at tag 34 as a bool", registry.get(34) == ("decode_outputs", "B"), str(registry.get(34)))
    check("the C++ encoder writes it at tag 34", "w.put_bool(34, s.decode_outputs);" in cpp)
    check("the C++ decoder reads it from tag 34", "case 34: return take(wire::as_bool(f), &out.decode_outputs);" in cpp)
    check("messages.hpp declares it as a bool that defaults to false", "bool decode_outputs{false};" in hpp)

    vector = golden["command_generate_core_decode"]
    command = wire.decode_message(messages.REGISTRY, "Command", bytes.fromhex(vector["payload_hex"]))
    spec = command["generate"]
    check("the golden frame decodes to a job that asks for the core's decode", spec.get("decode_outputs") is True and spec.get("model_id") == "h3_eros" and spec.get("frames") == 22, str(spec))
    check("...beside the ids and the staged noise tape", "text_token_ids" in spec and "initial_video_noise" in spec and "initial_audio_noise" in spec)
    check("it encodes back to its own bytes", wire.encode_message(messages.REGISTRY, "Command", command) == bytes.fromhex(vector["payload_hex"]))

    # a 1.4 peer: a registry with no tag 34 skips the field and reads everything else
    old = {**messages.REGISTRY, "GenerateSpec": {tag: spec_ for tag, spec_ in messages.REGISTRY["GenerateSpec"].items() if tag != 34}}
    seen = wire.decode_message(old, "GenerateSpec", wire.encode_message(messages.REGISTRY, "GenerateSpec", spec))
    check("a 1.4 codec skips tag 34 and reads the rest of the job", "decode_outputs" not in seen and seen.get("steps") == 20 and seen.get("model_id") == "h3_eros", str(seen))

    asked = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "h3_eros", "prompt": BEACH, "decode_outputs": True})
    check("the client sends decode_outputs for a job that asks", asked.get("decode_outputs") is True, str(asked))
    quiet = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "h3_eros", "prompt": BEACH})
    check("...and nothing for a job that does not", "decode_outputs" not in quiet, str(quiet))
    back = wire.decode_message(messages.REGISTRY, "GenerateSpec", wire.encode_message(messages.REGISTRY, "GenerateSpec", asked))
    check("the spec survives the codec", back.get("decode_outputs") is True)


# ------------------------------------------------------------------------------------------------ B. who gets the core's decode
def section_who() -> None:
    caps = {"model.h3_eros": "build_verified", bridge.CORE_H3_DECODE_CAPABILITY: "build_verified"}      # carries the stage, no claim for it
    claimed = {"model.h3_eros": "build_verified", bridge.CORE_H3_DECODE_CAPABILITY: "e2e_verified"}
    higher = {bridge.CORE_H3_DECODE_CAPABILITY: "production_enabled"}
    plain = {"prompt": BEACH}
    check("the capability is the one the core advertises", bridge.CORE_H3_DECODE_CAPABILITY == "decode.h3")
    with _Env(None):
        check("no word, no claim: the worker's VAEs for a family the owner has not made the default of (the stage stays opt-in until it is claimed)", not bridge.core_h3_decode_wanted("h3_fl2va", plain, caps) and not bridge.core_h3_decode_wanted("h3_fasth3_omni", plain, caps))
        check("no word, no claim: Eros uses the core's own stage all the same (the owner's word of 2026-11-07, msg-46)", bridge.core_h3_decode_wanted("h3_eros", plain, caps) and bridge.H3_CORE_STAGE_DEFAULT_FAMILIES == ("h3_eros", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va_w4a8"))
        check("no word, the stage advertised, no claim: the W4A8 exports (FL2VA, FastH3 and Ref2VA) use the core's own stage too (the owner's msg-41 and msg-47: native only)",
              all(bridge.core_h3_decode_wanted(f, plain, {"model." + f: "build_verified", bridge.CORE_H3_DECODE_CAPABILITY: "build_verified"})
                  for f in ("h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va_w4a8")))
        check("no word, Eros: a job whose core did not advertise the stage still goes without it", not bridge.core_h3_decode_wanted("h3_eros", plain, {"model.h3_eros": "build_verified"}))
        check("no word, a claim at the minimum: the core's own decode is the default", bridge.core_h3_decode_wanted("h3_eros", plain, claimed))
        check("no word, a claim above the minimum: the default too", bridge.core_h3_decode_wanted("h3_eros", plain, higher))
        check("no word, a claim one rung short (graph_verified) is not enough (outside the families the owner made the default of)", not bridge.core_h3_decode_wanted("h3_fl2va", plain, {bridge.CORE_H3_DECODE_CAPABILITY: "graph_verified"}))
        check("the default is for every H3 family", all(bridge.core_h3_decode_wanted(f, plain, claimed) for f in ("h3_fl2va", "h3_eros", "h3_fasth3_omni")))
        check("a family that is not H3 never gets it", not bridge.core_h3_decode_wanted("ltx25_distilled", plain, claimed) and not bridge.core_h3_decode_wanted("wan22", plain, claimed))
        check("a core that did not advertise the stage is not asked", not bridge.core_h3_decode_wanted("h3_eros", plain, {"model.h3_eros": "e2e_verified"}))
        check("the text stage's capability is not this one's", not bridge.core_h3_decode_wanted("h3_eros", plain, {bridge.CORE_H3_TEXT_CAPABILITY: "e2e_verified"}))
        check("a job with a first/last picture is as good as one without (the latents are the same)", bridge.core_h3_decode_wanted("h3_eros", {**plain, "image_b64": "x"}, claimed))
        check("no job given is a plain prompt", bridge.core_h3_decode_wanted("h3_eros", None, claimed))
        check("the setting reads as None", bridge.core_h3_decode_setting() is None)
    for word in ("0", "false", "no", "OFF", " off "):
        with _Env(word):
            check(f"ZETHUS_H3_CORE_DECODE={word!r} is off, even for a core that claims the stage", not bridge.core_h3_decode_wanted("h3_eros", plain, claimed) and bridge.core_h3_decode_setting() == "off")
    for word in ("1", "true", "Yes", "ON"):
        with _Env(word):
            check(f"ZETHUS_H3_CORE_DECODE={word!r} is on", bridge.core_h3_decode_wanted("h3_eros", plain, caps) and bridge.core_h3_decode_setting() == "on")
    with _Env("maybe"):
        check("a word that is neither says nothing: the default decides", bridge.core_h3_decode_setting() is None and not bridge.core_h3_decode_wanted("h3_fl2va", plain, caps)
              and bridge.core_h3_decode_wanted("h3_fl2va", plain, claimed) and bridge.core_h3_decode_wanted("h3_eros", plain, caps))
    with _Env("1"):
        check("on: a core that advertised the capability is asked, claimed or not", bridge.core_h3_decode_wanted("h3_fl2va", plain, caps) and bridge.core_h3_decode_wanted("h3_fl2va", plain, claimed))
        check("on: a core that did not advertise it is not asked", not bridge.core_h3_decode_wanted("h3_eros", plain, {"model.h3_eros": "e2e_verified"}))
        check("on: an empty capability value is not an advertisement", not bridge.core_h3_decode_wanted("h3_eros", plain, {bridge.CORE_H3_DECODE_CAPABILITY: ""}))
        check("on: a family that is not H3 is never asked", not bridge.core_h3_decode_wanted("ltx25_distilled", plain, caps))
        check("on: a benchmark or strict-backend run is not asked (the hybrid pre-stage refuses those)",
              not bridge.core_h3_decode_wanted("h3_eros", {**plain, "benchmark": True}, caps) and not bridge.core_h3_decode_wanted("h3_eros", {**plain, "strict_backend": True}, caps))
    with _Env(None):
        import app.engine.ipc as ipc_package
        real = ipc_package.connected_core_capabilities
        try:
            ipc_package.connected_core_capabilities = lambda *a, **k: None
            check("no core to ask: not asked", not bridge.core_h3_decode_wanted("h3_eros", plain))
            ipc_package.connected_core_capabilities = lambda *a, **k: dict(claimed)
            check("no capabilities given: the connected core is asked and a claimed stage is the default", bridge.core_h3_decode_wanted("h3_eros", plain))
            ipc_package.connected_core_capabilities = lambda *a, **k: dict(caps)
            check("... and an unclaimed stage is not used by default for a family the owner has not made it the default of", not bridge.core_h3_decode_wanted("h3_fl2va", plain))
            check("... but it is for Eros, claimed or not", bridge.core_h3_decode_wanted("h3_eros", plain))
        finally:
            ipc_package.connected_core_capabilities = real


# ------------------------------------------------------------------------------------------------ C. the pre-stage
def section_prestage() -> None:
    """The pre-stage of a job the core decodes: it puts decode_outputs on the job and keeps no component; a connected core without decode.h3, or
    the owner's word against it, ends the job by name with nothing staged."""
    import numpy as np

    from app.engine import h3_hybrid, qwen_tokens

    def fake_draw(seed, geometry, condition_shapes=None):
        return {"video_noise": np.full((1, 24, geometry["latent_t"], geometry["latent_h"], geometry["latent_w"]), 0.5, dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": [np.full(shape, 0.25, dtype="<f4") for shape in (condition_shapes or ())]}

    job_ids = ("h3_core_decode_1", "h3_core_decode_2")
    stages = {bridge.CORE_H3_TEXT_CAPABILITY: "e2e_verified", bridge.CORE_H3_PICTURES_CAPABILITY: "e2e_verified",
              bridge.CORE_H3_DECODE_CAPABILITY: "e2e_verified"}
    real_tokens, real_word = qwen_tokens.prompt_token_ids, os.environ.get("ZETHUS_H3_CORE_DECODE")
    qwen_tokens.prompt_token_ids = lambda encoder, prompt: [32, 19300, 11321, 518, 63819, 11]
    try:
        job = {"job_id": job_ids[0], "model_id": "10Eros_Max_H3_FL2VA-NVFP4-HQ", "prompt": BEACH, "resolution": "832x480", "frames": 22, "steps": 8, "seed": 1234}
        base = dict(emit=lambda e: None, draw=fake_draw, flush=lambda note=None: {"policy": "injected"}, staging_root=ROOT,
                    encoder_file="enc.safetensors", core_capabilities=stages)
        staged = h3_hybrid.h3_prestage(job, **base)
        check("the job asks the core to decode", staged.get("decode_outputs") is True)
        check("the pre-stage keeps no component: the text and the two VAEs are the core's", staged["hybrid_components"] == [], str(staged["hybrid_components"]))
        check("the manifest names who decodes", staged["staging"].get("decode_stage") == "core", str(staged["staging"]))
        spec = native_client.ZethusCoreClient._generate_spec(None, {**job, **staged})
        check("the spec built from the staged job asks for the decode", spec.get("decode_outputs") is True)

        def refusal(**overrides) -> str:
            try:
                h3_hybrid.h3_prestage({**job, "job_id": job_ids[1]}, **{**base, **overrides})
            except bridge.HybridStagingRefused as exc:
                return str(exc)
            return "returned a result"

        said = refusal(core_capabilities={key: value for key, value in stages.items() if key != bridge.CORE_H3_DECODE_CAPABILITY})
        check("with no decode.h3 on the connected core the job is refused by name, and nothing is staged (the worker's two VAEs that used to take it are gone)",
              "decode stage (decode.h3)" in said and "the connected core does not advertise it" in said and "nothing on this side decodes a clip" in said
              and not (ROOT / "Temp" / "ipc_staging" / job_ids[1]).exists(), said[:200])
        os.environ["ZETHUS_H3_CORE_DECODE"] = "0"
        try:
            said = refusal()
        finally:
            if real_word is None:
                os.environ.pop("ZETHUS_H3_CORE_DECODE", None)
            else:
                os.environ["ZETHUS_H3_CORE_DECODE"] = real_word
        check("ZETHUS_H3_CORE_DECODE=0 ends the job by name too, naming the word", "ZETHUS_H3_CORE_DECODE=0 turns the core's stage off" in said, said[:200])

        routes = bridge.hybrid_component_routes({"component_routes": {"transformer": "native", "video_vae": "native", "audio_vae": "native"}}, [])
        check("the dispatch's reading: with no component kept here the core's own words stand",
              routes == {"transformer": "native", "video_vae": "native", "audio_vae": "native"}, str(routes))
    finally:
        qwen_tokens.prompt_token_ids = real_tokens
        for name in job_ids:
            shutil.rmtree(ROOT / "Temp" / "ipc_staging" / name, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ D. the post-stage
def section_poststage() -> None:
    import numpy as np
    from app.engine import h3_hybrid
    from app.engine.ipc import staging

    job_id = "h3_core_decode_post"
    geometry = h3_hybrid.latent_geometry(22, 32, 48, 24.0)
    frames, height, width = int(geometry["frames"]), 32, 48
    samples = 1000
    directory = staging.stage_dir(ROOT, job_id)
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True, exist_ok=True)

    def make_result(**changes) -> dict:
        video = staging.write_safetensors(directory / "video_latent.safetensors",
                                          {"video_latent": np.full((1, 24, geometry["latent_t"], geometry["latent_h"], geometry["latent_w"]), 0.25, dtype="<f4")})
        audio = staging.write_safetensors(directory / "audio_latent.safetensors", {"audio_latent": np.full((1, 32, 2, geometry["audio_t"]), 0.5, dtype="<f4")})
        pixels = (np.arange(frames * height * width * 3) % 251).astype(np.uint8)
        pixels.tofile(directory / "frames.rgb")
        wave = np.linspace(-0.5, 0.5, samples * 2, dtype="<f4")
        wave.tofile(directory / "audio.f32")
        result = {"job_id": job_id, "backend": {"name": "cuda"}, "component_routes": {"transformer": "native", "video_vae": "native", "audio_vae": "native"},
                  "output_video_latent": {"path": video["path"]}, "output_audio_latent": {"path": audio["path"]},
                  "output_video_frames": {"path": str(directory / "frames.rgb"), "format": "rgb24", "frames": frames, "width": width, "height": height,
                                          "bytes": frames * height * width * 3},
                  "output_audio_wave": {"path": str(directory / "audio.f32"), "format": "f32le", "channels": 2, "samples": samples, "sample_rate": 32000, "bytes": samples * 8},
                  "core_decode": {"video_decode_ms": 2500.5, "audio_decode_ms": 380.25}}
        result.update(changes)
        return result

    taken: dict = {}

    def fake_finalize(jid, frames_list, fps, codec, audio=None, sample_rate=None, **kwargs):
        taken.update({"job_id": jid, "frames": len(frames_list), "shape": tuple(frames_list[0].shape), "dtype": str(frames_list[0].dtype), "fps": fps, "codec": codec,
                      "audio_shape": tuple(audio.shape), "audio_dtype": str(audio.dtype), "sample_rate": sample_rate,
                      "first_pixels": frames_list[0].reshape(-1)[:5].tolist(), "audio_first": audio[0].tolist(), "audio_last": audio[-1].tolist()})
        return {"url": f"/outputs/videos/{jid}.mp4", "file": str(ROOT / "Temp" / f"{jid}.mp4"), "bytes": 1234, "frames": len(frames_list), "duration_s": round(len(frames_list) / fps, 3),
                "codec": codec}

    notes: list[dict] = []
    job = {"job_id": job_id, "model_id": "h3_eros", "prompt": BEACH, "resolution": "48x32", "frames": 22, "geometry": geometry}
    try:
        out = h3_hybrid.h3_poststage_core(job, make_result(), emit=notes.append, finalize=fake_finalize, staging_root=ROOT)
        check("the mux got every frame, as height x width x 3 bytes", taken["frames"] == frames and taken["shape"] == (height, width, 3) and taken["dtype"] == "uint8", str(taken))
        check("the pixels are the file's, in order", taken["first_pixels"] == [0, 1, 2, 3, 4], str(taken["first_pixels"]))
        check("the audio is float32 interleaved stereo [samples, 2] at 32 kHz", taken["audio_shape"] == (samples, 2) and taken["audio_dtype"] == "float32" and taken["sample_rate"] == 32000, str(taken))
        check("...the file's values in order, left then right", abs(taken["audio_first"][0] + 0.5) < 1e-6 and abs(taken["audio_last"][1] - 0.5) < 1e-6, str((taken["audio_first"], taken["audio_last"])))
        check("the clip is muxed at the job's rate with the job's codec", taken["fps"] == 24.0 and taken["codec"] == "h264" and taken["job_id"] == job_id)
        check("the receipt has the served file", out["video_url"] == f"/outputs/videos/{job_id}.mp4" and out["file_size_bytes"] == 1234 and out["frames"] == frames)
        check("it says native for both VAEs and takes the core's times", out["component_routes"]["video_vae"] == "native" and out["component_routes"]["audio_vae"] == "native"
              and out["vae_decode_ms"] == 2500.5 and out["audio_vae_ms"] == 380.25 and "mux_ms" in out, str(out.get("component_routes")))
        check("the post-stage block names the core as the source", out["poststage"]["source"] == "core" and out["poststage"]["audio_samples"] == samples
              and out["poststage"]["audio_sample_rate"] == 32000 and out["poststage"]["frames_decoded"] == frames, str(out["poststage"]))
        check("the latents' digests are kept (made from the staged files), the refs are dropped", set(out["latents"]) == {"video", "audio"} and len(out["latents"]["video"]["sha256"]) == 64
              and not any(key in out for key in ("output_video_latent", "output_audio_latent", "output_video_frames", "output_audio_wave")), str(sorted(out)))
        check("the job's staging directory is cleaned once the artifact exists", out.get("staging_cleaned") is True and not directory.exists(), str(out.get("staging_cleaned")))
        check("the step is said to the user", any("core decoded" in str(n.get("phase", "")) for n in notes), str(notes))

        # a prores job
        directory.mkdir(parents=True, exist_ok=True)
        taken.clear()
        h3_hybrid.h3_poststage_core({**job, "format": "prores"}, make_result(), finalize=fake_finalize, staging_root=ROOT)
        check("the job's codec is the mux's", taken.get("codec") == "prores", str(taken.get("codec")))

        # a clip off the ladder: the job asks for 20 frames, the tape is cut on the ladder (22), and the core cuts the clip at 20 (65 asks for 73)
        directory.mkdir(parents=True, exist_ok=True)
        taken.clear()
        asked = 20
        assert asked < frames
        off_ladder = make_result()
        ((np.arange(asked * height * width * 3) % 251).astype(np.uint8)).tofile(directory / "frames.rgb")
        off_ladder["output_video_frames"] = {**off_ladder["output_video_frames"], "frames": asked, "bytes": asked * height * width * 3}
        out_off = h3_hybrid.h3_poststage_core({**job, "frames": asked}, off_ladder, finalize=fake_finalize, staging_root=ROOT)
        check("a clip off the ladder is the count the job asked for, not the ladder's", taken.get("frames") == asked and out_off["frames"] == asked, str(taken.get("frames")))
        directory.mkdir(parents=True, exist_ok=True)
        too_long = make_result()
        message = ""
        try:
            h3_hybrid.h3_poststage_core({**job, "frames": asked}, too_long, finalize=fake_finalize, staging_root=ROOT)
        except RuntimeError as exc:
            message = str(exc)
        check("a core that decoded more than the job asked for fails the job by name", f"decoded {frames} frames" in message and f"asked for {asked}" in message, message)

        # what makes the job fail by name
        def fails(what: str, result_changes: dict, part: str) -> None:
            directory.mkdir(parents=True, exist_ok=True)
            result = make_result(**result_changes)
            message = ""
            try:
                h3_hybrid.h3_poststage_core(job, result, finalize=fake_finalize, staging_root=ROOT)
            except RuntimeError as exc:
                message = str(exc)
            check(f"{what} fails the job by name", part in message, message)
            check(f"{what}: the staging directory is left for the receipt", directory.exists())

        directory.mkdir(parents=True, exist_ok=True)
        base_result = make_result()
        fails("a core that answered with latents alone", {"output_video_frames": {}, "output_audio_wave": {}}, "asked the core to decode the clip")
        fails("a frame count the job did not ask for", {"output_video_frames": {**base_result["output_video_frames"], "frames": frames - 1}}, f"decoded {frames - 1} frames")
        fails("a frame file of the wrong size", {"output_video_frames": {**base_result["output_video_frames"], "width": width + 2}}, "the core's frame file is")
        fails("a frame file that is not there", {"output_video_frames": {**base_result["output_video_frames"], "path": str(directory / "gone.rgb")}}, "the core's frame file is -1 bytes")
        fails("a waveform of another sample rate", {"output_audio_wave": {**base_result["output_audio_wave"], "sample_rate": 48000}}, "the core's waveform file")
        fails("a mono waveform", {"output_audio_wave": {**base_result["output_audio_wave"], "channels": 1}}, "the core's waveform file")
        fails("a waveform file of the wrong size", {"output_audio_wave": {**base_result["output_audio_wave"], "samples": samples + 5}}, "the core's waveform file")
        fails("a waveform that is empty", {"output_audio_wave": {**base_result["output_audio_wave"], "samples": 0}}, "the core's waveform file")
    finally:
        shutil.rmtree(directory, ignore_errors=True)
        (ROOT / "Temp" / f"{job_id}.mp4").unlink(missing_ok=True)


def main() -> int:
    for section in (section_protocol, section_who, section_prestage, section_poststage):
        print(f"-- {section.__name__.removeprefix('section_')}")
        section()
    print(f"{CHECKS['pass']} passed, {CHECKS['fail']} failed")
    return 1 if CHECKS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
