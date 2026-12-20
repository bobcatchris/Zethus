"""The pre-stage of a row labelled hybrid (Z-110, Z-141, Z-845): this side stages a job's inputs, and the core runs every model stage.

Proves, on the CPU with no torch model and no GPU (the noise draw and the flush are injected where a section needs no torch
model, the geometry cross-checks use the real CPU ``torch.Generator`` the reference engine draws with, and a tokenizer fixture
stands in for the model store):

  A. protocol v1.2 - the new GenerateSpec fields (Z-110 tags 21-24, Z-141 tags
     25-31) encode/decode, and an older peer's frames still decode
     (minor-additive); JobOutcome's typed output latent refs travel outside
     result_json so a 1.1 gateway finds them absent
  A2. protocol v1.3 (Z-175) - the LoraSpec adapter descriptor (path, rank,
     alpha) round-trips, 1.2 codecs and frames still interoperate both ways,
     and the descriptor the client sends defers rank/alpha to the file
  B. staging - safetensors written with a header the reader (and the core's own
     reader) understands, plus a manifest naming the job
  C. an LTX 2.5 row labelled hybrid - the core's own text stage or the job ends by
     name: a connected core that does not take text.gemma4 ends the job before
     anything reaches it, one that takes it runs the job whole; the route's reason
     says that none of the entry's components runs on the Python worker, the
     handoff spec still resolves LoRA descriptors into the store, and the real
     flush releases every registered pipeline
  F. H3 geometry - the staged-tape geometry matches the reference engine's own
     frame ladder (snap_frames + the vendored normalize_frame_count) and the
     vendored unpack_audio_tokens shapes the audio latent
  G. H3 noise tape - the CPU generator draw is bit-stable per seed, seed
     sensitive, drawn in the reference's order (conditions -> video -> audio),
     and conditioning shapes shift the tape exactly as _prepare_condition_rows does
  H. H3 pre-stage - h3_hybrid.h3_prestage stages inputs only: the prompt's token
     ids, a pictured job's pictures as raw pixels and a text-only job's noise
     tape, with the manifest; nothing of the text is staged and no model runs; the
     job asks the core to decode; a stage the core does not take, a size the
     picture stage does not take and a prompt over the window are refused by name
     before anything is staged; a misaligned tape is refused, and so is a benchmark job
  I. prestage timing (Z-112 item 4, Cursor 19:38) - the prestage wall is named
     per phase (tokenize, noise draw, stage writes, VRAM flush), the total covers
     the named phases, and the dispatch receipt adds the pipe connect
  J. the demote mechanism (Z-185 commit 1) - ``PipelineCache.demote()`` frees the
     VRAM blocks and keeps the host weights; the flush reports the policy it ran and
     defaults to full (Z-819 retired the choice; the worker's pre-stage that would
     have made it is gone)
  K. an H3 row labelled hybrid, through the mock core - the decision carries the
     manifest's split, the core receives the ids and the tape and is asked to decode,
     the post-stage only muxes, the receipt says native with nothing kept on this
     side, a core that answers with latents alone fails the job by name, and one
     that does not take a stage never sees the job
  L. staging release (Z-241) - a job's Temp/ipc_staging/<job>/ is removed when the job
     ends (finished, failed or cancelled; kept for a failed H3 decode, whose directory
     holds the core's output latents, and by the diagnostic switch), the janitor ages
     out the gateway's own orphans and spares the hand-named reference directories,
     and no job id reaches outside the staging root

Retired with the worker's pre-stage (handoff 2026-12-20): the staged Gemma text states and their stacking, the prompt-hash
text cache and its cap (Z-185 commit 2, Z-197) and the route-component post-stage that ran the worker's two VAEs. The staged-text
cache helpers remain in engine_bridge for a picture stage the dispatch no longer calls.

Run:  python tools/ops/probe_hybrid_prestage.py
"""


from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

def _refuse_beside_a_live_session() -> None:
    """Exit when another lane holds the card, unless the operator says otherwise.

    This probe is host-only, but it imports torch through whatever interpreter runs it, and on
    this machine that is the app's ROCm build - importing it is not free and was not obviously
    harmless during the 2026-11-01 FastH3 window. Setting HIP_VISIBLE_DEVICES inside the process
    does NOT hide the card on this build (measured: it still reports a device), so the guard has
    to be a refusal rather than an environment trick. ZETHUS_PROBE_ALLOW_LIVE_SESSION=1 overrides
    it for a deliberate run.
    """
    if os.environ.get("ZETHUS_PROBE_ALLOW_LIVE_SESSION", "").strip() in ("1", "on", "true"):
        return
    lock = Path(__file__).resolve().parents[2] / "Temp" / "gpu.lock"
    if lock.is_file():
        print(f"[refused] {lock} exists: another lane holds the card. "
              "Re-run with ZETHUS_PROBE_ALLOW_LIVE_SESSION=1 if this run is deliberate.")
        raise SystemExit(2)
    try:
        listed = os.popen('tasklist /FI "IMAGENAME eq zethus-core.exe" /NH').read()
    except OSError:
        listed = ""
    if "zethus-core.exe" in listed:
        print("[refused] a zethus-core.exe is live: the card is in use. "
              "Re-run with ZETHUS_PROBE_ALLOW_LIVE_SESSION=1 if this run is deliberate.")
        raise SystemExit(2)

_refuse_beside_a_live_session()

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-hybrid-{os.getpid()}"
os.environ.pop("ZETHUS_FORCE_ROUTE", None)
for _var in ("ZETHUS_FORCE_ROUTE", "ZETHUS_NATIVE_ROUTES", "ZETHUS_QWEN_CORE", "ZETHUS_H3_CORE_DECODE",
             "ZETHUS_H3_CORE_PICTURES", "ZETHUS_H3_CORE_TAPE", "ZETHUS_GEMMA_CORE"):
    os.environ.pop(_var, None)

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine.ipc import messages, protocol as P, staging, wire     # noqa: E402
from app.engine.ipc import routing as _routing                         # noqa: E402

# The cell of the 7900 XTX hardware block every section below hands the router: "windows+gfx1100" on the Windows host these probes were written on, and the same GPU's
# cell on any other host (capability_cell reads sys.platform), so the probe's own manifests name the cell the router will compute instead of a literal that only one OS has.
HOST_CELL = _routing.capability_cell({"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"})

RECEIPTS = ROOT / "outputs" / "receipts"
results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def tokenizer_fixture() -> Path:
    """A WordLevel tokenizer that carries Qwen's <|endoftext|> and picture markers, beside a placeholder encoder file: what
    ``h3_prestage`` tokenises with (``encoder_file``) when the model store is not required."""
    import tempfile

    from tokenizers import Tokenizer, models, pre_tokenizers

    from app.engine import qwen_tokens

    fixture = Path(tempfile.mkdtemp(prefix="hybrid_tokenizer_", dir=str(ROOT / "Temp")))
    (fixture / "qwen3vl.safetensors").write_bytes(b"fixture: the core encodes the prompt; nothing reads this file")
    vocab = {"<unk>": 0, "<|endoftext|>": qwen_tokens.TEXT_PAD, "<|vision_start|>": qwen_tokens.VISION_START,
             "<|vision_end|>": qwen_tokens.VISION_END, "<|image_pad|>": qwen_tokens.IMAGE_PAD}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(fixture / qwen_tokens.TOKENIZER_FILE))
    return fixture


H3_STAGES = {"text.qwen3vl": "e2e_verified", "pictures.h3": "e2e_verified", "decode.h3": "e2e_verified"}
H3_MODEL = "MiniMax-H3-FL2VA_int8_convrot"
LTX_MODEL = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
AMD = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}


def quiet_tape(seed, geometry, shapes=None) -> dict:
    """A noise tape of the geometry's exact shape (the real draw is pinned in section G)."""
    import numpy as np

    return {"video_noise": np.zeros((1, 24, geometry["latent_t"], geometry["latent_h"], geometry["latent_w"]), dtype="<f4"),
            "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
            "condition_noises": []}


def mux_double(calls: list):
    """``finalize`` as the post-stage takes it: no ffmpeg here. It records what it was handed and answers what the real one does."""
    def finalize(job_id, frames, fps, codec, audio=None, sample_rate=None, **_more):
        calls.append({"job_id": job_id, "frames": len(frames), "samples": None if audio is None else int(audio.shape[0]),
                      "rate": sample_rate})
        return {"url": f"/outputs/videos/{job_id}.mp4", "file": str(ROOT / "outputs" / "videos" / f"{job_id}.mp4"),
                "bytes": 4096, "frames": len(frames), "duration_s": len(frames) / float(fps), "codec": codec}

    return finalize


def await_handshake(wanted: dict) -> dict:
    """The mock core's answer once it is up; the capability cache is pinned for the caller's section (Z-572: a 5 s TTL under load
    caches a miss and every later dispatch then routes as with no core)."""
    from app.engine.ipc import routing

    routing.CORE_CAPS_TTL_S = 3600.0
    caps = None
    for _attempt in range(40):
        caps = routing.connected_core_capabilities(timeout_s=3.0, refresh=True)
        if caps:
            break
        time.sleep(0.25)
    return caps or {}


def section_protocol() -> None:
    # the 1.1/1.2 fields this section checks exist from minor 2 on (1.3 added the adapter descriptor, Z-175)
    check("protocol minor is at least 2 (v1.2 fields exist)", P.PROTOCOL_MINOR >= 2, str(P.PROTOCOL_MINOR))
    spec = {"model_id": "ltx", "prompt": "p", "text_hidden_states": {"path": "S:/staged/a.safetensors"},
            "negative_text_hidden_states": {"path": "S:/staged/b.safetensors"},
            "camera_motion": "zoomin", "loras": [{"name": "x.safetensors", "strength": 0.8},
                                                 {"name": "y.safetensors", "strength": -0.25}]}
    encoded = wire.encode_message(messages.REGISTRY, "GenerateSpec", spec)
    decoded = wire.decode_message(messages.REGISTRY, "GenerateSpec", encoded)
    check("v1.1 fields round-trip (staged refs, camera motion, LoRA stack)",
          decoded.get("text_hidden_states", {}).get("path") == "S:/staged/a.safetensors"
          and decoded.get("negative_text_hidden_states", {}).get("path") == "S:/staged/b.safetensors"
          and decoded.get("camera_motion") == "zoomin"
          and [entry["strength"] for entry in decoded.get("loras", [])] == [0.8, -0.25],
          json.dumps(decoded, default=str)[:160])
    # a v1.0 peer's frame (no v1.1 fields) still decodes: the change is additive
    old_spec = {"model_id": "ltx", "prompt": "p", "steps": 8}
    old = wire.encode_message(messages.REGISTRY, "GenerateSpec", old_spec)
    back = wire.decode_message(messages.REGISTRY, "GenerateSpec", old)
    check("a v1.0 frame still decodes (minor-additive)",
          back.get("model_id") == "ltx" and "text_hidden_states" not in back, json.dumps(back))


def section_protocol_v12() -> None:
    """Z-141: the H3 handoff fields (proto tags 25..31) and the typed output latent
    refs on JobOutcome, which leave result_json so a 1.1 gateway finds them absent."""
    spec = {"model_id": "MiniMax-H3-FL2VA_int8_convrot", "prompt": "p",
            "text_token_tags": {"path": "S:/staged/tags.safetensors"},
            "initial_video_noise": {"path": "S:/staged/video_noise.safetensors"},
            "initial_audio_noise": {"path": "S:/staged/audio_noise.safetensors"},
            "attention_mode": "veda", "attention_sparsity": 0.0,
            "first_frame_latent": {"path": "S:/staged/first.safetensors"},
            "end_frame_latent": {"path": "S:/staged/end.safetensors"}}
    encoded = wire.encode_message(messages.REGISTRY, "GenerateSpec", spec)
    decoded = wire.decode_message(messages.REGISTRY, "GenerateSpec", encoded)
    check("v1.2 GenerateSpec fields round-trip (tags 25-31)",
          decoded.get("text_token_tags", {}).get("path") == "S:/staged/tags.safetensors"
          and decoded.get("initial_video_noise", {}).get("path") == "S:/staged/video_noise.safetensors"
          and decoded.get("initial_audio_noise", {}).get("path") == "S:/staged/audio_noise.safetensors"
          and decoded.get("attention_mode") == "veda"
          and decoded.get("first_frame_latent", {}).get("path") == "S:/staged/first.safetensors"
          and decoded.get("end_frame_latent", {}).get("path") == "S:/staged/end.safetensors",
          json.dumps(decoded, default=str)[:170])
    old = wire.decode_message(messages.REGISTRY, "GenerateSpec",
                              wire.encode_message(messages.REGISTRY, "GenerateSpec",
                                                  {"model_id": "h3", "prompt": "p"}))
    check("a v1.1 frame still decodes with no v1.2 fields",
          "initial_video_noise" not in old and "attention_mode" not in old)
    # the core's completion carries the two final latents typed, outside result_json
    event = {"event": "job_completed", "job_id": "j1", "wall_s": 1.5,
             "result": {"family": "h3_fl2va", "seed": 1234},
             "output_video_latent": {"path": "S:/staged/out_video.safetensors"},
             "output_audio_latent": {"path": "S:/staged/out_audio.safetensors"}}
    msg = messages.dict_to_event(event)
    oc = msg["outcome"]
    check("job_completed's latent refs travel typed on JobOutcome, not in result_json",
          oc.get("output_video_latent", {}).get("path") == "S:/staged/out_video.safetensors"
          and oc.get("output_audio_latent", {}).get("path") == "S:/staged/out_audio.safetensors"
          and b"output_video_latent" not in oc.get("result_json", b""),
          json.dumps({k: v for k, v in oc.items() if k != "result_json"}, default=str))
    back = messages.event_to_dict(wire.decode_message(
        messages.REGISTRY, "Event",
        wire.encode_message(messages.REGISTRY, "Event", msg)))
    check("the typed refs survive the wire and surface on the relayed event",
          back.get("output_video_latent", {}).get("path") == "S:/staged/out_video.safetensors"
          and back.get("output_audio_latent", {}).get("path") == "S:/staged/out_audio.safetensors",
          json.dumps(back.get("output_video_latent"), default=str))
    # and a 1.1-style completion (no typed fields) still decodes untouched
    legacy = messages.event_to_dict(wire.decode_message(
        messages.REGISTRY, "Event",
        wire.encode_message(messages.REGISTRY, "Event",
                            messages.dict_to_event({"event": "job_completed", "job_id": "j1",
                                                    "result": {"family": "ltx"}}))))
    check("a 1.1 completion still decodes with no latent refs",
          legacy.get("event") == "job_completed" and "output_video_latent" not in legacy)


def section_protocol_v13() -> None:
    """Z-175: the adapter descriptor on LoraSpec (tags 3-5). A 1.3 frame round-trips,
    a 1.2 codec still decodes it (unknown inner tags are skipped), a 1.2 sender's frame
    still decodes under 1.3 with the descriptor fields absent, and the deferred
    descriptor (rank 0 / alpha 0, Z-179 ruling) is byte-identical to a 1.2 frame."""
    spec = {"model_id": "ltx", "prompt": "p",
            "loras": [{"name": "x.safetensors", "strength": 0.8,
                       "path": "S:/ckpts/loras/x.safetensors", "rank": 0, "alpha": 0},
                      {"name": "y.safetensors", "strength": -0.25,
                       "path": "S:/ckpts/loras/y.safetensors", "rank": 384, "alpha": 384.0}]}
    encoded = wire.encode_message(messages.REGISTRY, "GenerateSpec", spec)
    decoded = wire.decode_message(messages.REGISTRY, "GenerateSpec", encoded)
    check("v1.3 descriptor round-trips (path, non-zero rank/alpha) while rank/alpha 0 "
          "stay absent on the wire (proto3 implicit)",
          decoded.get("loras") == [{"name": "x.safetensors", "strength": 0.8,
                                    "path": "S:/ckpts/loras/x.safetensors"},
                                   {"name": "y.safetensors", "strength": -0.25,
                                    "path": "S:/ckpts/loras/y.safetensors",
                                    "rank": 384, "alpha": 384.0}],
          json.dumps(decoded.get("loras"), default=str)[:190])
    check("a decoded 1.3 frame re-encodes byte for byte",
          wire.encode_message(messages.REGISTRY, "GenerateSpec", decoded) == encoded)

    # a 1.2 peer's LoraSpec carries tags 1-2 only; it must still read the 1.3 frame
    registry_v12 = dict(messages.REGISTRY)
    registry_v12["LoraSpec"] = {n: f for n, f in messages.REGISTRY["LoraSpec"].items()
                                if n <= 2}
    old_view = wire.decode_message(registry_v12, "GenerateSpec", encoded)
    check("a 1.2 codec decodes a 1.3 frame and keeps name/strength (new inner tags skipped)",
          old_view.get("loras") == [{"name": "x.safetensors", "strength": 0.8},
                                    {"name": "y.safetensors", "strength": -0.25}],
          json.dumps(old_view.get("loras"), default=str))

    # and a 1.2 sender's frame reads under 1.3 with the descriptor fields absent
    old_frame = wire.encode_message(registry_v12, "GenerateSpec", spec)
    new_view = wire.decode_message(messages.REGISTRY, "GenerateSpec", old_frame)
    entry = (new_view.get("loras") or [{}])[0]
    check("a 1.2 sender's frame decodes under 1.3 with path/rank/alpha absent",
          entry.get("name") == "x.safetensors" and "path" not in entry
          and "rank" not in entry and "alpha" not in entry)

    # the deferred descriptor adds no bytes: rank 0 / alpha 0 encode to nothing, so
    # what the client sends today is wire-identical to what a 1.2 sender sent
    bare = wire.encode_message(messages.REGISTRY, "LoraSpec",
                               {"name": "x.safetensors", "strength": 0.8})
    deferred = wire.encode_message(messages.REGISTRY, "LoraSpec",
                                   {"name": "x.safetensors", "strength": 0.8,
                                    "rank": 0, "alpha": 0})
    check("rank 0 / alpha 0 add no bytes - the deferred descriptor is a 1.2 frame",
          deferred == bare)


def section_staging() -> None:
    import numpy as np
    directory = staging.stage_dir(ROOT, "probe_staging")
    written = staging.write_safetensors(directory / "probe.safetensors",
                                        {"hidden_states": np.zeros((2, 3, 4), dtype="<f4")})
    header, data_start = staging.read_safetensors_header(written["path"])
    entry = header["hidden_states"]
    check("the safetensors header carries dtype, shape and offsets",
          entry["dtype"] == "F32" and entry["shape"] == [2, 3, 4]
          and entry["data_offsets"] == [0, 96] and data_start == 8 + len(json.dumps(
              header, separators=(",", ":")).encode()),
          json.dumps(entry))
    decoded = staging.read_safetensors(written["path"])
    check("the staged tensor reads back byte-exact",
          decoded["hidden_states"].shape == (2, 3, 4)
          and decoded["hidden_states"].dtype.str.endswith("f4")
          and float(decoded["hidden_states"].sum()) == 0.0)
    # a truncated file is refused, not guessed
    truncated = directory / "truncated.safetensors"
    blob = Path(written["path"]).read_bytes()
    truncated.write_bytes(blob[:len(blob) // 2])
    try:
        staging.read_safetensors_header(truncated)
        check("a truncated staged file is refused", False, "no error raised")
    except ValueError as exc:
        check("a truncated staged file is refused", True, str(exc)[:80])


def section_ltx_hybrid_row() -> None:
    """C: an LTX 2.5 row labelled hybrid (the Linux cells' entries). The worker's Gemma encoder, its staged states and their
    cache are gone: the core's own text stage runs the job whole, or the job ends by name before anything reaches the core."""
    import tempfile

    from app.engine import engine_bridge
    from app.engine.ipc import mock_core
    from app.engine.ipc import routing as _routing
    from app.engine.ipc.native_client import ZethusCoreClient

    store = Path(tempfile.mkdtemp(prefix="hybrid_lora_", dir=str(ROOT / "Temp")))
    (store / "x.safetensors").write_bytes(b"stub")
    original_lora_dir = engine_bridge.lora_dir
    engine_bridge.lora_dir = lambda: store
    original_instances = engine_bridge.PipelineCache._instances
    real_prestage, real_ttl = engine_bridge.core_text_prestage, _routing.CORE_CAPS_TTL_S

    class FakeCache:
        def __init__(self):
            self.key, self.handle = "ltx25_distilled", object()

        def release(self):
            self.key, self.handle = None, None

    try:
        cached = FakeCache()
        engine_bridge.PipelineCache._instances = {cached}
        facts = engine_bridge._flush_worker_vram()
        check("the real flush releases every registered pipeline, collects, and runs the full policy",
              facts["pipelines_released"] == 1 and facts["gc_collected"] is True and facts["policy"] == "full" and cached.key is None,
              json.dumps(facts))

        job = {"job_id": "hybrid_1", "model_id": LTX_MODEL, "prompt": "a lighthouse", "negative_prompt": "blurry",
               "resolution": "640x384", "steps": 2, "camera_motion": "static",
               "loras": [{"name": "x.safetensors", "strength": 0.8}]}
        staged_route = {**job, "text_hidden_states_path": str(ROOT / "Temp" / "not-read-by-this-probe.safetensors")}
        spec = ZethusCoreClient._generate_spec(ZethusCoreClient.__new__(ZethusCoreClient), staged_route)
        # M1-060 (c108071d): a staged text handoff carries the move INSIDE the prompt tokens, so the core refuses any camera_motion
        # but "static" on that route. The check reads the staged handoff, so its word is "static".
        check("the handoff spec of a staged-text route carries the staged ref, that route's camera word and the LoRA descriptors "
              "(path resolved into the store, rank/alpha deferred to the file)",
              spec.get("text_hidden_states", {}).get("path") == staged_route["text_hidden_states_path"]
              and spec.get("camera_motion") == "static"
              and spec.get("loras") == [{"name": "x.safetensors", "strength": 0.8, "path": str(store / "x.safetensors"),
                                         "rank": 0, "alpha": 0.0}],
              json.dumps(spec, default=str)[:170])

        manifest = ROOT / "Temp" / "hybrid_routes.json"
        manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                        "routes": [{"family": "ltx25_distilled", "capability_cell": HOST_CELL, "mode": "hybrid",
                                                    "hybrid_components": ["text_encoder"],
                                                    "accepts": {"kind": "two_stage", "adapters": True},   # Z-411: an entry without it takes no input
                                                    "qualification": "e2e_verified", "reason": "probe hybrid"}]}), encoding="utf-8")
        os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
        real_text = engine_bridge.core_text_prestage

        def token_stage(job, *, emit, **_more):
            """The core's text stage as this box runs it without a Gemma tokenizer: the prompt's ids, nothing staged, nothing kept."""
            return {"text_token_ids": [1, 2, 3], "hybrid_components": [], "flush": {"policy": "full"},
                    "staging": {"family": "ltx25_distilled", "text_stage": "probe_tokens", "tokens": 3},
                    "prestage_breakdown": {"phases_ms": {"tokenize_ms": 0.0}, "total_ms": 0.0}}

        engine_bridge.core_text_prestage = token_stage
        try:
            for label, offered, needle in (("a core that does not advertise text.gemma4", {"model.ltx25_distilled": "e2e_verified"}, None),
                                           ("a core that advertises text.gemma4", {"model.ltx25_distilled": "e2e_verified",
                                                                                    "text.gemma4": "e2e_verified"}, "taken")):
                _routing.reset_core_caps_cache()                 # a partial reset is not a reset since Z-202
                mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities=offered,
                                                steps=2, step_seconds=0.03)
                mock.start()
                try:
                    caps = await_handshake(offered)
                    check(f"the mock core answers its handshake ({label})",
                          caps.get("model.ltx25_distilled") == "e2e_verified", str(caps)[:120])
                    events: list[dict] = []
                    result, got = None, "returned a result"
                    try:
                        result = engine_bridge.dispatch_generate(dict(job), emit=events.append, hardware=dict(AMD))
                    except engine_bridge.HybridStagingRefused as exc:
                        got = str(exc)
                    route = next(e for e in events if e.get("event") == "route_selected")["route"]
                    check("a hybrid manifest entry routes the job, and its reason names the component and says none of them runs on "
                          "the Python worker",
                          route["mode"] == "hybrid" and "text_encoder (pre-stage)" in route["reason"]
                          and "none of them runs on the Python worker" in route["reason"] and "stays on the Python worker" not in route["reason"],
                          route["reason"][:170])
                    if needle is None:
                        check(f"{label}: the job ends in the pre-stage by name - the core does not take the text stage - and nothing "
                              "reaches the core",
                              result is None and got.startswith("ltx25_distilled: the core does not take this job's text stage (text.gemma4)")
                              and "the connected core does not advertise it" in got and "nothing on this side encodes text" in got
                              and not mock.received_specs, got[:260])
                    else:
                        routes = (result or {}).get("component_routes") or {}
                        check(f"{label}: the prompt goes to the core as token ids, nothing is staged or kept, and the receipt says native",
                              isinstance(result, dict) and result.get("execution_mode") == "native" and result.get("hybrid_components") == []
                              and "text_encoder" not in routes and "python_compatibility" not in routes.values()
                              and len(mock.received_specs) == 1 and mock.received_specs[0].get("text_token_ids", {}).get("inline_bytes")
                              and "text_hidden_states" not in mock.received_specs[0]
                              and (result.get("staging") or {}).get("dir") is None,
                              json.dumps({k: (result or {}).get(k) for k in ("execution_mode", "hybrid_components", "component_routes")})[:200])
                finally:
                    mock.stop()
        finally:
            engine_bridge.core_text_prestage = real_text
            os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
            manifest.unlink(missing_ok=True)
            _routing.CORE_CAPS_TTL_S = real_ttl
            _routing.reset_core_caps_cache()
    finally:
        engine_bridge.PipelineCache._instances = original_instances
        engine_bridge.lora_dir = original_lora_dir
        engine_bridge.set_pending_loras([])
        for leftover in store.glob("*"):
            leftover.unlink()
        store.rmdir()


def section_h3_geometry() -> None:
    """F: the staged-tape geometry is the reference engine's own, cross-checked
    against the vendored frame ladder and audio packer (no model, CPU only)."""
    import importlib.util

    import numpy as np
    from app.engine import engine_bridge, h3_hybrid

    # the frame ladder: my align_frames vs the vendored normalize_frame_count the
    # reference pipeline calls (pipeline.py L74); snap_frames agrees with it above the
    # 5-frame floor (the worker's own request snapping enforces the 22-frame minimum clip)
    engine_root = str(ROOT / "backend" / "engine")
    if engine_root not in sys.path:
        sys.path.insert(0, engine_root)
    from shared.utils.frame_scheduler import normalize_frame_count  # noqa: E402

    mismatches = [n for n in (1, 5, 6, 17, 21, 22, 23, 38, 39, 47, 56, 72, 100, 122, 200)
                  if h3_hybrid.align_frames(n) != normalize_frame_count(max(5, n), 5, 17, 5)
                  or (n > 5 and h3_hybrid.align_frames(n) != engine_bridge.snap_frames("h3_fl2va", n))]
    check("the frame ladder matches the reference's normalize_frame_count and snap_frames",
          not mismatches, f"divergent counts: {mismatches}")
    # the reference's own 5+17k ladder and its latent counts (pipeline.py L71-75). A
    # request between ladder points snaps UP (47 -> 56, 72 -> 73, 122 -> 124) - the
    # Studio presets live on the denser 17+5k ladder, the engine's clip grid on this one
    latents = {frames: h3_hybrid.video_latent_frames(frames)
               for frames in (5, 22, 39, 56, 73, 107, 124)}
    check("video latent frames follow 2 + 5k on the 5+17k ladder",
          latents == {5: 2, 22: 7, 39: 12, 56: 17, 73: 22, 107: 32, 124: 37},
          json.dumps({**latents, "note": "47f->56/17, 72f->73/22, 122f->124/37 after the snap"}))
    check("a single frame is its own latent (the still case)",
          h3_hybrid.video_latent_frames(1) == 1)
    # the audio columns (pipeline.py L1168): the ALIGNED span at 40 Hz plus the 5-latent tail
    audio = {frames: h3_hybrid.audio_latent_frames(frames, 24.0) for frames in (22, 47, 72, 122)}
    check("audio latent columns are round(aligned/24*40) + 5",
          audio == {22: 42, 47: 98, 72: 127, 122: 212}, json.dumps(audio))
    geometry = h3_hybrid.latent_geometry(22, 480, 832, 24.0)
    check("the Z-130 baseline geometry is exact (832x480 22f)",
          geometry == {"frames": 22, "fps": 24.0, "latent_t": 7, "latent_h": 30,
                       "latent_w": 52, "audio_t": 42, "audio_sample_rate": 32000},
          json.dumps(geometry))
    # the packed audio draw -> the decoder-shaped latent, vs the vendored unpacker loaded
    # straight from its file (the package __init__ pulls torchaudio, which system python
    # cannot load; the module itself needs only torch + numpy)
    packing_path = Path(engine_root) / "models" / "minimax_h3" / "components" / "packing.py"
    spec = importlib.util.spec_from_file_location("zethus_probe_h3_packing", packing_path)
    packing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packing)
    check("the mirrored constants match the vendored packing module",
          packing.MINIMAX_H3_AUDIO_CHANNELS == 2
          and abs(packing.MINIMAX_H3_KEYFRAME_NOISE_AUG - h3_hybrid.VISUAL_COND_TIMESTEP) < 1e-12)
    packed = np.arange(42 * 2 * 32, dtype="<f4").reshape(42 * 2, 32)
    mine = h3_hybrid.unpack_audio_rows(packed)
    theirs = packing.unpack_audio_tokens(torch_from_numpy(packed), 42).permute(1, 0, 2).unsqueeze(0)
    check("unpack_audio_rows matches the reference's unpack_audio_tokens layout",
          mine.shape == (1, 32, 2, 42) and np.array_equal(mine[0], theirs[0].numpy()),
          f"shape {mine.shape}")


def torch_from_numpy(array):
    import torch
    return torch.from_numpy(array)


def section_h3_noise() -> None:
    """G: the CPU noise tape - bit-stable, seed-sensitive, and drawn in the
    reference's order (pipeline.py L1169-1186), with the conditioning draws
    leading it exactly as _prepare_condition_rows does (L1170-1175)."""
    import numpy as np
    import torch
    from app.engine import h3_hybrid

    geometry = h3_hybrid.latent_geometry(22, 480, 832, 24.0)
    first = h3_hybrid.draw_initial_noise(1234, geometry)
    again = h3_hybrid.draw_initial_noise(1234, geometry)
    check("the tape is bit-stable per seed (CPU generator, no GPU)",
          np.array_equal(first["video_noise"], again["video_noise"])
          and np.array_equal(first["audio_noise"], again["audio_noise"]))
    other = h3_hybrid.draw_initial_noise(1235, geometry)
    check("the tape is seed-sensitive",
          not np.array_equal(first["video_noise"], other["video_noise"]))
    # the exact reference sequence, drawn by hand: video randn then the packed audio
    # randn, unpacked - byte for byte what pipeline.py L1172+L1186 produce
    generator = torch.Generator(device="cpu").manual_seed(1234)
    video = torch.randn((1, 24, 7, 30, 52), generator=generator, dtype=torch.float32,
                        device="cpu").numpy()
    packed = torch.randn((42 * 2, 32), generator=generator, dtype=torch.float32,
                         device="cpu").numpy()
    check("the staged tape equals the reference's own draw order",
          np.array_equal(first["video_noise"], video)
          and np.array_equal(first["audio_noise"], h3_hybrid.unpack_audio_rows(packed)))
    # conditioning shapes lead the tape: one randn per condition before the video draw
    cond_shape = (1, 24, 1, 30, 52)
    conditioned = h3_hybrid.draw_initial_noise(1234, geometry, [cond_shape, cond_shape])
    generator = torch.Generator(device="cpu").manual_seed(1234)
    cond0 = torch.randn(cond_shape, generator=generator, dtype=torch.float32, device="cpu").numpy()
    cond1 = torch.randn(cond_shape, generator=generator, dtype=torch.float32, device="cpu").numpy()
    video = torch.randn((1, 24, 7, 30, 52), generator=generator, dtype=torch.float32,
                        device="cpu").numpy()
    check("conditioning draws lead the tape in presentation order (first, then end)",
          np.array_equal(conditioned["condition_noises"][0], cond0)
          and np.array_equal(conditioned["condition_noises"][1], cond1)
          and np.array_equal(conditioned["video_noise"], video)
          and not np.array_equal(conditioned["video_noise"], first["video_noise"]))
    check("the drawn tape honours the geometry",
          first["video_noise"].shape == (1, 24, 7, 30, 52)
          and first["audio_noise"].shape == (1, 32, 2, 42)
          and first["video_noise"].dtype == np.dtype("<f4"))


def section_h3_prestage() -> None:
    """H: the pre-stage with the heavy parts injected (the noise draw, the flush, the tokenizer) - what it stages, what it refuses by
    name, and the handoff spec. No model runs: the core encodes the prompt, makes the pictures and decodes the clip."""
    import shutil
    import struct

    import numpy as np
    from PIL import Image

    from app.engine import engine_bridge, h3_hybrid, qwen_tokens
    from app.engine.ipc.native_client import ZethusCoreClient

    fixture = tokenizer_fixture()
    encoder = fixture / "qwen3vl.safetensors"
    order: list[str] = []
    refused_ids = [f"h3_refused_{index}" for index in range(7)]
    for job_id in [*refused_ids, "h3_pre_1", "h3_pre_bad", "h3_pre_core_tape", "h3_pre_fasth3", "h3_pre_first"]:
        shutil.rmtree(ROOT / "Temp" / "ipc_staging" / job_id, ignore_errors=True)

    def fake_draw(seed, geometry, condition_shapes=None):
        order.append("draw")
        return {"video_noise": np.full((1, 24, geometry["latent_t"], geometry["latent_h"], geometry["latent_w"]), 0.5, dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": []}

    def fake_flush(note=None):
        order.append("flush")
        return {"pipelines_released": 0, "gc_collected": True, "cache_emptied": False}

    job = {"job_id": "h3_pre_1", "model_id": H3_MODEL, "prompt": "a lantern festival at night", "resolution": "832x480",
           "frames": 22, "steps": 8, "seed": 1234}
    base = dict(emit=lambda e: None, draw=fake_draw, flush=fake_flush, staging_root=ROOT, encoder_file=encoder,
                core_capabilities=H3_STAGES)
    try:
        staged = h3_hybrid.h3_prestage(job, **base)
        directory = Path(staged["staging"]["dir"])
        ids = qwen_tokens.prompt_token_ids(encoder, job["prompt"])
        check("the pre-stage draws the tape, then flushes - in that order - and encodes nothing (the core encodes the prompt)",
              order == ["draw", "flush"], str(order))
        check("the staged tape files exist with the exact geometry",
              Path(staged["initial_video_noise_path"]).is_file()
              and staging.read_safetensors(staged["initial_video_noise_path"])["video_noise"].shape == (1, 24, 7, 30, 52)
              and staging.read_safetensors(staged["initial_audio_noise_path"])["audio_noise"].shape == (1, 32, 2, 42))
        check("nothing of the text is staged: the ids ride the job, and the directory holds the two tapes and the manifest only",
              staged["text_token_ids"] == ids
              and sorted(p.name for p in directory.iterdir()) == ["audio_noise.safetensors", "manifest.json", "video_noise.safetensors"]
              and "text_hidden_states_path" not in staged and "text_token_tags_path" not in staged and "text_cache" not in staged["staging"],
              str(sorted(p.name for p in directory.iterdir())))
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        check("the manifest names the job, the prompt, the seed, the geometry and the core's stages",
              manifest["job_id"] == "h3_pre_1" and manifest["prompt"] == job["prompt"] and manifest["seed"] == 1234
              and manifest["geometry"]["latent_t"] == 7 and manifest["geometry"]["audio_t"] == 42
              and manifest["text_stage"] == "core_qwen3vl" and manifest["decode_stage"] == "core" and manifest["tokens"] == len(ids)
              and manifest["token_ids_sha256"] == engine_bridge.text_token_ids_digest(ids),
              json.dumps({k: v for k, v in manifest.items() if k != "geometry"}))
        check("the pre-stage keeps no component (every stage is the core's), and veda resolves to auto on the wire",
              staged["hybrid_components"] == [] and staged["decode_outputs"] is True
              and staged["attention_mode"] == "auto" and staged["attention_requested"] == "veda"
              and manifest.get("attention_requested") == "veda" and manifest.get("attention_mode") == "auto",
              f"components {staged['hybrid_components']} / wire {staged.get('attention_mode')} / asked {staged.get('attention_requested')}")
        staged_fasth3 = h3_hybrid.h3_prestage({**job, "model_id": "fasth3-omni-8-step-v1-pruned_rank8_int8_convrot",
                                               "job_id": "h3_pre_fasth3"}, **base)
        check("a FastH3 Omni job rides the same pre-stage: vsa requested, auto on the wire",
              staged_fasth3["staging"]["family"] == "h3_fasth3_omni" and staged_fasth3["attention_requested"] == "vsa"
              and staged_fasth3["attention_mode"] == "auto"
              and json.loads((Path(staged_fasth3["staging"]["dir"]) / "manifest.json").read_text(encoding="utf-8"))["family"]
              == "h3_fasth3_omni",
              f"family {staged_fasth3['staging']['family']} / wire {staged_fasth3['attention_mode']}")
        shutil.rmtree(staged_fasth3["staging"]["dir"], ignore_errors=True)
        spec = ZethusCoreClient._generate_spec(ZethusCoreClient.__new__(ZethusCoreClient), {**job, **staged})
        check("the handoff spec carries the ids, both noise tapes, the attention mode and the request to decode - and no staged text",
              spec.get("text_token_ids", {}).get("inline_bytes") == struct.pack(f"<{len(ids)}i", *ids)
              and spec.get("initial_video_noise", {}).get("path") == staged["initial_video_noise_path"]
              and spec.get("initial_audio_noise", {}).get("path") == staged["initial_audio_noise_path"]
              and spec.get("attention_mode") == "auto" and spec.get("decode_outputs") is True
              and "text_hidden_states" not in spec and "text_token_tags" not in spec,
              json.dumps(spec, default=str)[:200])

        picture = fixture / "first.png"
        Image.new("RGB", (640, 360), (200, 120, 40)).save(picture)
        order.clear()
        pictured = h3_hybrid.h3_prestage({**job, "job_id": "h3_pre_first", "image_path": str(picture)}, **base)
        with_pictures = qwen_tokens.prompt_token_ids_with_pictures(encoder, job["prompt"], 1)
        pixels = Path(pictured["first_picture_rgb_path"]).read_bytes()
        check("a job with a first picture: the picture is staged as raw pixels at the job's size, the ids carry one placeholder, "
              "and no tape is staged (the core's picture stage draws it)",
              order == ["flush"] and len(pixels) == 832 * 480 * 3
              and pixels == h3_hybrid.picture_pixels(None, str(picture), width=832, height=480)
              and pictured["text_token_ids"] == with_pictures and qwen_tokens.IMAGE_PAD in with_pictures
              and "initial_video_noise_path" not in pictured and pictured["staging"]["picture_stage"] == "core"
              and [p["anchor"] for p in pictured["staging"]["pictures"]] == ["first"],
              f"order {order} pixels {len(pixels)} ids {len(with_pictures)}")
        shutil.rmtree(pictured["staging"]["dir"], ignore_errors=True)
        order.clear()
        core_tape = h3_hybrid.h3_prestage({**job, "job_id": "h3_pre_core_tape"},
                                          **{**base, "core_capabilities": {**H3_STAGES, "tape.h3": "e2e_verified"}})
        check("a core that draws the tape (tape.h3): nothing of the tape is staged, the ids still go, and the manifest says the core "
              "draws it",
              order == ["flush"] and "initial_video_noise_path" not in core_tape and core_tape["text_token_ids"] == ids
              and core_tape["staging"]["noise_tape"] == "core"
              and sorted(p.name for p in Path(core_tape["staging"]["dir"]).iterdir()) == ["manifest.json"],
              f"order {order} files {sorted(p.name for p in Path(core_tape['staging']['dir']).iterdir())}")
        shutil.rmtree(core_tape["staging"]["dir"], ignore_errors=True)

        def bad_draw(seed, geometry, shapes=None):
            return {"video_noise": np.zeros((1, 24, 3, 30, 52), dtype="<f4"), "audio_noise": np.zeros((1, 32, 2, 42), dtype="<f4"),
                    "condition_noises": []}

        try:
            h3_hybrid.h3_prestage({**job, "job_id": "h3_pre_bad"}, **{**base, "draw": bad_draw})
            check("a misaligned tape is refused rather than staged", False, "no error")
        except RuntimeError as exc:
            check("a misaligned tape is refused rather than staged",
                  h3_hybrid.H3_FAMILY in str(exc) and "shape" in str(exc), str(exc)[:90])
        try:
            h3_hybrid.h3_prestage({**job, "benchmark": True}, **base)
            check("a benchmark H3 job is refused the hybrid route", False, "not refused")
        except engine_bridge.HybridStagingRefused:
            check("a benchmark H3 job is refused the hybrid route", True)

        def without(*names: str) -> dict:
            return {key: value for key, value in H3_STAGES.items() if key not in names}

        for index, (label, capabilities, words, extra, needles) in enumerate((
            ("no text.qwen3vl", without("text.qwen3vl"), {}, {},
             ("text stage (text.qwen3vl)", "the connected core does not advertise it", "nothing on this side encodes text")),
            ("no pictures.h3, a job with a first picture", without("pictures.h3"), {}, {"image_path": str(picture)},
             ("pictures stage (pictures.h3)", "the connected core does not advertise it", "nothing on this side makes a job's pictures")),
            ("no decode.h3", without("decode.h3"), {}, {},
             ("decode stage (decode.h3)", "the connected core does not advertise it", "nothing on this side decodes a clip")),
            ("ZETHUS_QWEN_CORE=0", H3_STAGES, {"ZETHUS_QWEN_CORE": "0"}, {},
             ("text stage (text.qwen3vl)", "ZETHUS_QWEN_CORE=0 turns the core's stage off")),
            ("ZETHUS_H3_CORE_DECODE=0", H3_STAGES, {"ZETHUS_H3_CORE_DECODE": "0"}, {},
             ("decode stage (decode.h3)", "ZETHUS_H3_CORE_DECODE=0 turns the core's stage off")),
            ("a picture job whose size is not a multiple of 16", H3_STAGES, {}, {"image_path": str(picture), "resolution": "804x480"},
             ("multiple of 16 (804x480 is not)", "nothing on this side makes a job's pictures")),
            ("a prompt over the core's window", H3_STAGES, {}, {"prompt": "lantern " * 2100},
             ("is 2100 tokens, more than the core's window (2048)", "nothing on this side encodes text")),
        )):
            job_id = f"h3_refused_{index}"
            saved = {name: os.environ.get(name) for name in words}
            for name, value in words.items():
                os.environ[name] = value
            try:
                h3_hybrid.h3_prestage({**job, "job_id": job_id, **extra}, **{**base, "core_capabilities": capabilities})
                said, ok = "returned a result", False
            except engine_bridge.HybridStagingRefused as exc:
                said = str(exc)
                ok = all(needle in said for needle in needles) and not (ROOT / "Temp" / "ipc_staging" / job_id).exists()
            finally:
                for name, value in saved.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
            check(f"{label}: refused by name before anything is staged, and the reason says nothing on this side runs the stage", ok, said[:240])
        check("the worker's encoders, the conditioning latents and the two VAEs are gone from h3_hybrid, and the pre-stage stages inputs only",
              not [name for name in ("encode_prompt_standalone", "encode_conditioning_latents", "load_standalone_vaes", "h3_poststage",
                                     "_encode_prompt_worker", "_encode_prompt_via_child", "_run_h3_child", "native_video_decode")
                   if hasattr(h3_hybrid, name)]
              and not [name for name in ("_encode_text_hidden_states_worker", "_encode_text_via_child", "_encode_text_warm",
                                         "release_warm_encoders", "stack_text_states", "_hybrid_flush_policy")
                       if hasattr(engine_bridge, name)]
              and "_text_cache_" not in Path(h3_hybrid.__file__).read_text(encoding="utf-8"),
              "names still in the tree")
    finally:
        for job_id in [*refused_ids, "h3_pre_1", "h3_pre_bad", "h3_pre_core_tape"]:
            shutil.rmtree(ROOT / "Temp" / "ipc_staging" / job_id, ignore_errors=True)
        shutil.rmtree(fixture, ignore_errors=True)


def section_prestage_timing() -> None:
    """I, Z-112 item 4 (Cursor 19:38): the wall between route_selected and the core handoff is named per phase - the tokenize, the
    noise draw, the staging writes and the VRAM flush - and the dispatch adds the pipe connect."""
    import shutil

    from app.engine import h3_hybrid

    fixture = tokenizer_fixture()
    stages_root = ROOT

    def slow_draw(seed, geometry, shapes=None):
        time.sleep(0.03)
        return quiet_tape(seed, geometry, shapes)

    def slow_flush(note=None):
        time.sleep(0.02)
        return {"pipelines_released": 0, "gc_collected": True, "cache_emptied": False}

    job = {"job_id": "h3_pre_timing", "model_id": H3_MODEL, "prompt": "a paper lantern rises", "resolution": "832x480",
           "frames": 22, "steps": 8, "seed": 1234}
    base = dict(emit=lambda e: None, draw=slow_draw, flush=slow_flush, staging_root=stages_root,
                encoder_file=fixture / "qwen3vl.safetensors", core_capabilities=H3_STAGES)
    try:
        staged = h3_hybrid.h3_prestage(job, **base)
        breakdown = staged.get("prestage_breakdown") or {}
        phases = breakdown.get("phases_ms") or {}
        check("the h3 prestage attaches a per-phase breakdown with the schema tag, and names no encode",
              breakdown.get("schema") == "zethus.prestage_breakdown/1"
              and set(phases) == {"tokenize_ms", "noise_draw_ms", "stage_write_ms", "flush_ms"}
              and breakdown.get("subshares_ms") == {},
              json.dumps(breakdown))
        check("noise_draw_ms is the measured wall of the draw call", phases.get("noise_draw_ms", 0.0) >= 30.0,
              f"noise_draw_ms {phases.get('noise_draw_ms')}")
        check("the flush phase measures the injected flush's own wall", phases.get("flush_ms", 0.0) >= 20.0,
              f"flush_ms {phases.get('flush_ms')}")
        check("the breakdown total covers every named phase",
              # each phase is rounded to 0.1 ms on its own, so the named sum can pass the total by up to half a step per phase
              breakdown.get("total_ms", 0.0) >= sum(phases.values()) - 0.05 * (len(phases) + 1),
              f"total {breakdown.get('total_ms')} vs named sum {round(sum(phases.values()), 1)}")
        staged_tape = h3_hybrid.h3_prestage(job, **{**base, "core_capabilities": {**H3_STAGES, "tape.h3": "e2e_verified"}})
        tape_breakdown = staged_tape.get("prestage_breakdown") or {}
        tape_phases = tape_breakdown.get("phases_ms") or {}
        check("a job whose tape the core draws names no noise draw, and its total still covers what it names",
              set(tape_phases) == {"tokenize_ms", "stage_write_ms", "flush_ms"}
              and tape_breakdown.get("total_ms", 0.0) >= sum(tape_phases.values()) - 0.05 * (len(tape_phases) + 1),
              json.dumps(tape_breakdown))
        for directory in (staged.get("staging", {}).get("dir"), staged_tape.get("staging", {}).get("dir")):
            if directory:
                shutil.rmtree(directory, ignore_errors=True)
    finally:
        shutil.rmtree(fixture, ignore_errors=True)


def section_z185_demote() -> None:
    """J, Z-185 commit 1: the demote mechanism. ``PipelineCache.demote()`` frees the VRAM
    blocks through the manager's ``unload_all`` while the host weights and the cache key
    stay; the flush carries a policy and reports the one it ran."""
    from app.engine import engine_bridge

    class FakeOffload:
        def __init__(self, fail=False, no_unload=False):
            self.calls: list[str] = []
            self._fail, self._no_unload = fail, no_unload

        def unload_all(self):
            if self._no_unload:
                raise AttributeError("no unload_all here")
            self.calls.append("unload_all")
            if self._fail:
                raise RuntimeError("manager refused")

        def release(self):
            self.calls.append("release")

    class Holder(engine_bridge.PipelineCache):
        def __init__(self, offloadobj):
            super().__init__()
            self.key = "ltx25_distilled"
            self.handle = {"offloadobj": offloadobj}

    # a healthy demote: VRAM freed through the manager, key + handle intact, release not called
    off = FakeOffload()
    cache = Holder(off)
    engine_bridge.PipelineCache.demote(cache)
    check("demote calls the manager's unload_all and keeps the cache key and handle",
          off.calls == ["unload_all"] and cache.key == "ltx25_distilled"
          and cache.handle is not None, str(off.calls))
    engine_bridge.PipelineCache.demote(cache)
    check("demote is repeatable on the same resident handle",
          off.calls == ["unload_all", "unload_all"], str(off.calls))
    # refusals: no handle, manager raises, manager without unload_all
    empty = engine_bridge.PipelineCache()
    check("demote on an empty cache is False", engine_bridge.PipelineCache.demote(empty) is False)
    broken = Holder(FakeOffload(fail=True))
    check("a manager that refuses to unload reads as not-demoted",
          engine_bridge.PipelineCache.demote(broken) is False and broken.key is not None)
    legacy = Holder(FakeOffload(no_unload=True))
    check("a manager without unload_all is not demoted and nothing is torn down",
          engine_bridge.PipelineCache.demote(legacy) is False and legacy.handle is not None)

    # release_all under both policies
    demotable = Holder(FakeOffload())
    releasable = Holder(FakeOffload())
    engine_bridge.PipelineCache._instances = {demotable, releasable}
    facts = engine_bridge.PipelineCache.release_all(policy="demote")
    check("release_all(demote) demotes without clearing keys",
          facts["demoted"] == 2 and facts["released"] == 0
          and demotable.key is not None and releasable.key is not None, json.dumps(facts))
    facts = engine_bridge.PipelineCache.release_all(policy="full")
    check("release_all(full) releases and clears",
          facts["released"] == 2 and demotable.key is None and releasable.handle is None,
          json.dumps(facts))
    engine_bridge.PipelineCache._instances = set()

    # the real flush under both policies (torch imports, cuda absent on the probe box)
    facts = engine_bridge._flush_worker_vram(policy="demote")
    check("the real flush reports the policy it ran",
          facts["policy"] == "demote" and "pipelines_demoted" in facts
          and facts["gc_collected"] is True, json.dumps(facts))
    facts = engine_bridge._flush_worker_vram()
    check("the flush default stays full (every pre-Z-185 caller's meaning)",
          facts["policy"] == "full" and "pipelines_released" in facts, json.dumps(facts))

    # Z-819 (ruling 921/922) retired the demote CHOICE ("ALL NATIVE, NO HYBRID"), and the worker's pre-stage that would have made it
    # is gone (handoff 2026-12-20): every flush before the core runs the full policy. The mechanism is still in the tree, pinned above.
    check("the demote floor is the config constant the D6 lifecycle shares",
          isinstance(engine_bridge.config.HOST_RAM_MIN_FREE_GB, float)
          and engine_bridge.config.HOST_RAM_MIN_FREE_GB > 0)


def section_h3_dispatch() -> None:
    """K: an H3 row labelled hybrid, through the mock core. The decision carries the manifest's split; the pre-stage stages the
    inputs before the handoff; the core is asked to decode; the post-stage only muxes; the receipt says native."""
    import shutil
    import struct

    from app.engine import engine_bridge, h3_hybrid, qwen_tokens
    from app.engine.ipc import mock_core, routing

    fixture = tokenizer_fixture()
    encoder = fixture / "qwen3vl.safetensors"
    manifest = ROOT / "Temp" / "h3_hybrid_routes.json"
    manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                    "routes": [{"family": "h3_fl2va", "capability_cell": HOST_CELL, "mode": "hybrid",
                                                "hybrid_components": ["text_encoder", "video_vae", "audio_vae"],
                                                "accepts": {"kind": "h3_staged"},
                                                "qualification": "e2e_verified", "reason": "probe h3 hybrid"}]}), encoding="utf-8")
    os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
    real_prestage, real_poststage = engine_bridge.hybrid_prestage, h3_hybrid.h3_poststage_core
    real_ttl = routing.CORE_CAPS_TTL_S
    muxed: list[dict] = []

    def prestage(job, *, emit, core_capabilities=None, **_more):    # the real pre-stage; the seam's own view of the core is kept
        return h3_hybrid.h3_prestage(job, emit=emit, draw=quiet_tape,
                                     flush=lambda note=None: {"pipelines_released": 0, "gc_collected": True, "cache_emptied": False},
                                     staging_root=ROOT, encoder_file=encoder, core_capabilities=core_capabilities)

    def poststage(job, result, **kwargs):
        return real_poststage(job, result, finalize=mux_double(muxed), staging_root=ROOT, **kwargs)

    engine_bridge.hybrid_prestage = prestage
    h3_hybrid.h3_poststage_core = poststage
    try:
        def start(capabilities: dict, **mock_more) -> mock_core.MockZethusCore:
            routing.reset_core_caps_cache()
            mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities=capabilities,
                                            steps=2, step_seconds=0.02, **mock_more)
            mock.start()
            return mock

        mock = start({"model.h3_fl2va": "e2e_verified", **H3_STAGES}, decode_outputs=True, decoded_dir=str(fixture))
        try:
            check("the mock core answers its handshake, with the three stages",
                  all(await_handshake(H3_STAGES).get(stage) == "e2e_verified" for stage in H3_STAGES))
            events: list[dict] = []
            job = {"job_id": "h3_dispatch_1", "model_id": H3_MODEL, "prompt": "rain on neon glass", "resolution": "832x480",
                   "frames": 22, "steps": 2, "seed": 1234}
            result = engine_bridge.dispatch_generate(job, emit=events.append, hardware=dict(AMD))
            route = next(e for e in events if e.get("event") == "route_selected")["route"]
            check("the decision carries the manifest's own component split, and its reason says none of it runs on the Python worker",
                  route["mode"] == "hybrid" and route["hybrid_components"] == ["text_encoder", "video_vae", "audio_vae"]
                  and "none of them runs on the Python worker" in route["reason"], route["reason"][:170])
            spec = mock.received_specs[-1]
            ids = qwen_tokens.prompt_token_ids(encoder, job["prompt"])
            check("the core received the ids, both noise tapes, a servable attention mode and the request to decode - no staged text",
                  spec.get("text_token_ids", {}).get("inline_bytes") == struct.pack(f"<{len(ids)}i", *ids)
                  and spec.get("initial_video_noise", {}).get("path", "").endswith("video_noise.safetensors")
                  and spec.get("initial_audio_noise", {}).get("path", "").endswith("audio_noise.safetensors")
                  and spec.get("attention_mode") in ("auto", "flash", "sdpa") and spec.get("attention_mode") != "veda"
                  and spec.get("decode_outputs") is True and "text_token_tags" not in spec and "text_hidden_states" not in spec,
                  json.dumps({k: spec.get(k) for k in ("initial_video_noise", "attention_mode", "decode_outputs")}, default=str)[:200])
            routes = result.get("component_routes") or {}
            check("the receipt says native - every stage ran in the core - and names no worker route",
                  result is not None and result.get("execution_mode") == "native" and result.get("hybrid_components") == []
                  and routes.get("video_vae") == "native" and routes.get("audio_vae") == "native"
                  and "python_compatibility" not in routes.values() and "text_encoder" not in routes
                  and (result.get("poststage") or {}).get("source") == "core",
                  json.dumps({k: result.get(k) for k in ("execution_mode", "hybrid_components", "component_routes")})[:200])
            check("the post-stage muxed what the core decoded (22 frames and its waveform at 32 kHz) and decoded nothing here",
                  muxed == [{"job_id": "h3_dispatch_1", "frames": 22, "samples": round(22 / 24.0 * 32000) + 4000, "rate": 32000}],
                  json.dumps(muxed))
            breakdown = result.get("prestage_breakdown") or {}
            check("the dispatch receipt carries the named prestage wall and the pipe connect",
                  breakdown.get("schema") == "zethus.prestage_breakdown/1"
                  and set(breakdown.get("phases_ms") or {}) == {"tokenize_ms", "noise_draw_ms", "stage_write_ms", "flush_ms"}
                  and isinstance(breakdown.get("core_connect_ms"), (int, float)) and breakdown["core_connect_ms"] >= 0.0,
                  json.dumps(breakdown))
        finally:
            mock.stop()

        # a core that answers with latents alone was not the one that advertised decode.h3
        mock = start({"model.h3_fl2va": "e2e_verified", **H3_STAGES})
        try:
            await_handshake(H3_STAGES)
            events = []
            try:
                engine_bridge.dispatch_generate({"job_id": "h3_dispatch_latents", "model_id": H3_MODEL, "prompt": "rain on neon glass",
                                                 "resolution": "832x480", "frames": 22, "steps": 1, "seed": 1234},
                                                emit=events.append, hardware=dict(AMD))
                got = "returned a result"
            except RuntimeError as exc:
                got = str(exc)
            check("a core that answers with latents alone fails the job by name, instead of returning a latent as if it were a video",
                  "the job asked the core to decode the clip but the core returned output_video_frames={}" in got, got[:170])
        finally:
            mock.stop()
            shutil.rmtree(ROOT / "Temp" / "ipc_staging" / "h3_dispatch_latents", ignore_errors=True)

        # a stage the connected core does not take: the job ends in the pre-stage and nothing reaches the core
        mock = start({"model.h3_fl2va": "e2e_verified", **{k: v for k, v in H3_STAGES.items() if k != "decode.h3"}})
        try:
            await_handshake(H3_STAGES)
            events = []
            try:
                engine_bridge.dispatch_generate({"job_id": "h3_dispatch_nodecode", "model_id": H3_MODEL, "prompt": "rain on neon glass",
                                                 "resolution": "832x480", "frames": 22, "steps": 1, "seed": 1234},
                                                emit=events.append, hardware=dict(AMD))
                got = "returned a result"
            except engine_bridge.HybridStagingRefused as exc:
                got = str(exc)
            check("a core that does not take decode.h3: the job ends in the pre-stage, by name, and nothing reaches the core",
                  "decode stage (decode.h3)" in got and "the connected core does not advertise it" in got
                  and "nothing on this side decodes a clip" in got and not mock.received_specs, got[:220])
        finally:
            mock.stop()
    finally:
        engine_bridge.hybrid_prestage = real_prestage
        h3_hybrid.h3_poststage_core = real_poststage
        os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
        manifest.unlink(missing_ok=True)
        routing.CORE_CAPS_TTL_S = real_ttl
        routing.reset_core_caps_cache()
        shutil.rmtree(ROOT / "Temp" / "ipc_staging" / "h3_dispatch_1", ignore_errors=True)
        shutil.rmtree(fixture, ignore_errors=True)


def section_z241_staging_release() -> None:
    """L, Z-241: a job's staging directory is gone when the job ends, the janitor ages out
    the gateway's own orphans and nothing else, and no job id reaches outside
    ``Temp/ipc_staging``.

    The staging helpers run on a scratch root. The dispatch cases run against a second
    scratch root that stands in for ``config.WORKSPACE_ROOT``, so the janitor and the
    release all see only what this section made - the probe never sweeps or
    caches in the real tree."""
    import inspect
    import shutil
    import tempfile
    import numpy as np
    from app import config
    from app.engine import engine_bridge, h3_hybrid
    from app.engine.ipc import mock_core, routing
    from app.engine.ipc.native_client import ZethusCoreClient

    now = time.time()
    day = 86400.0
    scratch = Path(tempfile.mkdtemp(prefix="z241_helpers_", dir=str(ROOT / "Temp")))
    scratch2 = Path(tempfile.mkdtemp(prefix="z241_root_", dir=str(ROOT / "Temp")))
    try:
        # ---- the helpers --------------------------------------------------------------
        base = staging.stage_root(scratch)
        cache = scratch / "cache"
        cache.mkdir(parents=True)
        (scratch / "Temp").mkdir(exist_ok=True)

        def make(name: str, age_s: float, files: dict, link: str | None = None) -> bool:
            """A job directory aged ``age_s``; ``link`` makes one file a hard link of a cache
            entry, as the text cache does. True when the filesystem really linked it."""
            directory = base / name
            directory.mkdir(parents=True, exist_ok=True)
            for filename, size in files.items():
                (directory / filename).write_bytes(b"x" * size)
            linked = False
            if link:
                entry = cache / link
                entry.write_bytes(b"c" * 2000)
                try:
                    os.link(entry, directory / "linked.safetensors")
                    linked = True
                except OSError:
                    shutil.copy2(entry, directory / "linked.safetensors")
            for path in [*directory.iterdir(), directory]:
                os.utime(path, (now - age_s, now - age_s))
            return linked

        files_a = {"text_hidden_states.safetensors": 1000, "manifest.json": 120}
        linked_a = make("zethus_job_a", 0, files_a, link="entry_a")
        facts = staging.remove_stage_dir(scratch, "zethus_job_a")
        check("removing a job's staging says what went and what it really freed: the file the "
              "text cache also links frees nothing",
              facts.get("removed") is True and facts.get("files") == 3
              and facts.get("bytes") == 1000 + 120 + 2000
              and facts.get("freed_bytes") == 1000 + 120 + (0 if linked_a else 2000)
              and not (base / "zethus_job_a").exists(),
              json.dumps({k: facts.get(k) for k in ("files", "bytes", "freed_bytes", "removed")}
                         ) + f", hard-linked: {linked_a}")
        check("the cache entry keeps its bytes after its job's directory is removed",
              (cache / "entry_a").read_bytes() == b"c" * 2000)
        check("a job that staged nothing (a legacy or native job) releases to nothing",
              staging.remove_stage_dir(scratch, "zethus_job_never_staged") == {}
              and staging.remove_stage_dir(scratch, "unnamed") == {})
        sentinel = scratch / "Temp" / "z241_sentinel"
        sentinel.mkdir(parents=True, exist_ok=True)
        (sentinel / "keep.txt").write_text("keep", encoding="utf-8")
        refused = {bad: staging.remove_stage_dir(scratch, bad)
                   for bad in ("..", ".", "", "a/b", "a\\b", "C:evil", "../z241_sentinel",
                               str(sentinel))}
        check("a job id that is not one plain directory name is refused and nothing outside "
              "Temp/ipc_staging is touched (../z241_sentinel names a real sibling)",
              all("refused" in outcome for outcome in refused.values())
              and (sentinel / "keep.txt").is_file() and base.is_dir(),
              json.dumps(sorted(k for k, v in refused.items() if "refused" not in v)))

        linked_old = make("zethus_job_old", 2 * day, files_a, link="entry_old")
        make("zethus_job_young", 3600, {"manifest.json": 120})
        make("zethus_job_keep", 2 * day, {"manifest.json": 120})
        make("h3-e2e", 30 * day, {"text_context.safetensors": 500})
        stray = base / "stray.txt"
        stray.write_bytes(b"s")
        os.utime(stray, (now - 30 * day, now - 30 * day))
        make("zethus_job_hit", 5 * day, {"manifest.json": 120}, link="entry_hit")
        os.utime(base / "zethus_job_hit", (now, now))     # a cache hit: old linked files, a fresh directory
        window = dict(prefix="zethus_job_", max_age_s=day, keep=("zethus_job_keep",), now=now)
        dry = staging.sweep_stale(scratch, dry_run=True, **window)
        check("the janitor's dry run names the one aged gateway directory and removes nothing",
              [item["name"] for item in dry["removed"]] == ["zethus_job_old"]
              and dry["dry_run"] is True and (base / "zethus_job_old").is_dir(),
              json.dumps([item["name"] for item in dry["removed"]]))
        swept = staging.sweep_stale(scratch, **window)
        survivors = ("zethus_job_young", "zethus_job_keep", "zethus_job_hit", "h3-e2e", "stray.txt")
        check("the janitor removes the aged gateway directory and keeps a running job's, a young "
              "one, a cache hit's (old linked files, fresh directory), the hand-named reference "
              "states and a loose file",
              [item["name"] for item in swept["removed"]] == ["zethus_job_old"]
              and not (base / "zethus_job_old").exists()
              and all((base / name).exists() for name in survivors)
              and swept["scanned"] == 5 and swept["kept_young"] == 2 and swept["kept_other"] == 2
              and not swept["failed"], json.dumps({k: swept[k] for k in
                                                   ("scanned", "kept_young", "kept_other")}))
        check("the janitor counts only the bytes it freed, and the cache entry survives it",
              swept["freed_bytes"] == 1000 + 120 + (0 if linked_old else 2000)
              and (cache / "entry_old").read_bytes() == b"c" * 2000, str(swept["freed_bytes"]))
        nowhere = staging.sweep_stale(scratch / "never_staged", prefix="zethus_job_", now=now)
        check("a root that never staged anything sweeps to nothing, without an error",
              nowhere["scanned"] == 0 and nowhere["removed"] == [] and nowhere["failed"] == [])
        check("keep_requested follows ZETHUS_KEEP_H3_STAGING and the H3 post-stage asks the same function",
              _keep_env_cases(staging) and "staging.keep_requested()"
              in (Path(h3_hybrid.__file__).read_text(encoding="utf-8")))

        # ---- the dispatch, through the mock core --------------------------------------
        token = f"z241{os.getpid()}t{int(time.time() * 1000) % 100000000}"
        h3_model = H3_MODEL
        ltx_model = LTX_MODEL
        hardware = dict(AMD)
        manifest = ROOT / "Temp" / "z241_routes.json"
        manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
            "routes": [{"family": "ltx25_distilled", "capability_cell": HOST_CELL,
                        "mode": "hybrid", "hybrid_components": ["text_encoder"],
                        "accepts": {"kind": "two_stage", "adapters": True},
                        "qualification": "e2e_verified", "reason": "probe z241 ltx"},
                       {"family": "h3_fl2va", "capability_cell": HOST_CELL,
                        "mode": "hybrid",
                        "hybrid_components": ["text_encoder", "video_vae", "audio_vae"],
                        "accepts": {"kind": "h3_staged"},
                        "qualification": "e2e_verified", "reason": "probe z241 h3"}]}),
            encoding="utf-8")
        stage2 = staging.stage_root(scratch2)
        fixture = tokenizer_fixture()

        def cpu_flush(note=None, policy="full"):
            return {"policy": policy, "pipelines_released": 0, "pipelines_demoted": 0,
                    "pipelines_skipped": 0, "gc_collected": True, "cache_emptied": False}

        real_prestage, real_text = engine_bridge.hybrid_prestage, engine_bridge.core_text_prestage
        real_poststage = h3_hybrid.h3_poststage_core

        def poststage(job, result, **kwargs):               # the real post-stage; only the mux is doubled (no ffmpeg on this box)
            return real_poststage(job, result, finalize=mux_double([]), staging_root=scratch2, **kwargs)

        def prestage(job, *, emit, core_capabilities=None, **_more):   # H3: the real pre-stage; draw, flush and tokenizer injected
            return real_prestage(job, emit=emit, draw=quiet_tape, flush=cpu_flush, staging_root=scratch2,
                                 encoder_file=fixture / "qwen3vl.safetensors", core_capabilities=core_capabilities)

        def token_stage(job, *, emit, **_more):             # LTX: the core's text stage stages nothing
            return {"text_token_ids": [1, 2, 3], "hybrid_components": [], "flush": cpu_flush(),
                    "staging": {"family": "ltx25_distilled", "text_stage": "probe_tokens", "tokens": 3},
                    "prestage_breakdown": {"phases_ms": {"tokenize_ms": 0.0}, "total_ms": 0.0}}

        handoff: dict = {}
        real_run = ZethusCoreClient.run_generate

        def spying_run(self, job, **kwargs):
            path = job.get("initial_video_noise_path")
            here = bool(path) and Path(path).is_file()
            handoff.update({"present": here, "nlink": os.stat(path).st_nlink if here else 0,
                            "bytes": os.stat(path).st_size if here else 0})
            return real_run(self, job, **kwargs)

        real_connect = inspect.getattr_static(ZethusCoreClient, "connect")   # the classmethod itself
        real_root = config.WORKSPACE_ROOT
        real_caps_ttl = routing.CORE_CAPS_TTL_S
        keep_before = os.environ.get("ZETHUS_KEEP_H3_STAGING")
        os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
        os.environ.pop("ZETHUS_KEEP_H3_STAGING", None)
        config.WORKSPACE_ROOT = scratch2
        routing.reset_core_caps_cache()
        engine_bridge.hybrid_prestage = prestage
        engine_bridge.core_text_prestage = token_stage
        h3_hybrid.h3_poststage_core = poststage
        ZethusCoreClient.run_generate = spying_run
        try:
            mock = mock_core.MockZethusCore(
                P.control_endpoint(), P.event_endpoint(),
                capabilities={"model.ltx25_distilled": "e2e_verified", "text.gemma4": "e2e_verified",
                              "model.h3_fl2va": "e2e_verified", **H3_STAGES}, steps=2, step_seconds=0.02,
                decode_outputs=True, decoded_dir=str(scratch2))
            mock.start()
            time.sleep(0.2)
            # Z-572: pin the core-capabilities answer for the whole section. routing caches the handshake for
            # CORE_CAPS_TTL_S (5 s) and a cache older than that is re-read through ZethusCoreClient.connect,
            # which case (c) replaces with a refusal: on a busy host the dispatches before (c) take longer than
            # the TTL, the re-read goes through the refusal, "no core" is cached, and every later dispatch
            # returns None (the legacy route) instead of raising. The handshake is also asked here with a generous
            # timeout (the default 0.5 s misses under load and caches that miss for 5 s the same way).
            caps_seen = await_handshake(H3_STAGES)
            check("the mock core answers its handshake before the dispatch cases, and the answer is pinned",
                  bool(caps_seen) and caps_seen.get("model.ltx25_distilled") == "e2e_verified", str(caps_seen))
            try:
                def h3_job(name: str, prompt: str = "rain on neon glass") -> dict:
                    return {"job_id": f"{token}_{name}", "model_id": h3_model, "prompt": prompt,
                            "resolution": "832x480", "frames": 22, "steps": 2, "seed": 1234}

                def ltx_job(name: str, prompt: str) -> dict:
                    return {"job_id": f"{token}_{name}", "model_id": ltx_model, "prompt": prompt,
                            "negative_prompt": "blurry", "resolution": "640x384", "steps": 2,
                            "camera_motion": "static"}

                def run(job: dict) -> dict:
                    return engine_bridge.dispatch_generate(job, emit=lambda event: None,
                                                           hardware=hardware)

                # (a) a job that stages its inputs: staged, handed to the core, then released
                job_a = h3_job("a", f"rain on neon glass {token}")
                result = run(job_a)
                released = result.get("staging_released") or {}
                check("an H3 job's staging is there while the core runs and gone when the job ends, and the receipt says so",
                      handoff.get("present") is True and handoff.get("bytes", 0) > 0
                      and not (stage2 / job_a["job_id"]).exists()
                      and result.get("staging_cleaned") is True
                      and (result.get("staging") or {}).get("dir") == str(stage2 / job_a["job_id"]),
                      json.dumps({"handoff": handoff, "staging_cleaned": result.get("staging_cleaned"),
                                  "released": {k: released.get(k) for k in ("files", "bytes", "freed_bytes")}}))

                # (c) a job that fails or is cancelled leaves nothing behind either
                def refuse_connect(*args, **kwargs):
                    raise RuntimeError("no core to connect to")

                # The dispatch reads the connected core's capabilities live for every job (never a cached answer), so the swap
                # below is seen by this job's route itself: the job ends at the dispatch by the route's reason, and nothing is staged.
                ZethusCoreClient.connect = staticmethod(refuse_connect)
                try:
                    run(h3_job("c1", f"unreachable {token}"))
                    check("a job whose core cannot be reached fails", False, "did not raise")
                except (RuntimeError, P.NativeCoreUnavailable) as exc:
                    check("a job whose core cannot be reached fails, and its staging is released",
                          ("no core" in str(exc) or "no connected core" in str(exc)) and not (stage2 / f"{token}_c1").exists(),
                          f"{type(exc).__name__}: {exc}")
                finally:
                    ZethusCoreClient.connect = real_connect

                def cancelled_run(self, job, **kwargs):
                    assert (stage2 / job["job_id"]).is_dir()      # staged by then
                    raise engine_bridge.GenerationCancelled("cancelled mid-run")

                ZethusCoreClient.run_generate = cancelled_run
                try:
                    run(h3_job("c2", f"cancelled {token}"))
                    check("a cancelled job raises", False, "did not raise")
                except engine_bridge.GenerationCancelled:
                    check("a cancelled job leaves no staging behind",
                          not (stage2 / f"{token}_c2").exists())
                finally:
                    ZethusCoreClient.run_generate = spying_run

                # (d) the diagnostic keep switch retains the directory and the result names it
                os.environ["ZETHUS_KEEP_H3_STAGING"] = "1"
                try:
                    kept = run(h3_job("d", f"keep {token}"))
                finally:
                    os.environ.pop("ZETHUS_KEEP_H3_STAGING", None)
                check("ZETHUS_KEEP_H3_STAGING keeps the job's staging and the result says which",
                      (stage2 / f"{token}_d").is_dir()
                      and (kept.get("staging_retained") or {}).get("dir") == str(stage2 / f"{token}_d")
                      and "staging_cleaned" not in kept)
                shutil.rmtree(stage2 / f"{token}_d", ignore_errors=True)

                # (e) a failed H3 decode keeps its directory: the core's output latents are in it
                def failing_poststage(job, result, **kwargs):
                    raise RuntimeError("the VAE decode failed")

                h3_hybrid.h3_poststage_core = failing_poststage
                try:
                    run(h3_job("e", "p"))
                    check("a failed H3 decode raises", False, "did not raise")
                except RuntimeError as exc:
                    check("a failed H3 decode keeps its staging for the receipt (h3_poststage_core's "
                          "rule), where a failed job's was released",
                          "VAE decode failed" in str(exc)
                          and (stage2 / f"{token}_e").is_dir()
                          and any((stage2 / f"{token}_e").iterdir()), str(exc))
                finally:
                    h3_hybrid.h3_poststage_core = poststage
                shutil.rmtree(stage2 / f"{token}_e", ignore_errors=True)

                # (f) the janitor reaches the dispatch: an old gateway directory is gone, a
                # hand-named old one stays, and the result names what the janitor did
                orphan = stage2 / "zethus_job_z241_orphan"
                orphan.mkdir(parents=True)
                (orphan / "video_noise.safetensors").write_bytes(b"o" * 4096)
                reference = stage2 / "z241-reference-states"
                reference.mkdir()
                (reference / "text_context.safetensors").write_bytes(b"r" * 64)
                for path in (orphan / "video_noise.safetensors", orphan,
                             reference / "text_context.safetensors", reference):
                    os.utime(path, (now - 3 * day, now - 3 * day))
                running = stage2 / "zethus_job_z241_running"       # a gateway job still in flight
                running.mkdir()
                (running / "video_noise.safetensors").write_bytes(b"j" * 64)
                swept_result = run(ltx_job("f", f"janitor {token}"))
                janitor = swept_result.get("staging_janitor") or {}
                check("a dispatch sweeps the gateway's aged orphan, spares a hand-named reference "
                      "directory and a young gateway job, and the result names what it freed",
                      not orphan.exists() and reference.is_dir() and running.is_dir()
                      and janitor.get("removed") == 1 and janitor.get("freed_bytes") == 4096
                      and not (stage2 / f"{token}_f").exists(), json.dumps(janitor))
                quiet = run(ltx_job("g", f"nothing to sweep {token}"))
                check("a dispatch with nothing to sweep says nothing about a janitor",
                      "staging_janitor" not in quiet)
            finally:
                mock.stop()
        finally:
            ZethusCoreClient.run_generate = real_run
            ZethusCoreClient.connect = real_connect
            engine_bridge.hybrid_prestage = real_prestage
            engine_bridge.core_text_prestage = real_text
            h3_hybrid.h3_poststage_core = real_poststage
            config.WORKSPACE_ROOT = real_root
            routing.CORE_CAPS_TTL_S = real_caps_ttl
            routing.reset_core_caps_cache()
            os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
            if keep_before is None:
                os.environ.pop("ZETHUS_KEEP_H3_STAGING", None)
            else:
                os.environ["ZETHUS_KEEP_H3_STAGING"] = keep_before
            manifest.unlink(missing_ok=True)
            shutil.rmtree(fixture, ignore_errors=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(scratch2, ignore_errors=True)


def _keep_env_cases(staging_module) -> bool:
    """staging.keep_requested() against the three truthy spellings, two falsy ones and unset."""
    before = os.environ.get("ZETHUS_KEEP_H3_STAGING")
    try:
        seen = {}
        for value in ("1", "true", "YES", "0", "no", ""):
            os.environ["ZETHUS_KEEP_H3_STAGING"] = value
            seen[value] = staging_module.keep_requested()
        os.environ.pop("ZETHUS_KEEP_H3_STAGING", None)
        seen[None] = staging_module.keep_requested()
        return seen == {"1": True, "true": True, "YES": True, "0": False, "no": False,
                        "": False, None: False}
    finally:
        if before is None:
            os.environ.pop("ZETHUS_KEEP_H3_STAGING", None)
        else:
            os.environ["ZETHUS_KEEP_H3_STAGING"] = before


def section_w4a8_families() -> None:
    """N, the W4A8 exports: two more families, each its own, resolved by its own file and never taken for the int8 family it exports.

    ``resolve_family`` answers with the first family that has a token in the id, and "fasth3_omni" is inside "h3_fasth3_omni_w4a8", so the W4A8 specs
    come first in the table; the hybrid list in ``h3_hybrid`` (which engine_bridge imports, so it cannot read engine_bridge's at import time) is the
    list engine_bridge names; both W4A8 families have the attention their int8 twins have.
    """
    from app import config
    from app.engine import engine_bridge as eb, h3_hybrid

    stems = {
        "minimax_h3_fl2va_pruned_w4a8_mixed": "h3_fl2va_w4a8",
        "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed": "h3_fasth3_omni_w4a8",
        "h3_fl2va_w4a8": "h3_fl2va_w4a8",
        "h3_fasth3_omni_w4a8": "h3_fasth3_omni_w4a8",
        "minimax_h3_ref2va_pruned_w4a8_mixed": "h3_ref2va_w4a8",
        "minimax_h3_ref2va_pruned_int8_convrot": "h3_ref2va",
        "h3_ref2va_w4a8": "h3_ref2va_w4a8",
        "h3_ref2va": "h3_ref2va",
        "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot": "h3_fasth3_omni",
        "h3_fasth3_omni": "h3_fasth3_omni",
        "MiniMax-H3-FL2VA_int8_convrot": "h3_fl2va",
        "10Eros_Max_H3_FL2VA-NVFP4-HQ": "h3_eros",
    }
    for stem, family in stems.items():
        got = eb.resolve_family(stem)
        check(f"{stem} is {family}", got == family, str(got))
    check("the two W4A8 specs name the transformer files the manifests name",
          eb.FAMILY_SPECS["h3_fl2va_w4a8"]["files"]["transformer"] == "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors"
          and eb.FAMILY_SPECS["h3_fasth3_omni_w4a8"]["files"]["transformer"] == "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors")
    check("the hybrid handoff list of h3_hybrid is the one engine_bridge names",
          tuple(h3_hybrid.H3_HYBRID_FAMILIES) == tuple(eb.H3_HYBRID_STAGE_FAMILIES),
          f"{h3_hybrid.H3_HYBRID_FAMILIES} vs {eb.H3_HYBRID_STAGE_FAMILIES}")
    check("every family that takes the core's text stage takes the hybrid handoff",
          set(eb.H3_CORE_TEXT_FAMILIES) <= set(eb.H3_HYBRID_STAGE_FAMILIES))
    check("FastH3 Omni in either file is the FastH3 student", eb.FASTH3_FAMILIES == ("h3_fasth3_omni", "h3_fasth3_omni_w4a8"))
    check("the Ref2VA model in either file is the Ref2VA model, which the loader builds in reference mode (and neither is a FastH3 student)",
          eb.REF2VA_FAMILIES == ("h3_ref2va", "h3_ref2va_w4a8") and not set(eb.REF2VA_FAMILIES) & set(eb.FASTH3_FAMILIES))
    check("the two Ref2VA specs name the transformer files the manifest and the checkpoint folder have, and carry no predictor",
          eb.FAMILY_SPECS["h3_ref2va_w4a8"]["files"]["transformer"] == "minimax_h3_ref2va_pruned_w4a8_mixed.safetensors"
          and eb.FAMILY_SPECS["h3_ref2va"]["files"]["transformer"] == "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
          and all("veda_predictor" not in eb.FAMILY_SPECS[f]["files"] for f in eb.REF2VA_FAMILIES))
    check("only the W4A8 Ref2VA file is a family the core runs: the int8 one is the worker's (the anchor)",
          "h3_ref2va_w4a8" in eb.H3_HYBRID_STAGE_FAMILIES and "h3_ref2va" not in eb.H3_HYBRID_STAGE_FAMILIES
          and "h3_ref2va_w4a8" in eb.H3_CORE_TEXT_FAMILIES and "h3_ref2va" not in eb.H3_CORE_TEXT_FAMILIES)
    check("Ref2VA W4A8 declares the two dense modes and has no sparse default; a pick of veda or vsa rides as auto, and the core's auto for it is dense",
          tuple(config.ATTENTION_FAMILY_MODES["h3_ref2va_w4a8"]) == ("sdpa", "flash")
          and h3_hybrid.wire_attention_mode("h3_ref2va_w4a8", "veda") == "auto" and h3_hybrid.wire_attention_mode("h3_ref2va_w4a8", "vsa") == "auto"
          and h3_hybrid.wire_attention_mode("h3_ref2va_w4a8", "flash") == "flash" and h3_hybrid.wire_attention_mode("h3_ref2va_w4a8", "sdpa") == "sdpa")
    # the Studio on automatic must put the family's own mode on the wire, whatever the worker's platform word is: the first judged session of this family sent 'sdpa' (the 5070 Ti worker's
    # platform word) because the family had no entry, and the core ran its SDPA path
    saved_platform, saved_studio = config._PLATFORM_ATTENTION, config._ATTENTION
    try:
        config.set_attention_mode("auto")
        wired = {}
        for platform in ("sdpa", "flash"):
            config.set_platform_attention(platform)
            wired[platform] = h3_hybrid.wire_attention_mode("h3_ref2va_w4a8", config.attention_for("h3_ref2va_w4a8"))
        automatic = config.ATTENTION_FAMILY_AUTO.get("h3_ref2va_w4a8")
    finally:
        config._PLATFORM_ATTENTION, config._ATTENTION = saved_platform, saved_studio
    check("Ref2VA W4A8 on the Studio's automatic puts flash on the wire on a card whose worker has no fused kernel and on one that has (the family's own mode is named, not the platform's)",
          automatic == "flash" and wired == {"sdpa": "flash", "flash": "flash"}, f"automatic={automatic!r} wired={wired!r}")
    check("the Studio's Auto chip for Ref2VA W4A8 reads flash, and an explicit SDPA pick still rides as sdpa",
          config.attention_ran("h3_ref2va_w4a8") == "flash" and h3_hybrid.wire_attention_mode("h3_ref2va_w4a8", "sdpa") == "sdpa")
    check("each W4A8 family has the attention of its int8 twin",
          config.ATTENTION_FAMILY_AUTO["h3_fl2va_w4a8"] == config.ATTENTION_FAMILY_AUTO["h3_fl2va"]
          and config.ATTENTION_FAMILY_AUTO["h3_fasth3_omni_w4a8"] == config.ATTENTION_FAMILY_AUTO["h3_fasth3_omni"]
          and config.ATTENTION_FAMILY_MODES["h3_fl2va_w4a8"] == config.ATTENTION_FAMILY_MODES["h3_fl2va"]
          and config.ATTENTION_FAMILY_MODES["h3_fasth3_omni_w4a8"] == config.ATTENTION_FAMILY_MODES["h3_fasth3_omni"])
    check("the FastH3 W4A8 student's attention is VSA whatever is picked, like its int8 twin",
          config.attention_ran("h3_fasth3_omni_w4a8") == config.attention_ran("h3_fasth3_omni") == "vsa")


def section_z290_attention() -> None:
    """M, Z-290: an explicit attention mode the family does not declare never reaches the core.

    The Studio offers every ``config.ATTENTION_MODES`` chip, and the core's H3 validator refuses
    any explicit mode outside the family's manifest ``attention_modes``
    (``ipc_engine.cpp:558-566``). FastH3 Omni declares only ``vsa``, so picking Flash or SDPA
    there produced a job the core refused under every such setting.
    """
    import json

    from app import config
    from app.engine import h3_hybrid

    # the mirror cannot drift from the manifests: this is the check that keeps the gateway's copy
    # honest, because the gateway must not read the native tree at request time
    for family, expected in sorted(config.ATTENTION_FAMILY_MODES.items()):
        path = ROOT / "native" / "manifests" / f"{family}.json"
        declared = ()
        if path.is_file():
            declared = tuple(json.loads(path.read_text(encoding="utf-8")).get("attention_modes") or ())
        check(f"M. {family}: the gateway's declared modes mirror the manifest's attention_modes",
              declared == tuple(expected), f"manifest {declared} | config {tuple(expected)}")

    cases = [
        ("h3_fasth3_omni", "flash", "auto", "FastH3 Omni declares only vsa, so Flash is clamped"),
        ("h3_fasth3_omni", "sdpa", "auto", "...and so is SDPA (the refusal this finding was filed on)"),
        ("h3_fasth3_omni", "vsa", "auto", "its own sparse mode still rides as auto (no sparse module yet)"),
        ("h3_fasth3_omni", "auto", "auto", "auto stays auto"),
        ("h3_fl2va", "flash", "flash", "FL2VA declares flash, so a dense choice is kept"),
        ("h3_fl2va", "sdpa", "sdpa", "...and sdpa likewise"),
        ("h3_fl2va", "vsa", "auto", "FL2VA does not declare vsa, so it is clamped"),
        ("h3_fl2va", "quantum", "auto", "an unknown mode is clamped rather than sent"),
    ]
    for family, requested, expected, why in cases:
        actual = h3_hybrid.wire_attention_mode(family, requested)
        check(f"M2. {family} + {requested} -> {expected}: {why}", actual == expected,
              f"got {actual}")

    # and the clamp is what the pre-stage actually stages (not a helper nobody calls)
    import inspect
    src = inspect.getsource(h3_hybrid.h3_prestage)
    check("M3. the pre-stage stages the clamped mode, not the requested one",
          "wire_attention_mode(" in src, "h3_prestage calls wire_attention_mode")


def main() -> int:
    started = time.time()
    print("== the pre-stage of a row labelled hybrid: inputs here, every model stage in the core ==")
    section_protocol()
    section_protocol_v12()
    section_protocol_v13()
    section_staging()
    section_ltx_hybrid_row()
    section_h3_geometry()
    section_h3_noise()
    section_h3_prestage()
    section_prestage_timing()
    section_z185_demote()
    section_h3_dispatch()
    section_z241_staging_release()
    section_z290_attention()
    section_w4a8_families()
    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_hybrid_prestage.json"
    receipt.write_text(json.dumps({
        "task": "Z-110 + Z-141 + Z-845: the pre-stage stages inputs only", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
