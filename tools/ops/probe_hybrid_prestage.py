"""Z-110 + Z-141 probe: IPC v1.1/v1.2 + the explicit hybrid text pre-stage.

Proves, on the CPU with no torch model and no GPU (the encoders and the VRAM
flush are injected, exactly as the design allows; the noise tape and the
geometry cross-checks use the real CPU ``torch.Generator`` the reference
engine draws with):

  A. protocol v1.2 - the new GenerateSpec fields (Z-110 tags 21-24, Z-141 tags
     25-31) encode/decode, and an older peer's frames still decode
     (minor-additive); JobOutcome's typed output latent refs travel outside
     result_json so a 1.1 gateway finds them absent
  A2. protocol v1.3 (Z-175) - the LoraSpec adapter descriptor (path, rank,
     alpha) round-trips, 1.2 codecs and frames still interoperate both ways,
     and the descriptor the client sends defers rank/alpha to the file
  B. staging - safetensors written with a header the reader (and the core's own
     reader) understands, plus a manifest naming the job
  C. ORDER - the states are staged and the resident pipeline is released with
     gc.collect() before any handoff; the release reaches the worker's cache
     through the PipelineCache registry, not by editing worker.py
  D. hybrid routing + receipt - a manifest entry with mode "hybrid" routes the
     job, the spec carries the staged refs and the camera/LoRA fields, and the
     returned receipt says execution_mode "hybrid" with hybrid_components
  E. benchmark refusal - a benchmark/strict job is refused, not hybridised
  F. H3 geometry - the staged-tape geometry matches the reference engine's own
     frame ladder (snap_frames + the vendored normalize_frame_count) and the
     vendored unpack_audio_tokens shapes the audio latent
  G. H3 noise tape - the CPU generator draw is bit-stable per seed, seed
     sensitive, drawn in the reference's order (conditions -> video -> audio),
     and conditioning shapes shift the tape exactly as _prepare_condition_rows does
  H. H3 pre-stage - h3_hybrid.h3_prestage stages context (BF16 bits), token
     tags, both noise tensors and the manifest, refuses misaligned material,
     and the handoff spec carries the v1.2 refs; a full dispatch through the
     mock core routes hybrid and receipts it
  I. prestage timing (Z-112 item 4, Cursor 19:38) - the prestage wall is named
     per phase (encoder load, encode, noise draw, stage writes, VRAM flush),
     the total covers the named phases, a mock encoder without a self-reported
     split still yields the breakdown, and the dispatch receipt adds the pipe
     connect
  L. staging release (Z-241) - a job's Temp/ipc_staging/<job>/ is removed when the job
     ends (finished, failed or cancelled; kept for a failed H3 decode, whose directory
     holds the core's output latents, and by the diagnostic switch), the text cache
     keeps its entry, the janitor ages out the gateway's own orphans and spares the
     hand-named reference directories, and no job id reaches outside the staging root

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
# the prompt-hash text cache (Z-185 commit 2) persists across probe runs, which would turn
# the seeded pre-stage sections into cache hits; every section that pins the encode path
# runs with it off, and section_z185_text_cache exercises the cache explicitly
os.environ["ZETHUS_TEXT_CACHE"] = "off"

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


def section_real_contract() -> None:
    """Z-110 follow-up: the staged block is the reference engine's own material for the text
    conditioning head - 49 states of [1, tokens, 3840] stacked to [tokens, 3840, 49] plus the
    0/1 mask - so the core can do the projection itself (its Z-091)."""
    import numpy as np
    from app.engine import engine_bridge

    class Raw:
        def __init__(self, tokens):
            self.hidden_states = tuple(np.zeros((1, tokens, 3840), dtype="<f4") + i
                                       for i in range(49))
            self.attention_mask = np.ones((1, tokens), dtype="<f4")

    stacked, mask = engine_bridge.stack_text_states(Raw(7))
    check("49 Gemma states stack to [tokens, 3840, 49] float32 with the batch axis dropped",
          stacked.shape == (7, 3840, 49) and stacked.dtype.str.endswith("f4"),
          f"shape {stacked.shape} dtype {stacked.dtype}")
    check("the attention mask rides beside the states as 0/1",
          mask is not None and mask.shape == (7,) and float(mask.sum()) == 7.0,
          f"mask shape {None if mask is None else mask.shape}")
    check("the constants match the feature extractor (3840 x 49)",
          engine_bridge.TEXT_STATE_EMBED_DIM == 3840
          and engine_bridge.TEXT_STATE_LAYERS_PLUS_EMBED == 49)
    # a wrong layer count or width is refused, not staged
    class WrongLayers:
        hidden_states = tuple(np.zeros((1, 4, 3840), dtype="<f4") for _ in range(20))
        attention_mask = np.ones((1, 4), dtype="<f4")

    class WrongDim:
        hidden_states = tuple(np.zeros((1, 4, 512), dtype="<f4") for _ in range(49))
        attention_mask = np.ones((1, 4), dtype="<f4")

    for label, raw in (("20 states", WrongLayers()), ("a 512-wide state", WrongDim())):
        try:
            engine_bridge.stack_text_states(raw)
            check(f"{label} is refused rather than staged", False, "no error")
        except RuntimeError as exc:
            check(f"{label} is refused rather than staged", True, str(exc)[:80])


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


def section_order_and_dispatch() -> None:
    import numpy as np
    import tempfile
    from app.engine import engine_bridge
    from app.engine.ipc import mock_core

    # Z-114: the fixture's adapter name is now validated against ckpts/loras, so give it a
    # real (temporary) store entry rather than a name that does not exist
    store = Path(tempfile.mkdtemp(prefix="hybrid_lora_", dir=str(ROOT / "Temp")))
    (store / "x.safetensors").write_bytes(b"stub")
    original_lora_dir = engine_bridge.lora_dir
    engine_bridge.lora_dir = lambda: store

    order: list[str] = []

    def fake_encode(job, note=None):
        order.append("encode")
        return {"text_hidden_states": np.ones((1, 4, 8), dtype="<f4"),
                "negative_text_hidden_states": np.zeros((1, 4, 8), dtype="<f4"),
                "prompt": job.get("prompt"), "family": "ltx25_distilled"}

    class FakeCache:
        def __init__(self):
            self.key = "ltx25_distilled"
            self.handle = object()

        def release(self):
            order.append("release")
            self.key, self.handle = None, None

    original_instances = engine_bridge.PipelineCache._instances
    engine_bridge.PipelineCache._instances = {FakeCache()}
    try:
        def fake_flush(note=None):
            order.append("flush")
            return {"pipelines_released": 1, "gc_collected": True, "cache_emptied": False}

        job = {"job_id": "hybrid_1", "model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
               "prompt": "a lighthouse", "negative_prompt": "blurry",
               "resolution": "640x384", "steps": 2, "camera_motion": "zoomin",
               "loras": [{"name": "x.safetensors", "strength": 0.8}]}
        staged = engine_bridge.hybrid_prestage(job, emit=lambda e: None, encode=fake_encode,
                                               flush=fake_flush, staging_root=ROOT)
        check("the pre-stage encodes, then flushes - in that order",
              order == ["encode", "flush"], str(order))
        # the release lives inside the REAL flush: assert it reaches the registry's caches
        cached = FakeCache()
        engine_bridge.PipelineCache._instances = {cached}
        facts = engine_bridge._flush_worker_vram()
        check("the real flush releases every registered pipeline and collects",
              facts["pipelines_released"] == 1 and facts["gc_collected"] is True
              and cached.key is None,
              json.dumps(facts))
        check("the staged file and the job manifest exist",
              Path(staged["text_hidden_states_path"]).is_file()
              and Path(staged["staging"]["dir"], "manifest.json").is_file()
              and staged["staging"]["text_hidden_states"]["shape"] == [1, 4, 8],
              str(staged["text_hidden_states_path"]))
        check("the negative prompt is staged too when one exists",
              "negative_text_hidden_states_path" in staged,
              str(staged.get("negative_text_hidden_states_path")))

        # the handoff spec carries everything the core needs
        client = engine_bridge.ZethusCoreClient if hasattr(engine_bridge, "ZethusCoreClient") else None
        from app.engine.ipc.native_client import ZethusCoreClient
        spec = ZethusCoreClient._generate_spec(ZethusCoreClient.__new__(ZethusCoreClient),
                                              {**job, **staged})
        # M1-060 (c108071d): a staged text handoff carries the move INSIDE the prompt tokens, so the
        # core refuses any camera_motion but "static" on that route (ipc_engine.cpp 499-505:
        # "the staged text carries no move"). The check reads the staged handoff, so its word is
        # "static"; the raw preset is pinned on the unstaged path by probe_h3_camera_motion.py.
        check("the handoff spec carries the staged refs, the staged route's camera word and the LoRA "
              "descriptors (path resolved into the store, rank/alpha deferred to the file)",
              spec.get("text_hidden_states", {}).get("path") == staged["text_hidden_states_path"]
              and spec.get("negative_text_hidden_states", {}).get("path")
              == staged["negative_text_hidden_states_path"]
              and spec.get("camera_motion") == "static"
              and spec.get("loras") == [{"name": "x.safetensors", "strength": 0.8,
                                         "path": str(store / "x.safetensors"),
                                         "rank": 0, "alpha": 0}],
              json.dumps(spec, default=str)[:170])

        # benchmark refusal
        try:
            engine_bridge.hybrid_prestage({**job, "benchmark": True}, emit=lambda e: None,
                                          encode=fake_encode, flush=fake_flush, staging_root=ROOT)
            check("a benchmark job is refused the hybrid route", False, "not refused")
        except engine_bridge.HybridStagingRefused as exc:
            check("a benchmark job is refused the hybrid route", True, str(exc)[:90])

        # the full dispatch through a live mock core, routed by a hybrid manifest entry
        manifest = ROOT / "Temp" / "hybrid_routes.json"
        manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                        "routes": [{"family": "ltx25_distilled",
                                                    "capability_cell": HOST_CELL,
                                                    "mode": "hybrid",
                                                    "hybrid_components": ["text_encoder"],
                                                    "accepts": {"kind": "two_stage", "adapters": True},   # Z-411: an entry without it takes no input
                                                    "qualification": "e2e_verified",
                                                    "reason": "probe hybrid"}]}), encoding="utf-8")
        os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
        real_prestage = engine_bridge.hybrid_prestage
        engine_bridge.hybrid_prestage = lambda job, *, emit, **_kwargs: real_prestage(
            job, emit=emit, encode=fake_encode, flush=fake_flush, staging_root=ROOT)
        try:
            ctl, evt = P.control_endpoint(), P.event_endpoint()
            mock = mock_core.MockZethusCore(ctl, evt,
                                            capabilities={"model.ltx25_distilled": "e2e_verified"},
                                            steps=2, step_seconds=0.03)
            mock.start()
            time.sleep(0.2)
            try:
                order.clear()                      # only the dispatch call's ordering matters here
                events: list[dict] = []
                # Z-411: the core defines no camera move but static on this route, so a job that carries one goes to the worker
                result = engine_bridge.dispatch_generate({**job, "camera_motion": "static"}, emit=events.append,
                                                        hardware={"vendor": "AMD", "backend": "rocm",
                                                                  "device": "AMD Radeon RX 7900 XTX"})
                route = next(e for e in events if e.get("event") == "route_selected")["route"]
                check("a hybrid manifest entry routes the job (mode hybrid, reason names the component)",
                      route["mode"] == "hybrid" and "text_encoder" in route["reason"],
                      route["reason"][:110])
                check("the receipt says hybrid and names the component route",
                      result is not None and result.get("execution_mode") == "hybrid"
                      and result.get("hybrid_components") == ["text_encoder"]
                      and result.get("component_routes", {}).get("text_encoder")
                      == "python_compatibility",
                      json.dumps({k: result.get(k) for k in ("execution_mode", "hybrid_components",
                                                             "component_routes")})[:170])
                check("the pre-stage ran before the core was handed the job",
                      order == ["encode", "flush"], str(order))
            finally:
                mock.stop()
        finally:
            engine_bridge.hybrid_prestage = real_prestage
            os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
            manifest.unlink(missing_ok=True)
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
    """H: the pre-stage flow with everything heavy injected - staging layout, the
    handoff spec, the misalignment refusals, and the benchmark refusal."""
    import numpy as np
    from app.engine import engine_bridge, h3_hybrid
    from app.engine.ipc import staging
    from app.engine.ipc.native_client import ZethusCoreClient

    order: list[str] = []

    def fake_encode(job, note=None, items=()):
        order.append("encode")
        order.append(f"items:{len(items)}")
        return {"context": np.ones((1, 9, 8), dtype="<u2"),      # bf16-bit-shaped payload
                "token_tags": np.ones((1, 9), dtype="<i8"),
                "prompt": job.get("prompt"), "family": "h3_fl2va"}

    def fake_draw(seed, geometry, condition_shapes=None):
        order.append("draw")
        return {"video_noise": np.full((1, 24, geometry["latent_t"], geometry["latent_h"],
                                        geometry["latent_w"]), 0.5, dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": [np.full(shape, 0.25, dtype="<f4")
                                     for shape in (condition_shapes or ())]}

    def fake_flush(note=None):
        order.append("flush")
        return {"pipelines_released": 0, "gc_collected": True, "cache_emptied": False}

    conditioning = [{"anchor": "first", "latent": np.full((1, 24, 1, 30, 52), 0.75, dtype="<f4"),
                     "shape": (1, 24, 1, 30, 52), "timestep": h3_hybrid.VISUAL_COND_TIMESTEP,
                     "presentation": np.zeros((1, 30, 52, 3), dtype="<f4")}]
    job = {"job_id": "h3_pre_1", "model_id": "MiniMax-H3-FL2VA_int8_convrot",
           "prompt": "a lantern festival at night", "resolution": "832x480",
           "frames": 22, "steps": 8, "seed": 1234,
           "image_b64": "data:image/png;base64,AAAA"}   # the conditioning the probe injects
    staged = h3_hybrid.h3_prestage(job, emit=lambda e: None, encode=fake_encode, draw=fake_draw,
                                   flush=fake_flush, conditions=conditioning, staging_root=ROOT)
    check("the pre-stage encodes (with the condition shown to the encoder), draws, then flushes",
          order == ["encode", "items:1", "draw", "flush"], str(order))
    check("the staged tape files exist with the exact geometry",
          Path(staged["initial_video_noise_path"]).is_file()
          and staging.read_safetensors(staged["initial_video_noise_path"])["video_noise"].shape
          == (1, 24, 7, 30, 52)
          and staging.read_safetensors(staged["initial_audio_noise_path"])["audio_noise"].shape
          == (1, 32, 2, 42))
    header, _data = staging.read_safetensors_header(staged["text_hidden_states_path"])
    tags_read = staging.read_safetensors(staged["text_token_tags_path"])["token_tags"]
    check("the context stages as BF16 bits and the tags as I32",
          header["hidden_states"]["dtype"] == "BF16" and header["hidden_states"]["shape"] == [1, 9, 8]
          and tags_read.dtype.str.endswith("i4") and tags_read.shape == (1, 9),
          json.dumps(header))
    cond = staging.read_safetensors(staged["first_frame_latent_path"])
    manifest = json.loads(Path(staged["staging"]["dir"], "manifest.json").read_text(encoding="utf-8"))
    check("the conditioning latent stages with its noise-aug draw and manifest metadata",
          set(cond) == {"latent", "cond_noise"}
          and cond["latent"].shape == (1, 24, 1, 30, 52)
          and manifest["first_frame_latent"]["anchor"] == "first"
          and abs(manifest["first_frame_latent"]["timestep"]
                  - h3_hybrid.VISUAL_COND_TIMESTEP) < 1e-9,
          json.dumps(manifest.get("first_frame_latent", {})))
    check("the manifest names the job, the prompt, the seed and the geometry",
          manifest["job_id"] == "h3_pre_1" and manifest["prompt"] == job["prompt"]
          and manifest["seed"] == 1234 and manifest["geometry"]["latent_t"] == 7
          and manifest["geometry"]["audio_t"] == 42)
    check("the default component list is the pre-stage's own and veda resolves to auto on the wire",
          staged["hybrid_components"] == ["text_encoder"]
          and staged["attention_mode"] == "auto"
          and staged["attention_requested"] == "veda"
          and manifest.get("attention_requested") == "veda"
          and manifest.get("attention_mode") == "auto",
          f"wire {staged.get('attention_mode')} / asked {staged.get('attention_requested')}")
    # the route's own split flows through when the dispatch hands it in (Cursor 17:50 A):
    staged_routed = h3_hybrid.h3_prestage(job, emit=lambda e: None, encode=fake_encode,
                                          draw=fake_draw, flush=fake_flush,
                                          conditions=[], staging_root=ROOT,
                                          hybrid_components=("text_encoder", "video_vae",
                                                             "audio_vae"))
    check("a route-driven component list is carried verbatim into the staged dict",
          staged_routed["hybrid_components"] == ["text_encoder", "video_vae", "audio_vae"],
          str(staged_routed["hybrid_components"]))
    import shutil
    shutil.rmtree(staged_routed["staging"]["dir"], ignore_errors=True)
    # the FastH3 Omni student (Lead directive 19:30) rides the same pre-stage: its
    # family default is vsa, which stages as auto on today's core with the request
    # recorded, and the manifest names the fasth3 family
    staged_fasth3 = h3_hybrid.h3_prestage(
        {**job, "model_id": "fasth3-omni-8-step-v1-pruned_rank8_int8_convrot",
         "job_id": "h3_pre_fasth3"},
        emit=lambda e: None, encode=fake_encode, draw=fake_draw, flush=fake_flush,
        conditions=[], staging_root=ROOT)
    check("a FastH3 Omni job rides the same pre-stage: vsa requested, auto on the wire",
          staged_fasth3["staging"]["family"] == "h3_fasth3_omni"
          and staged_fasth3["attention_requested"] == "vsa"
          and staged_fasth3["attention_mode"] == "auto"
          and json.loads(Path(staged_fasth3["staging"]["dir"], "manifest.json")
                         .read_text(encoding="utf-8"))["family"] == "h3_fasth3_omni",
          f"family {staged_fasth3['staging']['family']} / "
          f"wire {staged_fasth3['attention_mode']}")
    shutil.rmtree(staged_fasth3["staging"]["dir"], ignore_errors=True)
    spec = ZethusCoreClient._generate_spec(ZethusCoreClient.__new__(ZethusCoreClient),
                                           {**job, **staged})
    check("the handoff spec carries the v1.2 refs (tags, both noise tapes, condition, attention)",
          spec.get("text_hidden_states", {}).get("path") == staged["text_hidden_states_path"]
          and spec.get("text_token_tags", {}).get("path") == staged["text_token_tags_path"]
          and spec.get("initial_video_noise", {}).get("path") == staged["initial_video_noise_path"]
          and spec.get("initial_audio_noise", {}).get("path") == staged["initial_audio_noise_path"]
          and spec.get("first_frame_latent", {}).get("path") == staged["first_frame_latent_path"]
          and spec.get("attention_mode") == staged["attention_mode"],
          json.dumps(spec, default=str)[:200])
    # misaligned material is refused: tags that do not match the context tokens
    def bad_tags(job, note=None, items=()):
        return {"context": np.ones((1, 9, 8), dtype="<u2"),
                "token_tags": np.ones((1, 4), dtype="<i8"), "prompt": "p", "family": "h3_fl2va"}

    base = dict(emit=lambda e: None, encode=fake_encode, draw=fake_draw,
                flush=fake_flush, conditions=[], staging_root=ROOT)
    for label, overrides in (("a misaligned tape", {"draw": lambda s, g, c=None: {
                                "video_noise": np.zeros((1, 24, 3, 30, 52), dtype="<f4"),
                                "audio_noise": np.zeros((1, 32, 2, 42), dtype="<f4"),
                                "condition_noises": []}}),
                             ("a misaligned tag count", {"encode": bad_tags})):
        try:
            h3_hybrid.h3_prestage(job, **{**base, **overrides})
            check(f"{label} is refused rather than staged", False, "no error")
        except RuntimeError as exc:
            check(f"{label} is refused rather than staged", True, str(exc)[:80])
    try:
        h3_hybrid.h3_prestage({**job, "benchmark": True}, **base)
        check("a benchmark H3 job is refused the hybrid route", False, "not refused")
    except engine_bridge.HybridStagingRefused:
        check("a benchmark H3 job is refused the hybrid route", True)
    import shutil
    shutil.rmtree(staged["staging"]["dir"], ignore_errors=True)


def section_prestage_timing() -> None:
    """Z-112 item 4 (Cursor 19:38): about 10 s of every hybrid job sat between
    route_selected and the core handoff named by no receipt field. The prestage now
    names its phases - the encoder load, the encode, the noise draw, the staging
    writes and the VRAM flush - and the dispatch adds the pipe connect."""
    import shutil

    import numpy as np
    from app.engine import engine_bridge, h3_hybrid

    def timed_encode(job, note=None, items=()):
        time.sleep(0.03)
        return {"context": np.ones((1, 6, 8), dtype="<u2"),
                "token_tags": np.ones((1, 6), dtype="<i8"),
                "prompt": job.get("prompt"), "family": "h3_fl2va",
                # the load share the real standalone load reports (Z-112 item 4)
                "encoder_load_ms": 5.0}

    def quiet_encode(job, note=None, items=()):
        return {"context": np.ones((1, 6, 8), dtype="<u2"),
                "token_tags": np.ones((1, 6), dtype="<i8"),
                "prompt": job.get("prompt"), "family": "h3_fl2va"}

    def slow_flush(note=None):
        time.sleep(0.02)
        return {"pipelines_released": 0, "gc_collected": True, "cache_emptied": False}

    def quiet_draw(seed, geometry, shapes=None):
        return {"video_noise": np.zeros((1, 24, geometry["latent_t"], geometry["latent_h"],
                                         geometry["latent_w"]), dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": []}

    job = {"job_id": "h3_pre_timing", "model_id": "MiniMax-H3-FL2VA_int8_convrot",
           "prompt": "a paper lantern rises", "resolution": "832x480",
           "frames": 22, "steps": 8, "seed": 1234}
    base = dict(emit=lambda e: None, draw=quiet_draw, flush=slow_flush,
                conditions=[], staging_root=ROOT)
    staged = h3_hybrid.h3_prestage(job, encode=timed_encode, **base)
    breakdown = staged.get("prestage_breakdown") or {}
    phases = breakdown.get("phases_ms") or {}
    check("the h3 prestage attaches a per-phase breakdown with the schema tag",
          breakdown.get("schema") == "zethus.prestage_breakdown/1"
          and set(phases) == {"encode_ms", "noise_draw_ms", "stage_write_ms", "flush_ms"}
          and (breakdown.get("subshares_ms") or {}).get("encoder_load_ms") == 5.0,
          json.dumps(breakdown))
    check("encode_ms is the measured wall of the encode call and the load share sits inside it",
          phases.get("encode_ms", 0.0) >= 30.0
          and 0.0 < (breakdown.get("subshares_ms") or {}).get("encoder_load_ms", 0.0)
          <= phases.get("encode_ms", 0.0),
          f"encode_ms {phases.get('encode_ms')} / load subshare "
          f"{(breakdown.get('subshares_ms') or {}).get('encoder_load_ms')}")
    check("the flush phase measures the injected flush's own wall",
          phases.get("flush_ms", 0.0) >= 20.0, f"flush_ms {phases.get('flush_ms')}")
    check("the breakdown total covers every named phase (subshares are refinements, not additions)",
          # each phase is rounded to 0.1 ms on its own, so the named sum can pass the total by up to half a step per phase
          breakdown.get("total_ms", 0.0) >= sum(phases.values()) - 0.05 * (len(phases) + 1),
          f"total {breakdown.get('total_ms')} vs named sum {round(sum(phases.values()), 1)}")
    # an encoder that does not report its own split (a mock) must not break the breakdown
    staged_quiet = h3_hybrid.h3_prestage(job, encode=quiet_encode, **base)
    quiet_breakdown = staged_quiet.get("prestage_breakdown") or {}
    check("an encoder with no self-reported split still yields a breakdown, without the load subshare",
          quiet_breakdown.get("schema") == "zethus.prestage_breakdown/1"
          and quiet_breakdown.get("subshares_ms") == {} and "encode_ms" in (quiet_breakdown.get("phases_ms") or {}),
          json.dumps(quiet_breakdown))

    # the Z-110 (LTX/Gemma) text pre-stage names the same three candidates
    def z110_encode(job, note=None):
        return {"text_hidden_states": np.ones((1, 4, 8), dtype="<f4"),
                "negative_text_hidden_states": np.zeros((1, 4, 8), dtype="<f4"),
                "prompt": job.get("prompt"), "family": "ltx25_distilled"}

    ltx = engine_bridge.hybrid_prestage(
        {"job_id": "ltx_pre_timing", "model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
         "prompt": "waves against a sea wall", "steps": 8, "seed": 7},
        emit=None, encode=z110_encode, flush=slow_flush, staging_root=ROOT)
    ltx_breakdown = ltx.get("prestage_breakdown") or {}
    ltx_phases = ltx_breakdown.get("phases_ms") or {}
    check("the Z-110 text pre-stage attaches the same breakdown (encode, stage_write, flush)",
          ltx_breakdown.get("schema") == "zethus.prestage_breakdown/1"
          and {"encode_ms", "stage_write_ms", "flush_ms"} <= set(ltx_phases)
          and ltx_breakdown.get("total_ms", 0.0) >= sum(ltx_phases.values()) - 0.05,
          json.dumps(ltx_breakdown))
    for directory in (staged.get("staging", {}).get("dir"),
                      staged_quiet.get("staging", {}).get("dir"),
                      ltx.get("staging", {}).get("dir")):
        if directory:
            shutil.rmtree(directory, ignore_errors=True)


def section_z185_demote() -> None:
    """J, Z-185 commit 1: the demote policy. ``PipelineCache.demote()`` frees the VRAM
    blocks through the manager's ``unload_all`` while the host weights and the cache key
    stay (the next same-family ``ensure`` hits the resident handle); the flush carries a
    policy and the dispatch chooses it (same-family + RAM + no post-stage -> demote)."""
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

    # the pure dispatch decision
    # Z-826: Z-819 (ruling 921/922) retired the demote CHOICE - "ALL NATIVE, NO HYBRID" - so
    # _hybrid_flush_policy returns "full" for every input by design, with its own docstring saying so.
    # The four expectations below asked the pre-Z-819 question (when may weights stay resident), which the
    # product no longer asks; they read RED on clean main and red every land reaching stage 13. The demote()
    # MECHANISM is still live and is still pinned by the four checks above; only the choice is now constant.
    # The check keeps naming both halves: the choice is always "full", and the reason is in the function.
    choose = engine_bridge._hybrid_flush_policy
    check("Z-819: the flush policy is always full - same family, host room, no post-stage included",
          choose("ltx25_distilled", ("text_encoder",), "ltx25_distilled", 32.0) == "full")
    check("Z-819: the flush policy is always full - a family switch too",
          choose("h3_fl2va", ("text_encoder",), "ltx25_distilled", 32.0) == "full")
    check("Z-819: the flush policy is always full - a low host RAM figure does not change it",
          choose("ltx25_distilled", ("text_encoder",), "ltx25_distilled", 4.0) == "full")
    check("Z-819: the flush policy is always full - an unreadable RAM figure does not change it",
          choose("ltx25_distilled", ("text_encoder",), "ltx25_distilled", None) == "full")
    check("Z-819: the flush policy is always full - a pending Python post-stage does not change it",
          choose("ltx25_distilled", ("text_encoder", "video_vae", "audio_vae"),
                 "ltx25_distilled", 32.0) == "full")
    check("Z-819: and the function says why, in its own words (a later edit cannot turn it back silently)",
          "Ruling 921" in (engine_bridge._hybrid_flush_policy.__doc__ or "")
          and "full" in (engine_bridge._hybrid_flush_policy.__doc__ or ""),
          repr((engine_bridge._hybrid_flush_policy.__doc__ or "")[:80]))
    check("the demote floor is the config constant the D6 lifecycle shares",
          isinstance(engine_bridge.config.HOST_RAM_MIN_FREE_GB, float)
          and engine_bridge.config.HOST_RAM_MIN_FREE_GB > 0)


def section_z185_text_cache() -> None:
    """K, Z-185 commit 2: the prompt-hash staged-text cache. A staged entry is keyed by
    (family, prompt, negative, camera motion, H3 conditioning presentations) and nothing
    else; a hit links the cached safetensors into the job's staging dir and skips the
    encoder; a changed prompt/presentation misses; the env switch bypasses it.

    The run's prompts carry a per-run token, so every key is fresh - no wiping of the
    persistent cache needed (a Windows rmtree here raced its own delete-pending state
    and swallowed freshly committed entries)."""
    import json as _json
    import shutil

    import numpy as np
    from app.engine import engine_bridge, h3_hybrid
    from app.engine.ipc import staging

    cache_root = ROOT / "Temp" / "ipc_text_cache"
    os.environ.pop("ZETHUS_TEXT_CACHE", None)          # this section exercises it
    token = f"run{os.getpid()}t{int(time.time() * 1000) % 100000000}"
    calls = {"n": 0}

    def counting_encode(job, note=None):
        calls["n"] += 1
        return {"text_hidden_states": np.full((1, 4, 8), calls["n"], dtype="<f4"),
                "text_attention_mask": np.ones((4,), dtype="<f4"),
                "negative_text_hidden_states": np.full((1, 4, 8), -calls["n"], dtype="<f4"),
                "negative_text_attention_mask": np.ones((4,), dtype="<f4"),
                "prompt": job.get("prompt"), "family": "ltx25_distilled"}

    job = {"model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
           "prompt": f"a lighthouse at dusk {token}", "negative_prompt": "blurry",
           "steps": 8, "seed": 11}
    first = engine_bridge.hybrid_prestage({**job, "job_id": "cache_1"}, emit=None,
                                          encode=counting_encode, flush=lambda note=None: {},
                                          staging_root=ROOT)
    check("a cold pre-stage is a cache miss that commits an entry",
          first["staging"]["text_cache"]["hit"] is False and calls["n"] == 1
          and (cache_root / "ltx25_distilled").is_dir(), json.dumps(first["staging"]["text_cache"]))
    second = engine_bridge.hybrid_prestage({**job, "job_id": "cache_2"}, emit=None,
                                           encode=counting_encode, flush=lambda note=None: {},
                                           staging_root=ROOT)
    check("a same-prompt job hits the cache and skips the encoder",
          second["staging"]["text_cache"]["hit"] is True and calls["n"] == 1
          and second["staging"]["text_cache"]["key"] == first["staging"]["text_cache"]["key"],
          json.dumps(second["staging"]["text_cache"]))
    check("the hit's staged files exist and carry the miss's digests",
          Path(second["text_hidden_states_path"]).is_file()
          and second["staging"]["text_hidden_states"]["sha256"]
          == first["staging"]["text_hidden_states"]["sha256"]
          and second["staging"]["negative_text_hidden_states"]["sha256"]
          == first["staging"]["negative_text_hidden_states"]["sha256"])
    # a seed change alone must still hit (the staged text does not depend on the seed)
    swept = engine_bridge.hybrid_prestage({**job, "job_id": "cache_3", "seed": 12}, emit=None,
                                          encode=counting_encode, flush=lambda note=None: {},
                                          staging_root=ROOT)
    check("a seed sweep over one prompt still hits",
          swept["staging"]["text_cache"]["hit"] is True and calls["n"] == 1)
    changed = engine_bridge.hybrid_prestage({**job, "job_id": "cache_4", "prompt": f"a harbour {token}"},
                                            emit=None, encode=counting_encode,
                                            flush=lambda note=None: {}, staging_root=ROOT)
    check("a changed prompt misses and encodes again",
          changed["staging"]["text_cache"]["hit"] is False and calls["n"] == 2
          and changed["staging"]["text_cache"]["key"] != first["staging"]["text_cache"]["key"])
    # the switch off: no cache read, no cache write
    os.environ["ZETHUS_TEXT_CACHE"] = "off"
    off = engine_bridge.hybrid_prestage({**job, "job_id": "cache_5"}, emit=None,
                                        encode=counting_encode, flush=lambda note=None: {},
                                        staging_root=ROOT)
    check("ZETHUS_TEXT_CACHE=off bypasses the cache in both directions",
          off["staging"]["text_cache"]["hit"] is False and calls["n"] == 3)
    os.environ.pop("ZETHUS_TEXT_CACHE", None)

    # the H3 pair caches the token tags too, keyed by the conditioning presentation
    h3_calls = {"n": 0}

    def h3_encode(job, note=None, items=()):
        h3_calls["n"] += 1
        return {"context": np.full((1, 6, 8), h3_calls["n"], dtype="<u2"),
                "token_tags": np.ones((1, 6), dtype="<i8"),
                "prompt": job.get("prompt"), "family": "h3_fl2va"}

    def quiet_draw(seed, geometry, shapes=None):
        return {"video_noise": np.zeros((1, 24, geometry["latent_t"], geometry["latent_h"],
                                         geometry["latent_w"]), dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": []}

    def noop_flush(note=None, policy="full"):
        return {"policy": policy, "pipelines_released": 0, "pipelines_demoted": 0,
                "pipelines_skipped": 0, "gc_collected": True, "cache_emptied": False}

    presentation = np.zeros((1, 30, 52, 3), dtype="<f4")
    h3_job = {"job_id": "h3_cache_1", "model_id": "MiniMax-H3-FL2VA_int8_convrot",
              "prompt": f"a lantern festival {token}", "resolution": "832x480",
              "frames": 22, "steps": 8, "seed": 1234}
    base = dict(emit=None, draw=quiet_draw, flush=noop_flush,
                conditions=[{"anchor": "first", "latent": np.zeros((1, 24, 1, 30, 52), "<f4"),
                             "shape": (1, 24, 1, 30, 52), "timestep": h3_hybrid.VISUAL_COND_TIMESTEP,
                             "presentation": presentation}], staging_root=ROOT)
    h3_first = h3_hybrid.h3_prestage(h3_job, encode=h3_encode, **base)
    h3_second = h3_hybrid.h3_prestage({**h3_job, "job_id": "h3_cache_2", "seed": 999},
                                      encode=h3_encode, **base)
    check("the H3 tape (context + token tags) hits across a seed change",
          h3_first["staging"]["text_cache"]["hit"] is False
          and h3_second["staging"]["text_cache"]["hit"] is True and h3_calls["n"] == 1
          and h3_second["text_token_tags_path"].endswith("text_token_tags.safetensors")
          and staging.read_safetensors(h3_second["text_token_tags_path"])["token_tags"].shape
          == (1, 6))
    check("the H3 receipt carries the commit's evicted, cap and bytes on a miss and none of them on a hit (the keys the LTX path carries, Z-197)",
          {"evicted", "cap", "bytes"} <= set(h3_first["staging"]["text_cache"])
          and not ({"evicted", "cap", "bytes"} & set(h3_second["staging"]["text_cache"])),
          json.dumps({"miss": h3_first["staging"]["text_cache"], "hit": h3_second["staging"]["text_cache"]}))
    # a different conditioning presentation invalidates (the encoder sees a different image)
    other = dict(base, conditions=[{**base["conditions"][0],
                                    "presentation": np.ones((1, 30, 52, 3), "<f4")}])
    h3_third = h3_hybrid.h3_prestage(h3_job, encode=h3_encode, **other)
    check("a changed conditioning presentation misses (the encoder sees a different image)",
          h3_third["staging"]["text_cache"]["hit"] is False and h3_calls["n"] == 2)
    # the handoff spec builder accepts a hit-built staged dict (the refs point at the staging copies)
    from app.engine.ipc.native_client import ZethusCoreClient
    spec = ZethusCoreClient._generate_spec(ZethusCoreClient.__new__(ZethusCoreClient),
                                           {**h3_job, **h3_second})
    check("a cache-hit handoff spec carries the v1.2 tape refs",
          spec.get("text_hidden_states", {}).get("path") == h3_second["text_hidden_states_path"]
          and spec.get("text_token_tags", {}).get("path") == h3_second["text_token_tags_path"],
          _json.dumps(spec, default=str)[:160])
    # commit 3: the negative is only encoded when the run applies guidance > 1.0
    asked = {"negatives": []}

    def recording_encode(job, note=None):
        calls["n"] += 1
        asked["negatives"].append(job.get("negative_prompt"))
        return {"text_hidden_states": np.full((1, 4, 8), calls["n"], dtype="<f4"),
                "text_attention_mask": np.ones((4,), dtype="<f4"),
                "negative_text_hidden_states": (np.full((1, 4, 8), -calls["n"], dtype="<f4")
                                                if job.get("negative_prompt") else None),
                "text_cache_probe": True,
                "prompt": job.get("prompt"), "family": "ltx25_distilled"}

    g1 = {"model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
          "prompt": f"guidance one {token}", "negative_prompt": "blurry",
          "steps": 8, "seed": 5}                      # family guide_scale is 1.0
    g1_a = engine_bridge.hybrid_prestage({**g1, "job_id": "cache_g1a"}, emit=None,
                                         encode=recording_encode, flush=lambda note=None: {},
                                         staging_root=ROOT)
    check("at the family's guidance 1.0 the encoder is not asked for the negative at all",
          asked["negatives"][-1] == "" and "negative_text_hidden_states_path" not in g1_a
          and g1_a["staging"]["text_cache"]["hit"] is False,
          f"asked {asked['negatives'][-1]!r}")
    g1_b = engine_bridge.hybrid_prestage({**g1, "job_id": "cache_g1b", "negative_prompt": ""},
                                         emit=None, encode=recording_encode,
                                         flush=lambda note=None: {}, staging_root=ROOT)
    check("a guidance-1.0 job with an empty negative shares the entry (same staged bytes)",
          g1_b["staging"]["text_cache"]["hit"] is True and len(asked["negatives"]) == 1
          and g1_b["staging"]["text_cache"]["key"] == g1_a["staging"]["text_cache"]["key"],
          json.dumps({"b": g1_b["staging"]["text_cache"], "a": g1_a["staging"]["text_cache"],
                      "asks": asked["negatives"]}))
    g35 = {"model_id": "wan2.2_image2video_14B_high",   # family guide_scale 3.5
           "prompt": f"guidance three five {token}", "negative_prompt": "blurry",
           "steps": 16, "seed": 5, "resolution": "1280x720"}
    g35_a = engine_bridge.hybrid_prestage({**g35, "job_id": "cache_g35"}, emit=None,
                                          encode=recording_encode, flush=lambda note=None: {},
                                          staging_root=ROOT)
    check("at guidance 3.5 the negative is encoded and staged again",
          asked["negatives"][-1] == "blurry"
          and "negative_text_hidden_states_path" in g35_a
          and g35_a["staging"]["text_cache"]["key"] != g1_a["staging"]["text_cache"]["key"])

    # plan v4 section 5.3 C1 part 3: the LTX route fixes cfg at 1.0 and the core refuses anything
    # else (ipc_engine.cpp:465), and the pre-stage runs before the core sees the job - so a negative
    # asked for on that route is never read and must not be encoded or staged.
    g35_ltx = {**g1, 'job_id': 'cache_ltx35', 'prompt': f'ltx guidance three five {token}', 'cfg': 3.5}
    ltx35 = engine_bridge.hybrid_prestage(g35_ltx, emit=None, encode=recording_encode,
                                          flush=lambda note=None: {}, staging_root=ROOT)
    check('an LTX job asking for cfg 3.5 does not encode or stage the negative either',
          asked['negatives'][-1] == '' and 'negative_text_hidden_states_path' not in ltx35,
          f"asked {asked['negatives'][-1]!r}")
    ltx35_b = engine_bridge.hybrid_prestage({**g35_ltx, 'job_id': 'cache_ltx35b', 'cfg': 1.0},
                                            emit=None, encode=recording_encode,
                                            flush=lambda note=None: {}, staging_root=ROOT)
    check('...and shares the entry with the same prompt at the family own guide',
          ltx35_b['staging']['text_cache']['key'] == ltx35['staging']['text_cache']['key']
          and ltx35_b['staging']['text_cache']['hit'] is True,
          json.dumps({'a': ltx35['staging']['text_cache'], 'b': ltx35_b['staging']['text_cache']}))


    for name in ("h3_cache_1", "h3_cache_2", "h3_cache_3"):
        shutil.rmtree(ROOT / "Temp" / "ipc_staging" / name, ignore_errors=True)
    for name in ("cache_1", "cache_2", "cache_3", "cache_4", "cache_5", "cache_ltx35", "cache_ltx35b", "cache_ltx35", "cache_ltx35b",
                 "h3_pre_1", "h3_pre_fasth3"):
        shutil.rmtree(ROOT / "Temp" / "ipc_staging" / name, ignore_errors=True)
    os.environ["ZETHUS_TEXT_CACHE"] = "off"        # back to the module default for later sections


def section_h3_dispatch() -> None:
    """H, dispatch: a promoted h3_fl2va hybrid entry routes through the mock core,
    the pre-stage runs before the handoff, and the receipt names the components."""
    import numpy as np
    from app.engine import engine_bridge, h3_hybrid
    from app.engine.ipc import mock_core

    manifest = ROOT / "Temp" / "h3_hybrid_routes.json"
    manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                    "routes": [{"family": "h3_fl2va",
                                                "capability_cell": HOST_CELL,
                                                "mode": "hybrid",
                                                "hybrid_components": ["text_encoder"],
                                                "qualification": "e2e_verified",
                                                "reason": "probe h3 hybrid"}]}), encoding="utf-8")
    os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
    real_prestage = engine_bridge.hybrid_prestage

    def cpu_prestage(job, *, emit, **_kwargs):
        return h3_hybrid.h3_prestage(
            job, emit=emit,
            encode=lambda job, note=None, items=(): {
                "context": np.ones((1, 6, 8), dtype="<u2"),
                "token_tags": np.ones((1, 6), dtype="<i8"),
                "prompt": job.get("prompt"), "family": "h3_fl2va"},
            draw=lambda seed, geometry, shapes=None: {
                "video_noise": np.zeros((1, 24, geometry["latent_t"], geometry["latent_h"],
                                         geometry["latent_w"]), dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": []},
            flush=lambda note=None: {"pipelines_released": 0, "gc_collected": True,
                                     "cache_emptied": False},
            conditions=[], staging_root=ROOT)

    engine_bridge.hybrid_prestage = cpu_prestage
    try:
        from app.engine.ipc import routing
        routing.reset_core_caps_cache()      # a partial reset is not a reset since Z-202
        ctl, evt = P.control_endpoint(), P.event_endpoint()
        mock = mock_core.MockZethusCore(ctl, evt,
                                        capabilities={"model.h3_fl2va": "e2e_verified"},
                                        steps=2, step_seconds=0.02)
        mock.start()
        time.sleep(0.2)
        try:
            events: list[dict] = []
            job = {"job_id": "h3_dispatch_1", "model_id": "MiniMax-H3-FL2VA_int8_convrot",
                   "prompt": "rain on neon glass", "resolution": "832x480",
                   "frames": 22, "steps": 2, "seed": 1234}
            result = engine_bridge.dispatch_generate(job, emit=events.append,
                                                     hardware={"vendor": "AMD", "backend": "rocm",
                                                               "device": "AMD Radeon RX 7900 XTX"})
            route = next(e for e in events if e.get("event") == "route_selected")["route"]
            check("the promoted h3_fl2va entry routes hybrid with both stages named",
                  route["mode"] == "hybrid" and "text_encoder" in route["reason"],
                  route["reason"][:110])
            spec = mock.received_specs[-1]
            check("the core received the v1.2 spec (tape refs + a servable attention mode)",
                  spec.get("initial_video_noise", {}).get("path", "").endswith("video_noise.safetensors")
                  and spec.get("initial_audio_noise", {}).get("path", "").endswith("audio_noise.safetensors")
                  and spec.get("text_token_tags", {}).get("path", "").endswith("text_token_tags.safetensors")
                  and spec.get("attention_mode") in ("auto", "flash", "sdpa")
                  and spec.get("attention_mode") != "veda",
                  json.dumps({k: spec.get(k) for k in ("initial_video_noise", "attention_mode")},
                             default=str))
            check("the receipt says hybrid with the component route",
                  result is not None and result.get("execution_mode") == "hybrid"
                  and result.get("hybrid_components") == ["text_encoder"]
                  and result.get("component_routes", {}).get("text_encoder")
                  == "python_compatibility",
                  json.dumps({k: result.get(k) for k in ("execution_mode", "hybrid_components")}))
            breakdown = (result or {}).get("prestage_breakdown") or {}
            check("the dispatch receipt carries the named prestage wall and the pipe connect",
                  breakdown.get("schema") == "zethus.prestage_breakdown/1"
                  and "encode_ms" in (breakdown.get("phases_ms") or {})
                  and isinstance(breakdown.get("core_connect_ms"), (int, float))
                  and breakdown["core_connect_ms"] >= 0.0,
                  json.dumps(breakdown))
        finally:
            mock.stop()
    finally:
        engine_bridge.hybrid_prestage = real_prestage
        os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
        manifest.unlink(missing_ok=True)
        import shutil
        shutil.rmtree(ROOT / "Temp" / "ipc_staging" / "h3_dispatch_1", ignore_errors=True)


def section_h3_route_components() -> None:
    """Cursor 17:50 item A, proven end to end: with the REAL pre-stage path (only the
    heavy encoders injected), a route naming all three components drives the dispatch's
    post-stage hook - the core's latents are decoded, the receipt carries all three
    component routes, and the RouteDecision itself carries the manifest's split."""
    import numpy as np
    from app.engine import engine_bridge, h3_hybrid
    from app.engine.ipc import mock_core

    manifest = ROOT / "Temp" / "h3_route_components_routes.json"
    manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                    "routes": [{"family": "h3_fl2va",
                                                "capability_cell": HOST_CELL,
                                                "mode": "hybrid",
                                                "hybrid_components": ["text_encoder", "video_vae",
                                                                      "audio_vae"],
                                                "qualification": "e2e_verified",
                                                "reason": "probe route components"}]}),
                       encoding="utf-8")
    os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
    from app.engine.ipc import routing
    routing.reset_core_caps_cache()
    real_prestage, real_poststage = engine_bridge.hybrid_prestage, h3_hybrid.h3_poststage
    real_encode, real_draw, real_flush = (h3_hybrid._encode_prompt_worker,
                                          h3_hybrid.draw_initial_noise,
                                          engine_bridge._flush_worker_vram)
    poststage_calls: list[dict] = []

    def cpu_encode(job, note=None, items=()):
        return {"context": np.ones((1, 6, 8), dtype="<u2"),
                "token_tags": np.ones((1, 6), dtype="<i8"),
                "prompt": job.get("prompt"), "family": "h3_fl2va"}

    def cpu_draw(seed, geometry, shapes=None):
        return {"video_noise": np.zeros((1, 24, geometry["latent_t"], geometry["latent_h"],
                                         geometry["latent_w"]), dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": []}

    def cpu_flush(note=None, policy="full"):
        return {"policy": policy, "pipelines_released": 0, "pipelines_demoted": 0,
                "pipelines_skipped": 0, "gc_collected": True, "cache_emptied": False}

    def recording_poststage(job, result, **kwargs):
        poststage_calls.append({"result_keys": sorted(result)})
        # the core's own attention report, exactly as the real result carries it
        # (Agent-UI 21:22): asked auto on the wire, the core ran flash
        return {**result, "video_url": "/outputs/videos/route_components.mp4",
                "frames": 22, "vae_decode_ms": 1.0, "audio_vae_ms": 0.5, "mux_ms": 2.0,
                "attention": {"requested": "auto", "ran": "flash", "kernel": "flash"}}

    h3_hybrid._encode_prompt_worker = cpu_encode
    h3_hybrid.draw_initial_noise = cpu_draw
    engine_bridge._flush_worker_vram = cpu_flush
    h3_hybrid.h3_poststage = recording_poststage
    try:
        ctl, evt = P.control_endpoint(), P.event_endpoint()
        mock = mock_core.MockZethusCore(ctl, evt, capabilities={"model.h3_fl2va": "e2e_verified"},
                                        steps=1, step_seconds=0.02)
        mock.start()
        time.sleep(0.2)
        try:
            events: list[dict] = []
            job = {"job_id": "h3_route_components_1",
                   "model_id": "MiniMax-H3-FL2VA_int8_convrot", "prompt": "p",
                   "resolution": "832x480", "frames": 22, "steps": 1, "seed": 1234}
            result = engine_bridge.dispatch_generate(job, emit=events.append,
                                                     hardware={"vendor": "AMD", "backend": "rocm",
                                                               "device": "AMD Radeon RX 7900 XTX"})
            route = next(e for e in events if e.get("event") == "route_selected")["route"]
            check("the RouteDecision carries the manifest's own component split",
                  route.get("hybrid_components") == ["text_encoder", "video_vae", "audio_vae"],
                  str(route.get("hybrid_components")))
            check("the pre-stage staged the route's three components and the post-stage fired",
                  result.get("hybrid_components") == ["text_encoder", "video_vae", "audio_vae"]
                  and len(poststage_calls) == 1,
                  json.dumps({"components": result.get("hybrid_components"),
                              "poststage_calls": len(poststage_calls)}))
            routes = result.get("component_routes") or {}
            check("the receipt carries all three python_compatibility routes",
                  all(routes.get(name) == "python_compatibility"
                      for name in ("text_encoder", "video_vae", "audio_vae")),
                  json.dumps(routes))
            check("attention_resolved names what RAN, not the wire's auto (Agent-UI 21:22)",
                  result.get("attention_resolved") == "flash",
                  f"{result.get('attention_resolved')} (staged wire mode was "
                  f"{(result.get('staging') or {}).get('attention_mode')})")
        finally:
            mock.stop()
    finally:
        engine_bridge.hybrid_prestage = real_prestage
        h3_hybrid.h3_poststage = real_poststage
        h3_hybrid._encode_prompt_worker = real_encode
        h3_hybrid.draw_initial_noise = real_draw
        engine_bridge._flush_worker_vram = real_flush
        os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
        manifest.unlink(missing_ok=True)
        import shutil
        shutil.rmtree(ROOT / "Temp" / "ipc_staging" / "h3_route_components_1", ignore_errors=True)


def section_z241_staging_release() -> None:
    """L, Z-241: a job's staging directory is gone when the job ends, the janitor ages out
    the gateway's own orphans and nothing else, and no job id reaches outside
    ``Temp/ipc_staging``.

    The staging helpers run on a scratch root. The dispatch cases run against a second
    scratch root that stands in for ``config.WORKSPACE_ROOT``, so the janitor, the text
    cache and the release all see only what this section made - the probe never sweeps or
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
        check("keep_requested follows ZETHUS_KEEP_H3_STAGING and h3_poststage asks the same function",
              _keep_env_cases(staging) and "staging.keep_requested()"
              in (Path(h3_hybrid.__file__).read_text(encoding="utf-8")))

        # ---- the dispatch, through the mock core --------------------------------------
        token = f"z241{os.getpid()}t{int(time.time() * 1000) % 100000000}"
        ltx_model = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
        h3_model = "MiniMax-H3-FL2VA_int8_convrot"
        hardware = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}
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

        def fake_encode(job, note=None):
            return {"text_hidden_states": np.ones((1, 4, 8), dtype="<f4"),
                    "negative_text_hidden_states": np.zeros((1, 4, 8), dtype="<f4"),
                    "prompt": job.get("prompt"), "family": "ltx25_distilled"}

        def cpu_flush(note=None, policy="full"):
            return {"policy": policy, "pipelines_released": 0, "pipelines_demoted": 0,
                    "pipelines_skipped": 0, "gc_collected": True, "cache_emptied": False}

        real_prestage = engine_bridge.hybrid_prestage

        def prestage(job, *, emit, **kwargs):
            if engine_bridge.resolve_family(job.get("model_id") or "") == "ltx25_distilled":
                return real_prestage(job, emit=emit, encode=fake_encode, flush=cpu_flush,
                                     staging_root=scratch2)
            return real_prestage(job, emit=emit, **kwargs)        # H3: the real pre-stage

        handoff: dict = {}
        real_run = ZethusCoreClient.run_generate

        def spying_run(self, job, **kwargs):
            path = job.get("text_hidden_states_path")
            here = bool(path) and Path(path).is_file()
            handoff.update({"present": here, "nlink": os.stat(path).st_nlink if here else 0,
                            "bytes": os.stat(path).st_size if here else 0})
            return real_run(self, job, **kwargs)

        real_connect = inspect.getattr_static(ZethusCoreClient, "connect")   # the classmethod itself
        real_poststage = h3_hybrid.h3_poststage
        real_h3 = (h3_hybrid._encode_prompt_worker, h3_hybrid.draw_initial_noise,
                   engine_bridge._flush_worker_vram)
        real_root = config.WORKSPACE_ROOT
        real_caps_ttl = routing.CORE_CAPS_TTL_S
        keep_before = os.environ.get("ZETHUS_KEEP_H3_STAGING")
        os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
        os.environ.pop("ZETHUS_KEEP_H3_STAGING", None)
        config.WORKSPACE_ROOT = scratch2
        routing.reset_core_caps_cache()
        engine_bridge.hybrid_prestage = prestage
        ZethusCoreClient.run_generate = spying_run
        h3_hybrid._encode_prompt_worker = lambda job, note=None, items=(): {
            "context": np.ones((1, 6, 8), dtype="<u2"), "token_tags": np.ones((1, 6), dtype="<i8"),
            "prompt": job.get("prompt"), "family": "h3_fl2va"}
        h3_hybrid.draw_initial_noise = lambda seed, geometry, shapes=None: {
            "video_noise": np.zeros((1, 24, geometry["latent_t"], geometry["latent_h"],
                                     geometry["latent_w"]), dtype="<f4"),
            "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
            "condition_noises": []}
        engine_bridge._flush_worker_vram = cpu_flush
        try:
            mock = mock_core.MockZethusCore(
                P.control_endpoint(), P.event_endpoint(),
                capabilities={"model.ltx25_distilled": "e2e_verified",
                              "model.h3_fl2va": "e2e_verified"}, steps=2, step_seconds=0.02)
            mock.start()
            time.sleep(0.2)
            # Z-572: pin the core-capabilities answer for the whole section. routing caches the handshake for
            # CORE_CAPS_TTL_S (5 s) and a cache older than that is re-read through ZethusCoreClient.connect,
            # which case (c) replaces with a refusal: on a busy host the dispatches before (c) take longer than
            # the TTL, the re-read goes through the refusal, "no core" is cached, and every later dispatch
            # returns None (the legacy route) instead of raising - four "did not raise" and then an
            # AttributeError on None at the janitor case. The handshake is also asked here with a generous
            # timeout (the default 0.5 s misses under load and caches that miss for 5 s the same way).
            routing.CORE_CAPS_TTL_S = 3600.0
            caps_seen = None
            for _attempt in range(40):
                caps_seen = routing.connected_core_capabilities(timeout_s=3.0, refresh=True)
                if caps_seen:
                    break
                time.sleep(0.25)
            check("the mock core answers its handshake before the dispatch cases, and the answer is pinned",
                  bool(caps_seen) and caps_seen.get("model.ltx25_distilled") == "e2e_verified", str(caps_seen))
            try:
                def ltx_job(name: str, prompt: str) -> dict:
                    return {"job_id": f"{token}_{name}", "model_id": ltx_model, "prompt": prompt,
                            "negative_prompt": "blurry", "resolution": "640x384", "steps": 2,
                            "camera_motion": "static"}

                def run(job: dict) -> dict:
                    return engine_bridge.dispatch_generate(job, emit=lambda event: None,
                                                           hardware=hardware)

                # (a) a cache-off job: staged, handed to the core, then released
                os.environ["ZETHUS_TEXT_CACHE"] = "off"
                job_a = ltx_job("a", f"a lighthouse {token}")
                result = run(job_a)
                released = result.get("staging_released") or {}
                check("an LTX job's staging is there while the core runs and gone when the job "
                      "ends, and the receipt says so",
                      handoff.get("present") is True and not (stage2 / job_a["job_id"]).exists()
                      and result.get("staging_cleaned") is True and released.get("removed") is True
                      and released.get("files", 0) >= 2 and released.get("freed_bytes", 0) > 0
                      and (result.get("staging") or {}).get("dir")
                      == str(stage2 / job_a["job_id"]),
                      json.dumps({"handoff": handoff, "staging_cleaned": result.get("staging_cleaned"),
                                  "released": {k: released.get(k)
                                               for k in ("files", "bytes", "freed_bytes")}}))

                # (b) the text cache: a miss commits, the release keeps the entry, a hit reads it
                os.environ.pop("ZETHUS_TEXT_CACHE", None)
                prompt_b = f"a harbour at dawn {token}"
                miss = run(ltx_job("b1", prompt_b))
                key = (miss.get("staging") or {}).get("text_cache", {}).get("key", "")
                entry = engine_bridge._text_cache_dir(scratch2, "ltx25_distilled", key)
                entry_file = entry / "text_hidden_states.safetensors"
                miss_released = miss.get("staging_released") or {}
                linked_at_handoff = handoff.get("nlink", 0) >= 2
                check("a cache miss: the job's staging is released and the committed cache entry "
                      "keeps the staged text (a hard-linked file frees nothing)",
                      (miss.get("staging") or {}).get("text_cache", {}).get("hit") is False
                      and not (stage2 / f"{token}_b1").exists() and entry_file.is_file()
                      and entry_file.stat().st_size == (miss["staging"]["text_hidden_states"]["bytes"])
                      and (not linked_at_handoff
                           or (miss_released.get("freed_bytes", 0) < miss_released.get("bytes", 0)
                               and entry_file.stat().st_nlink == 1)),
                      json.dumps({"nlink_at_handoff": handoff.get("nlink"), "entry_nlink_after":
                                  entry_file.stat().st_nlink if entry_file.is_file() else None,
                                  "released": {k: miss_released.get(k)
                                               for k in ("bytes", "freed_bytes")}}))
                hit = run(ltx_job("b2", prompt_b))
                check("a cache hit: the linked staged text is intact at the handoff, the job's "
                      "staging is released afterwards, and the entry still serves the next job",
                      (hit.get("staging") or {}).get("text_cache", {}).get("hit") is True
                      and handoff.get("present") is True
                      and handoff.get("bytes") == miss["staging"]["text_hidden_states"]["bytes"]
                      and not (stage2 / f"{token}_b2").exists() and entry_file.is_file(),
                      json.dumps({"hit": (hit.get("staging") or {}).get("text_cache"),
                                  "handoff": handoff}))
                again = run(ltx_job("b3", prompt_b))
                check("the entry survived two releases and still hits",
                      (again.get("staging") or {}).get("text_cache", {}).get("hit") is True
                      and not (stage2 / f"{token}_b3").exists())

                # (c) a job that fails or is cancelled leaves nothing behind either
                os.environ["ZETHUS_TEXT_CACHE"] = "off"

                def refuse_connect(*args, **kwargs):
                    raise RuntimeError("no core to connect to")

                # Z-511: the capability read the dispatch seam makes (CORE_CAPS_TTL_S, 5 s) must find the mock core, and the
                # swap below makes every later connect fail: refresh the cache first, so this job's route does not depend on how
                # long the earlier jobs took (faster jobs, a cache aged past 5 s, route 'legacy', dispatch returns None).
                routing.connected_core_capabilities(refresh=True)
                ZethusCoreClient.connect = staticmethod(refuse_connect)
                try:
                    run(ltx_job("c1", f"unreachable {token}"))
                    check("a job whose core cannot be reached fails", False, "did not raise")
                except RuntimeError as exc:
                    check("a job whose core cannot be reached fails, and its staging is released",
                          "no core" in str(exc) and not (stage2 / f"{token}_c1").exists(), str(exc))
                finally:
                    ZethusCoreClient.connect = real_connect

                def cancelled_run(self, job, **kwargs):
                    assert (stage2 / job["job_id"]).is_dir()      # staged by then
                    raise engine_bridge.GenerationCancelled("cancelled mid-run")

                ZethusCoreClient.run_generate = cancelled_run
                try:
                    run(ltx_job("c2", f"cancelled {token}"))
                    check("a cancelled job raises", False, "did not raise")
                except engine_bridge.GenerationCancelled:
                    check("a cancelled job leaves no staging behind",
                          not (stage2 / f"{token}_c2").exists())
                finally:
                    ZethusCoreClient.run_generate = spying_run

                # (d) the diagnostic keep switch retains the directory and the result names it
                os.environ["ZETHUS_KEEP_H3_STAGING"] = "1"
                try:
                    kept = run(ltx_job("d", f"keep {token}"))
                finally:
                    os.environ.pop("ZETHUS_KEEP_H3_STAGING", None)
                check("ZETHUS_KEEP_H3_STAGING keeps the job's staging and the result says which",
                      (stage2 / f"{token}_d").is_dir()
                      and (kept.get("staging_retained") or {}).get("dir") == str(stage2 / f"{token}_d")
                      and "staging_cleaned" not in kept)

                # (e) a failed H3 decode keeps its directory: the core's output latents are in it
                def failing_poststage(job, result, **kwargs):
                    raise RuntimeError("the VAE decode failed")

                h3_hybrid.h3_poststage = failing_poststage
                h3_job = {"job_id": f"{token}_e", "model_id": h3_model, "prompt": "p",
                          "resolution": "832x480", "frames": 22, "steps": 1, "seed": 1234}
                try:
                    run(h3_job)
                    check("a failed H3 decode raises", False, "did not raise")
                except RuntimeError as exc:
                    check("a failed H3 decode keeps its staging for the receipt (h3_poststage's "
                          "rule), where a failed LTX job's was released",
                          "VAE decode failed" in str(exc)
                          and (stage2 / f"{token}_e").is_dir()
                          and any((stage2 / f"{token}_e").iterdir()), str(exc))
                finally:
                    h3_hybrid.h3_poststage = real_poststage

                # (f) the janitor reaches the dispatch: an old gateway directory is gone, a
                # hand-named old one stays, and the result names what the janitor did
                orphan = stage2 / "zethus_job_z241_orphan"
                orphan.mkdir(parents=True)
                (orphan / "text_hidden_states.safetensors").write_bytes(b"o" * 4096)
                reference = stage2 / "z241-reference-states"
                reference.mkdir()
                (reference / "text_context.safetensors").write_bytes(b"r" * 64)
                for path in (orphan / "text_hidden_states.safetensors", orphan,
                             reference / "text_context.safetensors", reference):
                    os.utime(path, (now - 3 * day, now - 3 * day))
                running = stage2 / "zethus_job_z241_running"       # a gateway job still in flight
                running.mkdir()
                (running / "text_hidden_states.safetensors").write_bytes(b"j" * 64)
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
            h3_hybrid.h3_poststage = real_poststage
            (h3_hybrid._encode_prompt_worker, h3_hybrid.draw_initial_noise,
             engine_bridge._flush_worker_vram) = real_h3
            config.WORKSPACE_ROOT = real_root
            routing.CORE_CAPS_TTL_S = real_caps_ttl
            routing.reset_core_caps_cache()
            os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
            os.environ["ZETHUS_TEXT_CACHE"] = "off"            # the module default for later sections
            if keep_before is None:
                os.environ.pop("ZETHUS_KEEP_H3_STAGING", None)
            else:
                os.environ["ZETHUS_KEEP_H3_STAGING"] = keep_before
            manifest.unlink(missing_ok=True)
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


def section_z197_c1() -> None:
    """Z-197 / plan §5.3 C1: the stack is written in place, only the real text rows are
    staged, and the prompt-hash cache is bounded.

    All three are host-side and measurable here: the preallocated fill is compared with the
    concat loop it replaced (bit-identical), the trimmed tensor is compared with the tail of
    the untrimmed one (bit-identical), and the evictor is driven over a scratch cache root
    with a cap small enough to force a choice."""
    import json as _json
    import shutil

    import numpy as np
    from app.engine import engine_bridge

    rng = np.random.default_rng(197)

    class Raw:
        def __init__(self, total, real):
            self.hidden_states = tuple(rng.random((1, total, 3840), dtype="<f4") + i for i in range(49))
            mask = np.zeros((1, total), dtype="<f4")
            mask[0, total - real:] = 1.0
            self.attention_mask = mask

    # -- the stack: one array, filled; the bits are the concat loop's ----------------------------
    full = Raw(8, 8)
    stacked, mask = engine_bridge.stack_text_states(full)
    concat = None
    for state in full.hidden_states:
        piece = state[0][..., None]
        concat = piece if concat is None else np.concatenate([concat, piece], axis=-1)
    check("the preallocated stack is bit-identical to the concat loop it replaced",
          np.array_equal(stacked, concat) and stacked.shape == (8, 3840, 49)
          and stacked.flags["C_CONTIGUOUS"],
          f"shape {stacked.shape} equal={np.array_equal(stacked, concat)}")

    # -- the trim: real rows only, the same bits, the matching mask ------------------------------
    padded = Raw(16, 5)
    trimmed, trimmed_mask = engine_bridge.stack_text_states(padded)
    untrimmed = np.concatenate([h[0][..., None] for h in padded.hidden_states], axis=-1)
    check("only the real rows are staged (5 of 16), and they are the untrimmed tail bit for bit",
          trimmed.shape == (5, 3840, 49) and np.array_equal(trimmed, untrimmed[-5:]),
          f"shape {trimmed.shape}")
    check("the staged mask matches the trimmed rows",
          trimmed_mask is not None and trimmed_mask.shape == (5,) and float(trimmed_mask.sum()) == 5.0,
          f"mask {None if trimmed_mask is None else trimmed_mask.shape}")
    # the size claim the row is measured on: what a real LTX prompt actually writes
    wide = Raw(64, 5)
    wide_stacked, _ = engine_bridge.stack_text_states(wide)
    untrimmed_bytes = 64 * 3840 * 49 * 4
    check("the trim is a size win, not only a shape: 5 of 64 rows is 7.8% of the untrimmed write " 
          "(the 1,024-row case scales the same way)",
          wide_stacked.nbytes == untrimmed_bytes * 5 // 64,
          f"{wide_stacked.nbytes} of {untrimmed_bytes} bytes")
    check("a prompt that fills the window is not trimmed",
          engine_bridge.stack_text_states(Raw(8, 8))[0].shape == (8, 3840, 49))

    class Broken(Raw):
        def __init__(self):
            super().__init__(16, 5)
            self.attention_mask = np.ones((1, 16), dtype="<f4")
            self.attention_mask[0, 3] = 0.0            # ones, a hole, ones: not a suffix

    broken_stacked, broken_mask = engine_bridge.stack_text_states(Broken())
    check("a mask that is not one contiguous suffix falls back to the untrimmed tensor",
          broken_stacked.shape == (16, 3840, 49) and broken_mask.shape == (16,),
          f"shape {broken_stacked.shape}")

    # -- the cache cap: LRU, the newest kept, the oldest evicted --------------------------------
    scratch = ROOT / "Temp" / "probe_z197_cache"
    shutil.rmtree(scratch, ignore_errors=True)
    base = scratch / "Temp" / "ipc_text_cache"
    stamps = {"old": 300, "mid": 200, "new": 100}
    for key, age in stamps.items():
        entry = base / "ltx25_distilled" / key
        entry.mkdir(parents=True, exist_ok=True)
        (entry / "text_hidden_states.safetensors").write_bytes(b"x" * (3 * 1024 * 1024))
        (entry / "meta.json").write_text(_json.dumps({"version": "2", "files": {"text_hidden_states": {}}}),
                                         encoding="utf-8")
        when = time.time() - age
        os.utime(entry / "meta.json", (when, when))
    os.environ["ZETHUS_TEXT_CACHE_MB"] = "7"          # 3 x 3 MB against a 7 MB cap: one goes
    try:
        facts = engine_bridge._text_cache_evict(scratch)
    finally:
        os.environ.pop("ZETHUS_TEXT_CACHE_MB", None)
    left = sorted(p.name for p in base.glob("*/*"))
    check("the cache cap evicts the least recently used entry and keeps the rest",
          [Path(p).name for p in facts["evicted"]] == ["old"] and left == ["mid", "new"]
          and facts["bytes"] <= facts["cap"],
          _json.dumps({"evicted": [Path(p).name for p in facts["evicted"]], "left": left,
                       "bytes": facts["bytes"], "cap": facts["cap"]}))
    os.environ["ZETHUS_TEXT_CACHE_MB"] = "0"
    try:
        unbounded = engine_bridge._text_cache_evict(scratch)
    finally:
        os.environ.pop("ZETHUS_TEXT_CACHE_MB", None)
    check("a cap of 0 is unbounded: nothing is evicted",
          unbounded["evicted"] == [] and sorted(p.name for p in base.glob("*/*")) == ["mid", "new"],
          _json.dumps({"evicted": unbounded["evicted"]}))
    shutil.rmtree(scratch, ignore_errors=True)

    # -- the cap through the real path: a seed sweep cannot grow the cache without bound ---------
    sweep_root = ROOT / 'Temp' / 'probe_z197_sweep'
    shutil.rmtree(sweep_root, ignore_errors=True)
    os.environ['ZETHUS_TEXT_CACHE_MB'] = '8'          # one 6 MB entry fits, a second must push it out
    os.environ.pop('ZETHUS_TEXT_CACHE', None)

    def big_encode(job, note=None):
        return {'text_hidden_states': np.full((8, 3840, 49), 1.0, dtype='<f4'),
                'text_attention_mask': np.ones((8,), dtype='<f4'),
                'prompt': job.get('prompt'), 'family': 'ltx25_distilled'}

    sweep_job = {'model_id': 'ltx-2.5-22b-distilled_diffusion_model_int8_convrot',
                 'negative_prompt': '', 'steps': 8, 'seed': 3}
    keys = []
    receipts = []
    disk_after = []
    try:
        for index in range(3):
            out = engine_bridge.hybrid_prestage(
                {**sweep_job, 'job_id': f'sweep_{index}', 'prompt': f'sweep prompt {index} {time.time_ns()}'},
                emit=None, encode=big_encode, flush=lambda note=None: {}, staging_root=sweep_root)
            keys.append(out['staging']['text_cache']['key'])
            receipts.append(dict(out['staging']['text_cache']))
            disk_after.append(sum(f.stat().st_size for f in (sweep_root / 'Temp' / 'ipc_text_cache').rglob('*') if f.is_file()))
    finally:
        os.environ.pop('ZETHUS_TEXT_CACHE_MB', None)
    sweep_base = sweep_root / 'Temp' / 'ipc_text_cache'
    entries = list(sweep_base.glob('*/*'))
    live = sum(f.stat().st_size for e in entries for f in e.iterdir() if f.is_file())
    cap8 = 8 * 1024 * 1024
    check('a seed sweep through the real path stays under the cap, and the entry it just wrote survives',
          len(entries) >= 1 and live <= cap8 and (sweep_base / 'ltx25_distilled' / keys[-1]).is_dir(),
          _json.dumps({'entries': len(entries), 'live_bytes': live, 'cap': cap8}))
    # Z-197's card leg judges these off the receipt, so the worker's own figures must be on it and must be true
    check("a miss's receipt carries the worker's own cap and the bytes the cache held once the commit was done (the card leg reads them, not an environment variable)",
          len(receipts) == 3 and all(r.get('cap') == cap8 and r.get('bytes') == disk for r, disk in zip(receipts, disk_after)),
          _json.dumps({'receipts': receipts, 'disk': disk_after}))
    check("a miss's receipt names the entries its commit evicted, and they are gone from disk",
          sum(len(r.get('evicted') or []) for r in receipts) >= 2
          and all(not Path(p).exists() for r in receipts for p in (r.get('evicted') or [])),
          _json.dumps([r.get('evicted') for r in receipts]))
    shutil.rmtree(sweep_root, ignore_errors=True)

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
    print("== Z-110 + Z-141 hybrid pre-stage probe ==")
    section_protocol()
    section_protocol_v12()
    section_protocol_v13()
    section_real_contract()
    section_staging()
    section_order_and_dispatch()
    section_h3_geometry()
    section_h3_noise()
    section_h3_prestage()
    section_prestage_timing()
    section_z185_demote()
    section_z185_text_cache()
    section_h3_dispatch()
    section_h3_route_components()
    section_z241_staging_release()
    section_z197_c1()
    section_z290_attention()
    section_w4a8_families()
    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_hybrid_prestage.json"
    receipt.write_text(json.dumps({
        "task": "Z-110 + Z-141", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
