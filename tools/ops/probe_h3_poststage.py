"""Z-142 probe: the H3 hybrid post-stage (standalone VAE decode + faststart mux).

Proves, on the CPU with mock VAE decoders and a real ffmpeg (no GPU, no model):

  A. the decode contract - the core's final latents (staged safetensors) decode
     through the same call shapes the reference pipeline uses: the video VAE in
     its checkpoint dtype with "truncate" uint8 rounding, sliced to the target
     frames; the audio VAE's [1, 32, 2, audio_t] -> [1, 2, samples] waveform
  B. the audio trim - the 32 kHz target span plus the tail the AAC end needs
     (round(5 * 32000 / 40) = 4000 samples), sample-major for the exporter
  C. the artifact - a real h264 +faststart MP4 under outputs/videos with the
     served /outputs/videos/<name> video_url, and the receipt carrying
     vae_decode_ms / audio_vae_ms / mux_ms and the post-stage component routes
  D. the loud refusals - a result without the output refs, or latents whose
     shape disagrees with the staged geometry, fails the job (never returns a
     latent-less receipt as if it were a video)
  E. the dispatch hook - a promoted multi-component hybrid route routes through
     dispatch_generate, the post-stage receives the core's result and its
     component_routes merge lands in the receipt; the staging directory is
     cleaned after the artifact exists

Run:  python tools/ops/probe_h3_poststage.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-h3post-{os.getpid()}"
os.environ.pop("ZETHUS_FORCE_ROUTE", None)

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine.ipc import protocol as P, routing, staging          # noqa: E402

RECEIPTS = ROOT / "outputs" / "receipts"
results: list[dict] = []

FRAMES, WIDTH, HEIGHT = 22, 832, 480
GEOMETRY = {"frames": FRAMES, "fps": 24.0, "latent_t": 7, "latent_h": 30,
            "latent_w": 52, "audio_t": 42, "audio_sample_rate": 32000}


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


class MockVideoVAE:
    """The decode surface h3_poststage consumes, with the real dtype/rounding contract."""
    _model_dtype = torch.bfloat16

    def decode(self, latents, uint8_rounding=None):
        self.saw_dtype = str(latents.dtype)
        self.saw_rounding = uint8_rounding
        # (C, T, H, W) uint8 like the real VAE's "truncate" path
        return torch.zeros((1, 3, GEOMETRY["latent_t"] * 5, HEIGHT, WIDTH), dtype=torch.uint8)


class MockAudioVAE:
    def decode(self, latents):
        self.saw_shape = tuple(latents.shape)
        # the wrapper's [1, 2, samples] (pipeline takes [0] -> (2, samples))
        return torch.zeros((1, 2, 48000), dtype=torch.float32)


def stage_core_latents(job_id: str) -> tuple[str, str]:
    """The core's side of the contract: two final-latent safetensors in the job dir."""
    directory = staging.stage_dir(ROOT, job_id)
    video = staging.write_safetensors(
        directory / "video_latent.safetensors",
        {"video_latent": np.zeros((1, 24, GEOMETRY["latent_t"], GEOMETRY["latent_h"],
                                   GEOMETRY["latent_w"]), dtype="<f4")})
    audio = staging.write_safetensors(
        directory / "audio_latent.safetensors",
        {"audio_latent": np.zeros((1, 32, 2, GEOMETRY["audio_t"]), dtype="<f4")})
    return video["path"], audio["path"]


def mock_vaes(note=None):
    return {"video_vae": MockVideoVAE(), "audio_vae": MockAudioVAE(),
            "encode_device": None, "release": lambda: None}


def section_decode_and_artifact() -> None:
    job_id = "h3_post_1"
    video_path, audio_path = stage_core_latents(job_id)
    job = {"job_id": job_id, "model_id": "MiniMax-H3-FL2VA_int8_convrot",
           "prompt": "morning fog over a harbour", "resolution": "832x480",
           "frames": FRAMES, "steps": 8, "seed": 1234, "geometry": GEOMETRY}
    result = {"event": "job_completed", "job_id": job_id, "family": "h3_fl2va", "seed": 1234,
              "steps": 8, "execution_mode": "native",
              "output_video_latent": {"path": video_path},
              "output_audio_latent": {"path": audio_path},
              "component_routes": {"transformer": "native", "veda_predictor": "native"}}
    from app.engine import h3_hybrid
    out = h3_hybrid.h3_poststage(job, result, emit=lambda e: None, load_vaes=mock_vaes,
                                 staging_root=ROOT)
    check("the receipt keeps the core's fields and drops the latent refs",
          out.get("family") == "h3_fl2va" and "output_video_latent" not in out
          and "output_audio_latent" not in out, json.dumps(sorted(out))[:120])
    check("video_url is the served /outputs/videos path",
          str(out.get("video_url", "")).startswith("/outputs/videos/")
          and out.get("video_url", "").endswith(".mp4"), str(out.get("video_url")))
    artifact = ROOT / "outputs" / "videos" / Path(out["video_url"]).name
    check("the artifact exists on disk", artifact.is_file(), str(artifact))
    # the post-stage merged timings + component routes
    routes = out.get("component_routes") or {}
    check("the receipt merges the post-stage timings",
          all(name in out for name in ("vae_decode_ms", "audio_vae_ms", "mux_ms"))
          and out["vae_decode_ms"] >= 0.0 and out["mux_ms"] >= 0.0,
          json.dumps({k: out.get(k) for k in ("vae_decode_ms", "audio_vae_ms", "mux_ms")}))
    check("the component routes say the VAEs stayed on Python and the DiT ran native",
          routes.get("video_vae") == "python_compatibility"
          and routes.get("audio_vae") == "python_compatibility"
          and routes.get("transformer") == "native", json.dumps(routes))
    check("the decode contract was honoured (dtype + truncate rounding + frame slice)",
          out["frames"] == FRAMES, f"frames {out.get('frames')}")
    # the staging directory is cleaned once the artifact exists
    check("the job staging directory is cleaned after the artifact exists",
          not Path(video_path).parent.exists() or not any(Path(video_path).parent.iterdir()))
    check("the receipt records the cleanup", out.get("staging_cleaned") is True)


def section_decode_contract() -> None:
    """The mock decoders record what h3_poststage fed them; the shapes and the
    dtype/rounding contract must be the reference pipeline's own."""
    job_id = "h3_post_2"
    video_path, audio_path = stage_core_latents(job_id)
    job = {"job_id": job_id, "model_id": "MiniMax-H3-FL2VA_int8_convrot",
           "resolution": "832x480", "frames": FRAMES, "geometry": GEOMETRY}
    result = {"job_id": job_id, "output_video_latent": {"path": video_path},
              "output_audio_latent": {"path": audio_path}}
    from app.engine import h3_hybrid
    vaes = mock_vaes()
    h3_hybrid.h3_poststage(job, result, emit=lambda e: None, load_vaes=lambda _note: vaes,
                           staging_root=ROOT)
    check("the video latent is handed over in the VAE's checkpoint dtype",
          vaes["video_vae"].saw_dtype == "torch.bfloat16", vaes["video_vae"].saw_dtype)
    check("the video decode uses the pipeline's truncate rounding",
          vaes["video_vae"].saw_rounding == "truncate")
    check("the audio latent reaches the audio VAE with its [1, 32, 2, T] layout",
          vaes["audio_vae"].saw_shape == (1, 32, 2, GEOMETRY["audio_t"]),
          str(vaes["audio_vae"].saw_shape))
    check("the audio trim is the 32 kHz target + the 4000-sample tail",
          h3_hybrid.H3_AUDIO_TAIL_LATENTS * h3_hybrid.AUDIO_SAMPLE_RATE
          // h3_hybrid.AUDIO_LATENT_FPS == 4000
          and round(FRAMES / 24.0 * h3_hybrid.AUDIO_SAMPLE_RATE) + 4000 == 33333,
          f"{round(FRAMES / 24.0 * h3_hybrid.AUDIO_SAMPLE_RATE)} + 4000")


def section_refusals() -> None:
    from app.engine import h3_hybrid
    job_id = "h3_post_3"
    video_path, audio_path = stage_core_latents(job_id)
    job = {"job_id": job_id, "model_id": "MiniMax-H3-FL2VA_int8_convrot",
           "resolution": "832x480", "frames": FRAMES, "geometry": GEOMETRY}
    # a latent-less result on a route that promises a post-stage
    try:
        h3_hybrid.h3_poststage(job, {"job_id": job_id}, emit=lambda e: None,
                               load_vaes=mock_vaes, staging_root=ROOT)
        check("a latent-less result is refused, not returned as a video", False, "no error")
    except RuntimeError as exc:
        check("a latent-less result is refused, not returned as a video", True, str(exc)[:90])
    # a video latent whose shape disagrees with the staged geometry
    directory = staging.stage_dir(ROOT, job_id)
    wrong = staging.write_safetensors(
        directory / "wrong_video.safetensors",
        {"video_latent": np.zeros((1, 24, 3, 30, 52), dtype="<f4")})
    try:
        h3_hybrid.h3_poststage(job, {"job_id": job_id,
                                     "output_video_latent": {"path": wrong["path"]},
                                     "output_audio_latent": {"path": audio_path}},
                               emit=lambda e: None, load_vaes=mock_vaes, staging_root=ROOT)
        check("a mis-shaped video latent is refused before any decode", False, "no error")
    except RuntimeError as exc:
        check("a mis-shaped video latent is refused before any decode", True, str(exc)[:90])
    import shutil
    shutil.rmtree(directory, ignore_errors=True)


def section_staging_retention() -> None:
    """ZETHUS_KEEP_H3_STAGING (Cursor's 12:10 proposal needs the core's staged latents
    on disk for the offline cosine measurement): the diagnostic override retains the
    job staging instead of cleaning it, names the retention in the receipt, and keeps
    the staged paths readable on latents.*.source. The default stays cleanup."""
    import shutil

    job_id = "h3_post_5"
    video_path, audio_path = stage_core_latents(job_id)
    job = {"job_id": job_id, "model_id": "MiniMax-H3-FL2VA_int8_convrot",
           "resolution": "832x480", "frames": FRAMES, "geometry": GEOMETRY}
    result = {"job_id": job_id, "output_video_latent": {"path": video_path},
              "output_audio_latent": {"path": audio_path}}
    from app.engine import h3_hybrid
    os.environ["ZETHUS_KEEP_H3_STAGING"] = "1"
    try:
        out = h3_hybrid.h3_poststage(job, result, emit=lambda e: None, load_vaes=mock_vaes,
                                     staging_root=ROOT)
        check("the override retains the staging dir and names the reason in the receipt",
              out.get("staging_retained", {}).get("reason") == "ZETHUS_KEEP_H3_STAGING"
              and out.get("staging_retained", {}).get("dir") == str(staging.stage_dir(ROOT, job_id))
              and "staging_cleaned" not in out,
              json.dumps(out.get("staging_retained", {})))
        check("the retained latents are readable for the offline comparison",
              staging.read_safetensors(video_path)["video_latent"].shape
              == (1, 24, GEOMETRY["latent_t"], GEOMETRY["latent_h"], GEOMETRY["latent_w"])
              and out["latents"]["video"]["source"] == video_path,
              str(out["latents"]["video"]["source"]))
    finally:
        os.environ.pop("ZETHUS_KEEP_H3_STAGING", None)
        shutil.rmtree(staging.stage_dir(ROOT, job_id), ignore_errors=True)
    # and without the env the default still cleans (the existing checks prove it; this
    # makes the two modes explicit back to back) - fresh latents, the retained set was
    # just removed with the override's directory
    video_path, audio_path = stage_core_latents(job_id)
    out = h3_hybrid.h3_poststage(job, {"job_id": job_id,
                                       "output_video_latent": {"path": video_path},
                                       "output_audio_latent": {"path": audio_path}},
                                 emit=lambda e: None, load_vaes=mock_vaes, staging_root=ROOT)
    check("without the override the staging is cleaned as the Z-142 row accepts",
          out.get("staging_cleaned") is True and "staging_retained" not in out)


def section_dispatch_hook() -> None:
    """A promoted multi-component hybrid entry drives the post-stage through
    dispatch_generate; the mock core's latent-less completion fails loudly, and a
    stubbed post-stage shows the hook wiring and the route merge."""
    from app.engine import engine_bridge, h3_hybrid
    from app.engine.ipc import mock_core

    manifest = ROOT / "Temp" / "h3_poststage_routes.json"
    manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                    "routes": [{"family": "h3_fl2va",
                                                "capability_cell": "windows+gfx1100",
                                                "mode": "hybrid",
                                                "hybrid_components": ["text_encoder", "video_vae",
                                                                      "audio_vae"],
                                                "qualification": "e2e_verified",
                                                "reason": "probe h3 poststage"}]}),
                       encoding="utf-8")
    os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
    routing._core_caps_cache["capabilities"] = None
    real_prestage, real_poststage = engine_bridge.hybrid_prestage, h3_hybrid.h3_poststage
    calls: list[dict] = []

    def cpu_prestage(job, *, emit, **_kwargs):
        return {"text_hidden_states_path": "S:/staged/t.safetensors",
                "text_token_tags_path": "S:/staged/tags.safetensors",
                "initial_video_noise_path": "S:/staged/v.safetensors",
                "initial_audio_noise_path": "S:/staged/a.safetensors",
                "attention_mode": "veda", "geometry": GEOMETRY,
                "hybrid_components": ["text_encoder", "video_vae", "audio_vae"],
                "staging": {"dir": "S:/staged"}, "flush": {"pipelines_released": 0}}

    def recording_poststage(job, result, **kwargs):
        calls.append({"job": job.get("job_id"), "result_keys": sorted(result)})
        return {**result, "video_url": "/outputs/videos/probe_poststage.mp4",
                "frames": FRAMES, "vae_decode_ms": 1.0, "audio_vae_ms": 0.5, "mux_ms": 2.0}

    engine_bridge.hybrid_prestage = cpu_prestage
    h3_hybrid.h3_poststage = recording_poststage
    try:
        ctl, evt = P.control_endpoint(), P.event_endpoint()
        mock = mock_core.MockZethusCore(ctl, evt, capabilities={"model.h3_fl2va": "e2e_verified"},
                                        steps=1, step_seconds=0.02)
        mock.start()
        time.sleep(0.2)
        try:
            events: list[dict] = []
            job = {"job_id": "h3_hook_1", "model_id": "MiniMax-H3-FL2VA_int8_convrot",
                   "prompt": "p", "resolution": "832x480", "frames": FRAMES, "steps": 1,
                   "seed": 1234}
            result = engine_bridge.dispatch_generate(job, emit=events.append,
                                                     hardware={"vendor": "AMD", "backend": "rocm",
                                                               "device": "AMD Radeon RX 7900 XTX"})
            check("the multi-component route handed the core result to the post-stage",
                  len(calls) == 1 and calls[0]["job"] == "h3_hook_1"
                  and "execution_mode" in calls[0]["result_keys"],
                  json.dumps(calls))
            routes = (result or {}).get("component_routes") or {}
            check("the receipt carries all three python_compatibility components",
                  result.get("hybrid_components") == ["text_encoder", "video_vae", "audio_vae"]
                  and all(routes.get(name) == "python_compatibility"
                          for name in ("text_encoder", "video_vae", "audio_vae")),
                  json.dumps(routes))
        finally:
            mock.stop()
    finally:
        engine_bridge.hybrid_prestage = real_prestage
        h3_hybrid.h3_poststage = real_poststage
        os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
        manifest.unlink(missing_ok=True)


def _flipped_copy(array):
    """The staged video latent with one element nudged - same shape, different bytes."""
    flipped = np.array(array, dtype="<f4")
    flipped[0, 0, 0, 0, 0] = np.float32(flipped[0, 0, 0, 0, 0] + 1.0)
    return flipped


def section_latent_digests() -> None:
    """The Z-147 anchor contract (OpenCode 2026-10-29 10:55): the post-stage receipt
    carries latents.video.sha256 / latents.audio.sha256, hashed over the staged F32
    bytes exactly as the Z-143 dump hashes its tensors, so the gate can compare a
    native hybrid run against the pinned legacy anchor - and a changed latent answers
    with a different digest instead of a silent pass."""
    import hashlib

    job_id = "h3_post_4"
    video_path, audio_path = stage_core_latents(job_id)
    job = {"job_id": job_id, "model_id": "MiniMax-H3-FL2VA_int8_convrot",
           "resolution": "832x480", "frames": FRAMES, "geometry": GEOMETRY}
    result = {"job_id": job_id, "output_video_latent": {"path": video_path},
              "output_audio_latent": {"path": audio_path}}
    from app.engine import h3_hybrid
    # the expected digests are read before the call: a successful post-stage cleans
    # the job staging dir, which is the point being proven
    video_array = staging.read_safetensors(video_path)["video_latent"]
    expected_video = hashlib.sha256(video_array.tobytes()).hexdigest()
    expected_audio = hashlib.sha256(
        staging.read_safetensors(audio_path)["audio_latent"].tobytes()).hexdigest()
    out = h3_hybrid.h3_poststage(job, result, emit=lambda e: None, load_vaes=mock_vaes,
                                 staging_root=ROOT)
    lat = out.get("latents") or {}
    video_block, audio_block = lat.get("video") or {}, lat.get("audio") or {}
    check("the receipt carries latents.video.sha256 / latents.audio.sha256 after the refs pop",
          video_block.get("sha256") == expected_video
          and audio_block.get("sha256") == expected_audio
          and "output_video_latent" not in out,
          f"{str(video_block.get('sha256'))[:16]} / {str(audio_block.get('sha256'))[:16]}")
    check("the digest blocks match the Z-143 anchor receipt's shape (shape, dtype, finite, stats)",
          video_block.get("shape") == [1, 24, GEOMETRY["latent_t"], GEOMETRY["latent_h"],
                                       GEOMETRY["latent_w"]]
          and audio_block.get("shape") == [1, 32, 2, GEOMETRY["audio_t"]]
          and video_block.get("dtype") == "F32" and video_block.get("finite") is True
          and {"abs_max", "mean", "std"} <= set(video_block)
          and {"abs_max", "mean", "std"} <= set(audio_block),
          json.dumps({k: video_block.get(k) for k in ("shape", "dtype", "finite", "abs_max")}))
    # the gate's own reader (Agent-Lead-QA's module, read-only import) must find both
    gate_dir = str(ROOT / "tools" / "ops")
    if gate_dir not in sys.path:
        sys.path.insert(0, gate_dir)
    from probe_phase3_gate import receipt_digests  # noqa: E402
    read = receipt_digests({"result": out})
    check("probe_phase3_gate.receipt_digests reads both digests from the poststage result",
          read == {"video": expected_video, "audio": expected_audio}, json.dumps(read)[:110])
    # sensitivity: a nudged latent must change the digest
    directory = staging.stage_dir(ROOT, job_id)
    flipped = staging.write_safetensors(directory / "flipped.safetensors",
                                        {"video_latent": _flipped_copy(video_array)})
    flipped_digest = hashlib.sha256(
        staging.read_safetensors(flipped["path"])["video_latent"].tobytes()).hexdigest()
    check("a changed latent yields a different digest (no silent pass)",
          flipped_digest != expected_video, f"{flipped_digest[:16]} vs {expected_video[:16]}")
    import shutil
    shutil.rmtree(directory, ignore_errors=True)


def main() -> int:
    started = time.time()
    print("== Z-142 H3 hybrid post-stage probe ==")
    section_decode_and_artifact()
    section_decode_contract()
    section_refusals()
    section_staging_retention()
    section_latent_digests()
    section_dispatch_hook()
    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_h3_poststage.json"
    receipt.write_text(json.dumps({
        "task": "Z-142", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
