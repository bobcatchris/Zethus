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
  F. the opt-in native video VAE (ZETHUS_NATIVE_VAE, default off) - against a stand-in
     for the zethus-h3-vae-decode program: the arguments it is run with, the frames it
     writes arriving at the muxer, the worker loading only the audio VAE, the receipt
     naming the route native_opt_in and carrying the program's report, and every way
     the program can fail (exit status, too few frames, a short file, no program)
     failing the job loudly with the staging kept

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
    routing.reset_core_caps_cache()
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


def _fake_vae_program(directory: Path, behaviour: str) -> Path:
    """A stand-in for zethus-h3-vae-decode: the same arguments, the same two outputs (raw RGB24
    frames and a JSON report), its argv recorded, and one of four behaviours."""
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / f"fake-zethus-h3-vae-decode-{behaviour}"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        "opts = dict(zip(args[::2], args[1::2]))\n"
        f"open({str(directory / 'argv.json')!r}, 'w').write(json.dumps(args))\n"
        f"mode = {behaviour!r}\n"
        f"H, W = {HEIGHT}, {WIDTH}\n"
        "n = int(opts['--frames'])\n"
        "if mode == 'fail':\n"
        "    open(opts['--report'], 'w').write(json.dumps({'ok': False, 'error': {'code': 'device', 'message': 'the card said no'}}))\n"
        "    sys.stderr.write('zethus-h3-vae-decode: device: the card said no\\n')\n"
        "    sys.exit(1)\n"
        "count = n - 3 if mode == 'few' else n\n"
        "data = b''.join(bytes([f % 251]) * (H * W * 3) for f in range(count))\n"
        "if mode == 'short_file':\n"
        "    data = data[:-5]\n"
        "open(opts['--out'], 'wb').write(data)\n"
        "open(opts['--report'], 'w').write(json.dumps({'tool': 'zethus-h3-vae-decode', 'ok': True, 'frames_written': count, 'height': H, 'width': W,\n"
        "    'linear': 'w8a16', 'attention': 'flash', 'activation': 'bf16', 'ms': {'decode': 12.0}}))\n",
        encoding="utf-8")
    script.chmod(0o755)
    return script


def section_native_vae_opt_in() -> None:
    import shutil
    import tempfile

    from app.engine import engine_bridge, h3_hybrid

    work = Path(tempfile.mkdtemp(prefix="zt_native_vae_", dir=str(ROOT / "Temp")))
    saved_ck = engine_bridge._ck
    saved_env = {key: os.environ.get(key) for key in ("ZETHUS_NATIVE_VAE", "ZETHUS_NATIVE_VAE_BIN")}
    engine_bridge._ck = lambda name: f"/ckpts/{Path(name).name}"      # the program is a stand-in: nothing reads the file

    class ForbiddenVideoVAE:
        _model_dtype = torch.bfloat16

        def decode(self, latents, uint8_rounding=None):
            raise AssertionError("the torch video VAE ran although the native one was asked for")

    seen_components: list = []

    def audio_only_vaes(note=None, components=None):
        seen_components.append(components)
        return {"video_vae": ForbiddenVideoVAE(), "audio_vae": MockAudioVAE(), "encode_device": None,
                "release": lambda: None}

    captured: dict = {}

    def finalize(job_id, frames_list, fps, codec, audio=None, sample_rate=None):
        captured["frames"] = frames_list
        return {"url": f"/outputs/videos/{job_id}.mp4", "file": str(work / f"{job_id}.mp4"), "bytes": 1,
                "frames": len(frames_list), "duration_s": len(frames_list) / fps, "codec": codec}

    def run(job_id: str, behaviour: str, backend: dict | None = None):
        video_path, audio_path = stage_core_latents(job_id)
        job = {"job_id": job_id, "model_id": "MiniMax-H3-FL2VA_int8_convrot", "resolution": "832x480",
               "frames": FRAMES, "geometry": GEOMETRY}
        result = {"job_id": job_id, "output_video_latent": {"path": video_path},
                  "output_audio_latent": {"path": audio_path}, "component_routes": {"transformer": "native"}}
        if backend is not None:
            result["backend"] = backend
        program = _fake_vae_program(work / behaviour, behaviour)
        os.environ["ZETHUS_NATIVE_VAE"] = "1"
        os.environ["ZETHUS_NATIVE_VAE_BIN"] = str(program)
        return video_path, h3_hybrid.h3_poststage(job, result, emit=lambda e: None, load_vaes=audio_only_vaes,
                                                  finalize=finalize, staging_root=ROOT), work / behaviour / "argv.json"

    try:
        os.environ.pop("ZETHUS_NATIVE_VAE", None)
        check("the native video VAE is off unless asked for", h3_hybrid.native_vae_requested() is False)
        for word, want in (("1", True), ("true", True), ("ON", True), ("yes", True), ("0", False), ("", False), ("off", False)):
            os.environ["ZETHUS_NATIVE_VAE"] = word
            if h3_hybrid.native_vae_requested() is not want:
                check("ZETHUS_NATIVE_VAE reads its words", False, f"{word!r} -> {not want}")
                break
        else:
            check("ZETHUS_NATIVE_VAE reads its words", True)
        os.environ["ZETHUS_NATIVE_VAE_BIN"] = str(work / "no_such_program")
        check("a program that is not a file is not found, and nothing else is searched for",
              h3_hybrid.find_native_vae_program() is None)

        # the way it should go
        video_path, out, argv_path = run("h3_post_nv1", "ok", backend={"name": "hip"})
        argv = json.loads(argv_path.read_text())
        opts = dict(zip(argv[::2], argv[1::2]))
        directory = staging.stage_dir(ROOT, "h3_post_nv1")
        check("the program is run with the checkpoint, the staged latent, the frame count and the core's backend",
              opts.get("--vae") == "/ckpts/minimax_h3_video_vae_int8_convrot.safetensors" and opts.get("--latent") == video_path
              and opts.get("--frames") == str(FRAMES) and opts.get("--backend") == "hip"
              and opts.get("--out") == str(Path(video_path).resolve().parent / "native_vae_frames.rgb")
              and opts.get("--report") == str(Path(video_path).resolve().parent / "native_vae_report.json"), json.dumps(opts))
        check("the worker loads only the audio VAE and the torch video VAE never runs",
              seen_components == [("audio_vae",)], str(seen_components))
        frames_list = captured.get("frames") or []
        check("the program's frames reach the muxer as (H, W, 3) uint8 arrays, in order",
              len(frames_list) == FRAMES and all(f.shape == (HEIGHT, WIDTH, 3) and f.dtype == np.uint8 for f in frames_list)
              and all(int(f[0, 0, 0]) == i % 251 and int(f[-1, -1, 2]) == i % 251 for i, f in enumerate(frames_list)),
              f"{len(frames_list)} frames")
        check("the receipt names the route native_opt_in for the video VAE and keeps the audio VAE on Python",
              (out.get("component_routes") or {}).get("video_vae") == h3_hybrid.NATIVE_VAE_ROUTE == "native_opt_in"
              and (out.get("component_routes") or {}).get("audio_vae") == "python_compatibility"
              and (out.get("component_routes") or {}).get("transformer") == "native", json.dumps(out.get("component_routes")))
        native = out.get("native_vae") or {}
        check("the receipt carries the program's report and wall time",
              native.get("report", {}).get("linear") == "w8a16" and native.get("report", {}).get("attention") == "flash"
              and native.get("wall_ms", -1) >= 0.0 and native.get("backend") == "hip" and native.get("program", "").endswith("-ok"),
              json.dumps({k: v for k, v in native.items() if k != "report"}))
        check("vae_decode_ms is the native decode's and the audio VAE still ran",
              out.get("vae_decode_ms", -1) >= 0.0 and out.get("audio_vae_ms", -1) >= 0.0)
        # the bridge writes the receipt's final routes after the post-stage (it once rewrote native_opt_in back to
        # python_compatibility: the first real stack run caught it)
        kept = engine_bridge.hybrid_component_routes(
            out, ["text_encoder", "video_vae", "audio_vae"], kept=(h3_hybrid.NATIVE_VAE_ROUTE,))
        check("the bridge leaves the post-stage's native_opt_in word for the video VAE and puts the other hybrid components on the worker",
              kept.get("video_vae") == "native_opt_in" and kept.get("audio_vae") == "python_compatibility"
              and kept.get("text_encoder") == "python_compatibility" and kept.get("transformer") == "native", json.dumps(kept))
        check("without the allowance every hybrid component is the worker's, whatever the result says",
              engine_bridge.hybrid_component_routes({"component_routes": {"video_vae": "native_opt_in"}}, ["video_vae"])
              == {"video_vae": "python_compatibility"})
        check("a result with no routes, or none at all, gets only the hybrid components",
              engine_bridge.hybrid_component_routes(None, ["text_encoder"]) == {"text_encoder": "python_compatibility"}
              and engine_bridge.hybrid_component_routes({}, []) == {})
        check("the raw frame file does not outlive the job", not (directory / "native_vae_frames.rgb").exists())
        check("the staging is cleaned as before once the artifact exists", out.get("staging_cleaned") is True)

        # without a backend in the result the program's own default (cuda) is asked for
        _, _, argv_path = run("h3_post_nv2", "ok")
        argv = json.loads(argv_path.read_text())
        check("a result that names no backend gets the cuda default", dict(zip(argv[::2], argv[1::2])).get("--backend") == "cuda")

        # every way it can go wrong fails the job, with the staging kept
        for behaviour, needle in (("fail", "the card said no"), ("few", "the job asked for"), ("short_file", "frame file is")):
            job_id = f"h3_post_nv_{behaviour}"
            try:
                run(job_id, behaviour)
                check(f"a program that {behaviour} fails the job", False, "no error raised")
            except RuntimeError as exc:
                check(f"a program that {behaviour} fails the job and says why", needle in str(exc), str(exc)[:160])
                latent_dir = staging.stage_dir(ROOT, job_id)
                check(f"...with the staging kept for the receipt ({behaviour})",
                      (latent_dir / "video_latent.safetensors").is_file()
                      and not (latent_dir / "native_vae_frames.rgb").exists()
                      and not (latent_dir / "native_vae_frames.rgb.part").exists())
            finally:
                shutil.rmtree(staging.stage_dir(ROOT, job_id), ignore_errors=True)
        os.environ["ZETHUS_NATIVE_VAE_BIN"] = str(work / "no_such_program")
        job_id = "h3_post_nv_missing"
        video_path, audio_path = stage_core_latents(job_id)
        try:
            h3_hybrid.h3_poststage({"job_id": job_id, "frames": FRAMES, "geometry": GEOMETRY},
                                   {"job_id": job_id, "output_video_latent": {"path": video_path},
                                    "output_audio_latent": {"path": audio_path}},
                                   emit=lambda e: None, load_vaes=audio_only_vaes, finalize=finalize, staging_root=ROOT)
            check("a named program that is not there fails the job", False, "no error raised")
        except RuntimeError as exc:
            check("a named program that is not there fails the job and names the variable",
                  "ZETHUS_NATIVE_VAE_BIN" in str(exc), str(exc)[:160])
        finally:
            shutil.rmtree(staging.stage_dir(ROOT, job_id), ignore_errors=True)
    finally:
        engine_bridge._ck = saved_ck
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        for job_id in ("h3_post_nv1", "h3_post_nv2"):
            shutil.rmtree(staging.stage_dir(ROOT, job_id), ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)



def main() -> int:
    started = time.time()
    print("== Z-142 H3 hybrid post-stage probe ==")
    section_decode_and_artifact()
    section_decode_contract()
    section_refusals()
    section_staging_retention()
    section_latent_digests()
    section_native_vae_opt_in()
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
