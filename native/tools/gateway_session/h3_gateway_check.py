"""The H3 hybrid route through the gateway's own functions, against a core the script starts.

Two modes, the same code path:

  default   CPU only (no GPU, no lease): a core on the host backend. Nothing of the job runs here to stand in for: the pre-stage
            stages a job's inputs only (the prompt's token ids, the pictures as pixels, the CPU noise tape) and the core runs
            every model stage, so the one stand-in is the VRAM flush (nothing is released); a host core cannot finish a 50 block
            job, so the admitted job is watched for a few seconds and cancelled. This is the door check: does the core admit
            the job the gateway really builds, and does its reader take the files the product's own staging writer makes?
  --real    on the card, under the lease the caller holds (h3_session.ps1): the HIP core runs every stage - the text encode, the
            pictures and the decode (decode_outputs, IPC 1.5) - and dispatch_generate muxes the two files it writes. ZETHUS_KEEP_H3_STAGING
            keeps the two latents so they can be compared with the legacy anchor afterwards.

What it runs, all of it the repo's own code: the job as backend/app/main.py makes it (GenerateRequest's defaults and the key
mapping of the generate handler); engine_bridge.dispatch_generate (the route decision against the live core's capabilities,
h3_hybrid.h3_prestage with the real staging writer and the real CPU noise tape drawn with the job's seed, the repo's own
ZethusCoreClient._generate_spec, the core's door, and h3_hybrid.h3_poststage_core's mux when the job asked the core to decode).
The core takes the claims the repository commits
(native/qualification), so a job's qualification stamp is what the tree carries for the family (h3_fl2va: e2e_verified; h3_fasth3_omni:
build_verified until its latent envelope is ratified and a claim is committed). A rehearsal copy of the route table, under Temp and never
committed, asks for that same state, so the route is granted without promoting anything; --rehearsal-claim is the older way (a claim of
e2e_verified under Temp), kept for a run that needs the stamp.

It also states, from the pre-stage's own return value, whether the job asked the core to decode the clip (staged["decode_outputs"]),
which is what decides whether dispatch_generate muxes; nothing on this side decodes.

--family picks the model: h3_fl2va (the default: the Z-143 anchor, 22 frames) or h3_fasth3_omni (Z-148: the frozen h3-fasth3-omni-short
workload, 175 frames, compared with the legacy VSA anchor). The rehearsal claim and route copy name the family; the job is the one the
gateway builds for that family's model id, so what runs is what the product would stage.

usage: h3_gateway_check.py [--family h3_fl2va|h3_fasth3_omni] [--real] [--poststage] [--keyframes none|first|last|both]
                           [--attention MODE] [--watch S] [--join S] [--frames N] [--resolution WxH] [--steps N] [--seed N]
                           [--cancel-after-steps N] [--cancel-delay-ms MS] [--timeout S] [--job-id ID] [--pipe-base BASE] [--tag TAG] [--keep]
                           [--core PATH] [--rehearsal-claim]"""
import argparse
import base64
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))

FAMILIES = {
    # family -> (the model id the studio sends, the pixel frames of the family's reference workload, the legacy anchor the latents are
    #            compared with ("" = h3_latent_compare.py's own default, the Z-143 dump), the line printed under the step times)
    "h3_fl2va": ("MiniMax-H3-FL2VA_int8_convrot", 22, "", "the gate's dense-flash ceiling is 10.54 s, converged 7.47 s"),
    "h3_eros": ("10Eros_Max_H3_FL2VA-NVFP4-HQ", 22, "", "the gate's dense-flash ceiling is 10.54 s, converged 7.47 s"),
    "h3_fasth3_omni": ("FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot", 175, "Temp/golden/h3_fasth3_omni_short_latents.pt",
                       "the legacy VSA anchor converged at 14.2958 s/step (tools/baselines/h3_fasth3_omni_short.json)"),
}

# what a host core's mock device says when the first block's scratch does not fit its fixed budget (native/backends/mock/src/mock_backend.cpp, whose words
# native/tests/backends/mock_backend_test.cpp pins)
MOCK_DEVICE_FULL = re.compile(r"the mock device has \d+ bytes free; \d+ were requested")

ap = argparse.ArgumentParser()
ap.add_argument("--family", default="h3_fl2va", choices=sorted(FAMILIES), help="the H3 family whose model id the job names")
ap.add_argument("--anchor", default="", metavar="PT",
                help="the legacy latents the run is compared with (a torch dump {video, audio}); default: the family's own anchor")
ap.add_argument("--real", action="store_true", help="the card: the HIP core runs every stage, the pre-stage tokenises with the real tokenizer (the caller holds the GPU lease)")
ap.add_argument("--poststage", action="store_true",
                help="accepted for older command lines (h3_session.ps1 -Poststage) and changes nothing: the decode is the core's own (IPC 1.5) and "
                     "dispatch_generate always muxes the two files it writes; the output says whether it did")
ap.add_argument("--core", default="", help="the core executable (default: the host build, or the HIP build with --real)")
ap.add_argument("--keyframes", default="none", choices=("none", "first", "last", "both"))
ap.add_argument("--watch", type=float, default=12.0, help="CPU mode: seconds to let the admitted job run before the cancel")
ap.add_argument("--join", type=float, default=15.0,
                help="seconds to wait for the job to end after a cancel (a host-backend attention op cannot be interrupted, so "
                     "the host core answers a cancel late: the CPU check does not judge cancel latency, the GPU run does)")
ap.add_argument("--attention", default="", help="the studio's attention setting (empty = leave it at auto)")
ap.add_argument("--frames", type=int, default=0, help="pixel frames; 0 = the family's reference workload (22 for h3_fl2va, 175 for h3_fasth3_omni)")
ap.add_argument("--resolution", default="832x480")
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--cancel-after-steps", type=int, default=0,
                help="--real: cancel when this many denoise steps have finished (0 = run to the end); the latency is measured from "
                     "the moment the cancel is requested to the terminal event")
ap.add_argument("--cancel-delay-ms", type=float, default=0.0,
                help="--real with --cancel-after-steps: request the cancel this many milliseconds after that step's event instead of at once, "
                     "so that it lands that far into the next step (a block of FastH3 Omni is about 270 ms): the latency is a function of where "
                     "in the step the cancel arrives, and the step boundary is only one of those places")
ap.add_argument("--timeout", type=float, default=1500.0, help="--real: seconds the whole dispatch may take")
ap.add_argument("--job-id", default="")
ap.add_argument("--pipe-base", default="",
                help="the core's pipe base (default zethus-h3gate, zethus-h3real with --real). A standing probe passes its own, with its own "
                     "--job-id, so that two runs on one machine do not meet on one pair of pipes or one staging directory")
ap.add_argument("--tag", default="z146_h3_direct")
ap.add_argument("--keep", action="store_true", help="leave the scratch directory (claims, routes) behind")
ap.add_argument("--rehearsal-claim", action="store_true",
                help="grant the route with a claim of e2e_verified written under Temp (the older behaviour): the core then stamps the job "
                     "e2e_verified whatever native/qualification holds. By default the core takes the repository's own claims and the "
                     "rehearsal route table asks for the state they give the family")
ap.add_argument("--reuse-text", default="", metavar="DIR",
                help="refused by name: the worker's text states are gone (the core encodes the prompt from the ids the pre-stage tokenises), "
                     "so there is nothing in DIR to stage")
ap.add_argument("--activation", default="", choices=("", "bf16", "f32"),
                help="the core's precision switch (ZETHUS_H3_ACTIVATION, a diagnostic): f32 is the exact-arithmetic reference and needs --attention sdpa")
ap.add_argument("--save-latents-as", default="", metavar="NAME",
                help="copy the two output latents to Temp/golden/NAME_{video,audio}_latent.safetensors, where a later run with the same job id cannot overwrite them")
ap.add_argument("--also-compare", action="append", default=[], metavar="NAME",
                help="also compare the output latents with Temp/golden/NAME_{video,audio}_latent.safetensors (saved by --save-latents-as)")
args = ap.parse_args()
if args.reuse_text:
    raise SystemExit(f"--reuse-text {args.reuse_text}: the worker's text states are gone - the core encodes the prompt from the ids the pre-stage "
                     "tokenises, and nothing on this side writes text_hidden_states.safetensors to reuse")

FAMILY = args.family
MODEL, _family_frames, _family_anchor, STEP_NOTE = FAMILIES[FAMILY]
if not args.frames:
    args.frames = _family_frames
ANCHOR = args.anchor or _family_anchor
BASE = args.pipe_base or ("zethus-h3real" if args.real else "zethus-h3gate")
JOB_ID = args.job_id or ("h3-e2e" if args.real else "h3-gate-check")
PROMPT = ("a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, "
          "warm rim light, fine dust in the air")
TINY_PNG = base64.b64encode(bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c6360f8cfc0f01f0005000201"
    "a1ef9f390000000049454e44ae426082")).decode()

backend_name = "hip" if args.real else "mock"
bin_dir = ROOT / "Temp" / "build" / ("windows-msvc-hip-release" if args.real else "windows-msvc-release") / "bin"
core_exe = Path(args.core) if args.core else bin_dir / "zethus-core.exe"

scratch = Path(tempfile.mkdtemp(prefix="h3gate_", dir=str(ROOT / "Temp")))
committed_claims = ROOT / "native" / "qualification"


def committed_state(family: str, backend: str) -> str:
    """What native/qualification claims for the family on the backend; build_verified when it claims nothing."""
    state = "build_verified"
    for path in sorted(committed_claims.glob("*.json")):
        try:
            claim = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if claim.get("family") == family and claim.get("backend") == backend:
            state = str(claim.get("state") or state)
    return state


if args.rehearsal_claim:
    # the older behaviour: a claim under Temp that says e2e_verified, so the core stamps the job with a state the tree does not carry
    claims = scratch / "claims"
    claims.mkdir()
    (claims / f"{FAMILY}.json").write_text(json.dumps({
        "schema": "zethus.qualification/1", "family": FAMILY, "state": "e2e_verified", "backend": backend_name,
        "cell": "windows+gfx1100", "receipts": ["outputs/receipts/rehearsal_only_not_a_claim.json"],
        "note": "a rehearsal claim for h3_gateway_check.py, in Temp, never committed: it lets the gateway's route table grant the route"}),
        encoding="utf-8")
    route_state = "e2e_verified"
    claim_source = "rehearsal claim written under Temp (not a claim)"
else:
    # the default: the claims the repository commits. The route table below asks for the state they give the family, so a family that has
    # no claim (h3_fasth3_omni until its latent envelope is ratified) runs as build_verified and its receipt says so
    claims = committed_claims
    route_state = committed_state(FAMILY, backend_name)
    claim_source = "native/qualification (the committed claims)"
routes = scratch / "routes.json"
routes.write_text(json.dumps({"version": 1, "minimum_qualification": route_state, "routes": [{
    "family": FAMILY, "capability_cell": "windows+gfx1100", "mode": "hybrid",
    "hybrid_components": ["text_encoder", "video_vae", "audio_vae"], "qualification": route_state,
    "reason": f"h3_gateway_check.py (rehearsal copy of native_routes.json at the state of the claims: {claim_source})"}]}), encoding="utf-8")

os.environ["ZETHUS_CORE_PIPE_BASE"] = BASE
os.environ["ZETHUS_NATIVE_ROUTES"] = str(routes)
os.environ["TEMP"] = os.environ["TMP"] = os.environ["TMPDIR"] = str(ROOT / "Temp")
if args.real:
    os.environ["ZETHUS_KEEP_H3_STAGING"] = "1"
def default_ckpts_dir() -> str:
    """The checkpoint store when ZETHUS_CKPTS_DIR is not set: this tree's `ckpts` if something git does not track lives in it, else the main checkout's. The store is not tracked,
    so a worktree (a lane's, or the merge runner's clean tree) holds only the tracked READMEs and the door would end at "checkpoint not found" before it was tried."""
    def git(*words: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *words], capture_output=True, text=True, timeout=20).stdout

    own = ROOT / "ckpts"
    try:
        tracked = {Path(line).parts[1] for line in git("ls-files", "ckpts").splitlines() if len(Path(line).parts) > 1}
        if own.is_dir() and any(entry.name not in tracked for entry in own.iterdir()):
            return str(own)
        common = git("rev-parse", "--git-common-dir").strip()
        shared = (Path(common) if Path(common).is_absolute() else ROOT / common).resolve().parent / "ckpts"
        if common and shared.is_dir():
            return str(shared)
    except (OSError, subprocess.SubprocessError):
        pass
    return str(own)


env = dict(os.environ, ZETHUS_CKPTS_DIR=os.environ.get("ZETHUS_CKPTS_DIR") or default_ckpts_dir())
core_cmd = [str(core_exe), "serve", "--pipe-base", BASE, "--qualifications", str(claims)]
if args.real:
    core_cmd += ["--backend", "hip", "--plugin-dir", str(bin_dir)]
    native_tmp = ROOT / "Temp" / "native_core"
    native_tmp.mkdir(parents=True, exist_ok=True)
    env.update(ZETHUS_GPU_LEASE_HELD="1", TEMP=str(native_tmp), TMP=str(native_tmp), TMPDIR=str(native_tmp))
    for name in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        env.pop(name, None)
if args.activation:
    env["ZETHUS_H3_ACTIVATION"] = args.activation

core = subprocess.Popen(core_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                        errors="replace")
verdict: dict = {"admitted": False}
failed = True
samplers: list = []
# what the session receipt (--real) is written from; filled as the run goes
core_version = ""
os_counters: dict = {}
cancel_info: dict = {}
compare_files: list = []
summary: dict | None = None
post_keys = ("video_url", "output_file", "file_size_bytes", "frames", "duration_s", "vae_decode_ms", "audio_vae_ms", "mux_ms",
             "staging_retained", "staging_cleaned")


def stop_core() -> None:
    for _who, _path, proc in samplers:
        if proc.poll() is None:
            proc.kill()
    if core.poll() is None:
        core.kill()
        core.wait(timeout=10)


try:
    ready = core.stdout.readline()
    print("core:", ready.strip()[:300])
    if '"core_ready"' not in ready:
        print("the core did not become ready:", (core.stderr.read() if core.poll() is not None else "")[:800])
        sys.exit(2)
    try:
        core_version = subprocess.run([str(core_exe), "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
        print("core version:", core_version[:200])
    except Exception:  # noqa: BLE001
        pass

    if args.real:
        # the OS's own per-process GPU counters, for the core and for this process (the text encode and the VAEs run here)
        sampler = ROOT / "native" / "tools" / "gateway_session" / "core_sampler.py"
        sample_dir = ROOT / "Temp" / "gateway_session" / args.tag
        sample_dir.mkdir(parents=True, exist_ok=True)
        # R1 (Argon msg-122): the session script stops THIS core by the pid recorded here, never by
        # a name sweep; h3_session.ps1's finally reads this file and nothing else.
        (sample_dir / "core.pid").write_text(str(core.pid), encoding="utf-8")
        for who, pid in (("core", core.pid), ("worker", os.getpid())):
            samplers.append((who, sample_dir / f"{who}_samples.jsonl",
                             subprocess.Popen([sys.executable, str(sampler), str(pid), str(sample_dir / f"{who}_samples.jsonl"), "2400"],
                                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))

    from app.engine import engine_bridge  # noqa: E402
    from app.engine.ipc import routing  # noqa: E402
    from app.main import GenerateRequest  # noqa: E402

    routing.reset_core_caps_cache()

    if not args.real:
        # ---- the stand-in of the CPU mode: the VRAM flush only (nothing of the job runs here: the pre-stage stages inputs, the core runs every stage) ----
        real_flush = engine_bridge._flush_worker_vram

        def stand_in_flush(*args, **kwargs):
            # The real function's own signature decides what a caller may pass (a keyword it lacks still raises, as it would for the product); nothing is released. This was a fixed
            # `lambda note=None:` until Z-185 gave the real one a `policy` keyword, and from then on the door check failed on the stand-in ("unexpected keyword argument 'policy'"), never reaching the core.
            bound = inspect.signature(real_flush).bind(*args, **kwargs)
            bound.apply_defaults()
            return {"policy": bound.arguments.get("policy", "full"), "pipelines_released": 0, "pipelines_demoted": 0, "pipelines_skipped": 0,
                    "gc_collected": False, "cache_emptied": False, "stand_in": True}

        engine_bridge._flush_worker_vram = stand_in_flush

    prestage_seen: dict = {}
    real_prestage = engine_bridge.hybrid_prestage

    def recording_prestage(job, **kwargs):
        staged = real_prestage(job, **kwargs)
        prestage_seen.update(staged)
        return staged

    engine_bridge.hybrid_prestage = recording_prestage

    if args.attention:
        from app import config  # noqa: E402
        config.set_attention_mode(args.attention)

    fields = dict(model_id=MODEL, prompt=PROMPT, resolution=args.resolution, frames=args.frames, steps=args.steps, seed=args.seed)
    if args.keyframes in ("first", "both"):
        fields["image_b64"] = TINY_PNG
    if args.keyframes in ("last", "both"):
        fields["image_end_b64"] = TINY_PNG
    req = GenerateRequest(**fields)
    job = {"cmd": "generate", "job_id": JOB_ID, "model_id": req.model_id, "prompt": req.prompt,
           "negative_prompt": req.negative_prompt, "steps": req.steps, "resolution": req.resolution, "seed": req.seed,
           "cfg": req.cfg, "denoising_strength": req.denoising_strength, "teacache": req.teacache,
           "scratch_mb": req.scratch_mb, "frames": req.frames, "format": req.format,
           "image_b64": req.image_b64, "image_path": req.image_path, "mask_png": req.mask_png,
           "base_image_url": req.base_image_url, "prompt_enhancer": req.prompt_enhancer, "rgba": req.rgba,
           "image_end_b64": req.image_end_b64, "image_end_path": req.image_end_path,
           "guide_frames": req.guide_frames, "guide_mode": req.guide_mode, "camera_motion": req.camera_motion,
           "loras": [lora.model_dump() for lora in req.loras] if req.loras else None}

    events: list[dict] = []
    t0 = time.time()
    trace: list[str] = []
    cancel = threading.Event()
    steps_done = [0]
    cancel_requested_at: list[float] = []
    cancel_armed: list[bool] = []
    terminal_at: list[float] = []

    def request_cancel() -> None:
        cancel_requested_at.append(time.time())
        cancel.set()

    def emit(event: dict) -> None:
        events.append(event)
        name = event.get("event")
        if name == "job_started":
            verdict["admitted"] = True
        if name in ("job_completed", "job_failed", "job_cancelled", "job_rejected", "job_released"):
            terminal_at.append(time.time())
        if name == "step_progress" and event.get("phase") == "denoise" and event.get("step_time_s") is not None:
            steps_done[0] = int(event.get("step") or 0)
            if args.real and args.cancel_after_steps and steps_done[0] >= args.cancel_after_steps and not cancel_armed:
                cancel_armed.append(True)
                if args.cancel_delay_ms > 0:
                    timer = threading.Timer(args.cancel_delay_ms / 1000.0, request_cancel)
                    timer.daemon = True
                    timer.start()
                else:
                    request_cancel()
        if name in ("vram", "latent_frame"):
            return
        brief = {k: event.get(k) for k in ("event", "status", "phase", "step", "total_steps", "step_time_s", "error", "reason",
                                           "mode", "route", "cancel_latency_ms")
                 if event.get(k) is not None}
        trace.append(f"t+{time.time() - t0:6.1f}s {json.dumps(brief, default=str)[:300]}")

    def run() -> None:
        try:
            verdict["result"] = engine_bridge.dispatch_generate(
                job, emit=emit, cancel_flag=cancel,
                hardware={"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"})
            verdict["outcome"] = "COMPLETED"
        except Exception as exc:  # noqa: BLE001
            verdict["outcome"] = f"{type(exc).__name__}: {exc}"

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    if args.real:
        worker.join(timeout=args.timeout)
        if worker.is_alive():
            print(f"--- the dispatch did not end within {args.timeout:.0f} s; cancelling")
            cancel.set()
            worker.join(timeout=args.join)
    else:
        # watch: until the job is admitted, then `watch` seconds of it running, then the cancel
        deadline = time.time() + 180
        while time.time() < deadline and worker.is_alive() and not verdict["admitted"]:
            time.sleep(0.2)
        if verdict["admitted"] and worker.is_alive():
            stop_at = time.time() + args.watch
            while time.time() < stop_at and worker.is_alive():
                time.sleep(0.2)
            if worker.is_alive():
                print(f"--- cancelling after {args.watch:.0f} s of the admitted job")
                cancel.set()
                worker.join(timeout=args.join)
    print("--- what the gateway saw (events, in order):")
    print("\n".join(trace[:90]))

    print("--- the pre-stage's return value (inputs only: the ids, the pictures, the tape):")
    ids = prestage_seen.get("text_token_ids")
    for key in ("first_picture_rgb_path", "last_picture_rgb_path", "image_ref_latent_paths", "initial_video_noise_path", "initial_audio_noise_path",
                "attention_mode", "hybrid_components", "decode_outputs", "geometry"):
        print(f"  {key}: {prestage_seen.get(key)}")
    print(f"  text_token_ids: {None if ids is None else len(ids)} ids, the first five {list(ids[:5]) if ids else None}")
    components = prestage_seen.get("hybrid_components", [])
    core_decodes = bool(prestage_seen.get("decode_outputs"))
    print(f"--- the job asked the core to decode the clip: {core_decodes} (staged['decode_outputs']; dispatch_generate then muxes the two files the "
          f"core writes, and nothing on this side decodes); components kept here: staged['hybrid_components'] = {components}")
    staged_name = (prestage_seen.get("staging") or {}).get("dir")       # no name, no staging: Path("") is the working directory, and its files are not staged files
    if staged_name and Path(staged_name).is_dir():
        print("  staged files:", sorted(p.name for p in Path(staged_name).iterdir()))
    print("OUTCOME:", verdict.get("outcome", "no outcome (the dispatch thread is still running)"))
    refused = str(verdict.get("outcome", "")).startswith("JobRejected")
    print("DOOR:", "REFUSED" if refused else ("ADMITTED" if verdict["admitted"] else "NOT ADMITTED"))
    if cancel_requested_at and terminal_at:
        latency_ms = (min(t for t in terminal_at if t >= cancel_requested_at[0]) - cancel_requested_at[0]) * 1000.0
        print(f"CANCEL: requested after {steps_done[0]} denoise steps; the terminal event came {latency_ms:.0f} ms later "
              f"(measured here at the gateway side, the pipe included)")
        core_latency = next((e.get("cancel_latency_ms") for e in events if e.get("event") == "job_cancelled"), None)
        cancel_info.update(requested_after_denoise_steps=steps_done[0], gateway_terminal_latency_ms=round(latency_ms, 1),
                           core_cancel_latency_ms=core_latency, law_ms=250,
                           within_law=(latency_ms <= 250.0 and (core_latency is None or core_latency <= 250.0)))

    for who, path, _proc in samplers:
        peak_ded = peak_shared = None
        try:
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if rows:
                peak_ded = rows[-1].get("peak_core_dedicated_mb")
                peak_shared = rows[-1].get("peak_core_shared_mb")
        except OSError:
            pass
        print(f"OS COUNTERS ({who} process, sampled every ~5 s): peak dedicated {peak_ded} MB, peak shared {peak_shared} MB  [{path}]")
        os_counters[who] = {"peak_dedicated_mb": peak_ded, "peak_shared_mb": peak_shared}

    result = verdict.get("result")
    if args.real and isinstance(result, dict):
        timing = result.get("timing") or {}
        summary = {key: result.get(key) for key in ("family", "execution_mode", "steps", "frames", "seed", "kernel_ids",
                                                    "component_routes", "attention", "vram_dedicated_peak_mb", "vram_shared_mb",
                                                    "qualification", "staged")}
        summary["timing"] = {k: timing.get(k) for k in ("prestage_ms", "denoise_ms", "total_ms", "cold_load_ms", "setup_ms",
                                                         "latent_export_ms", "step_times_s", "embed_s", "decode_s", "compute_s",
                                                         "head_s")}
        summary["latents"] = result.get("latents") or {k: result.get(k) for k in ("output_video_latent", "output_audio_latent")}
        print("RESULT:", json.dumps(summary, indent=1, default=str)[:4000])
        steps_s = timing.get("step_times_s") or []
        if steps_s:
            print(f"STEP TIMES: {steps_s}  (last {steps_s[-1]:.3f} s; {STEP_NOTE})")
        # the decode is the core's own (decode_outputs) and dispatch_generate muxes the two files it writes (h3_poststage_core); whether it did is
        # read from what it leaves: the result carries the decoded file. Nothing here can run it instead: the worker's VAE post-stage is gone.
        ran_in_dispatch = core_decodes and bool(result.get("output_file") or result.get("video_url"))
        if ran_in_dispatch:
            print("POSTSTAGE (the core decoded; dispatch_generate muxed):",
                  json.dumps({k: result.get(k) for k in post_keys if result.get(k) is not None}, default=str))
            verdict["poststage"] = {k: result.get(k) for k in post_keys}
        elif args.poststage:
            print(f"POSTSTAGE: not run - the job {'asked' if core_decodes else 'did not ask'} the core to decode and dispatch_generate returned "
                  f"{'no decoded file' if core_decodes else 'latents alone'}; nothing on this side decodes (the worker's VAE post-stage is gone)")
        if args.cancel_after_steps == 0:
            # Z-306: 697f1426 removed the assignment this block reads. It binds here again, from the name read at 425, so
            # that "no staging name" stays "no staging" (None) and never becomes Path(""), the working directory
            staged_dir = Path(staged_name) if staged_name else None
            video = staged_dir / "video_latent.safetensors" if staged_dir is not None else None
            audio = staged_dir / "audio_latent.safetensors" if staged_dir is not None else None
            compare = ROOT / "native" / "tools" / "h3_latent_compare.py"
            if video is not None and audio is not None and video.is_file() and audio.is_file() and compare.is_file():
                out_json = ROOT / "outputs" / "receipts" / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.tag}_latent_compare.json"
                anchor_args = ["--anchor", str(ROOT / ANCHOR)] if ANCHOR else []
                proc = subprocess.run([sys.executable, str(compare), "--video", str(video), "--audio", str(audio), *anchor_args,
                                       "--out", str(out_json)], capture_output=True, text=True, timeout=300)
                anchor_name = Path(ANCHOR).name if ANCHOR else "the Z-143 legacy anchor"
                print(f"LATENT COMPARE (vs {anchor_name}):")
                print((proc.stdout or "")[-3500:], (proc.stderr or "")[-800:])
                compare_files.append({"against": anchor_name, "receipt": str(out_json)})
                golden = ROOT / "Temp" / "golden"
                golden.mkdir(parents=True, exist_ok=True)
                if args.save_latents_as:
                    import shutil
                    shutil.copyfile(video, golden / f"{args.save_latents_as}_video_latent.safetensors")
                    shutil.copyfile(audio, golden / f"{args.save_latents_as}_audio_latent.safetensors")
                    print(f"LATENTS SAVED as {golden / (args.save_latents_as + '_{video,audio}_latent.safetensors')}")
                for name in args.also_compare:
                    other_video = golden / f"{name}_video_latent.safetensors"
                    other_audio = golden / f"{name}_audio_latent.safetensors"
                    if not (other_video.is_file() and other_audio.is_file()):
                        print(f"LATENT COMPARE vs {name}: {other_video.name} / {other_audio.name} are not in {golden}")
                        continue
                    out_other = ROOT / "outputs" / "receipts" / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.tag}_vs_{name}.json"
                    proc = subprocess.run([sys.executable, str(compare), "--video", str(video), "--audio", str(audio),
                                           "--anchor-video", str(other_video), "--anchor-audio", str(other_audio),
                                           "--out", str(out_other)], capture_output=True, text=True, timeout=300)
                    print(f"LATENT COMPARE (vs {name}):")
                    print((proc.stdout or "")[-3500:], (proc.stderr or "")[-800:])
                    compare_files.append({"against": name, "receipt": str(out_other)})
            else:
                print("LATENT COMPARE: the latents were not kept under",
                      staged_dir if staged_dir is not None else "(the pre-stage reported no staging directory)")
    sys.stdout.flush()
    # A host core runs on a mock device with a fixed memory budget. A family whose first block needs more scratch than the mock has left stops there ("the mock device has N
    # bytes free; M were requested"): that is the host's limit, not the door's. The job was admitted, its files were read and its first block ran into the budget, and whether it
    # got there before the watch ended is a race with the weight load. On the card (--real) the same words are a failure like any other.
    host_limit = [e for e in events if e.get("event") == "job_failed" and not args.real and MOCK_DEVICE_FULL.search(str(e.get("error") or ""))]
    if host_limit:
        print(f"HOST LIMIT: the mock device ran out of room ({str(host_limit[0].get('error', ''))[:240]}); the door was passed, the host cannot run this family")
    failed = (refused or not verdict["admitted"] or any(e.get("event") == "job_failed" and e not in host_limit for e in events)
              or (args.real and not isinstance(result, dict) and not args.cancel_after_steps))
    if args.real:
        # one receipt per leased session, written from what this run saw (the comparison receipts it made are listed, not copied)
        try:
            ready_event = json.loads(ready)
        except ValueError:
            ready_event = {}
        post_seen = verdict.get("poststage") or {}
        steps_seen = ((summary or {}).get("timing") or {}).get("step_times_s") or []
        session = {
            "schema": "zethus.native.h3_session/1",
            "tag": args.tag, "job_id": JOB_ID, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "request": {"family": FAMILY, "model": MODEL, "frames": args.frames, "resolution": args.resolution, "steps": args.steps, "seed": args.seed,
                        "attention": args.attention or "auto", "keyframes": args.keyframes,
                        "cancel_after_steps": args.cancel_after_steps, "activation": args.activation or "bf16",
                        "decode_by_core": core_decodes, "poststage_flag": args.poststage},
            "core": {"version": core_version, **{k: ready_event.get(k) for k in ("engine_kind", "protocol", "version", "commit", "backend",
                                                                                   "gemm_implementation")}},
            # where the job's qualification stamp (result.qualification) comes from: the claims the tree commits, or a claim written
            # under Temp for this run alone (--rehearsal-claim), which backs nothing
            "claims": {"source": claim_source, "state": route_state, "rehearsal": bool(args.rehearsal_claim)},
            "outcome": verdict.get("outcome"),
            "door": "REFUSED" if refused else ("ADMITTED" if verdict["admitted"] else "NOT ADMITTED"),
            "cancel": cancel_info or None,
            "os_counters": os_counters,
            "result": summary,
            "step_times_s": steps_seen, "last_step_s": steps_seen[-1] if steps_seen else None,
            "poststage": {k: post_seen.get(k) for k in post_keys if post_seen.get(k) is not None} or None,
            "latent_compare_receipts": compare_files,
            "events": trace,
        }
        session_path = ROOT / "outputs" / "receipts" / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.tag}_session.json"
        session_path.write_text(json.dumps(session, indent=2, default=str), encoding="utf-8")
        print(f"SESSION RECEIPT: {session_path}")
finally:
    stop_core()
    if not args.keep:
        import shutil
        shutil.rmtree(scratch, ignore_errors=True)
        if not args.real:
            shutil.rmtree(ROOT / "Temp" / "ipc_staging" / JOB_ID, ignore_errors=True)
os._exit(1 if failed else 0)
