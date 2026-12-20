"""The gateway's half of the core's first-frame stage (capability ltx.first_frame), on the CPU with no model, no card and no core.

The core holds the first frame of an LTX clip at a picture's staged latents (native/core: ltx25::FrameCondition, read_staged_picture) and reads no pictures. The
worker's video VAE encoder makes the latents (a child that loads that encoder and nothing else) and the gateway sends them as the spec's first_frame_latent. This
probe holds the contract that makes that safe:

  A. the core's source: the capability name the gateway reads is the name the core advertises, the families that carry the stage are the families the gateway sends
     a picture for, and the two refusals and the strength rule the gateway mirrors are the core's own words;
  B. the route decision on the NVIDIA cell (linux+sm120+single): a first frame stays native only when the entry declares accepts.first_frame AND the core advertises
     ltx.first_frame at the manifest's minimum (or the owner asked for the stage by name, ZETHUS_FIRST_FRAME_CORE=1; 0 keeps it on the worker). Every other input
     the core refuses still goes to the worker with the reason: the last frame, a mask, a base image, guide frames, LoRAs on an entry that declares none, a cfg, a
     partial denoise with no picture. The Windows AMD cell's entries, which declare nothing about it, decide as they always did;
  C. who gets the stage: an LTX family's job with a start picture on a core that advertised the capability (and not otherwise);
  D. the pre-stage: the picture's latents staged to one file of two float32 tensors, the same picture at the same size from the cache (the encoder not run
     again), another picture or size encoded afresh, every refusal named, the receipt's facts and the breakdown folded into the job's one pre-stage clock;
  E. the spec the core is sent carries the staged latent beside the picture;
  F. the encode child: the first-frame encode says its own name where the text encode's sentences say theirs (and the text ones are byte for byte what they were),
     a job's two children's spill is one block the guard judges, an unknown kind of encode is refused;
  P. the child encodes what the worker's own LTX route would: the same picture tensor, the engine's lanczos entry at latent 0, stage 1 at half the served size, the
     tiling config the worker's call builds (the streamed single-frame path), the worker's reflect-padded VAE, held to the engine's source line by line;
  G. mutants: each guard removed turns a check red.

Run:  python tools/ops/probe_first_frame.py        (stdlib + numpy; PIL for the one leg that decodes a picture, skipped without it)
Exit: 0 every check passed, 1 one failed.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

for name in ("ZETHUS_FORCE_ROUTE", "ZETHUS_NATIVE_ROUTES", "ZETHUS_FIRST_FRAME_CORE", "ZETHUS_TEXT_CACHE", "ZETHUS_TEXT_CACHE_MB", "ZETHUS_GEMMA_CORE"):
    os.environ.pop(name, None)
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-firstframe-{os.getpid()}"       # the mock core's endpoints (read when the ipc package is imported)

import numpy as np                                                  # noqa: E402

from app.engine import encode_child, engine_bridge as bridge        # noqa: E402
from app.engine.ipc import native_client, routing                   # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

CHECKS = {"pass": 0, "fail": 0}
LTX_ID = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"       # resolve_family() takes the checkpoint's id, not the family's
NVIDIA = {"backend": "cuda", "device": "NVIDIA GeForce RTX 5070 Ti", "gpu": "NVIDIA GeForce RTX 5070 Ti", "arch": "sm_120", "total_vram_mb": 16303}
AMD = {"backend": "rocm", "device": "AMD Radeon RX 7900 XTX", "gpu": "AMD Radeon RX 7900 XTX", "arch": "gfx1100"}
B64 = base64.b64encode(b"\x89PNG-probe").decode()


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""))


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


class _Env:
    """ZETHUS_FIRST_FRAME_CORE set to a value (or removed) for a block."""

    def __init__(self, value):
        self.value, self.saved = value, os.environ.get("ZETHUS_FIRST_FRAME_CORE")

    def __enter__(self):
        if self.value is None:
            os.environ.pop("ZETHUS_FIRST_FRAME_CORE", None)
        else:
            os.environ["ZETHUS_FIRST_FRAME_CORE"] = self.value

    def __exit__(self, *exc):
        if self.saved is None:
            os.environ.pop("ZETHUS_FIRST_FRAME_CORE", None)
        else:
            os.environ["ZETHUS_FIRST_FRAME_CORE"] = self.saved


# ------------------------------------------------------------------------------------------------ A. the core's source
def section_core_source() -> None:
    engine = read(ROOT / "native/core/src/ipc_engine.cpp")
    header = read(ROOT / "native/core/include/zethus/core/ipc/engine.hpp")
    cli = read(ROOT / "native/core/src/cli.cpp")
    name = re.search(r'kFirstFrameStageName\s*=\s*"([^"]+)"', header)
    check("the capability the gateway reads is the name the core advertises and claims", bool(name) and name.group(1) == routing.FIRST_FRAME_CAPABILITY == "ltx.first_frame",
          str(name.group(1) if name else None))
    check("the core advertises it through capabilities() and prints its state in the ready line", "kFirstFrameStageName" in engine and "kFirstFrameStageName" in cli)
    families = re.search(r"bool has_core_first_frame_stage\(std::string_view family\) \{(.*?)\n\}", engine, re.S)
    body = families.group(1) if families else ""
    check("the families that carry the stage are the LTX ones (distilled and uncensored), as first_frame_wanted's startswith('ltx25')",
          '"ltx25_distilled"' in body and '"ltx25_uncensored"' in body and "h3" not in body, body.strip()[:140])
    two = engine[engine.index("std::string validate_two_stage_job"):engine.index("std::string validate_h3_job")]
    for sentence in ("image_start is conditioned through its staged latent (first_frame_latent), which this job does not carry",
                     "first_frame_latent is the staged latent of image_start, which this job does not carry",
                     "denoising_strength is not defined by the text-to-video route"):
        check(f"the core's own words are in validate_two_stage_job: {sentence[:60]}", sentence in two)
    check("the core takes a partial denoise only with a first or a last frame (the strength they are held at), as the gateway mirrors",
          "if (!first_frame && !last_frame && spec.denoising_strength != 0.0" in two)
    check("the core still refuses a mask, a base image and guide frames, and a picture of a family that has no stage for it",
          "(spec.image_start && !first_frame) || (spec.image_end && !last_frame) || spec.mask || spec.base_image || !spec.guide_frames.empty()" in two)
    shipped = json.loads(read(ROOT / "backend/app/engine/ipc/native_routes.json"))
    declared = {(e["family"], e.get("capability_cell")): bool((e.get("accepts") or {}).get("first_frame")) for e in shipped["routes"]}
    check("only the distilled entries of the two Linux cells and the uncensored entry of the RTX 5070 Ti's declare accepts.first_frame (the Windows cell's entry does not; the AMD cell's is declared ahead of its stage claim, "
          "which its picture plan earns, and a job with a picture stays on the worker until the core's claim for the stage reaches the minimum)",
          sorted(k for k, v in declared.items() if v) == [("ltx25_distilled", "linux+gfx1201"), ("ltx25_distilled", "linux+sm120+single"), ("ltx25_uncensored", "linux+sm120+single")], str(sorted(k for k, v in declared.items() if v)))
    protocol = read(ROOT / "backend/app/engine/ipc/protocol.py")
    messages = read(ROOT / "backend/app/engine/ipc/messages.py")
    check("the stage adds no wire field of its own: it rides first_frame_latent, the 1.2 field the H3 route uses (the minors after 1.2 came with other stages)",
          '30: ("first_frame_latent", "m:PayloadRef")' in messages and "first/end frame latents" in protocol
          and int(re.search(r"PROTOCOL_MINOR = (\d+)", protocol).group(1)) >= 4)


# ------------------------------------------------------------------------------------------------ B. the route decision
def decide(inputs: dict | None, caps: dict, family: str = "ltx25_distilled", hardware: dict = NVIDIA, shape: dict | None = None):
    return routing.route_for(family, family, hardware=hardware, core_capabilities=caps, shape=shape,
                             inputs=None if inputs is None else routing.job_inputs(inputs))


def section_route() -> None:
    family_caps = {"model.ltx25_distilled": "e2e_verified"}
    claimed = {**family_caps, routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}
    carried = {**family_caps, routing.FIRST_FRAME_CAPABILITY: "build_verified"}
    picture = {"image_b64": B64}
    with _Env(None):
        check("a text-to-video job is decided as before, whatever the core says about the first frame",
              decide({}, family_caps).mode == "hybrid" and decide({}, claimed).mode == "hybrid" and decide({}, claimed).reason == decide(None, claimed).reason)
        no_stage = decide(picture, family_caps)
        check("a first frame to a core that does not advertise the stage goes to the worker, and the reason says why",
              no_stage.mode == "legacy" and "first frame" in no_stage.reason and "does not advertise ltx.first_frame" in no_stage.reason, no_stage.reason)
        unclaimed = decide(picture, carried)
        check("a first frame to a core that carries the stage with no claim goes to the worker and names the way to take it anyway",
              unclaimed.mode == "legacy" and "build_verified, below the required e2e_verified" in unclaimed.reason and "ZETHUS_FIRST_FRAME_CORE=1" in unclaimed.reason, unclaimed.reason)
        check("a first frame to a core that claims the stage at the minimum stays native (the entry's own reason, untouched)",
              decide(picture, claimed).mode == "hybrid" and decide(picture, claimed).reason == decide({}, claimed).reason)
        check("the stored picture (image_path) is a first frame too", decide({"image_path": "/outputs/a.png"}, claimed).mode == "hybrid"
              and decide({"image_path": "/outputs/a.png"}, family_caps).mode == "legacy")
        check("a claim above the minimum is taken too", decide(picture, {**family_caps, routing.FIRST_FRAME_CAPABILITY: "production_enabled"}).mode == "hybrid")
        check("a state one rung short (graph_verified) or one that is not a state is not enough",
              decide(picture, {**family_caps, routing.FIRST_FRAME_CAPABILITY: "graph_verified"}).mode == "legacy"
              and decide(picture, {**family_caps, routing.FIRST_FRAME_CAPABILITY: "verified-ish"}).mode == "legacy")
        check("an empty advertisement is not one", decide(picture, {**family_caps, routing.FIRST_FRAME_CAPABILITY: ""}).mode == "legacy")

        # the NVIDIA entry takes adapters (the adapters baseline's session): a LoRA alone is the core's, a LoRA beside a held picture is not (each is qualified alone)
        lora = {"loras": [{"id": "a", "weight": 1}]}
        lora_alone, lora_with_picture = decide(lora, claimed), decide({**picture, **lora}, claimed)
        check("a LoRA alone stays native on the NVIDIA cell, and beside a first frame it goes to the worker naming the LoRAs and that each is qualified alone",
              lora_alone.mode == "hybrid" and lora_with_picture.mode == "legacy" and "LoRAs" in lora_with_picture.reason and "qualified alone" in lora_with_picture.reason,
              f"{lora_alone.mode} / {lora_with_picture.reason}")

        # what is still the worker's, picture or not
        for label, extra, word in [("a last frame", {"image_end_b64": B64}, "last frame"), ("the stored last frame", {"image_end_path": "/outputs/b.png"}, "last frame"),
                                   ("a mask", {"mask_png": B64}, "mask"), ("a base image", {"base_image_url": "/outputs/x.png"}, "base image"),
                                   ("guide frames", {"guide_frames": [B64]}, "guide frames"), ("LoRAs", {"loras": [{"id": "a", "weight": 1}]}, "LoRAs"),
                                   ("a cfg of 3.5", {"cfg": 3.5}, "cfg"), ("a webm export", {"format": "webm"}, "export format")]:
            got = decide({**picture, **extra}, claimed)
            check(f"{label} beside a first frame still goes to the worker, naming it", got.mode == "legacy" and word in got.reason, got.reason)
        # M1-048: a camera move is the worker's no more on this cell: the route takes it as words in the prompt (probe_camera_move.py holds that), picture or not
        moved = decide({**picture, "camera_motion": "pan_left"}, claimed)
        check("a camera move beside a first frame stays on the engine, and the decision says the route holds both the picture and the move",
              moved.mode == "hybrid" and moved.first_frame is True and moved.camera_motion is True, moved.reason)
        both = decide({**picture, "image_end_b64": B64}, claimed)
        check("a first and a last frame: the last is named (the first is the part the core takes)", "last frame" in both.reason and "first frame" not in both.reason, both.reason)

        # the strength rule: partial with a first frame is the strength it is held at; partial with none is a start from a clip, which the route does not define
        check("a partial denoising strength with a first frame stays native", decide({**picture, "denoising_strength": 0.6}, claimed).mode == "hybrid")
        check("denoising 1.0, 0 and unset with a first frame stay native", all(decide({**picture, "denoising_strength": v}, claimed).mode == "hybrid" for v in (1.0, 0.0, None)))
        partial_alone = decide({"denoising_strength": 0.6}, claimed)
        check("a partial denoising strength with no picture goes to the worker, naming it", partial_alone.mode == "legacy" and "denoising strength of 0.6" in partial_alone.reason, partial_alone.reason)
        cfg_first = decide({**picture, "cfg": 3.5, "denoising_strength": 0.6}, claimed)
        check("with a cfg and a first frame the cfg is named first (the core checks it first)", "cfg" in cfg_first.reason and "first frame" not in cfg_first.reason, cfg_first.reason)
        # the hint on how to take the stage is the first frame's alone: it never rides on a refusal about something else
        cfg_no_stage = decide({**picture, "cfg": 3.5}, family_caps)
        check("a cfg beside a picture, on a core with no stage, is named for the cfg and carries no hint about the stage",
              cfg_no_stage.mode == "legacy" and "a cfg of 3.5" in cfg_no_stage.reason and "ltx.first_frame" not in cfg_no_stage.reason, cfg_no_stage.reason)
        partial_no_stage = decide({"denoising_strength": 0.6}, carried)
        check("a partial denoise with no picture, on a core that carries the stage with no claim, carries no hint either",
              partial_no_stage.mode == "legacy" and "denoising strength of 0.6" in partial_no_stage.reason and "ZETHUS_FIRST_FRAME_CORE" not in partial_no_stage.reason, partial_no_stage.reason)
        last_no_stage = decide({**picture, "image_end_b64": B64}, carried)
        check("a first and a last frame on a core with no claim name the FIRST frame (it is refused first) and say how to take the stage",
              "first frame" in last_no_stage.reason and "ZETHUS_FIRST_FRAME_CORE=1" in last_no_stage.reason, last_no_stage.reason)
        uncensored = decide(picture, claimed, family="ltx25_uncensored")
        check("a family whose entry declares nothing about the stage is not given it by another family's advertisement",
              uncensored.mode == "legacy", uncensored.reason)

        # the other cells and families
        amd_caps = {"model.ltx25_distilled": "e2e_verified", routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}
        amd = routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=AMD, core_capabilities=amd_caps, inputs=routing.job_inputs(picture))
        # the Windows cell's own entry is judged by the platform's cell label; on this box the AMD hardware reads as linux+gfx1100, which has no entry at all, so the
        # entry is read straight off the shipped table
        entry = next(e for e in json.loads(read(ROOT / "backend/app/engine/ipc/native_routes.json"))["routes"]
                     if e["family"] == "ltx25_distilled" and e["capability_cell"] == "windows+gfx1100")
        refused = routing._refused_input(entry, routing.job_inputs(picture), first_frame=routing.first_frame_stage(entry, amd_caps, "e2e_verified")[0])
        check("the Windows AMD entry declares nothing about the stage, so even an advertising core is not sent its first frame",
              routing.first_frame_stage(entry, amd_caps, "e2e_verified") == (False, "") and refused is not None and refused[0] == "image_start", str(refused))
        check("...and its reason is the one it always gave (no hint about a stage it does not use)", "ltx.first_frame" not in amd.reason, amd.reason)
        h3 = routing.route_for("h3_fasth3_omni", "h3_fasth3_omni", hardware=NVIDIA, core_capabilities={"model.h3_fasth3_omni": "e2e_verified"},
                               inputs=routing.job_inputs({"image_b64": B64, "image_end_b64": B64}))
        check("an H3 job with both frames keeps its native route, as it did", h3.mode == "hybrid", h3.reason)

    # the owner's word
    with _Env("1"):
        check("ZETHUS_FIRST_FRAME_CORE=1 takes the stage whatever the core claims (so long as it advertised it)",
              decide(picture, carried).mode == "hybrid" and decide(picture, claimed).mode == "hybrid")
        check("...but not from a core that did not advertise it: the core would refuse the picture by name", decide(picture, family_caps).mode == "legacy")
        check("...and not for what the core still refuses", decide({**picture, "image_end_b64": B64}, carried).mode == "legacy")
    for word in ("0", "false", "No", " OFF "):
        with _Env(word):
            off = decide(picture, claimed)
            check(f"ZETHUS_FIRST_FRAME_CORE={word!r} keeps first frames on the worker even for a core that claims the stage",
                  off.mode == "legacy" and "ZETHUS_FIRST_FRAME_CORE=0" in off.reason, off.reason)
    for word in ("1", "true", "Yes", "ON"):
        with _Env(word):
            check(f"ZETHUS_FIRST_FRAME_CORE={word!r} reads as on", routing.first_frame_core_setting() == "on")
    with _Env("maybe"):
        check("a word that is neither says nothing: the claim decides", routing.first_frame_core_setting() is None and decide(picture, carried).mode == "legacy"
              and decide(picture, claimed).mode == "hybrid")

    # the catalogue and health ask about a family and carry no inputs: granted as before
    with _Env(None):
        check("a call with no inputs is granted whatever the stage says", decide(None, family_caps).mode == "hybrid")

    # what the page is told: the route says it holds the first frame, only when it does (the catalogue's decision carries no inputs, so this is the family's answer)
    with _Env(None):
        taken, not_taken = decide(None, claimed), decide(None, family_caps)
        check("a route that takes the stage publishes first_frame: true, in the decision and in its dict",
              taken.first_frame is True and taken.as_dict().get("first_frame") is True and decide(picture, claimed).first_frame is True and decide({}, claimed).first_frame is True)
        check("a route whose core does not advertise the stage, or advertises it below the claim, publishes nothing (the dict reads as it always did)",
              not_taken.first_frame is False and "first_frame" not in not_taken.as_dict() and decide(None, carried).first_frame is False
              and "first_frame" not in decide(None, carried).as_dict())
        check("a first frame that goes to the worker does not publish it", decide(picture, family_caps).first_frame is False and "first_frame" not in decide(picture, family_caps).as_dict())
    with _Env("1"):
        check("the owner's opt-in publishes it once the core carries the stage, and not before", decide(None, carried).first_frame is True and decide(None, family_caps).first_frame is False)
    with _Env("0"):
        check("the owner's off word publishes nothing, even for a claimed stage", decide(None, claimed).first_frame is False and "first_frame" not in decide(None, claimed).as_dict())
    with _Env(None):
        amd = routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=AMD, core_capabilities=claimed)
        check("the AMD cell's decision never carries it, whatever the core advertises", amd.first_frame is False and "first_frame" not in amd.as_dict())
        legacy = routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=NVIDIA, core_capabilities=None)
        check("a decision for a core that is not connected carries nothing", legacy.first_frame is False and "first_frame" not in legacy.as_dict())


# ------------------------------------------------------------------------------------------------ C. who gets the stage
def section_wanted() -> None:
    caps = {"model.ltx25_distilled": "e2e_verified", routing.FIRST_FRAME_CAPABILITY: "build_verified"}
    job = {"model_id": LTX_ID, "image_b64": B64}
    check("an LTX family's job with a start picture, on a core that advertised the stage", bridge.first_frame_wanted(job, "ltx25_distilled", caps)
          and bridge.first_frame_wanted(job, "ltx25_uncensored", caps))
    check("...whatever state the core claims (the route decided that)", bridge.first_frame_wanted(job, "ltx25_distilled", {**caps, routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}))
    check("the stored picture counts", bridge.first_frame_wanted({"image_path": "/outputs/a.png"}, "ltx25_distilled", caps))
    check("no picture, no stage", not bridge.first_frame_wanted({"model_id": "ltx25_distilled"}, "ltx25_distilled", caps))
    check("a core that did not advertise the stage is not sent a staged latent it would refuse",
          not bridge.first_frame_wanted(job, "ltx25_distilled", {"model.ltx25_distilled": "e2e_verified"})
          and not bridge.first_frame_wanted(job, "ltx25_distilled", {routing.FIRST_FRAME_CAPABILITY: ""}))
    check("a family that is not LTX is not given it", not bridge.first_frame_wanted(job, "h3_fl2va", caps) and not bridge.first_frame_wanted(job, "wan22", caps))
    import app.engine.ipc as ipc_package
    real = ipc_package.connected_core_capabilities
    try:
        ipc_package.connected_core_capabilities = lambda *a, **k: dict(caps)
        check("no capabilities given: the connected core is asked", bridge.first_frame_wanted(job, "ltx25_distilled"))
        ipc_package.connected_core_capabilities = lambda *a, **k: None
        check("no core to ask: no stage", not bridge.first_frame_wanted(job, "ltx25_distilled"))
    finally:
        ipc_package.connected_core_capabilities = real


# ------------------------------------------------------------------------------------------------ D. the pre-stage
def fake_encode_factory(calls: list):
    def encode(request: dict, work: Path, note):
        calls.append(dict(request))
        w, h = request["width"], request["height"]
        seed = int(hashlib.sha256(Path(request["picture_file"]).read_bytes()).hexdigest()[:6], 16)
        rng = np.random.default_rng(seed)
        return {"stage_1": rng.standard_normal((1, 4, 1, h // 64, w // 64)).astype(np.float32),
                "stage_2": rng.standard_normal((1, 4, 1, h // 32, w // 32)).astype(np.float32),
                "encoder_load_ms": 1234.5, "encode_ms": {"stage_1": 100.0, "stage_2": 200.0}, "dtype": "bfloat16"}
    return encode


def section_prestage() -> None:
    from app.engine.ipc import staging

    root = Path(tempfile.mkdtemp(prefix="first_frame_probe_"))
    try:
        calls: list = []
        encode = fake_encode_factory(calls)
        events: list = []
        picture = b"\x89PNG-first-picture" * 40
        job = {"model_id": LTX_ID, "job_id": "job-ff-1", "resolution": "832x512", "image_b64": base64.b64encode(picture).decode()}
        out = bridge.first_frame_prestage(job, emit=events.append, encode=encode, staging_root=root)
        path = Path(out["first_frame_latent_path"])
        check("the pre-stage stages first_frame_latent.safetensors under the job's own directory", path.name == bridge.FIRST_FRAME_LATENT_FILE and path.is_file()
              and path.parent == staging.stage_dir(root, "job-ff-1"), str(path))
        header, _start = staging.read_safetensors_header(path)
        check("the file holds the two stages' latents, float32, [1, channels, 1, h, w] at the stage grids (half the served size's latent grid, and the grid)",
              set(header) == {"stage_1", "stage_2"} and header["stage_1"]["dtype"] == "F32" and header["stage_2"]["dtype"] == "F32"
              and header["stage_1"]["shape"] == [1, 4, 1, 8, 13] and header["stage_2"]["shape"] == [1, 4, 1, 16, 26], str(header))
        picture_file = root / "picture.bin"
        picture_file.write_bytes(picture)
        expected = fake_encode_factory([])({"width": 832, "height": 512, "picture_file": str(picture_file)}, root, None)
        arrays = staging.read_safetensors(path)
        check("...and they are the encoder's own values, bit for bit", np.array_equal(arrays["stage_1"], expected["stage_1"]) and np.array_equal(arrays["stage_2"], expected["stage_2"]))
        check("the encoder was asked once, for this family at the served size, with the picture in a file it can read",
              len(calls) == 1 and calls[0]["family"] == "ltx25_distilled" and (calls[0]["width"], calls[0]["height"]) == (832, 512))
        facts = out["first_frame"]
        check("the receipt's facts name the picture, both stage sizes, the shapes, the file's digest and the encoder file",
              facts["picture_sha256"] == hashlib.sha256(picture).hexdigest() and facts["picture_bytes"] == len(picture) and facts["served_size"] == [832, 512]
              and facts["stage_sizes"] == {"stage_1": [416, 256], "stage_2": [832, 512]} and facts["shapes"]["stage_2"] == [1, 4, 1, 16, 26]
              and facts["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() and facts["video_vae"].endswith(".safetensors") and facts["cache"]["hit"] is False, str(facts)[:300])
        phases = out["first_frame_breakdown"]["phases_ms"]
        check("its own clock names the encode and the write (and the encoder's load share), with names the text stage's clock does not use",
              set(phases) == {"first_frame_encode_ms", "first_frame_write_ms"} and out["first_frame_breakdown"]["subshares_ms"].get("first_frame_encoder_load_ms") == 1234.5
              and out["first_frame_breakdown"]["schema"] == "zethus.prestage_breakdown/1", str(out["first_frame_breakdown"]))
        check("it tells the job's events what it is doing", any(e.get("event") == "model_load" and "first frame" in str(e.get("phase")) for e in events), str(events)[:200])
        check("the picture's source bytes are not kept in the job's directory (they are the request's)", not (path.parent / "first_frame_source.bin").exists())

        # the same picture at the same size: the cache, and no encoder
        job2 = {**job, "job_id": "job-ff-2"}
        hit = bridge.first_frame_prestage(job2, emit=None, encode=encode, staging_root=root)
        check("the same picture at the same size is the cache's: the encoder is not asked again", len(calls) == 1 and hit["first_frame"]["cache"]["hit"] is True, str(hit["first_frame"]["cache"]))
        check("...and the file it stages is the same bytes", Path(hit["first_frame_latent_path"]).read_bytes() == path.read_bytes()
              and Path(hit["first_frame_latent_path"]).parent == staging.stage_dir(root, "job-ff-2") and hit["first_frame"]["sha256"] == facts["sha256"])
        check("a cache hit has no phase at all (nothing was encoded or written)", hit["first_frame_breakdown"]["phases_ms"] == {})
        other_size = bridge.first_frame_prestage({**job, "job_id": "job-ff-3", "resolution": "640x384"}, emit=None, encode=encode, staging_root=root)
        other_picture = bridge.first_frame_prestage({**job, "job_id": "job-ff-4", "image_b64": base64.b64encode(picture + b"!").decode()}, emit=None, encode=encode, staging_root=root)
        check("another size, or another picture, is encoded afresh", len(calls) == 3 and other_size["first_frame"]["cache"]["hit"] is False
              and other_picture["first_frame"]["cache"]["hit"] is False and other_size["first_frame"]["sha256"] != facts["sha256"])
        keys = {bridge._first_frame_cache_key("ltx25_distilled", "a" * 64, 832, 512, "v.safetensors"),
                bridge._first_frame_cache_key("ltx25_uncensored", "a" * 64, 832, 512, "v.safetensors"),
                bridge._first_frame_cache_key("ltx25_distilled", "b" * 64, 832, 512, "v.safetensors"),
                bridge._first_frame_cache_key("ltx25_distilled", "a" * 64, 512, 832, "v.safetensors"),
                bridge._first_frame_cache_key("ltx25_distilled", "a" * 64, 832, 512, "w.safetensors")}
        check("the cache key depends on the family, the picture, the size (and which way round) and the encoder's file", len(keys) == 5)
        check("it is not the text cache's key for anything (the two kinds of entry share a directory and an eviction budget)",
              bridge._first_frame_cache_key("ltx25_distilled", "a" * 64, 832, 512, "v") != bridge._text_cache_key("ltx25_distilled", "a" * 64, "", ""))

        os.environ["ZETHUS_TEXT_CACHE"] = "off"
        try:
            n = len(calls)
            off = bridge.first_frame_prestage({**job, "job_id": "job-ff-5"}, emit=None, encode=encode, staging_root=root)
            check("the cache's own switch turns it off (the staged-text cache's)", len(calls) == n + 1 and off["first_frame"]["cache"]["hit"] is False)
        finally:
            os.environ.pop("ZETHUS_TEXT_CACHE", None)

        def refused_with(job_like: dict) -> str:
            try:
                bridge.first_frame_prestage(job_like, emit=None, encode=encode, staging_root=root)
            except bridge.HybridStagingRefused as exc:
                return str(exc)
            return ""
        check("a benchmark/strict run is refused by name", "benchmark/strict" in refused_with({**job, "benchmark": True}))
        check("a job with no size is refused by name", "needs the job's size" in refused_with({k: v for k, v in job.items() if k != "resolution"}))
        check("a size that is not WxH is refused by name", "needs the job's size" in refused_with({**job, "resolution": "big"}))
        check("a job with no picture is refused by name", "could not be read" in refused_with({k: v for k, v in job.items() if k != "image_b64"}))
        no_b64 = {k: v for k, v in job.items() if k != "image_b64"}
        check("a stored picture that is not there is refused by name, with the OS's reason", "could not be read" in refused_with({**no_b64, "image_path": str(root / "no_such.png")})
              and "No such file" in refused_with({**no_b64, "image_path": str(root / "no_such.png")}))
        check("a picture that is not base64 is refused by name", "could not be read" in refused_with({**job, "image_b64": "not base64 at all !!"}))
        check("a model that is not an LTX 2.5 checkpoint is refused by name, not with a KeyError", "has no video encoder" in refused_with({**job, "model_id": "no-such-model"})
              and "has no video encoder" in refused_with({**job, "model_id": "wan22-14b"}))

        # a child that fails is the job's error, by its own sentence
        def failing(request, work, note):
            raise bridge.HybridStagingRefused("the first-frame encode child exited 3: RuntimeError: out of memory")
        message = ""
        try:
            bridge.first_frame_prestage({**job, "job_id": "job-ff-6", "image_b64": base64.b64encode(b"another" * 9).decode()}, emit=None, encode=failing, staging_root=root)
        except bridge.HybridStagingRefused as exc:
            message = str(exc)
        check("a failed encode ends the job with the child's own sentence", "first-frame encode child exited 3" in message, message)

        # the clock folded into the text stage's
        text = {"prestage_breakdown": {"schema": "zethus.prestage_breakdown/1", "total_ms": 9000.0, "phases_ms": {"encode_ms": 8000.0, "flush_ms": 500.0},
                                        "subshares_ms": {"encoder_load_ms": 6000.0}}, "staging": {"family": "ltx25_distilled"}}
        merged = bridge._with_first_frame_stage(text, out)
        total = merged["prestage_breakdown"]["total_ms"]
        check("the first-frame stage's clock is folded into the pre-stage's, so total_ms is every wall second before the handoff",
              abs(total - (9000.0 + out["first_frame_breakdown"]["total_ms"])) < 0.2 and merged["prestage_breakdown"]["phases_ms"]["encode_ms"] == 8000.0
              and "first_frame_encode_ms" in merged["prestage_breakdown"]["phases_ms"] and merged["prestage_breakdown"]["subshares_ms"]["encoder_load_ms"] == 6000.0
              and merged["prestage_breakdown"]["subshares_ms"]["first_frame_encoder_load_ms"] == 1234.5, str(merged["prestage_breakdown"]))
        check("...and the text stage's own dict is not changed by it", text["prestage_breakdown"]["total_ms"] == 9000.0 and "first_frame" not in text)
        bare = bridge._with_first_frame_stage({}, out)
        check("a route with no text stage has the first-frame clock as its pre-stage's", bare["prestage_breakdown"] == out["first_frame_breakdown"] and bare["first_frame"] == facts)
    finally:
        import shutil
        shutil.rmtree(root, ignore_errors=True)


def _raises(fn) -> str:
    try:
        fn()
    except Exception as exc:                                        # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return ""


# ------------------------------------------------------------------------------------------------ D2. the child's launch
def section_via_child() -> None:
    seen: list = []
    result = {"stage_1": np.zeros((1, 4, 1, 2, 3), dtype=np.float32), "stage_2": np.zeros((1, 4, 1, 4, 6), dtype=np.float32), "encoder_load_ms": 5.0,
              "spill": {"peak_shared_process_mb": 480.0, "peak_judged_mb": 0.0, "peak_single_judged_mb": 0.0, "peak_dedicated_mb": 3000.0, "samples": 4,
                        "source": "first-frame encode child", "what": "first-frame encode"}}
    real_run = encode_child.run_child
    work_root = Path(tempfile.mkdtemp(prefix="first_frame_via_child_"))
    notes: list = []
    try:
        def fake_run(request, **kwargs):
            seen.append((request, kwargs))
            return dict(result)
        encode_child.run_child = fake_run
        encode_child._CHILD_SPILL.clear()
        request = {"family": "ltx25_distilled", "width": 832, "height": 512, "picture_file": "/stage/job/first_frame_source.bin"}
        out = bridge._encode_first_frame_via_child(request, work_root / "child", notes.append, job_id="job-via-1")
        sent, kwargs = seen[0]
        check("the child is launched as a first-frame encode (kind), with the request the encode takes and the profile the owner chose",
              sent["kind"] == "first_frame" and sent["family"] == "ltx25_distilled" and (sent["width"], sent["height"]) == (832, 512)
              and sent["picture_file"] == request["picture_file"] and "memory_profile" in sent, str(sent))
        check("...named as one for its sentences, with its own files under the work directory this job owns",
              kwargs.get("what") == encode_child.FIRST_FRAME_WHAT and Path(kwargs["request_path"]).parent == work_root / "child"
              and Path(kwargs["result_path"]).parent == work_root / "child" and Path(kwargs["log_path"]).parent == work_root / "child" and (work_root / "child").is_dir(), str(kwargs))
        check("the arrays and the facts come back as the child made them", out["encoder_load_ms"] == 5.0 and out["stage_2"].shape == (1, 4, 1, 4, 6))
        check("the child's spill is the job's, for the guard's next vram event", encode_child.pop_child_spill("job-via-1") == result["spill"])
        check("...and the job's events say what the child's samples were", any("peak shared 480.0 MB over 4 samples" in n for n in notes), str(notes))
        notes.clear()
        encode_child._CHILD_SPILL.clear()
        result["spill"] = {"samples": 0}
        bridge._encode_first_frame_via_child(request, work_root / "child2", notes.append, job_id="job-via-2")
        check("a child that sampled nothing says so loudly (the guard cannot see that encode)", any("NO spill samples" in n for n in notes), str(notes))
        encode_child._CHILD_SPILL.clear()
        bridge._encode_first_frame_via_child(request, work_root / "child3", None, job_id=None)
        check("a launch with no job id records nothing, and a launch with no note callback is fine", encode_child._CHILD_SPILL == {})

        def failing(request, **kwargs):
            raise encode_child.EncodeChildFailed("the first-frame encode breached the shared GPU memory bar: judged spill 77.0 MB",
                                                 spill={"peak_judged_mb": 77.0, "samples": 2, "breach": True, "source": "first-frame encode child (breach)"})
        encode_child.run_child = failing
        said = ""
        try:
            bridge._encode_first_frame_via_child(request, work_root / "child4", None, job_id="job-via-3")
        except bridge.HybridStagingRefused as exc:
            said = str(exc)
        kept = encode_child.pop_child_spill("job-via-3")
        check("a child that ends on a breach ends the job with its own sentence, and the breach's figures are the job's (the vram event shows what the error names)",
              "breached the shared GPU memory bar" in said and kept is not None and kept.get("breach") is True and kept["peak_judged_mb"] == 77.0, f"{said!r} {kept}")

        def failing_plain(request, **kwargs):
            raise encode_child.EncodeChildFailed("the first-frame encode child exited 1: RuntimeError: boom")
        encode_child.run_child = failing_plain
        try:
            bridge._encode_first_frame_via_child(request, work_root / "child5", None, job_id="job-via-4")
        except bridge.HybridStagingRefused:
            pass
        check("a child that fails without a spill block records none", encode_child.pop_child_spill("job-via-4") is None)
    finally:
        encode_child.run_child = real_run
        encode_child._CHILD_SPILL.clear()
        import shutil
        shutil.rmtree(work_root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ E. the spec
def section_spec() -> None:
    spec = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "ltx25_distilled", "prompt": "p", "image_b64": B64, "resolution": "832x512",
                                                                "first_frame_latent_path": "/stage/job/first_frame_latent.safetensors", "denoising_strength": 0.8})
    check("the spec carries the picture and the path of its staged latents, and the strength the picture is held at",
          spec["first_frame_latent"] == {"path": "/stage/job/first_frame_latent.safetensors"} and "image_start" in spec and spec["denoising_strength"] == 0.8, str(sorted(spec)))
    plain = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "ltx25_distilled", "prompt": "p"})
    check("a text-to-video spec carries neither", "first_frame_latent" not in plain and "image_start" not in plain)


# ------------------------------------------------------------------------------------------------ F. the encode child
def section_child() -> None:
    log = Path(tempfile.mkdtemp(prefix="first_frame_child_")) / "child.log"
    try:
        log.write_text("Traceback (most recent call last):\nRuntimeError: CUDA out of memory\n", encoding="utf-8")
        check("the text encode's failure sentence is byte for byte what it was",
              encode_child.child_failure_sentence(1, log) == "the cold text encode child exited 1: RuntimeError: CUDA out of memory")
        check("the first-frame encode names itself in the same sentence",
              encode_child.child_failure_sentence(1, log, encode_child.FIRST_FRAME_WHAT) == "the first-frame encode child exited 1: RuntimeError: CUDA out of memory")
        log.write_text("loading\n", encoding="utf-8")
        check("the unnamed-exception form says the same for each", encode_child.child_failure_sentence(137, log).startswith("the cold text encode child exited 137; log:")
              and encode_child.child_failure_sentence(137, log, encode_child.FIRST_FRAME_WHAT).startswith("the first-frame encode child exited 137; log:"))
    finally:
        import shutil
        shutil.rmtree(log.parent, ignore_errors=True)
    check("the defaults are the text encode's words", encode_child.DEFAULT_WHAT == "cold text encode" and encode_child.DEFAULT_SOURCE == "text-encode child"
          and encode_child.FIRST_FRAME_WHAT == "first-frame encode" and encode_child.FIRST_FRAME_SOURCE == "first-frame encode child")

    # run_child with a fake child: the sentences for every way it ends, per kind
    class _Proc:
        def __init__(self, code, on_start=None):
            self.returncode = code
            self._code = code
            if on_start:
                on_start()

        def poll(self):
            return self._code

        def terminate(self):
            pass

        def kill(self):
            pass

        def wait(self, timeout=None):
            return self._code

    work = Path(tempfile.mkdtemp(prefix="first_frame_child_run_"))
    try:
        def run(kind_what: str | None, code: int, writes: bool):
            result_path = work / "result.json"

            def popen(argv, cwd, env, stdout, stderr):
                if writes:
                    result_path.write_text(json.dumps({"ok": True, "spill": {"samples": 2, "source": "x"}}), encoding="utf-8")
                return _Proc(code)
            kwargs = {} if kind_what is None else {"what": kind_what}
            return encode_child.run_child({"family": "ltx25_distilled"}, python="python", cwd=work, env={}, request_path=work / "request.json",
                                          result_path=result_path, log_path=work / "child.log", popen=popen, **kwargs)

        for what, label in ((None, "cold text encode"), (encode_child.FIRST_FRAME_WHAT, "first-frame encode")):
            try:
                run(what, 0, False)
                said = ""
            except encode_child.EncodeChildFailed as exc:
                said = str(exc)
            check(f"a child that exits 0 and writes nothing: the {label} says so by name", said.startswith(f"the {label} child exited 0 without writing its result"), said)
            try:
                run(what, 5, False)
                said = ""
            except encode_child.EncodeChildFailed as exc:
                said = str(exc)
            check(f"a child that exits non-zero: the {label} names it", said.startswith(f"the {label} child exited 5"), said)
            check(f"a child that finishes returns its result ({label})", run(what, 0, True).get("ok") is True)
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)

    # the sampler says what it is and where its figures come from, and says nothing new when it is the text encode
    text_sampler = encode_child._SpillSampler()
    first_sampler = encode_child._SpillSampler(what=encode_child.FIRST_FRAME_WHAT, source=encode_child.FIRST_FRAME_SOURCE)
    check("a text sampler's spill block is what it always was (no new key)", set(text_sampler.spill_block()) == {
        "peak_shared_process_mb", "peak_judged_mb", "peak_single_judged_mb", "peak_dedicated_mb", "samples", "source"} and text_sampler.spill_block()["source"] == "text-encode child")
    block = first_sampler.spill_block()
    check("a first-frame sampler's block names its source and what it was", block["source"] == "first-frame encode child" and block["what"] == "first-frame encode", str(block))
    reading = {"raw_mb": 400.0, "dedicated_mb": 100.0, "pinned_registered_mb": 0.0, "pinned_allocator_mb": 0.0, "floor_mb": 256.0, "judged_mb": 144.0}
    breach_dir = Path(tempfile.mkdtemp(prefix="first_frame_breach_"))
    try:
        for sampler, word in ((encode_child._SpillSampler(breach_path=breach_dir / "t.json"), "cold text encode"),
                              (encode_child._SpillSampler(breach_path=breach_dir / "f.json", what=encode_child.FIRST_FRAME_WHAT, source=encode_child.FIRST_FRAME_SOURCE), "first-frame encode")):
            sampler.observe(reading, 10.0)
            ended = sampler.observe(reading, 10.0)
            written = json.loads(sampler.breach_path.read_text(encoding="utf-8"))
            spill = encode_child.breach_spill(written)
            check(f"two successive readings over the bar end the {word}, by its own sentence, and the block names its source",
                  ended and written["sentence"].startswith(f"the {word} breached the shared GPU memory bar") and spill["source"] == f"{sampler.source} (breach)", written["sentence"][:90])
    finally:
        import shutil
        shutil.rmtree(breach_dir, ignore_errors=True)
    check("an older breach file with no source reads as the text encode's", encode_child.breach_spill({"breach": True, "judged_mb": 5.0})["source"] == "text-encode child (breach)")

    # two children of one job: one block, the guard's
    encode_child._CHILD_SPILL.clear()
    encode_child.record_child_spill("job-two", {"peak_shared_process_mb": 600.0, "peak_judged_mb": 300.0, "peak_single_judged_mb": 320.0, "peak_dedicated_mb": 9000.0, "samples": 7,
                                                "source": "text-encode child"})
    encode_child.record_child_spill("job-two", {"peak_shared_process_mb": 400.0, "peak_judged_mb": 0.0, "peak_single_judged_mb": 5.0, "peak_dedicated_mb": 1200.0, "samples": 3,
                                                "source": "first-frame encode child", "what": "first-frame encode"})
    both = encode_child.pop_child_spill("job-two")
    check("a job's second child adds to the first's spill and does not replace it (a spill in the first is still judged)",
          both["peak_judged_mb"] == 300.0 and both["peak_shared_process_mb"] == 600.0 and both["peak_dedicated_mb"] == 9000.0 and both["samples"] == 10
          and both["source"] == "text-encode child + first-frame encode child", str(both))
    check("...and it is taken once", encode_child.pop_child_spill("job-two") is None)
    encode_child.record_child_spill("job-one", {"peak_shared_process_mb": 5.0, "samples": 1})
    check("a job with one child is exactly as before", encode_child.pop_child_spill("job-one") == {"peak_shared_process_mb": 5.0, "samples": 1})
    encode_child.record_child_spill("job-b", {"peak_judged_mb": 90.0, "samples": 2, "breach": True, "streak": 2, "source": "text-encode child (breach)"})
    encode_child.record_child_spill("job-b", {"peak_judged_mb": 1.0, "samples": 4})
    kept = encode_child.pop_child_spill("job-b")
    check("a breach in the first child is kept when the second finishes clean", kept["breach"] is True and kept["peak_judged_mb"] == 90.0 and kept["streak"] == 2, str(kept))
    folded = encode_child.fold_into_vram({"event": "vram", "vram_shared_mb": 0.0}, {"samples": 0, "what": "first-frame encode"})
    check("a first-frame child that sampled nothing says so in its own words", "first-frame encode child sampled no spill figure" in folded["child_spill_warning"], str(folded))
    folded_text = encode_child.fold_into_vram({"event": "vram", "vram_shared_mb": 0.0}, {"samples": 0})
    check("...and the text child's warning is the one it always was", folded_text["child_spill_warning"].startswith("the cold text encode child sampled no spill figure"))

    # the child's own main: a kind it does not have is refused before anything loads
    request = Path(tempfile.mkdtemp(prefix="first_frame_main_")) / "request.json"
    try:
        request.write_text(json.dumps({"kind": "no_such_kind", "result_path": str(request.parent / "result.json")}), encoding="utf-8")
        check("the child refuses a kind of encode it does not have (exit 2)", encode_child.child_main(["x", str(request)]) == 2)
    finally:
        import shutil
        shutil.rmtree(request.parent, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ the picture decode
def section_picture() -> None:
    try:
        from PIL import Image
    except ImportError:
        print("[SKIP] the picture decode leg: PIL is not installed in this interpreter")
        return
    buffer = io.BytesIO()
    image = Image.new("RGBA", (7, 5), (10, 200, 30, 255))
    image.putpixel((1, 1), (255, 0, 0, 255))
    image.save(buffer, "PNG")
    data = buffer.getvalue()
    got = bridge._decode_start_picture(data)
    want = bridge._load_image_bytes(base64.b64encode(data).decode(), None)
    check("the first-frame stage decodes a picture exactly as the worker's own LTX route does (upright, RGB, same pixels)",
          got.mode == "RGB" and got.size == want.size and list(got.getdata()) == list(want.getdata()))
    tagged = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6                                                  # rotated 90 degrees: a phone's portrait shot
    Image.new("RGB", (8, 4), (1, 2, 3)).save(tagged, "JPEG", exif=exif)
    turned = bridge._decode_start_picture(tagged.getvalue())
    check("a picture with an orientation tag comes back upright, as it does on the worker", turned.size == (4, 8)
          and turned.size == bridge._load_image_bytes(base64.b64encode(tagged.getvalue()).decode(), None).size)
    check("the stored picture is read from the outputs root or a path, as the worker reads it",
          bridge._start_picture_bytes({"image_b64": "data:image/png;base64," + base64.b64encode(b"abc").decode()}) == b"abc"
          and bridge._start_picture_bytes({"image_b64": base64.b64encode(b"abc").decode()}) == b"abc" and bridge._start_picture_bytes({}) is None)


# ------------------------------------------------------------------------------------------------ P. the child encodes what the worker's own route would
def section_worker_parity() -> None:
    """The staged latents are only the right latents if the child prepares and encodes the picture the way the worker's LTX route does. The engine's code cannot
    run here (no torch, no card), so this holds the source of both sides to each other: what the worker's call hands the engine, what the engine does with it, and
    what the child does. A change on either side turns a line red before it turns a picture soft on the card."""
    import inspect
    child = inspect.getsource(bridge._encode_picture_only)       # the body both pictures' encodes share (the first frame's is the wrapper of it)
    source = read(ROOT / "backend/app/engine/engine_bridge.py")
    engine = read(ROOT / "backend/engine/models/ltx2/ltx2.py")
    distilled = read(ROOT / "backend/engine/models/ltx2/ltx_pipelines/distilled.py")
    start = source.index('if family.startswith("ltx") or family == "sulphur":')
    call = source[start:source.index("_with_raw_steps", start)]
    check("the worker's LTX call hands the engine the picture as _image_tensor makes it: resized to the served size, [-1, 1], (3, H, W)",
          "start = _image_tensor(image, width, height, frame=False)" in call and "image_start=start" in call)
    check("the child makes the same tensor with the same helper from the same decoded picture", "start = _image_tensor(picture, width, height, frame=False)" in child)
    check("the engine holds the first frame at latent index 0 with the job's strength, resampled by lanczos, and the child resamples by lanczos",
          '(image_start, _to_latent_index(0, latent_stride), input_video_strength, "lanczos")' in engine and 'resample = None if last else "lanczos"' in child)
    check("the engine conditions stage 1 at half the served size and stage 2 at the served size (stage 2 reusing the same entries), as the child encodes them",
          "width=width if skip_stage_2 else width // 2" in distilled and "images=images_stage2 if images_stage2 is not None else images" in distilled
          and '("stage_1", (height // 2, width // 2)), ("stage_2", (height, width))' in child)
    check("the worker's LTX call gives the engine the job's fps and no tile size, so the engine encodes under _build_tiling_config(None, fps)",
          'fps=spec["fps"]' in call and "VAE_tile_size=" not in source and "tiling_config = _build_tiling_config(VAE_tile_size, fps)" in engine)
    check("the child encodes under that same config (the streamed path a single frame takes when a temporal config exists), never with none",
          'tiling = _build_tiling_config(None, spec["fps"])' in child and "encode_video(tensor, encoder, tiling)" in child and "encode_video(tensor, encoder, None)" not in child)
    check("the picture goes to the encoder as bfloat16 on the card (a test's device is the only other choice), the engine loader's own arguments",
          'dtype=torch.bfloat16, device=torch.device(device_name), resample=resample)' in child and 'device_name = str(request.get("device") or "cuda")' in child)
    # the loader's keywords: the engine's _load_component passes postprocess_sd (there is no `postprocess`); a keyword the vendored loader does not have is a TypeError
    # at the first line of the encode, on the card, after the queue wait, so the child's call is held to the loader's signature and to the engine's own arguments
    import ast
    import textwrap
    loader = next(node for node in ast.walk(ast.parse(read(ROOT / "backend/engine/mmgp/offload.py")))
                  if isinstance(node, ast.FunctionDef) and node.name == "load_model_data")
    accepted = {arg.arg for arg in loader.args.args + loader.args.kwonlyargs}
    calls = [node for node in ast.walk(ast.parse(textwrap.dedent(child))) if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "load_model_data"]
    used = {keyword.arg for call in calls for keyword in call.keywords}
    check("the child calls the memory manager's load_model_data once, with keywords its signature has", len(calls) == 1 and used <= accepted and loader.args.kwarg is None,
          f"calls {len(calls)}, unknown {sorted(used - accepted)}")
    engine_call = [node for node in ast.walk(ast.parse(engine)) if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "load_model_data"
                   and any(keyword.arg == "postprocess_sd" for keyword in node.keywords)]
    engine_used = {keyword.arg for call in engine_call for keyword in call.keywords}
    check("... and those are the keywords the engine's own VAE load passes (its state-dict hook, the dtype, read-only tensors, strict keys, unused weights allowed)",
          bool(engine_call) and used == engine_used == {"postprocess_sd", "default_dtype", "writable_tensors", "ignore_missing_keys", "ignore_unused_weights"},
          f"child {sorted(used)} engine {sorted(engine_used)}")
    values = {keyword.arg: ast.unparse(keyword.value) for call in calls for keyword in call.keywords if keyword.arg != "postprocess_sd"}
    check("... with the engine's values: bfloat16 weights, read-only tensors, no missing key forgiven, the decoder's unused keys allowed",
          values == {"default_dtype": "torch.bfloat16", "writable_tensors": "False", "ignore_missing_keys": "False", "ignore_unused_weights": "True"}, str(values))
    check("the encoder is the worker's video VAE with the worker's reflect padding on all three modes (the child keeps no decoder)",
          all(f'vae_cfg["{key}"] = "reflect"' in source and f'vae_config["{key}"] = "reflect"' in child
              for key in ("spatial_padding_mode", "encoder_spatial_padding_mode", "decoder_spatial_padding_mode")) and "vae.decoder = None" in child)


# ------------------------------------------------------------------------------------------------ H. the dispatch, through a mock core
def section_dispatch() -> None:
    import shutil
    import time
    from app.engine.ipc import mock_core, protocol as P

    root = Path(tempfile.mkdtemp(prefix="first_frame_dispatch_"))
    picture = b"\x89PNG-dispatch-picture" * 30
    calls = {"first_frame": [], "text": []}
    encode = fake_encode_factory(calls["first_frame"])
    real_first, real_text, real_flush = bridge.first_frame_prestage, bridge.hybrid_prestage, bridge._flush_worker_vram

    def text_encode(job, note=None):
        calls["text"].append(job.get("job_id"))
        return {"text_hidden_states": np.ones((1, 4, 8), dtype="<f4"), "negative_text_hidden_states": np.zeros((1, 4, 8), dtype="<f4"),
                "prompt": job.get("prompt"), "family": "ltx25_distilled"}

    bridge.first_frame_prestage = lambda job, *, emit, **_k: real_first(job, emit=emit, encode=encode, staging_root=root)
    bridge.hybrid_prestage = lambda job, *, emit, **_k: real_text(job, emit=emit, encode=text_encode, flush=lambda note=None: {"policy": "injected"}, staging_root=root)
    base = {"model_id": LTX_ID, "prompt": "a lighthouse in fog", "resolution": "640x384", "steps": 2}
    picture_job = {**base, "image_b64": base64.b64encode(picture).decode()}
    ended: list[str] = []                                       # the reason of each dispatch that ended at the route

    def run(core_caps: dict, job: dict, setting: str | None):
        """One job through dispatch_generate against a live mock core that advertises ``core_caps``: (result, route, events, specs)."""
        mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities=core_caps, steps=2, step_seconds=0.03)
        mock.start()
        time.sleep(0.2)
        routing.connected_core_capabilities(refresh=True)           # this core is up now: the dispatch's cached read must be of IT
        try:
            with _Env(setting):
                events: list = []
                try:
                    result = bridge.dispatch_generate(dict(job), emit=events.append, hardware=NVIDIA)
                except P.NativeCoreUnavailable as exc:
                    # the core is the only executor: a decision it cannot take ends the job inside the dispatch, by the route's own reason
                    result = None
                    ended.append(str(exc))
            route = next(e for e in events if e.get("event") == "route_selected")["route"]
            return result, route, events, list(mock.received_specs)
        finally:
            mock.stop()

    try:
        carried = {"model.ltx25_distilled": "e2e_verified", routing.FIRST_FRAME_CAPABILITY: "build_verified"}
        claimed = {"model.ltx25_distilled": "e2e_verified", routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}
        routing.connected_core_capabilities(refresh=True)

        # a core that carries the stage with no claim: the job ends at the dispatch, with the way to take it
        before = len(calls["first_frame"])
        result, route, events, specs = run({**carried, "job": "a"}, {**picture_job, "job_id": "ff_d1"}, None)
        check("build_verified, no word: the job ends at the dispatch by the route's reason, and the reason names how to take the stage",
              result is None and ended[-1:] == [route["reason"]] and route["mode"] == "legacy" and "ZETHUS_FIRST_FRAME_CORE=1" in route["reason"] and not specs and len(calls["first_frame"]) == before, route["reason"][:200])

        # the owner's word
        result, route, events, specs = run(carried, {**picture_job, "job_id": "ff_d2"}, "1")
        spec = specs[0] if specs else {}
        check("ZETHUS_FIRST_FRAME_CORE=1: the route is the hybrid one on the NVIDIA cell", route["mode"] == "hybrid" and route["cell"] == "linux+sm120+single", str(route)[:200])
        check("...the core is handed the picture and the path of its staged latents (the file the pre-stage wrote under this job)",
              len(specs) == 1 and spec.get("first_frame_latent", {}).get("path", "").endswith(f"ff_d2/{bridge.FIRST_FRAME_LATENT_FILE}")
              and spec.get("image_start", {}).get("inline_bytes") == picture and "text_hidden_states" in spec, str(sorted(spec)))
        check("...and still the text pre-stage's states: the first frame is staged beside the text, not instead of it", calls["text"][-1:] == ["ff_d2"])
        check("the encoder was asked once, for this job's picture at the served size", len(calls["first_frame"]) == before + 1 and calls["first_frame"][-1]["family"] == "ltx25_distilled"
              and (calls["first_frame"][-1]["width"], calls["first_frame"][-1]["height"]) == (640, 384))
        stage = (result or {}).get("first_frame_stage") or {}
        check("the result carries what the stage did: the picture's digest, the shapes, the cache entry and the clock",
              stage.get("picture_sha256") == hashlib.sha256(picture).hexdigest() and stage.get("shapes", {}).get("stage_2") == [1, 4, 1, 12, 20]
              and stage.get("cache", {}).get("hit") is False and "first_frame_encode_ms" in (stage.get("breakdown") or {}).get("phases_ms", {}), json.dumps(stage, default=str)[:300])
        check("the job's one pre-stage breakdown carries both stages' phases", "first_frame_encode_ms" in ((result or {}).get("prestage_breakdown") or {}).get("phases_ms", {})
              or "first_frame_encode_ms" in (stage.get("breakdown") or {}).get("phases_ms", {}))

        # the same picture again: the cache, and still the stage
        again, _route, _events, again_specs = run(carried, {**picture_job, "job_id": "ff_d3", "seed": 7}, "1")
        check("the same picture at the same size from the cache: no second encode, the core still handed its own file",
              len(calls["first_frame"]) == before + 1 and (again or {}).get("first_frame_stage", {}).get("cache", {}).get("hit") is True
              and again_specs and again_specs[0].get("first_frame_latent", {}).get("path", "").endswith(f"ff_d3/{bridge.FIRST_FRAME_LATENT_FILE}"))

        # a partial strength is the strength the picture is held at: it rides the spec
        _r, _rt, _e, strength_specs = run(carried, {**picture_job, "job_id": "ff_d4", "denoising_strength": 0.6}, "1")
        check("a partial denoising strength with a picture goes to the core as the strength it is held at", strength_specs and strength_specs[0].get("denoising_strength") == 0.6
              and strength_specs[0].get("first_frame_latent"), str(sorted(strength_specs[0])) if strength_specs else "no spec")

        # a text-to-video job: nothing about the stage
        n = len(calls["first_frame"])
        _r, route_t, _e, text_specs = run(carried, {**base, "job_id": "ff_d5"}, "1")
        check("a text-to-video job through the same core stages no picture and sends none", route_t["mode"] == "hybrid" and len(calls["first_frame"]) == n and text_specs
              and "first_frame_latent" not in text_specs[0] and "image_start" not in text_specs[0], str(sorted(text_specs[0])) if text_specs else "no spec")

        # a claim at the minimum is the default
        _r, route_c, _e, claimed_specs = run(claimed, {**picture_job, "job_id": "ff_d6"}, None)
        check("a core that claims the stage at the minimum is sent the picture with no word from the owner", route_c["mode"] == "hybrid" and claimed_specs
              and claimed_specs[0].get("first_frame_latent"), route_c["reason"][:160])

        # the last frame is still the worker's, and the picture is not staged for a job the core will not take
        n = len(calls["first_frame"])
        result_e, route_e, _e, end_specs = run(claimed, {**picture_job, "job_id": "ff_d7", "image_end_b64": base64.b64encode(b"end" * 9).decode()}, None)
        check("a first and a last frame end the job at the dispatch, naming the last, and nothing is staged for them", result_e is None and route_e["mode"] == "legacy"
              and "last frame" in route_e["reason"] and not end_specs and len(calls["first_frame"]) == n, route_e["reason"][:200])

        # the owner turned it off
        result_o, route_o, _e, off_specs = run(claimed, {**picture_job, "job_id": "ff_d8"}, "0")
        check("ZETHUS_FIRST_FRAME_CORE=0: the job ends at the dispatch even for a claimed stage", result_o is None and route_o["mode"] == "legacy" and not off_specs
              and "ZETHUS_FIRST_FRAME_CORE=0" in route_o["reason"], route_o["reason"][:200])

        # a picture the encoder cannot take ends the job here, by name, before the core is handed anything
        def failing(request, work, note):
            raise bridge.HybridStagingRefused("the first-frame encode child exited 3: RuntimeError: out of memory")
        bridge.first_frame_prestage = lambda job, *, emit, **_k: real_first(job, emit=emit, encode=failing, staging_root=root)
        failure = ""
        specs_seen: list = []
        mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities=claimed, steps=2, step_seconds=0.03)
        mock.start()
        time.sleep(0.2)
        routing.connected_core_capabilities(refresh=True)
        try:
            try:
                bridge.dispatch_generate({**picture_job, "job_id": "ff_d9", "image_b64": base64.b64encode(b"never encoded" * 5).decode()}, emit=lambda e: None, hardware=NVIDIA)
            except (bridge.HybridStagingRefused, P.NativeCoreUnavailable) as exc:     # a route the core cannot take ends the job there too
                failure = str(exc)
            specs_seen = list(mock.received_specs)
        finally:
            mock.stop()
        check("a failed encode is the job's error by the child's own sentence, and the core was never handed the job", "first-frame encode child exited 3" in failure and not specs_seen, failure)
    finally:
        bridge.first_frame_prestage, bridge.hybrid_prestage, bridge._flush_worker_vram = real_first, real_text, real_flush
        shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ G. mutants
def section_mutants() -> None:
    caps = {"model.ltx25_distilled": "e2e_verified", routing.FIRST_FRAME_CAPABILITY: "build_verified"}
    picture = {"image_b64": B64}
    with _Env(None):
        original = routing.first_frame_stage
        routing.first_frame_stage = lambda entry, capabilities, minimum=None: (True, "")
        stage_always = decide(picture, {"model.ltx25_distilled": "e2e_verified"}).mode
        routing.first_frame_stage = original
        check("MUTANT: the stage always taken sends a picture to a core that never advertised it (B's check would go red)", stage_always == "hybrid")

        routing.first_frame_stage = lambda entry, capabilities, minimum=None: (False, "")
        stage_never = decide(picture, {**caps, routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}).mode
        routing.first_frame_stage = original
        check("MUTANT: the stage never taken sends every first frame to the worker (B's check would go red)", stage_never == "legacy")

        entry = next(e for e in json.loads(read(ROOT / "backend/app/engine/ipc/native_routes.json"))["routes"]
                     if e["family"] == "ltx25_distilled" and e["capability_cell"] == "linux+sm120+single")
        with_picture = routing.job_inputs({**picture, "image_end_b64": B64})
        mutated = dict(entry)
        refused_taken = routing._refused_input(mutated, with_picture, first_frame=True)
        check("the last frame is what the route names when the first is taken", refused_taken is not None and refused_taken[0] == "image_end")
        no_picture = routing.job_inputs({"denoising_strength": 0.6})
        check("MUTANT: a first frame 'held' with no picture would take a partial denoise the core refuses (the gate keys on the picture)",
              routing._refused_input(mutated, no_picture, first_frame=True) is not None and routing._refused_input(mutated, no_picture, first_frame=True)[0] == "denoising_strength")

    wanted = bridge.first_frame_wanted
    bridge.first_frame_wanted = lambda job, family, core_capabilities=None: True
    try:
        check("MUTANT: the stage wanted for every job would stage a picture a text-to-video job does not have (C's check would go red)",
              bridge.first_frame_wanted({}, "ltx25_distilled", {}) is True and not wanted({}, "ltx25_distilled", {}))
    finally:
        bridge.first_frame_wanted = wanted

    real_merge = encode_child.merge_spills
    encode_child.merge_spills = lambda earlier, later: later
    try:
        encode_child._CHILD_SPILL.clear()
        encode_child.record_child_spill("job-m", {"peak_judged_mb": 300.0, "samples": 7})
        encode_child.record_child_spill("job-m", {"peak_judged_mb": 0.0, "samples": 3})
        lost = encode_child.pop_child_spill("job-m")
        check("MUTANT: the second child replacing the first loses a spill the guard should judge (F's check would go red)", lost["peak_judged_mb"] == 0.0)
    finally:
        encode_child.merge_spills = real_merge


def main() -> int:
    for title, section in (("A. the core's source", section_core_source), ("B. the route decision", section_route), ("C. who gets the stage", section_wanted),
                           ("D. the pre-stage", section_prestage), ("D2. the child's launch", section_via_child), ("E. the spec", section_spec), ("F. the encode child", section_child),
                           ("the picture decode", section_picture), ("P. the child encodes what the worker's route would", section_worker_parity),
                           ("H. the dispatch, through a mock core", section_dispatch), ("G. mutants", section_mutants)):
        print(f"\n== {title}")
        section()
    print(f"\n{CHECKS['pass']} passed, {CHECKS['fail']} failed")
    return 1 if CHECKS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
