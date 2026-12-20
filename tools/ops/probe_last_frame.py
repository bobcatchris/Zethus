"""The gateway's half of the core's last-frame stage (capability ltx.last_frame), on the CPU with no model, no card and no core.

The engine takes the last picture of an LTX clip as a guide (``VideoConditionByKeyframeIndex``): not put in place of a frame but appended to the video stream after
the clip's own tokens, one latent frame's worth, in both stages. The core does the same from a picture's staged latents (native/core: ltx25::KeyframeCondition,
read_job_pictures) and reads no pictures; the worker's video VAE encoder makes the latents (the same child as the first frame's, with the engine's guide recipe:
no resampling filter named) and the gateway sends them as the spec's end_frame_latent. This probe holds the contract that makes that safe, beside
probe_first_frame.py (which holds the first frame's):

  A. the core's source: the capability name the gateway reads is the name the core advertises and claims, the families that carry the stage are the families the
     gateway sends a picture for, and the refusals and the strength rule the gateway mirrors are the core's own words;
  B. the route decision on the NVIDIA cell (linux+sm120+single): a last frame stays native only when the entry declares accepts.last_frame AND the core advertises
     ltx.last_frame at the manifest's minimum (or the owner asked for the stage by name, ZETHUS_LAST_FRAME_CORE=1; 0 keeps it on the worker), independent of the
     first frame's stage in both directions; the hint on how to take a stage rides only on the refusal of its own picture; the guide's extra latent frame is
     counted by the token ceiling and the memory curve; the AMD cell's entries declare nothing and decide as they always did;
  C. who gets the stage: an LTX family's job with an end picture on a core that advertised the capability (and not otherwise);
  D. the pre-stage: the picture's latents staged to last_frame_latent.safetensors, the same picture at the same size from the cache, the same picture as a first
     frame another entry, every refusal named, the receipt's facts and the breakdown folded into the job's one pre-stage clock;
  D2. the child's launch (kind last_frame) and its spill; E. the spec carries end_frame_latent beside image_end;
  F. the encode child: the last-frame encode says its own name, a job's three children's spill is one block, the child's own main runs the last-frame encode for
     kind last_frame and the first-frame encode for kind first_frame;
  P. the child encodes what the worker's own LTX route would for an end picture: the same picture tensor, the engine's guide entry (a three-tuple, no resample) at
     both stage sizes;
  H. the dispatch through a mock core: what the core is sent, what the result carries, the first and last frame together, a failed encode ending the job before
     the core;
  G. mutants: each guard removed turns a check red.

Run:  python tools/ops/probe_last_frame.py        (stdlib + numpy)
Exit: 0 every check passed, 1 one failed.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_first_frame as ff                                      # noqa: E402  (its helpers; importing it clears the route words and sets the mock core's endpoints)

os.environ.pop("ZETHUS_LAST_FRAME_CORE", None)

ROOT, routing, bridge, encode_child, native_client = ff.ROOT, ff.routing, ff.bridge, ff.encode_child, ff.native_client
np, NVIDIA, AMD, B64, LTX_ID = ff.np, ff.NVIDIA, ff.AMD, ff.B64, ff.LTX_ID
check, read, decide, fake_encode_factory = ff.check, ff.read, ff.decide, ff.fake_encode_factory


class _LastEnv:
    """ZETHUS_LAST_FRAME_CORE set to a value (or removed) for a block."""

    def __init__(self, value):
        self.value, self.saved = value, os.environ.get("ZETHUS_LAST_FRAME_CORE")

    def __enter__(self):
        if self.value is None:
            os.environ.pop("ZETHUS_LAST_FRAME_CORE", None)
        else:
            os.environ["ZETHUS_LAST_FRAME_CORE"] = self.value

    def __exit__(self, *exc):
        if self.saved is None:
            os.environ.pop("ZETHUS_LAST_FRAME_CORE", None)
        else:
            os.environ["ZETHUS_LAST_FRAME_CORE"] = self.saved


def _entry() -> dict:
    return next(e for e in json.loads(read(ROOT / "backend/app/engine/ipc/native_routes.json"))["routes"]
                if e["family"] == "ltx25_distilled" and e["capability_cell"] == "linux+sm120+single")


class _one_route_manifest:
    """A manifest with one route entry (the test's own), for a decision the shipped manifest cannot be asked for: yields the path ``route_for(manifest_path=...)`` reads."""

    def __init__(self, entry: dict):
        self.entry = entry
        self.directory = None

    def __enter__(self) -> str:
        self.directory = Path(tempfile.mkdtemp(prefix="last_frame_entry_"))
        path = self.directory / "routes.json"
        path.write_text(json.dumps({"minimum_qualification": "e2e_verified", "routes": [self.entry]}), encoding="utf-8")
        return str(path)

    def __exit__(self, *exc) -> None:
        import shutil
        shutil.rmtree(self.directory, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ A. the core's source
def section_core_source() -> None:
    engine = read(ROOT / "native/core/src/ipc_engine.cpp")
    header = read(ROOT / "native/core/include/zethus/core/ipc/engine.hpp")
    cli = read(ROOT / "native/core/src/cli.cpp")
    name = re.search(r'kLastFrameStageName\s*=\s*"([^"]+)"', header)
    first = re.search(r'kFirstFrameStageName\s*=\s*"([^"]+)"', header)
    check("the capability the gateway reads is the name the core advertises and claims", bool(name) and name.group(1) == routing.LAST_FRAME_CAPABILITY == "ltx.last_frame",
          str(name.group(1) if name else None))
    check("it is a stage of its own, not the first frame's (each is claimed and judged apart)", bool(first) and first.group(1) != name.group(1) and
          routing.FIRST_FRAME_CAPABILITY != routing.LAST_FRAME_CAPABILITY)
    check("the core advertises it through capabilities() and prints its state in the ready line", "kLastFrameStageName" in engine and "kLastFrameStageName" in cli)
    families = re.search(r"bool has_core_last_frame_stage\(std::string_view family\) \{(.*?)\n\}", engine, re.S)
    body = families.group(1) if families else ""
    check("the families that carry the stage are the LTX ones (distilled and uncensored), as last_frame_wanted's startswith('ltx25')",
          '"ltx25_distilled"' in body and '"ltx25_uncensored"' in body and "h3" not in body, body.strip()[:140])
    two = engine[engine.index("std::string validate_two_stage_job"):engine.index("std::string validate_h3_job")]
    for sentence in ("image_end is conditioned through its staged latent (end_frame_latent), which this job does not carry",
                     "end_frame_latent is the staged latent of image_end, which this job does not carry",
                     "denoising_strength is not defined by the text-to-video route"):
        check(f"the core's own words are in validate_two_stage_job: {sentence[:60]}", sentence in two)
    check("the core takes a picture only with its staged latent, and a family without the stage gets the old refusal",
          "const bool last_frame = static_cast<bool>(spec.image_end) && has_core_last_frame_stage(family);" in two
          and "(spec.image_end && !last_frame)" in two)
    check("the core takes a partial denoise with a last frame too (the strength the guide is held at), as the gateway mirrors",
          "if (!first_frame && !last_frame && spec.denoising_strength != 0.0" in two)
    declared = {(e["family"], e.get("capability_cell")): bool((e.get("accepts") or {}).get("last_frame")) for e in json.loads(read(ROOT / "backend/app/engine/ipc/native_routes.json"))["routes"]}
    check("only the distilled entries of the two Linux cells and the uncensored entry of the RTX 5070 Ti's declare accepts.last_frame (the Windows cell's entry does not; the AMD cell's is declared ahead of its stage claim, "
          "which its picture plan earns, and a job with a picture stays on the worker until the core's claim for the stage reaches the minimum)",
          sorted(k for k, v in declared.items() if v) == [("ltx25_distilled", "linux+gfx1201"), ("ltx25_distilled", "linux+sm120+single"), ("ltx25_uncensored", "linux+sm120+single")], str(sorted(k for k, v in declared.items() if v)))
    protocol = read(ROOT / "backend/app/engine/ipc/protocol.py")
    messages = read(ROOT / "backend/app/engine/ipc/messages.py")
    check("the stage adds no wire field of its own: it rides end_frame_latent, the 1.2 field the H3 route uses (the minors after 1.2 came with other stages)",
          int(re.search(r"PROTOCOL_MINOR = (\d+)", protocol).group(1)) >= 4 and '31: ("end_frame_latent", "m:PayloadRef")' in messages)
    pipeline = read(ROOT / "native/core/src/ltx25_pipeline.cpp")
    check("the core guides the clip at pixel frame frames - 1 with the strength the job holds its pictures at, 0 meaning the engine's 1 (what the engine's image_end entry does)",
          "guide.pixel_frame = frames == 0 ? 0 : frames - 1;" in pipeline and "guide.strength = denoising_strength == 0.0 ? 1.0 : denoising_strength;" in pipeline)


# ------------------------------------------------------------------------------------------------ B. the route decision
def section_route() -> None:
    family_caps = {"model.ltx25_distilled": "e2e_verified"}
    claimed = {**family_caps, routing.LAST_FRAME_CAPABILITY: "e2e_verified"}
    carried = {**family_caps, routing.LAST_FRAME_CAPABILITY: "build_verified"}
    first_claimed = {**family_caps, routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}
    both_claimed = {**claimed, routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}
    end = {"image_end_b64": B64}
    start_end = {"image_b64": B64, "image_end_b64": B64}
    with ff._Env(None), _LastEnv(None):
        check("a text-to-video job is decided as before, whatever the core says about the last frame",
              decide({}, family_caps).mode == "hybrid" and decide({}, claimed).mode == "hybrid" and decide({}, claimed).reason == decide(None, claimed).reason)
        no_stage = decide(end, family_caps)
        check("a last frame to a core that does not advertise the stage goes to the worker, and the reason says why",
              no_stage.mode == "legacy" and "last frame" in no_stage.reason and "does not advertise ltx.last_frame" in no_stage.reason, no_stage.reason)
        unclaimed = decide(end, carried)
        check("a last frame to a core that carries the stage with no claim goes to the worker and names the way to take it anyway",
              unclaimed.mode == "legacy" and "build_verified, below the required e2e_verified" in unclaimed.reason and "ZETHUS_LAST_FRAME_CORE=1" in unclaimed.reason, unclaimed.reason)
        check("a last frame to a core that claims the stage at the minimum stays native (the entry's own reason, untouched)",
              decide(end, claimed).mode == "hybrid" and decide(end, claimed).reason == decide({}, claimed).reason)
        check("the stored picture (image_end_path) is a last frame too", decide({"image_end_path": "/outputs/b.png"}, claimed).mode == "hybrid"
              and decide({"image_end_path": "/outputs/b.png"}, family_caps).mode == "legacy")
        check("a claim above the minimum is taken too", decide(end, {**family_caps, routing.LAST_FRAME_CAPABILITY: "production_enabled"}).mode == "hybrid")
        check("a state one rung short (graph_verified) or one that is not a state is not enough",
              decide(end, {**family_caps, routing.LAST_FRAME_CAPABILITY: "graph_verified"}).mode == "legacy"
              and decide(end, {**family_caps, routing.LAST_FRAME_CAPABILITY: "verified-ish"}).mode == "legacy")
        check("an empty advertisement is not one", decide(end, {**family_caps, routing.LAST_FRAME_CAPABILITY: ""}).mode == "legacy")
        check("a last frame needs no first frame: the stage alone takes it (the first frame's stage is not advertised here)", decide(end, claimed).mode == "hybrid"
              and routing.FIRST_FRAME_CAPABILITY not in claimed)

        # what is still the worker's, picture or not
        for label, extra, word in [("a mask", {"mask_png": B64}, "mask"), ("a base image", {"base_image_url": "/outputs/x.png"}, "base image"),
                                   ("guide frames", {"guide_frames": [B64]}, "guide frames"), ("LoRAs", {"loras": [{"id": "a", "weight": 1}]}, "LoRAs"),
                                   ("a cfg of 3.5", {"cfg": 3.5}, "cfg"), ("a webm export", {"format": "webm"}, "export format")]:
            got = decide({**end, **extra}, claimed)
            check(f"{label} beside a last frame still goes to the worker, naming it", got.mode == "legacy" and word in got.reason, got.reason)
        # M1-048: a camera move is the worker's no more on this cell: the route takes it as words in the prompt (probe_camera_move.py holds that), picture or not
        moved = decide({**end, "camera_motion": "pan_left"}, claimed)
        check("a camera move beside a last frame stays on the engine, and the decision says the route holds both the picture and the move",
              moved.mode == "hybrid" and moved.last_frame is True and moved.camera_motion is True, moved.reason)

        # the first frame's stage and the last frame's are two decisions
        check("a first and a last frame, both stages claimed, stay native", decide(start_end, both_claimed).mode == "hybrid"
              and decide(start_end, both_claimed).reason == decide({}, both_claimed).reason)
        only_last = decide(start_end, claimed)
        check("a first and a last frame with only the last frame's stage claimed: the FIRST is named (it is refused first), with its own hint and not the last's",
              only_last.mode == "legacy" and "first frame" in only_last.reason and "does not advertise ltx.first_frame" in only_last.reason
              and "ltx.last_frame" not in only_last.reason, only_last.reason)
        only_first = decide(start_end, first_claimed)
        check("a first and a last frame with only the first frame's stage claimed: the LAST is named, with its own hint and not the first's",
              only_first.mode == "legacy" and "last frame" in only_first.reason and "does not advertise ltx.last_frame" in only_first.reason
              and "ltx.first_frame" not in only_first.reason, only_first.reason)
        check("a first frame alone, with only the last frame's stage claimed, goes to the worker naming the first (the stages do not stand in for each other)",
              decide({"image_b64": B64}, claimed).mode == "legacy" and "first frame" in decide({"image_b64": B64}, claimed).reason)
        check("a last frame alone, with only the first frame's stage claimed, goes to the worker naming the last",
              decide(end, first_claimed).mode == "legacy" and "last frame" in decide(end, first_claimed).reason)

        # the strength rule: partial with a last frame is the strength the guide is held at; partial with none is a start from a clip, which the route does not define
        check("a partial denoising strength with a last frame stays native", decide({**end, "denoising_strength": 0.6}, claimed).mode == "hybrid")
        check("denoising 1.0, 0 and unset with a last frame stay native", all(decide({**end, "denoising_strength": v}, claimed).mode == "hybrid" for v in (1.0, 0.0, None)))
        check("a partial denoising strength with both pictures and both stages stays native", decide({**start_end, "denoising_strength": 0.6}, both_claimed).mode == "hybrid")
        partial_alone = decide({"denoising_strength": 0.6}, claimed)
        check("a partial denoising strength with no picture goes to the worker, naming it", partial_alone.mode == "legacy" and "denoising strength of 0.6" in partial_alone.reason, partial_alone.reason)
        cfg_last = decide({**end, "cfg": 3.5, "denoising_strength": 0.6}, claimed)
        check("with a cfg and a last frame the cfg is named first (the core checks it first)", "cfg" in cfg_last.reason and "last frame" not in cfg_last.reason, cfg_last.reason)
        # a hint on how to take a stage is that stage's alone: it never rides on a refusal about something else
        cfg_no_stage = decide({**end, "cfg": 3.5}, family_caps)
        check("a cfg beside an end picture, on a core with no stage, is named for the cfg and carries no hint about the stage",
              cfg_no_stage.mode == "legacy" and "a cfg of 3.5" in cfg_no_stage.reason and "ltx.last_frame" not in cfg_no_stage.reason, cfg_no_stage.reason)
        partial_no_stage = decide({"denoising_strength": 0.6}, carried)
        check("a partial denoise with no picture, on a core that carries the stage with no claim, carries no hint either",
              partial_no_stage.mode == "legacy" and "denoising strength of 0.6" in partial_no_stage.reason and "ZETHUS_LAST_FRAME_CORE" not in partial_no_stage.reason, partial_no_stage.reason)
        uncensored = decide(end, claimed, family="ltx25_uncensored")
        check("a family whose entry declares nothing about the stage is not given it by another family's advertisement", uncensored.mode == "legacy", uncensored.reason)

        # the other cells and families
        amd_caps = {"model.ltx25_distilled": "e2e_verified", routing.LAST_FRAME_CAPABILITY: "e2e_verified"}
        amd_entry = next(e for e in json.loads(read(ROOT / "backend/app/engine/ipc/native_routes.json"))["routes"]
                         if e["family"] == "ltx25_distilled" and e["capability_cell"] == "windows+gfx1100")
        refused = routing._refused_input(amd_entry, routing.job_inputs(end), last_frame=routing.last_frame_stage(amd_entry, amd_caps, "e2e_verified")[0])
        check("the Windows AMD entry declares nothing about the stage, so even an advertising core is not sent its last frame",
              routing.last_frame_stage(amd_entry, amd_caps, "e2e_verified") == (False, "") and refused is not None and refused[0] == "image_end", str(refused))
        amd = routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=AMD, core_capabilities=amd_caps, inputs=routing.job_inputs(end))
        check("...and its reason is the one it always gave (no hint about a stage it does not use)", "ltx.last_frame" not in amd.reason, amd.reason)
        h3 = routing.route_for("h3_fasth3_omni", "h3_fasth3_omni", hardware=NVIDIA, core_capabilities={"model.h3_fasth3_omni": "e2e_verified"},
                               inputs=routing.job_inputs({"image_b64": B64, "image_end_b64": B64}))
        check("an H3 job with both frames keeps its native route, as it did", h3.mode == "hybrid", h3.reason)

        # the two stages are declared apart (an entry that declares one is not given the other), and an entry of the staged-frames kind (H3) never holds either
        base = _entry()
        first_only = {**base, "accepts": {**base["accepts"], "first_frame": True, "last_frame": False}}
        last_only = {**base, "accepts": {**base["accepts"], "first_frame": False, "last_frame": True}}
        check("an entry that declares only the first frame is given only the first frame's stage (a core that claims both)",
              routing.first_frame_stage(first_only, both_claimed, "e2e_verified") == (True, "") and routing.last_frame_stage(first_only, both_claimed, "e2e_verified") == (False, ""))
        check("an entry that declares only the last frame is given only the last frame's stage",
              routing.last_frame_stage(last_only, both_claimed, "e2e_verified") == (True, "") and routing.first_frame_stage(last_only, both_claimed, "e2e_verified") == (False, ""))

        def through(path: str, job_like: dict, shape: dict | None = None):
            return routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=NVIDIA, core_capabilities=both_claimed, manifest_path=path, shape=shape,
                                     inputs=routing.job_inputs(job_like))
        with _one_route_manifest(first_only) as path_first, _one_route_manifest(last_only) as path_last:
            check("a route that declares only the first frame keeps a start picture and sends an end picture to the worker",
                  through(path_first, {"image_b64": B64}).mode == "hybrid" and through(path_first, {"image_end_b64": B64}).mode == "legacy"
                  and "last frame" in through(path_first, {"image_end_b64": B64}).reason)
            check("a route that declares only the last frame keeps an end picture and sends a start picture to the worker",
                  through(path_last, {"image_end_b64": B64}).mode == "hybrid" and through(path_last, {"image_b64": B64}).mode == "legacy"
                  and "first frame" in through(path_last, {"image_b64": B64}).reason)
        staged_kind = {**base, "accepts": {"kind": "h3_staged", "first_frame": True, "last_frame": True}}
        with _one_route_manifest(staged_kind) as path_staged:
            for label, job_like in (("a start picture", {"image_b64": B64}), ("an end picture", {"image_end_b64": B64}), ("both", {"image_b64": B64, "image_end_b64": B64})):
                partial = through(path_staged, {**job_like, "denoising_strength": 0.6})
                check(f"a route of the staged-frames kind never reads a partial denoise as the strength a held picture is at, whatever stages its entry declares ({label})",
                      partial.mode == "legacy" and "denoising strength of 0.6" in partial.reason, partial.reason)
        shape_121 = {"width": 832, "height": 512, "frames": 121}
        at_cap = {**base, "accepts": {"kind": "h3_staged"}, "max_stage2_tokens": routing.stage2_tokens(832, 512, 121)}
        with _one_route_manifest(at_cap) as path_cap:
            check("an entry that does not take the stage is not charged for a guide the core never appends: an end picture on it reads the clip's own tokens against the ceiling",
                  through(path_cap, {"image_end_b64": B64}, shape_121).mode == "hybrid" and through(path_cap, {}, shape_121).mode == "hybrid",
                  through(path_cap, {"image_end_b64": B64}, shape_121).reason)

    # the owner's word
    with ff._Env(None), _LastEnv("1"):
        check("ZETHUS_LAST_FRAME_CORE=1 takes the stage whatever the core claims (so long as it advertised it)", decide(end, carried).mode == "hybrid" and decide(end, claimed).mode == "hybrid")
        check("...but not from a core that did not advertise it: the core would refuse the picture by name", decide(end, family_caps).mode == "legacy")
        check("...and not for what the core still refuses", decide({**end, "mask_png": B64}, carried).mode == "legacy")
        check("...and it says nothing about the first frame: the first frame's stage still decides alone", decide({"image_b64": B64}, claimed).mode == "legacy")
    for word in ("0", "false", "No", " OFF "):
        with ff._Env(None), _LastEnv(word):
            off = decide(end, claimed)
            check(f"ZETHUS_LAST_FRAME_CORE={word!r} keeps last frames on the worker even for a core that claims the stage",
                  off.mode == "legacy" and "ZETHUS_LAST_FRAME_CORE=0" in off.reason, off.reason)
    for word in ("1", "true", "Yes", "ON"):
        with _LastEnv(word):
            check(f"ZETHUS_LAST_FRAME_CORE={word!r} reads as on", routing.last_frame_core_setting() == "on")
    with ff._Env(None), _LastEnv("maybe"):
        check("a word that is neither says nothing: the claim decides", routing.last_frame_core_setting() is None and decide(end, carried).mode == "legacy"
              and decide(end, claimed).mode == "hybrid")
    with ff._Env("0"), _LastEnv(None):
        check("ZETHUS_FIRST_FRAME_CORE=0 does not touch the last frame (the two words are two decisions)",
              decide(end, claimed).mode == "hybrid" and decide({"image_b64": B64}, both_claimed).mode == "legacy")
    with ff._Env(None), _LastEnv("0"):
        check("ZETHUS_LAST_FRAME_CORE=0 does not touch the first frame", decide({"image_b64": B64}, both_claimed).mode == "hybrid" and decide(end, both_claimed).mode == "legacy")
    with ff._Env("1"), _LastEnv(None):
        check("ZETHUS_FIRST_FRAME_CORE=1 does not take a last frame (it is the first frame's word)",
              decide(end, {**family_caps, routing.LAST_FRAME_CAPABILITY: "build_verified"}).mode == "legacy")

    # what the page is told: the route says it holds the last frame, only when it does (the catalogue's decision carries no inputs, so this is the family's answer)
    with ff._Env(None), _LastEnv(None):
        taken, not_taken = decide(None, claimed), decide(None, family_caps)
        check("a route that takes the stage publishes last_frame: true, in the decision and in its dict",
              taken.last_frame is True and taken.as_dict().get("last_frame") is True and decide(end, claimed).last_frame is True and decide({}, claimed).last_frame is True)
        check("a route whose core does not advertise the stage, or advertises it below the claim, publishes nothing (the dict reads as it always did)",
              not_taken.last_frame is False and "last_frame" not in not_taken.as_dict() and decide(None, carried).last_frame is False and "last_frame" not in decide(None, carried).as_dict())
        check("it is the stage's own flag: the first frame's is not published by the last frame's claim", taken.first_frame is False and "first_frame" not in taken.as_dict())
        check("a last frame that goes to the worker does not publish it", decide(end, family_caps).last_frame is False and "last_frame" not in decide(end, family_caps).as_dict())
        both = decide(None, both_claimed)
        check("a core that claims both publishes both", both.first_frame is True and both.last_frame is True and both.as_dict().get("first_frame") is True and both.as_dict().get("last_frame") is True)
    with ff._Env(None), _LastEnv("1"):
        check("the owner's opt-in publishes it once the core carries the stage, and not before", decide(None, carried).last_frame is True and decide(None, family_caps).last_frame is False)
    with ff._Env(None), _LastEnv("0"):
        check("the owner's off word publishes nothing, even for a claimed stage", decide(None, claimed).last_frame is False and "last_frame" not in decide(None, claimed).as_dict())
    with ff._Env(None), _LastEnv(None):
        amd = routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=AMD, core_capabilities=claimed)
        check("the AMD cell's decision never carries it, whatever the core advertises", amd.last_frame is False and "last_frame" not in amd.as_dict())
        legacy = routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=NVIDIA, core_capabilities=None)
        check("a decision for a core that is not connected carries nothing", legacy.last_frame is False and "last_frame" not in legacy.as_dict())


def section_tokens() -> None:
    """The guide is one more latent frame in the stream: the ceiling and the memory curve are read at the length the core will run."""
    check("a guide adds one latent frame's tokens (stage2_tokens' guides), a first frame adds none and the default is the clip's own",
          routing.stage2_tokens(832, 512, 361) == 19136 and routing.stage2_tokens(832, 512, 361, 0) == 19136 and routing.stage2_tokens(832, 512, 361, 1) == 19136 + 26 * 16
          and routing.stage2_tokens(832, 512, 361, 2) == 19136 + 2 * 26 * 16 and routing.stage2_tokens(832, 512, 121, 1) == (16 + 1) * 416)
    check("the 64-rounding of the grid is the guide's too (a 840x500 picture is served on 896x512 cells)", routing.stage2_tokens(840, 500, 9, 1) == (2 + 1) * 28 * 16)
    claimed = {"model.ltx25_distilled": "e2e_verified", routing.LAST_FRAME_CAPABILITY: "e2e_verified", routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}
    at_ceiling = {"width": 832, "height": 512, "frames": 481}
    one_short = {"width": 832, "height": 512, "frames": 473}
    end, start = {"image_end_b64": B64}, {"image_b64": B64}
    with ff._Env(None), _LastEnv(None):
        check("a clip at the route's ceiling stays native with no end picture (25,376 stage-2 tokens)", decide({}, claimed, shape=at_ceiling).mode == "hybrid")
        over = decide(end, claimed, shape=at_ceiling)
        check("...and goes to the worker with an end picture, naming both numbers and the picture (25,792 is over the ceiling of 25,376)",
              over.mode == "legacy" and "25,792 stage-2 tokens" in over.reason and "25,376" in over.reason and "a last frame" in over.reason, over.reason)
        check("a first frame adds no tokens: the same clip at the ceiling stays native", decide(start, claimed, shape=at_ceiling).mode == "hybrid")
        check("a clip one latent frame short of the ceiling takes the guide and stays native (25,376 is not over)", decide(end, claimed, shape=one_short).mode == "hybrid")
        check("a clip that is over the ceiling without a guide says so as it always did (no mention of a last frame)",
              "last frame" not in decide({}, claimed, shape={**at_ceiling, "frames": 489}).reason and decide({}, claimed, shape={**at_ceiling, "frames": 489}).mode == "legacy")
        # the memory curve is read at the stream the core runs: a made-up manifest, so the curve's points are the test's own
        manifest = {"minimum_qualification": "e2e_verified", "routes": [dict(_entry(), max_stage2_tokens=None,
                                                                               memory_model={"tokens": "stage2_tokens", "core_peak_mb": [[0, 0.0], [10000, 10000.0]]})]}
        manifest["routes"][0].pop("max_stage2_tokens")
        path = Path(tempfile.mkdtemp(prefix="last_frame_manifest_")) / "routes.json"
        try:
            path.write_text(json.dumps(manifest), encoding="utf-8")
            hardware = {**NVIDIA, "vram_cap_mb": 6500}

            def with_curve(inputs, frames):
                return routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=hardware, core_capabilities=claimed, manifest_path=str(path),
                                         shape={"width": 832, "height": 512, "frames": frames}, inputs=routing.job_inputs(inputs))
            check("a clip whose curve reading is under the card's cap stays native (113 frames: 6,240 tokens, 6,240 MB, cap 6,500)", with_curve({}, 113).mode == "hybrid")
            guided = with_curve(end, 113)
            check("...and with an end picture the curve is read at the stream the core runs (6,656 tokens, 6,656 MB, over the cap) and the reason names it",
                  guided.mode == "legacy" and "6,656 tokens" in guided.reason and "a last frame" in guided.reason and "6,500" in guided.reason, guided.reason)
            check("a first frame is read at the clip's own length", with_curve(start, 113).mode == "hybrid")
        finally:
            import shutil
            shutil.rmtree(path.parent, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ C. who gets the stage
def section_wanted() -> None:
    caps = {"model.ltx25_distilled": "e2e_verified", routing.LAST_FRAME_CAPABILITY: "build_verified"}
    job = {"model_id": LTX_ID, "image_end_b64": B64}
    check("an LTX family's job with an end picture, on a core that advertised the stage", bridge.last_frame_wanted(job, "ltx25_distilled", caps)
          and bridge.last_frame_wanted(job, "ltx25_uncensored", caps))
    check("...whatever state the core claims (the route decided that)", bridge.last_frame_wanted(job, "ltx25_distilled", {**caps, routing.LAST_FRAME_CAPABILITY: "e2e_verified"}))
    check("the stored picture counts", bridge.last_frame_wanted({"image_end_path": "/outputs/b.png"}, "ltx25_distilled", caps))
    check("no end picture, no stage (a start picture is the first frame's)", not bridge.last_frame_wanted({"model_id": "ltx25_distilled"}, "ltx25_distilled", caps)
          and not bridge.last_frame_wanted({"model_id": LTX_ID, "image_b64": B64}, "ltx25_distilled", caps))
    check("a core that did not advertise the stage is not sent a staged latent it would refuse",
          not bridge.last_frame_wanted(job, "ltx25_distilled", {"model.ltx25_distilled": "e2e_verified"})
          and not bridge.last_frame_wanted(job, "ltx25_distilled", {routing.LAST_FRAME_CAPABILITY: ""})
          and not bridge.last_frame_wanted(job, "ltx25_distilled", {routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}))
    check("a family that is not LTX is not given it (an H3 job's end picture is its own staged keyframe)",
          not bridge.last_frame_wanted(job, "h3_fl2va", caps) and not bridge.last_frame_wanted(job, "wan22", caps))
    check("the first frame's question is its own: an end picture alone is no first frame, and a start picture alone is no last frame",
          not bridge.first_frame_wanted(job, "ltx25_distilled", {**caps, routing.FIRST_FRAME_CAPABILITY: "e2e_verified"})
          and not bridge.last_frame_wanted({"model_id": LTX_ID, "image_b64": B64}, "ltx25_distilled", {**caps, routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}))
    import app.engine.ipc as ipc_package
    real = ipc_package.connected_core_capabilities
    try:
        ipc_package.connected_core_capabilities = lambda *a, **k: dict(caps)
        check("no capabilities given: the connected core is asked", bridge.last_frame_wanted(job, "ltx25_distilled"))
        ipc_package.connected_core_capabilities = lambda *a, **k: None
        check("no core to ask: no stage", not bridge.last_frame_wanted(job, "ltx25_distilled"))
    finally:
        ipc_package.connected_core_capabilities = real
    check("the end picture's bytes are read where the request carries them: its base64 (plain or a data: URL) or its stored path, as the start picture's are",
          bridge._end_picture_bytes({"image_end_b64": "data:image/png;base64," + base64.b64encode(b"abc").decode()}) == b"abc"
          and bridge._end_picture_bytes({"image_end_b64": base64.b64encode(b"abc").decode()}) == b"abc" and bridge._end_picture_bytes({}) is None
          and bridge._end_picture_bytes({"image_b64": base64.b64encode(b"start").decode()}) is None
          and bridge._start_picture_bytes({"image_end_b64": base64.b64encode(b"end").decode()}) is None)


# ------------------------------------------------------------------------------------------------ D. the pre-stage
def section_prestage() -> None:
    from app.engine.ipc import staging

    root = Path(tempfile.mkdtemp(prefix="last_frame_probe_"))
    try:
        calls: list = []
        encode = fake_encode_factory(calls)
        events: list = []
        picture = b"\x89PNG-last-picture" * 40
        job = {"model_id": LTX_ID, "job_id": "job-lf-1", "resolution": "832x512", "image_end_b64": base64.b64encode(picture).decode()}
        out = bridge.last_frame_prestage(job, emit=events.append, encode=encode, staging_root=root)
        path = Path(out["last_frame_latent_path"])
        check("the pre-stage stages last_frame_latent.safetensors under the job's own directory", path.name == bridge.LAST_FRAME_LATENT_FILE == "last_frame_latent.safetensors"
              and path.is_file() and path.parent == staging.stage_dir(root, "job-lf-1"), str(path))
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
        facts = out["last_frame"]
        check("the receipt's facts name the picture, both stage sizes, the shapes, the file's digest and the encoder file",
              facts["picture_sha256"] == hashlib.sha256(picture).hexdigest() and facts["picture_bytes"] == len(picture) and facts["served_size"] == [832, 512]
              and facts["stage_sizes"] == {"stage_1": [416, 256], "stage_2": [832, 512]} and facts["shapes"]["stage_2"] == [1, 4, 1, 16, 26]
              and facts["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() and facts["video_vae"].endswith(".safetensors") and facts["cache"]["hit"] is False, str(facts)[:300])
        phases = out["last_frame_breakdown"]["phases_ms"]
        check("its own clock names the encode and the write (and the encoder's load share), with names neither the text stage's nor the first frame's clock uses",
              set(phases) == {"last_frame_encode_ms", "last_frame_write_ms"} and out["last_frame_breakdown"]["subshares_ms"].get("last_frame_encoder_load_ms") == 1234.5
              and out["last_frame_breakdown"]["schema"] == "zethus.prestage_breakdown/1", str(out["last_frame_breakdown"]))
        check("it tells the job's events what it is doing, and says last frame", any(e.get("event") == "model_load" and "last frame" in str(e.get("phase")) for e in events), str(events)[:200])
        check("the receipt's keys are the last frame's alone", set(out) == {"last_frame_latent_path", "last_frame", "last_frame_breakdown"}, str(sorted(out)))
        check("the picture's source bytes are not kept in the job's directory (they are the request's)", not (path.parent / "last_frame_source.bin").exists())

        # the same picture at the same size: the cache, and no encoder
        job2 = {**job, "job_id": "job-lf-2"}
        hit = bridge.last_frame_prestage(job2, emit=None, encode=encode, staging_root=root)
        check("the same picture at the same size is the cache's: the encoder is not asked again", len(calls) == 1 and hit["last_frame"]["cache"]["hit"] is True, str(hit["last_frame"]["cache"]))
        check("...and the file it stages is the same bytes", Path(hit["last_frame_latent_path"]).read_bytes() == path.read_bytes()
              and Path(hit["last_frame_latent_path"]).parent == staging.stage_dir(root, "job-lf-2") and hit["last_frame"]["sha256"] == facts["sha256"])
        check("a cache hit has no phase at all (nothing was encoded or written)", hit["last_frame_breakdown"]["phases_ms"] == {})
        other_size = bridge.last_frame_prestage({**job, "job_id": "job-lf-3", "resolution": "640x384"}, emit=None, encode=encode, staging_root=root)
        other_picture = bridge.last_frame_prestage({**job, "job_id": "job-lf-4", "image_end_b64": base64.b64encode(picture + b"!").decode()}, emit=None, encode=encode, staging_root=root)
        check("another size, or another picture, is encoded afresh", len(calls) == 3 and other_size["last_frame"]["cache"]["hit"] is False
              and other_picture["last_frame"]["cache"]["hit"] is False and other_size["last_frame"]["sha256"] != facts["sha256"])

        # the picture as a first frame is another entry: the role is in the key
        as_first = bridge.first_frame_prestage({**job, "job_id": "job-lf-5", "image_b64": job["image_end_b64"]}, emit=None, encode=encode, staging_root=root)
        check("the same picture as a FIRST frame is not the last frame's cache entry (the recipes differ: lanczos, none), so the encoder is asked again",
              len(calls) == 4 and as_first["first_frame"]["cache"]["hit"] is False and as_first["first_frame"]["cache"]["key"] != facts["cache"]["key"], str(as_first["first_frame"]["cache"]))
        again_last = bridge.last_frame_prestage({**job, "job_id": "job-lf-6"}, emit=None, encode=encode, staging_root=root)
        again_first = bridge.first_frame_prestage({**job, "job_id": "job-lf-7", "image_b64": job["image_end_b64"]}, emit=None, encode=encode, staging_root=root)
        check("...and each role then hits its own entry (nothing is evicted by the other)", len(calls) == 4 and again_last["last_frame"]["cache"]["hit"] is True
              and again_first["first_frame"]["cache"]["hit"] is True)
        keys = {bridge._last_frame_cache_key("ltx25_distilled", "a" * 64, 832, 512, "v.safetensors"),
                bridge._last_frame_cache_key("ltx25_uncensored", "a" * 64, 832, 512, "v.safetensors"),
                bridge._last_frame_cache_key("ltx25_distilled", "b" * 64, 832, 512, "v.safetensors"),
                bridge._last_frame_cache_key("ltx25_distilled", "a" * 64, 512, 832, "v.safetensors"),
                bridge._last_frame_cache_key("ltx25_distilled", "a" * 64, 832, 512, "w.safetensors"),
                bridge._first_frame_cache_key("ltx25_distilled", "a" * 64, 832, 512, "v.safetensors")}
        check("the cache key depends on the role, the family, the picture, the size (and which way round) and the encoder's file", len(keys) == 6)
        saved_versions = (bridge.FIRST_FRAME_CACHE_VERSION, bridge.LAST_FRAME_CACHE_VERSION)
        args = ("ltx25_distilled", "a" * 64, 832, 512, "v.safetensors")
        before = (bridge._first_frame_cache_key(*args), bridge._last_frame_cache_key(*args))
        try:
            bridge.LAST_FRAME_CACHE_VERSION = saved_versions[1] + 1
            last_bumped = (bridge._first_frame_cache_key(*args), bridge._last_frame_cache_key(*args))
            bridge.LAST_FRAME_CACHE_VERSION = saved_versions[1]
            bridge.FIRST_FRAME_CACHE_VERSION = saved_versions[0] + 1
            first_bumped = (bridge._first_frame_cache_key(*args), bridge._last_frame_cache_key(*args))
        finally:
            bridge.FIRST_FRAME_CACHE_VERSION, bridge.LAST_FRAME_CACHE_VERSION = saved_versions
        check("each role's recipe has a version of its own: bumping the last frame's changes its keys and not the first frame's, and the other way round",
              last_bumped[0] == before[0] and last_bumped[1] != before[1] and first_bumped[1] == before[1] and first_bumped[0] != before[0])
        check("it is not the text cache's key for anything (the kinds of entry share a directory and an eviction budget)",
              bridge._last_frame_cache_key("ltx25_distilled", "a" * 64, 832, 512, "v") != bridge._text_cache_key("ltx25_distilled", "a" * 64, "", ""))
        check("the first frame's key is what it was (the recipe's version and layout are the first frame's own)",
              bridge._first_frame_cache_key("ltx25_distilled", "a" * 64, 832, 512, "v") == bridge._picture_cache_key("first_frame", bridge.FIRST_FRAME_CACHE_VERSION,
                                                                                                                    "ltx25_distilled", "a" * 64, 832, 512, "v"))

        os.environ["ZETHUS_TEXT_CACHE"] = "off"
        try:
            n = len(calls)
            off = bridge.last_frame_prestage({**job, "job_id": "job-lf-8"}, emit=None, encode=encode, staging_root=root)
            check("the cache's own switch turns it off (the staged-text cache's)", len(calls) == n + 1 and off["last_frame"]["cache"]["hit"] is False)
        finally:
            os.environ.pop("ZETHUS_TEXT_CACHE", None)

        def refused_with(job_like: dict) -> str:
            try:
                bridge.last_frame_prestage(job_like, emit=None, encode=encode, staging_root=root)
            except bridge.HybridStagingRefused as exc:
                return str(exc)
            return ""
        check("a benchmark/strict run is refused by name, and the stage is the last frame's", "benchmark/strict" in refused_with({**job, "benchmark": True})
              and "last-frame stage" in refused_with({**job, "benchmark": True}))
        check("a job with no size is refused by name", "the last-frame stage needs the job's size" in refused_with({k: v for k, v in job.items() if k != "resolution"}))
        check("a size that is not WxH is refused by name", "needs the job's size" in refused_with({**job, "resolution": "big"}))
        no_end = {k: v for k, v in job.items() if k != "image_end_b64"}
        check("a job with no end picture is refused by name", "the job names a last frame that could not be read" in refused_with(no_end))
        check("...and a start picture is not an end picture", "could not be read" in refused_with({**no_end, "image_b64": job["image_end_b64"]}))
        check("a stored picture that is not there is refused by name, with the OS's reason", "the job's last frame could not be read" in refused_with({**no_end, "image_end_path": str(root / "no_such.png")})
              and "No such file" in refused_with({**no_end, "image_end_path": str(root / "no_such.png")}))
        check("a picture that is not base64 is refused by name", "could not be read" in refused_with({**job, "image_end_b64": "not base64 at all !!"}))
        check("a model that is not an LTX 2.5 checkpoint is refused by name, not with a KeyError", "has no video encoder" in refused_with({**job, "model_id": "no-such-model"})
              and "stages the last frame of the LTX 2.5 families' clips" in refused_with({**job, "model_id": "wan22-14b"}))

        # a child that fails is the job's error, by its own sentence
        def failing(request, work, note):
            raise bridge.HybridStagingRefused("the last-frame encode child exited 3: RuntimeError: out of memory")
        message = ""
        try:
            bridge.last_frame_prestage({**job, "job_id": "job-lf-9", "image_end_b64": base64.b64encode(b"another" * 9).decode()}, emit=None, encode=failing, staging_root=root)
        except bridge.HybridStagingRefused as exc:
            message = str(exc)
        check("a failed encode ends the job with the child's own sentence", "last-frame encode child exited 3" in message, message)

        # the clock folded into the text stage's, then the first frame's
        text = {"prestage_breakdown": {"schema": "zethus.prestage_breakdown/1", "total_ms": 9000.0, "phases_ms": {"encode_ms": 8000.0, "flush_ms": 500.0},
                                        "subshares_ms": {"encoder_load_ms": 6000.0}}, "staging": {"family": "ltx25_distilled"}}
        merged = bridge._with_last_frame_stage(text, out)
        total = merged["prestage_breakdown"]["total_ms"]
        check("the last-frame stage's clock is folded into the pre-stage's, so total_ms is every wall second before the handoff",
              abs(total - (9000.0 + out["last_frame_breakdown"]["total_ms"])) < 0.2 and merged["prestage_breakdown"]["phases_ms"]["encode_ms"] == 8000.0
              and "last_frame_encode_ms" in merged["prestage_breakdown"]["phases_ms"] and merged["prestage_breakdown"]["subshares_ms"]["encoder_load_ms"] == 6000.0
              and merged["prestage_breakdown"]["subshares_ms"]["last_frame_encoder_load_ms"] == 1234.5 and merged["last_frame"] == facts, str(merged["prestage_breakdown"]))
        check("...and the text stage's own dict is not changed by it", text["prestage_breakdown"]["total_ms"] == 9000.0 and "last_frame" not in text)
        first_out = bridge.first_frame_prestage({**job, "job_id": "job-lf-10", "image_b64": base64.b64encode(b"a start picture" * 9).decode()}, emit=None, encode=encode, staging_root=root)
        both = bridge._with_last_frame_stage(bridge._with_first_frame_stage(text, first_out), out)
        check("a job with a text stage, a first frame and a last frame has one pre-stage clock that carries all three, and both pictures' facts",
              abs(both["prestage_breakdown"]["total_ms"] - (9000.0 + first_out["first_frame_breakdown"]["total_ms"] + out["last_frame_breakdown"]["total_ms"])) < 0.3
              and {"encode_ms", "first_frame_encode_ms", "last_frame_encode_ms"} <= set(both["prestage_breakdown"]["phases_ms"])
              and {"first_frame_encoder_load_ms", "last_frame_encoder_load_ms"} <= set(both["prestage_breakdown"]["subshares_ms"])
              and both["first_frame"] == first_out["first_frame"] and both["last_frame"] == facts, str(both["prestage_breakdown"]))
        bare = bridge._with_last_frame_stage({}, out)
        check("a route with no text stage has the last-frame clock as its pre-stage's", bare["prestage_breakdown"] == out["last_frame_breakdown"] and bare["last_frame"] == facts)
    finally:
        import shutil
        shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ D2. the child's launch
def section_via_child() -> None:
    seen: list = []
    result = {"stage_1": np.zeros((1, 4, 1, 2, 3), dtype=np.float32), "stage_2": np.zeros((1, 4, 1, 4, 6), dtype=np.float32), "encoder_load_ms": 5.0,
              "spill": {"peak_shared_process_mb": 480.0, "peak_judged_mb": 0.0, "peak_single_judged_mb": 0.0, "peak_dedicated_mb": 3000.0, "samples": 4,
                        "source": "last-frame encode child", "what": "last-frame encode"}}
    real_run = encode_child.run_child
    work_root = Path(tempfile.mkdtemp(prefix="last_frame_via_child_"))
    notes: list = []
    try:
        def fake_run(request, **kwargs):
            seen.append((request, kwargs))
            return dict(result)
        encode_child.run_child = fake_run
        encode_child._CHILD_SPILL.clear()
        request = {"family": "ltx25_distilled", "width": 832, "height": 512, "picture_file": "/stage/job/last_frame_source.bin"}
        out = bridge._encode_last_frame_via_child(request, work_root / "child", notes.append, job_id="job-lvia-1")
        sent, kwargs = seen[0]
        check("the child is launched as a last-frame encode (kind), with the request the encode takes and the profile the owner chose",
              sent["kind"] == "last_frame" and sent["family"] == "ltx25_distilled" and (sent["width"], sent["height"]) == (832, 512)
              and sent["picture_file"] == request["picture_file"] and "memory_profile" in sent, str(sent))
        check("...named as one for its sentences, with its own files under the work directory this job owns",
              kwargs.get("what") == encode_child.LAST_FRAME_WHAT and Path(kwargs["request_path"]).parent == work_root / "child"
              and Path(kwargs["result_path"]).parent == work_root / "child" and Path(kwargs["log_path"]).parent == work_root / "child" and (work_root / "child").is_dir(), str(kwargs))
        check("the arrays and the facts come back as the child made them", out["encoder_load_ms"] == 5.0 and out["stage_2"].shape == (1, 4, 1, 4, 6))
        check("the child's spill is the job's, for the guard's next vram event", encode_child.pop_child_spill("job-lvia-1") == result["spill"])
        check("...and the job's events say what the child's samples were, for the last frame", any("last frame: encode in a child, peak shared 480.0 MB over 4 samples" in n for n in notes), str(notes))
        notes.clear()
        bridge._encode_first_frame_via_child(request, work_root / "childf", notes.append, job_id="job-lvia-f")
        check("the first frame's launch is still a first-frame encode, with its own kind, words and notes",
              seen[-1][0]["kind"] == "first_frame" and seen[-1][1].get("what") == encode_child.FIRST_FRAME_WHAT and any(n.startswith("first frame: encode in a child") for n in notes), str(notes))
        encode_child.pop_child_spill("job-lvia-f")
        notes.clear()
        encode_child._CHILD_SPILL.clear()

        # the pre-stages launch the child themselves when no encode is injected: each as its own kind, in its own words
        from app.engine.ipc import staging
        stage_root = work_root / "stage"
        picture_job = {"model_id": LTX_ID, "resolution": "832x512", "image_b64": B64, "image_end_b64": B64}
        for name, prestage in (("last_frame", bridge.last_frame_prestage), ("first_frame", bridge.first_frame_prestage)):
            seen.clear()
            staged = prestage({**picture_job, "job_id": f"job-lvia-{name}"}, emit=None, staging_root=stage_root)
            sent, kwargs = seen[0]
            file = Path(staged[f"{name}_latent_path"])
            check(f"the {name.replace('_', ' ')} pre-stage with no injected encode launches the child of its own kind, in its own words, and stages what the child returned",
                  len(seen) == 1 and sent["kind"] == name and kwargs.get("what") == (encode_child.LAST_FRAME_WHAT if name == "last_frame" else encode_child.FIRST_FRAME_WHAT)
                  and file.name == f"{name}_latent.safetensors" and file.parent == staging.stage_dir(stage_root, f"job-lvia-{name}")
                  and staging.read_safetensors(file)["stage_2"].shape == (1, 4, 1, 4, 6), f"{sent.get('kind')} {kwargs.get('what')} {file}")
            encode_child.pop_child_spill(f"job-lvia-{name}")
        notes.clear()
        encode_child._CHILD_SPILL.clear()
        result["spill"] = {"samples": 0}
        bridge._encode_last_frame_via_child(request, work_root / "child2", notes.append, job_id="job-lvia-2")
        check("a child that sampled nothing says so loudly (the guard cannot see that encode)", any(n.startswith("last frame: the encode child reported NO spill samples") for n in notes), str(notes))
        encode_child._CHILD_SPILL.clear()
        bridge._encode_last_frame_via_child(request, work_root / "child3", None, job_id=None)
        check("a launch with no job id records nothing, and a launch with no note callback is fine", encode_child._CHILD_SPILL == {})

        def failing(request, **kwargs):
            raise encode_child.EncodeChildFailed("the last-frame encode breached the shared GPU memory bar: judged spill 77.0 MB",
                                                 spill={"peak_judged_mb": 77.0, "samples": 2, "breach": True, "source": "last-frame encode child (breach)"})
        encode_child.run_child = failing
        said = ""
        try:
            bridge._encode_last_frame_via_child(request, work_root / "child4", None, job_id="job-lvia-3")
        except bridge.HybridStagingRefused as exc:
            said = str(exc)
        kept = encode_child.pop_child_spill("job-lvia-3")
        check("a child that ends on a breach ends the job with its own sentence, and the breach's figures are the job's",
              "last-frame encode breached the shared GPU memory bar" in said and kept is not None and kept.get("breach") is True and kept["peak_judged_mb"] == 77.0, f"{said!r} {kept}")

        def failing_plain(request, **kwargs):
            raise encode_child.EncodeChildFailed("the last-frame encode child exited 1: RuntimeError: boom")
        encode_child.run_child = failing_plain
        try:
            bridge._encode_last_frame_via_child(request, work_root / "child5", None, job_id="job-lvia-4")
        except bridge.HybridStagingRefused:
            pass
        check("a child that fails without a spill block records none", encode_child.pop_child_spill("job-lvia-4") is None)
    finally:
        encode_child.run_child = real_run
        encode_child._CHILD_SPILL.clear()
        import shutil
        shutil.rmtree(work_root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ E. the spec
def section_spec() -> None:
    spec = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "ltx25_distilled", "prompt": "p", "image_end_b64": B64, "resolution": "832x512",
                                                                "end_frame_latent_path": "/stage/job/last_frame_latent.safetensors", "denoising_strength": 0.8})
    check("the spec carries the end picture and the path of its staged latents (the field the H3 route's end frame uses), and the strength the guide is held at",
          spec["end_frame_latent"] == {"path": "/stage/job/last_frame_latent.safetensors"} and "image_end" in spec and spec["denoising_strength"] == 0.8
          and "first_frame_latent" not in spec and "image_start" not in spec, str(sorted(spec)))
    both = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "ltx25_distilled", "prompt": "p", "image_b64": B64, "image_end_b64": B64,
                                                                "first_frame_latent_path": "/stage/job/first_frame_latent.safetensors",
                                                                "end_frame_latent_path": "/stage/job/last_frame_latent.safetensors"})
    check("a spec with both carries each picture beside its own latents", both["first_frame_latent"]["path"].endswith("first_frame_latent.safetensors")
          and both["end_frame_latent"]["path"].endswith("last_frame_latent.safetensors") and "image_start" in both and "image_end" in both)
    plain = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "ltx25_distilled", "prompt": "p"})
    check("a text-to-video spec carries neither", "end_frame_latent" not in plain and "image_end" not in plain)


# ------------------------------------------------------------------------------------------------ F. the encode child
def section_child() -> None:
    log = Path(tempfile.mkdtemp(prefix="last_frame_child_")) / "child.log"
    try:
        log.write_text("Traceback (most recent call last):\nRuntimeError: CUDA out of memory\n", encoding="utf-8")
        check("the first-frame encode's sentence is what it was, the text encode's is byte for byte what it was, and the last-frame encode names itself",
              encode_child.child_failure_sentence(1, log) == "the cold text encode child exited 1: RuntimeError: CUDA out of memory"
              and encode_child.child_failure_sentence(1, log, encode_child.FIRST_FRAME_WHAT) == "the first-frame encode child exited 1: RuntimeError: CUDA out of memory"
              and encode_child.child_failure_sentence(1, log, encode_child.LAST_FRAME_WHAT) == "the last-frame encode child exited 1: RuntimeError: CUDA out of memory")
        log.write_text("loading\n", encoding="utf-8")
        check("the unnamed-exception form says the same", encode_child.child_failure_sentence(137, log, encode_child.LAST_FRAME_WHAT).startswith("the last-frame encode child exited 137; log:"))
    finally:
        import shutil
        shutil.rmtree(log.parent, ignore_errors=True)
    check("the words are the stage's own", encode_child.LAST_FRAME_WHAT == "last-frame encode" and encode_child.LAST_FRAME_SOURCE == "last-frame encode child"
          and encode_child.LAST_FRAME_WHAT != encode_child.FIRST_FRAME_WHAT and encode_child.LAST_FRAME_SOURCE != encode_child.FIRST_FRAME_SOURCE
          and encode_child.FIRST_FRAME_WHAT == "first-frame encode" and encode_child.DEFAULT_WHAT == "cold text encode")

    sampler = encode_child._SpillSampler(what=encode_child.LAST_FRAME_WHAT, source=encode_child.LAST_FRAME_SOURCE)
    block = sampler.spill_block()
    check("a last-frame sampler's block names its source and what it was", block["source"] == "last-frame encode child" and block["what"] == "last-frame encode", str(block))
    reading = {"raw_mb": 400.0, "dedicated_mb": 100.0, "pinned_registered_mb": 0.0, "pinned_allocator_mb": 0.0, "floor_mb": 256.0, "judged_mb": 144.0}
    breach_dir = Path(tempfile.mkdtemp(prefix="last_frame_breach_"))
    try:
        sampler = encode_child._SpillSampler(breach_path=breach_dir / "l.json", what=encode_child.LAST_FRAME_WHAT, source=encode_child.LAST_FRAME_SOURCE)
        sampler.observe(reading, 10.0)
        ended = sampler.observe(reading, 10.0)
        written = json.loads(sampler.breach_path.read_text(encoding="utf-8"))
        spill = encode_child.breach_spill(written)
        check("two successive readings over the bar end the last-frame encode, by its own sentence, and the block names its source",
              ended and written["sentence"].startswith("the last-frame encode breached the shared GPU memory bar") and spill["source"] == "last-frame encode child (breach)", written["sentence"][:90])
    finally:
        import shutil
        shutil.rmtree(breach_dir, ignore_errors=True)

    # three children of one job: one block, the guard's
    encode_child._CHILD_SPILL.clear()
    encode_child.record_child_spill("job-3", {"peak_shared_process_mb": 600.0, "peak_judged_mb": 300.0, "peak_single_judged_mb": 320.0, "peak_dedicated_mb": 9000.0, "samples": 7,
                                              "source": "text-encode child"})
    encode_child.record_child_spill("job-3", {"peak_shared_process_mb": 400.0, "peak_judged_mb": 0.0, "peak_single_judged_mb": 5.0, "peak_dedicated_mb": 1200.0, "samples": 3,
                                              "source": "first-frame encode child", "what": "first-frame encode"})
    encode_child.record_child_spill("job-3", {"peak_shared_process_mb": 450.0, "peak_judged_mb": 120.0, "peak_single_judged_mb": 130.0, "peak_dedicated_mb": 1300.0, "samples": 2,
                                              "source": "last-frame encode child", "what": "last-frame encode"})
    block = encode_child.pop_child_spill("job-3")
    check("a job's third child adds to the first two's spill and replaces nothing (a spill in any is still judged)",
          block["peak_judged_mb"] == 300.0 and block["peak_shared_process_mb"] == 600.0 and block["peak_dedicated_mb"] == 9000.0 and block["samples"] == 12
          and block["source"] == "text-encode child + first-frame encode child + last-frame encode child", str(block))
    encode_child._CHILD_SPILL.clear()
    encode_child.record_child_spill("job-4", {"peak_judged_mb": 1.0, "samples": 4, "source": "first-frame encode child"})
    encode_child.record_child_spill("job-4", {"peak_judged_mb": 88.0, "samples": 2, "breach": True, "streak": 2, "source": "last-frame encode child (breach)"})
    kept = encode_child.pop_child_spill("job-4")
    check("a breach in the last child is kept, with the highest peak", kept["breach"] is True and kept["peak_judged_mb"] == 88.0 and kept["samples"] == 6, str(kept))
    folded = encode_child.fold_into_vram({"event": "vram", "vram_shared_mb": 0.0}, {"samples": 0, "what": "last-frame encode"})
    check("a last-frame child that sampled nothing says so in its own words", "last-frame encode child sampled no spill figure" in folded["child_spill_warning"], str(folded))

    # the child's own main: the kind picks the encode, the sampler names the encode, and a kind it does not have is refused before anything loads
    class _Sampler:
        made: list = []

        def __init__(self, breach_path=None, what=None, source=None):
            self.what, self.source, self.samples = what, source, 1
            _Sampler.made.append((what, source))

        def start(self):
            pass

        def stop(self):
            pass

        def spill_block(self):
            return {"samples": 1, "source": self.source}

    real_sampler, real_first, real_last = encode_child._SpillSampler, bridge._encode_first_frame_only, bridge._encode_last_frame_only
    ran: list = []
    directory = Path(tempfile.mkdtemp(prefix="last_frame_main_"))
    try:
        encode_child._SpillSampler = _Sampler
        bridge._encode_first_frame_only = lambda request, note=None: ran.append("first") or {"stage_1": np.zeros((1, 4, 1, 2, 3), "<f4"), "stage_2": np.zeros((1, 4, 1, 4, 6), "<f4")}
        bridge._encode_last_frame_only = lambda request, note=None: ran.append("last") or {"stage_1": np.ones((1, 4, 1, 2, 3), "<f4"), "stage_2": np.ones((1, 4, 1, 4, 6), "<f4")}
        for kind, want_what in (("last_frame", "last-frame encode"), ("first_frame", "first-frame encode")):
            request = directory / f"{kind}.json"
            request.write_text(json.dumps({"kind": kind, "result_path": str(directory / kind / "result.json"), "family": "ltx25_distilled"}), encoding="utf-8")
            code = encode_child.child_main(["x", str(request)])
            written = json.loads((directory / kind / "result.json").read_text(encoding="utf-8")) if (directory / kind / "result.json").exists() else {}
            check(f"the child's main runs the {kind.replace('_', ' ')} encode for kind {kind} and names it {want_what!r} to its sampler",
                  code == 0 and ran[-1] == kind.split("_")[0] and _Sampler.made[-1][0] == want_what and written.get("spill", {}).get("source") == _Sampler.made[-1][1], f"{code} {ran} {_Sampler.made}")
        check("...and the last frame's arrays are the last frame's (not the first's)", np.load(directory / "last_frame" / next(p.name for p in (directory / "last_frame").glob("*stage_2*.npy"))).min() == 1.0)
        bad = directory / "bad.json"
        bad.write_text(json.dumps({"kind": "no_such_kind", "result_path": str(directory / "bad" / "result.json")}), encoding="utf-8")
        import contextlib
        import io
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            refused_code = encode_child.child_main(["x", str(bad)])
        check("the child refuses a kind of encode it does not have (exit 2), and its sentence names the three it has", refused_code == 2
              and "no encode of kind 'no_such_kind' (text, first_frame, last_frame)" in said.getvalue(), said.getvalue())
    finally:
        encode_child._SpillSampler, bridge._encode_first_frame_only, bridge._encode_last_frame_only = real_sampler, real_first, real_last
        import shutil
        shutil.rmtree(directory, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ P. the child encodes what the worker's own route would
def section_worker_parity() -> None:
    """The staged latents are only the right latents if the child prepares and encodes the end picture the way the worker's LTX route does. The engine's code
    cannot run here (no torch, no card), so this holds the source of both sides to each other. The real-weights parity (the child's own body against the engine's
    image_conditionings_by_adding_guiding_latent, element for element) is probe_last_frame_encode.py."""
    import inspect
    child = inspect.getsource(bridge._encode_picture_only)
    source = read(ROOT / "backend/app/engine/engine_bridge.py")
    engine = read(ROOT / "backend/engine/models/ltx2/ltx2.py")
    helpers = read(ROOT / "backend/engine/models/ltx2/ltx_pipelines/utils/helpers.py")
    distilled = read(ROOT / "backend/engine/models/ltx2/ltx_pipelines/distilled.py")
    start = source.index('if family.startswith("ltx") or family == "sulphur":')
    call = source[start:source.index("_with_raw_steps", start)]
    check("the worker's LTX call hands the engine the end picture as _conditioning_tensors makes it, and that is _image_tensor's (the start picture's helper)",
          "end, control = _conditioning_tensors(end_image, guide_frames, width, height)" in call and "image_end=end" in call
          and "end = _image_tensor(end_image, width, height, frame=False) if end_image is not None else None" in source)
    check("the child makes the same tensor with the same helper from the same decoded picture (the body is the first frame's)", "start = _image_tensor(picture, width, height, frame=False)" in child)
    check("the worker's call gives the engine the job's strength as the pictures' strength (input_video_strength = denoise_strength_val), as the core holds the guide at it",
          "input_video_strength=denoise_strength_val" in call and "denoising_strength=denoise_strength_val" in call)
    check("the engine takes the end picture as a GUIDE entry, a three-tuple at pixel frame output_frame_num - 1 with the job's strength and no resample named",
          "entry = (image_end, output_frame_num - 1 if image_end_frame_position is None else int(image_end_frame_position), input_video_strength)\n"
          "            guiding_images.append(entry)\n            guiding_images_stage2.append(entry)" in engine)
    check("the engine loads a guide of three fields with resample None, and a start picture's entry names lanczos",
          re.search(r"else:\s+image_path, frame_idx, strength = image_entry\s+resample = None\s+image = load_image_conditioning", helpers[helpers.index("def image_conditionings_by_adding_guiding_latent"):])
          is not None and '(image_start, _to_latent_index(0, latent_stride), input_video_strength, "lanczos")' in engine)
    check("the child's recipe takes the end picture with no resample and the start picture's with lanczos, and hands the loader that choice",
          'resample = None if last else "lanczos"' in child and "resample=resample)" in child)
    check("the engine conditions its guides at stage 1 at half the served size and at stage 2 at the served size, as the child encodes them (the same two sizes as the pictures)",
          distilled.count("image_conditionings_by_adding_guiding_latent(") >= 2 and "guiding_images_stage2" in distilled
          and "images=guiding_images,\n                height=stage_1_output_shape.height,\n                width=stage_1_output_shape.width," in distilled
          and "images=guiding_images_stage2,\n                height=stage_2_output_shape.height,\n                width=stage_2_output_shape.width," in distilled
          and '("stage_1", (height // 2, width // 2)), ("stage_2", (height, width))' in child)
    check("the engine encodes a guide with the same encoder call as a picture (vae_encode_video under the tiling config), as the child does",
          helpers.count("encoded_image = vae_encode_video(image, video_encoder, tiling_config)") >= 2 and "encode_video(tensor, encoder, tiling)" in child)
    check("the two roles differ in the resample and nothing else the encode reads (the wrappers pass only the role)",
          "return _encode_picture_only(request, note, last=False)" in source and "return _encode_picture_only(request, note, last=True)" in source)
    check("the child's note and error words are the role's (first frame, last frame)", 'noun = "last frame" if last else "first frame"' in child
          and "{noun.replace(' ', '-')} encode takes the served size" in child)


# ------------------------------------------------------------------------------------------------ H. the dispatch, through a mock core
def section_dispatch() -> None:
    import shutil
    import time
    from app.engine.ipc import mock_core, protocol as P

    root = Path(tempfile.mkdtemp(prefix="last_frame_dispatch_"))
    picture = b"\x89PNG-dispatch-start" * 30
    end_picture = b"\x89PNG-dispatch-end" * 30
    both_end = b"\x89PNG-dispatch-both-end" * 30          # not the one a job above has staged: the cache would answer for it
    calls = {"first_frame": [], "last_frame": [], "text": []}
    first_encode = fake_encode_factory(calls["first_frame"])
    last_encode = fake_encode_factory(calls["last_frame"])
    real_first, real_last, real_text, real_flush = bridge.first_frame_prestage, bridge.last_frame_prestage, bridge.hybrid_prestage, bridge._flush_worker_vram

    def text_encode(job, note=None):
        calls["text"].append(job.get("job_id"))
        return {"text_hidden_states": np.ones((1, 4, 8), dtype="<f4"), "negative_text_hidden_states": np.zeros((1, 4, 8), dtype="<f4"),
                "prompt": job.get("prompt"), "family": "ltx25_distilled"}

    bridge.first_frame_prestage = lambda job, *, emit, **_k: real_first(job, emit=emit, encode=first_encode, staging_root=root)
    bridge.last_frame_prestage = lambda job, *, emit, **_k: real_last(job, emit=emit, encode=last_encode, staging_root=root)
    bridge.hybrid_prestage = lambda job, *, emit, **_k: real_text(job, emit=emit, encode=text_encode, flush=lambda note=None: {"policy": "injected"}, staging_root=root)
    base = {"model_id": LTX_ID, "prompt": "a lighthouse in fog", "resolution": "640x384", "steps": 2}
    end_job = {**base, "image_end_b64": base64.b64encode(end_picture).decode()}
    both_job = {**end_job, "image_b64": base64.b64encode(picture).decode(), "image_end_b64": base64.b64encode(both_end).decode()}
    ended: list[str] = []                                       # the reason of each dispatch that ended at the route

    def run(core_caps: dict, job: dict, first_word: str | None, last_word: str | None):
        """One job through dispatch_generate against a live mock core that advertises ``core_caps``: (result, route, events, specs)."""
        mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities=core_caps, steps=2, step_seconds=0.03)
        mock.start()
        time.sleep(0.2)
        routing.connected_core_capabilities(refresh=True)           # this core is up now: the dispatch's cached read must be of IT
        try:
            with ff._Env(first_word), _LastEnv(last_word):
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
        fam = "model.ltx25_distilled"
        carried = {fam: "e2e_verified", routing.LAST_FRAME_CAPABILITY: "build_verified"}
        claimed = {fam: "e2e_verified", routing.LAST_FRAME_CAPABILITY: "e2e_verified"}
        both_claimed = {**claimed, routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}
        routing.connected_core_capabilities(refresh=True)

        # a core that carries the stage with no claim: the job ends at the dispatch, with the way to take it
        before = len(calls["last_frame"])
        result, route, events, specs = run({**carried, "job": "a"}, {**end_job, "job_id": "lf_d1"}, None, None)
        check("build_verified, no word: the job ends at the dispatch by the route's reason, and the reason names how to take the stage",
              result is None and ended[-1:] == [route["reason"]] and route["mode"] == "legacy" and "ZETHUS_LAST_FRAME_CORE=1" in route["reason"] and not specs and len(calls["last_frame"]) == before, route["reason"][:200])

        # the owner's word
        result, route, events, specs = run(carried, {**end_job, "job_id": "lf_d2"}, None, "1")
        spec = specs[0] if specs else {}
        check("ZETHUS_LAST_FRAME_CORE=1: the route is the hybrid one on the NVIDIA cell, and it says it holds the last frame",
              route["mode"] == "hybrid" and route["cell"] == "linux+sm120+single" and route.get("last_frame") is True and "first_frame" not in route, str(route)[:260])
        check("...the core is handed the picture and the path of its staged latents (the file the pre-stage wrote under this job), and no first frame",
              len(specs) == 1 and spec.get("end_frame_latent", {}).get("path", "").endswith(f"lf_d2/{bridge.LAST_FRAME_LATENT_FILE}")
              and spec.get("image_end", {}).get("inline_bytes") == end_picture and "text_hidden_states" in spec and "image_start" not in spec and "first_frame_latent" not in spec, str(sorted(spec)))
        check("...and still the text pre-stage's states: the last frame is staged beside the text, not instead of it", calls["text"][-1:] == ["lf_d2"])
        check("the encoder was asked once, for this job's end picture at the served size, and the first frame's was not asked",
              len(calls["last_frame"]) == before + 1 and calls["last_frame"][-1]["family"] == "ltx25_distilled"
              and (calls["last_frame"][-1]["width"], calls["last_frame"][-1]["height"]) == (640, 384) and not calls["first_frame"])
        stage = (result or {}).get("last_frame_stage") or {}
        check("the result carries what the stage did: the picture's digest, the shapes, the cache entry and the clock (under last_frame_stage, with no first_frame_stage)",
              stage.get("picture_sha256") == hashlib.sha256(end_picture).hexdigest() and stage.get("shapes", {}).get("stage_2") == [1, 4, 1, 12, 20]
              and stage.get("cache", {}).get("hit") is False and "last_frame_encode_ms" in (stage.get("breakdown") or {}).get("phases_ms", {})
              and "first_frame_stage" not in (result or {}), json.dumps(stage, default=str)[:300])

        # the same picture again: the cache, and still the stage
        again, _route, _events, again_specs = run(carried, {**end_job, "job_id": "lf_d3", "seed": 7}, None, "1")
        check("the same picture at the same size from the cache: no second encode, the core still handed its own file",
              len(calls["last_frame"]) == before + 1 and (again or {}).get("last_frame_stage", {}).get("cache", {}).get("hit") is True
              and again_specs and again_specs[0].get("end_frame_latent", {}).get("path", "").endswith(f"lf_d3/{bridge.LAST_FRAME_LATENT_FILE}"))

        # a partial strength is the strength the guide is held at: it rides the spec
        _r, _rt, _e, strength_specs = run(carried, {**end_job, "job_id": "lf_d4", "denoising_strength": 0.6}, None, "1")
        check("a partial denoising strength with an end picture goes to the core as the strength the guide is held at", strength_specs and strength_specs[0].get("denoising_strength") == 0.6
              and strength_specs[0].get("end_frame_latent"), str(sorted(strength_specs[0])) if strength_specs else "no spec")

        # a text-to-video job: nothing about the stage
        n = len(calls["last_frame"])
        _r, route_t, _e, text_specs = run(carried, {**base, "job_id": "lf_d5"}, None, "1")
        check("a text-to-video job through the same core stages no picture and sends none", route_t["mode"] == "hybrid" and len(calls["last_frame"]) == n and text_specs
              and "end_frame_latent" not in text_specs[0] and "image_end" not in text_specs[0], str(sorted(text_specs[0])) if text_specs else "no spec")

        # a claim at the minimum is the default
        _r, route_c, _e, claimed_specs = run(claimed, {**end_job, "job_id": "lf_d6"}, None, None)
        check("a core that claims the stage at the minimum is sent the picture with no word from the owner", route_c["mode"] == "hybrid" and claimed_specs
              and claimed_specs[0].get("end_frame_latent"), route_c["reason"][:160])

        # the first frame and the last frame together: two children, two staged files, one spec
        nf, nl = len(calls["first_frame"]), len(calls["last_frame"])
        result_b, route_b, events_b, both_specs = run(both_claimed, {**both_job, "job_id": "lf_d7"}, None, None)
        spec_b = both_specs[0] if both_specs else {}
        check("a first and a last frame, both stages claimed: one route that holds both, the core is handed both pictures and each one's staged latents",
              route_b["mode"] == "hybrid" and route_b.get("first_frame") is True and route_b.get("last_frame") is True and len(both_specs) == 1
              and spec_b.get("first_frame_latent", {}).get("path", "").endswith(f"lf_d7/{bridge.FIRST_FRAME_LATENT_FILE}")
              and spec_b.get("end_frame_latent", {}).get("path", "").endswith(f"lf_d7/{bridge.LAST_FRAME_LATENT_FILE}")
              and spec_b.get("image_start", {}).get("inline_bytes") == picture and spec_b.get("image_end", {}).get("inline_bytes") == both_end, str(sorted(spec_b)))
        check("...each encoder was asked once, for its own picture", len(calls["first_frame"]) == nf + 1 and len(calls["last_frame"]) == nl + 1
              and hashlib.sha256(picture).hexdigest() != hashlib.sha256(both_end).hexdigest())
        phases = ((result_b or {}).get("prestage_breakdown") or {}).get("phases_ms", {})
        check("the job's one pre-stage breakdown carries the text stage's, the first frame's and the last frame's phases, and the result carries both stages' facts",
              {"first_frame_encode_ms", "last_frame_encode_ms"} <= set(phases) and (result_b or {}).get("first_frame_stage") and (result_b or {}).get("last_frame_stage")
              and (result_b or {})["first_frame_stage"]["picture_sha256"] == hashlib.sha256(picture).hexdigest()
              and (result_b or {})["last_frame_stage"]["picture_sha256"] == hashlib.sha256(both_end).hexdigest(), str(phases))

        # one stage claimed: the job is the worker's and nothing is staged for either picture
        n1, n2 = len(calls["first_frame"]), len(calls["last_frame"])
        result_o, route_o, _e, only_specs = run(claimed, {**both_job, "job_id": "lf_d8"}, None, None)
        check("a first and a last frame with only the last frame's stage claimed end the job at the dispatch, naming the first, and nothing is staged for either",
              result_o is None and route_o["mode"] == "legacy" and "first frame" in route_o["reason"] and not only_specs
              and len(calls["first_frame"]) == n1 and len(calls["last_frame"]) == n2, route_o["reason"][:200])

        # the owner turned it off
        result_f, route_f, _e, off_specs = run(claimed, {**end_job, "job_id": "lf_d9"}, None, "0")
        check("ZETHUS_LAST_FRAME_CORE=0: the job ends at the dispatch even for a claimed stage", result_f is None and route_f["mode"] == "legacy" and not off_specs
              and "ZETHUS_LAST_FRAME_CORE=0" in route_f["reason"], route_f["reason"][:200])
        result_g, route_g, _e, first_only = run(both_claimed, {**both_job, "job_id": "lf_d10"}, None, "0")
        check("...and the first frame's word is not the last frame's: with the last frame off, a job that carries both is the worker's, naming the last",
              result_g is None and route_g["mode"] == "legacy" and "last frame" in route_g["reason"] and "ZETHUS_LAST_FRAME_CORE=0" in route_g["reason"] and not first_only, route_g["reason"][:200])

        # a picture the encoder cannot take ends the job here, by name, before the core is handed anything
        def failing(request, work, note):
            raise bridge.HybridStagingRefused("the last-frame encode child exited 3: RuntimeError: out of memory")
        bridge.last_frame_prestage = lambda job, *, emit, **_k: real_last(job, emit=emit, encode=failing, staging_root=root)
        failure = ""
        specs_seen: list = []
        mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities=claimed, steps=2, step_seconds=0.03)
        mock.start()
        time.sleep(0.2)
        routing.connected_core_capabilities(refresh=True)
        try:
            try:
                bridge.dispatch_generate({**end_job, "job_id": "lf_d11", "image_end_b64": base64.b64encode(b"never encoded" * 5).decode()}, emit=lambda e: None, hardware=NVIDIA)
            except (bridge.HybridStagingRefused, P.NativeCoreUnavailable) as exc:     # a route the core cannot take ends the job there too
                failure = str(exc)
            specs_seen = list(mock.received_specs)
        finally:
            mock.stop()
        check("a failed encode is the job's error by the child's own sentence, and the core was never handed the job", "last-frame encode child exited 3" in failure and not specs_seen, failure)
    finally:
        bridge.first_frame_prestage, bridge.last_frame_prestage, bridge.hybrid_prestage, bridge._flush_worker_vram = real_first, real_last, real_text, real_flush
        shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ G. mutants
def section_mutants() -> None:
    caps = {"model.ltx25_distilled": "e2e_verified", routing.LAST_FRAME_CAPABILITY: "build_verified"}
    end = {"image_end_b64": B64}
    with ff._Env(None), _LastEnv(None):
        original = routing.last_frame_stage
        routing.last_frame_stage = lambda entry, capabilities, minimum=None: (True, "")
        try:
            stage_always = decide(end, {"model.ltx25_distilled": "e2e_verified"}).mode
        finally:
            routing.last_frame_stage = original
        check("MUTANT: the stage always taken sends an end picture to a core that never advertised it (B's check would go red)", stage_always == "hybrid")
        routing.last_frame_stage = lambda entry, capabilities, minimum=None: (False, "")
        try:
            stage_never = decide(end, {**caps, routing.LAST_FRAME_CAPABILITY: "e2e_verified"}).mode
        finally:
            routing.last_frame_stage = original
        check("MUTANT: the stage never taken sends every last frame to the worker (B's check would go red)", stage_never == "legacy")

        entry = _entry()
        with_end = routing.job_inputs({**end, "image_b64": B64})
        taken = routing._refused_input(dict(entry), with_end, first_frame=True, last_frame=True)
        check("with both stages taken nothing is refused", taken is None, str(taken))
        no_picture = routing.job_inputs({"denoising_strength": 0.6})
        refused = routing._refused_input(dict(entry), no_picture, last_frame=True)
        check("MUTANT: a last frame 'held' with no picture would take a partial denoise the core refuses (the gate keys on the picture)", refused is not None and refused[0] == "denoising_strength")
        first_only = routing._refused_input(dict(entry), with_end, first_frame=True)
        check("MUTANT: the first frame's stage taking the last frame would not name it (the stages are two)", first_only is not None and first_only[0] == "image_end")

    wanted = bridge.last_frame_wanted
    bridge.last_frame_wanted = lambda job, family, core_capabilities=None: True
    try:
        check("MUTANT: the stage wanted for every job would stage a picture a text-to-video job does not have (C's check would go red)",
              bridge.last_frame_wanted({}, "ltx25_distilled", {}) is True and not wanted({}, "ltx25_distilled", {}))
    finally:
        bridge.last_frame_wanted = wanted

    real_merge = encode_child.merge_spills
    encode_child.merge_spills = lambda earlier, later: later
    try:
        encode_child._CHILD_SPILL.clear()
        encode_child.record_child_spill("job-m", {"peak_judged_mb": 300.0, "samples": 7})
        encode_child.record_child_spill("job-m", {"peak_judged_mb": 0.0, "samples": 3})
        lost = encode_child.pop_child_spill("job-m")
        check("MUTANT: a later child replacing the earlier loses a spill the guard should judge (F's check would go red)", lost["peak_judged_mb"] == 0.0)
    finally:
        encode_child.merge_spills = real_merge
        encode_child._CHILD_SPILL.clear()

    real_tokens = routing.stage2_tokens
    routing.stage2_tokens = lambda width, height, frames, guides=0: real_tokens(width, height, frames)
    try:
        with ff._Env(None), _LastEnv(None):
            over = decide(end, {"model.ltx25_distilled": "e2e_verified", routing.LAST_FRAME_CAPABILITY: "e2e_verified"}, shape={"width": 832, "height": 512, "frames": 481})
            check("MUTANT: a guide that adds no tokens lets a clip over the ceiling through (the token section's check would go red)", over.mode == "hybrid")
    finally:
        routing.stage2_tokens = real_tokens


def main() -> int:
    for title, section in (("A. the core's source", section_core_source), ("B. the route decision", section_route), ("B2. the guide's tokens", section_tokens),
                           ("C. who gets the stage", section_wanted), ("D. the pre-stage", section_prestage), ("D2. the child's launch", section_via_child),
                           ("E. the spec", section_spec), ("F. the encode child", section_child), ("P. the child encodes what the worker's route would", section_worker_parity),
                           ("H. the dispatch, through a mock core", section_dispatch), ("G. mutants", section_mutants)):
        print(f"\n== {title}")
        section()
    print(f"\n{ff.CHECKS['pass']} passed, {ff.CHECKS['fail']} failed")
    return 1 if ff.CHECKS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
