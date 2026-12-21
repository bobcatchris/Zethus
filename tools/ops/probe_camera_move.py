"""The gateway's half of the camera move on the native route (M1-048), on the CPU with no model, no card and no core.

The Director's camera move is conditioning, not a parameter: the old worker turns the id into words (``CAMERA_MOTION_TOKENS``) and appends them to the prompt
before the text encoder reads it. The core has no camera input and refuses every move but "static" (ipc_engine.cpp: "the staged text carries no move"), so a
job with a move used to go to the worker. A native route that declares ``accepts.camera_motion`` now does what the worker does, at the one place every text
stage reads from: the dispatch folds the words into the prompt before the pre-stage tokenises or encodes it, clears the field the core would refuse, and keeps
what was typed and what was encoded on the result (``camera_move``). This probe holds the contract that makes that safe:

  A. the core's source: its validators still refuse a move (the safety net behind the fold), the words are the worker's own, the route-input order still
     names the move for the routes that do not take it;
  B. the route decision: the two LTX entries of the 5070 Ti cell take a move (and a move with a first picture) and publish it; the H3 entries take the
     move without publishing it (M1-060: their pre-stage folds it); an entry that declares nothing refuses it by name; "static" is no move on any
     route. The fake cards are judged on the Linux cells whatever host runs the probe;
  C. the fold: the words are appended after what the user wrote, once; an unknown id is dropped and cleared; nothing is changed when there is no move; the
     caller's job is not touched;
  D. the spec: a folded job's spec carries no camera_motion, a job with the still camera carries "static" as before;
  E. the token stage and the dispatch's seams: the dispatch folds the move before any pre-stage reads the prompt and returns its
     result through the record's stamp; the core's own text stage tokenises the folded prompt, once, and its receipt names the words
     that were encoded. (The dispatch half that injected the worker's text encoder into the hybrid pre-stage is gone with that
     encoder, handoff 2026-12-20: the worker tokenises, the core encodes.)
  F. mutants: each guard removed turns a check red.

Run:  python tools/ops/probe_camera_move.py        (stdlib only)
Exit: 0 every check passed, 1 one failed.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

for name in ("ZETHUS_FORCE_ROUTE", "ZETHUS_NATIVE_ROUTES", "ZETHUS_FIRST_FRAME_CORE", "ZETHUS_TEXT_CACHE", "ZETHUS_TEXT_CACHE_MB", "ZETHUS_GEMMA_CORE"):
    os.environ.pop(name, None)
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-cameramove-{os.getpid()}"       # never the live core's endpoints

from app.engine import engine_bridge as bridge                       # noqa: E402
from app.engine.ipc import native_client, routing                   # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

CHECKS = {"pass": 0, "fail": 0}
LTX_ID = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"       # resolve_family() takes the checkpoint's id, not the family's
NVIDIA = {"backend": "cuda", "device": "NVIDIA GeForce RTX 5070 Ti", "gpu": "NVIDIA GeForce RTX 5070 Ti", "arch": "sm_120", "total_vram_mb": 16303}
B64 = base64.b64encode(b"\x89PNG-probe").decode()


# The probe's fake cards are judged on the Linux cells their manifest rows are written for, whatever host runs the probe: a Windows host
# would look for windows+ rows, which the table does not have, and every route check below would be an environment red.
_real_cell = routing.capability_cell
routing.capability_cell = lambda hardware: _real_cell(hardware).replace("windows+", "linux+", 1)


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""))


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def decide(inputs: dict | None, caps: dict, family: str = "ltx25_distilled", hardware: dict = NVIDIA, shape: dict | None = None):
    return routing.route_for(family, family, hardware=hardware, core_capabilities=caps, shape=shape,
                             inputs=None if inputs is None else routing.job_inputs(inputs))

LTX_CAPS = {"model.ltx25_distilled": "e2e_verified", "model.ltx25_uncensored": "e2e_verified"}
H3_CAPS = {"model.h3_eros": "e2e_verified", "model.h3_fl2va_w4a8": "e2e_verified"}
SHIPPED = json.loads(read(ROOT / "backend/app/engine/ipc/native_routes.json"))["routes"]


class _one_route_manifest:
    """A manifest with one route entry (the test's own): yields the path ``route_for(manifest_path=...)`` reads."""

    def __init__(self, entry: dict):
        self.entry, self.directory = entry, None

    def __enter__(self) -> str:
        self.directory = Path(tempfile.mkdtemp(prefix="camera_move_entry_"))
        path = self.directory / "routes.json"
        path.write_text(json.dumps({"minimum_qualification": "e2e_verified", "routes": [self.entry]}), encoding="utf-8")
        return str(path)

    def __exit__(self, *exc) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)


def entry_of(family: str, cell: str) -> dict:
    return next(e for e in SHIPPED if e["family"] == family and e.get("capability_cell") == cell)


# ------------------------------------------------------------------------------------------------ A. the core's source
def section_core_source() -> None:
    engine = read(ROOT / "native/core/src/ipc_engine.cpp")
    two = engine[engine.index("std::string validate_two_stage_job"):engine.index("std::string validate_h3_job")]
    h3 = engine[engine.index("std::string validate_h3_job"):]
    sentence = "is not defined by this route (only 'static': the staged text carries no move)"
    check("the core's two-stage validator still refuses every move but static (the safety net behind the fold)", "folded_move_id(spec.camera_motion)" in two and sentence in two)
    check("...and so does the H3 validator", "folded_move_id(spec.camera_motion)" in h3 and sentence in h3)
    check("the words are the worker's own: the dispatch folds with camera_motion_prompt, the one function the worker's encoders call",
          "camera_motion_prompt(typed, move)" in read(ROOT / "backend/app/engine/engine_bridge.py")
          and bridge.camera_motion_prompt("a fox", "zoom_in") == "a fox, camera pushes in")
    check("the route-input order still names the move (the routes that do not take it refuse by name)",
          "camera_motion" in routing.ROUTE_INPUT_ORDER["two_stage"] and "camera_motion" in routing.ROUTE_INPUT_ORDER["h3_staged"])
    taking = sorted((e["family"], e["capability_cell"]) for e in SHIPPED if (e.get("accepts") or {}).get("camera_motion"))
    check("only the two LTX entries of the RTX 5070 Ti's cell declare accepts.camera_motion (the AMD and Windows cells and the H3 entries do not: their receipts are another card's)",
          taking == [("ltx25_distilled", "linux+sm120+single"), ("ltx25_uncensored", "linux+sm120+single")], str(taking))


# ------------------------------------------------------------------------------------------------ B. the route decision
def section_route() -> None:
    move = {"camera_motion": "zoom_in"}
    for family in ("ltx25_distilled", "ltx25_uncensored"):
        taken = decide(move, LTX_CAPS, family=family)
        check(f"{family}: a camera move stays on the engine (hybrid) and the decision says it takes it", taken.mode == "hybrid" and taken.camera_motion is True
              and taken.as_dict().get("camera_motion") is True and taken.as_dict()["cell"] == "linux+sm120+single", taken.reason[:200])
        for other in ("pan_left", "pan_right", "tilt_up", "tilt_down", "zoom_out", "roll_cw", "roll_ccw", "orbit_left", "orbit_right", " Zoom_In "):
            check(f"{family}: the move {other!r} is taken", decide({"camera_motion": other}, LTX_CAPS, family=family).mode == "hybrid")
        none = decide(None, LTX_CAPS, family=family)
        check(f"{family}: the catalogue's decision (no job) publishes the flag, so the page can draw the move row", none.mode == "hybrid" and none.camera_motion is True
              and none.as_dict().get("camera_motion") is True)
        for still in ({}, {"camera_motion": "static"}, {"camera_motion": ""}, {"camera_motion": " Static "}):
            check(f"{family}: no move ({still}) is decided as before and still publishes the flag", decide(still, LTX_CAPS, family=family).mode == "hybrid")
    with_picture = {**move, "image_b64": B64}
    # a first picture is taken through the core's own picture stage (ltx.picture_encode); ltx.first_frame alone only means the core consumes a
    # latent something else encoded, which nothing does now (handoff section 1B)
    claimed = {**LTX_CAPS, routing.PICTURE_ENCODE_CAPABILITY: "e2e_verified"}
    held = decide(with_picture, claimed)
    check("a move with a first picture the core holds stays on the engine (the Director's row is drawn once a picture is there)",
          held.mode == "hybrid" and held.first_frame is True and held.camera_motion is True, held.reason[:200])
    unheld = decide(with_picture, LTX_CAPS)
    check("...and a first picture the core does not hold is refused, naming the picture (the move is not the reason)",
          unheld.mode == "legacy" and "first frame" in unheld.reason and "camera" not in unheld.reason, unheld.reason[:200])

    # the H3 entries declare no camera flag: their pre-stage folds the move into the prompt the ids are made from (M1-060), so the route takes
    # the job and publishes nothing for the page
    for family, caps in (("h3_eros", H3_CAPS), ("h3_fl2va_w4a8", H3_CAPS)):
        taken = decide(move, caps, family=family)
        check(f"{family}: the H3 route takes a camera move and publishes no camera flag", taken.mode == "hybrid" and taken.camera_motion is False
              and "camera_motion" not in taken.as_dict(), taken.reason[:200])
        check(f"{family}: no move is decided as before", decide({}, caps, family=family).mode == "hybrid" and decide({"camera_motion": "static"}, caps, family=family).mode == "hybrid")
    entry = dict(entry_of("ltx25_distilled", "linux+sm120+single"))
    without = {**entry, "accepts": {k: v for k, v in entry["accepts"].items() if k != "camera_motion"}}
    with _one_route_manifest(without) as path:
        absent = routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=NVIDIA, core_capabilities=LTX_CAPS, manifest_path=path,
                                   inputs=routing.job_inputs(move))
        absent_static = routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=NVIDIA, core_capabilities=LTX_CAPS, manifest_path=path,
                                          inputs=routing.job_inputs({"camera_motion": "static"}))
    check("an LTX entry that does not declare the move is refused with the core's own sentence (the job ends at the dispatch), and publishes nothing",
          absent.mode == "legacy" and "the camera move 'zoom_in' is not defined by this route" in absent.reason and absent.camera_motion is False
          and "camera_motion" not in absent.as_dict(), absent.reason[:240])
    check("...and the still camera is no move on a route that does not declare it", absent_static.mode == "hybrid")
    off = {**entry, "accepts": {**entry["accepts"], "camera_motion": False}}
    with _one_route_manifest(off) as path:
        declared_off = routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=NVIDIA, core_capabilities=LTX_CAPS, manifest_path=path,
                                         inputs=routing.job_inputs(move))
    check("accepts.camera_motion false is the same as absent", declared_off.mode == "legacy" and declared_off.camera_motion is False)
    other = decide({**move, "cfg": 3.5}, LTX_CAPS)
    check("a move does not hide another input the route refuses: a cfg is still named (the core checks it first)", other.mode == "legacy" and "cfg" in other.reason, other.reason[:200])


# ------------------------------------------------------------------------------------------------ C. the fold
def section_fold() -> None:
    fold = bridge.fold_camera_move
    job = {"model_id": LTX_ID, "prompt": "a lighthouse in fog", "camera_motion": "zoom_in", "seed": 7}
    before = json.dumps(job, sort_keys=True)
    out = fold(job)
    check("the words are appended after what the user wrote, the field is cleared, and the rest of the job is untouched",
          out["prompt"] == "a lighthouse in fog, camera pushes in" and out["camera_motion"] == "" and out["seed"] == 7 and out["model_id"] == LTX_ID)
    check("the caller's job is not changed (the dispatch works on its own copy)", json.dumps(job, sort_keys=True) == before and out is not job)
    record = out["_camera_record"]
    check("the record names the move, its words, what was typed and what was encoded",
          record == {"move": "zoom_in", "words": "camera pushes in", "applied": True, "prompt_typed": "a lighthouse in fog",
                     "prompt_encoded": "a lighthouse in fog, camera pushes in", "already_in_prompt": False}, str(record))
    again = fold(out)
    check("folding twice changes nothing more (the field is clear the second time)", again == out)
    regenerate = fold({**job, "prompt": "a lighthouse in fog, camera pushes in"})
    check("a prompt that already ends with the move's words is not given them twice (a Regenerate), and the record says so",
          regenerate["prompt"] == "a lighthouse in fog, camera pushes in" and regenerate["_camera_record"]["already_in_prompt"] is True and regenerate["camera_motion"] == "")
    for motion in ("static", "", None, "  ", " Static "):
        same = fold({**job, "camera_motion": motion})
        check(f"camera_motion {motion!r} is no move: the job comes back as it came", same == {**job, "camera_motion": motion} and "_camera_record" not in same)
    unknown = fold({**job, "camera_motion": "wobble"})
    check("an id this build does not know is dropped as the worker drops it (the prompt as written) and cleared, so the core is not sent a word it would refuse",
          unknown["prompt"] == "a lighthouse in fog" and unknown["camera_motion"] == "" and unknown["_camera_record"]["applied"] is False and unknown["_camera_record"]["words"] is None)
    check("an empty prompt becomes the move's words", fold({"prompt": "", "camera_motion": "pan_left"})["prompt"] == "camera pans left"
          and fold({"camera_motion": "pan_left"})["prompt"] == "camera pans left")
    check("every move the Studio offers has words, and the fold uses the same words as the worker for each",
          all(fold({"prompt": "p", "camera_motion": m})["prompt"] == bridge.camera_motion_prompt("p", m) != "p" for m in bridge.CAMERA_MOTION_TOKENS))
    check("a move typed in capitals is read as the worker reads it", fold({"prompt": "p", "camera_motion": " Orbit_Left "})["prompt"] == "p, camera orbits left around the subject")
    stamped = bridge.stamp_camera_record({"video_url": "/outputs/videos/x.mp4"}, out)
    check("the result carries the record under camera_move", stamped["camera_move"] == record and stamped["video_url"] == "/outputs/videos/x.mp4")
    check("a job with no move leaves the result as it was (no key), and a result that is not a dict is returned as it came",
          "camera_move" not in bridge.stamp_camera_record({"a": 1}, {"prompt": "p"}) and bridge.stamp_camera_record(None, out) is None)


# ------------------------------------------------------------------------------------------------ D. the spec
def section_spec() -> None:
    spec_of = lambda job: native_client.ZethusCoreClient._generate_spec(None, {"model_id": "ltx25_distilled", "prompt": "p", **job})
    folded = bridge.fold_camera_move({"prompt": "p", "camera_motion": "zoom_in"})
    check("a folded job's spec carries no camera_motion (there is nothing for the core to refuse) and the prompt with the words",
          "camera_motion" not in spec_of(folded) and spec_of(folded)["prompt"] == "p, camera pushes in", str(sorted(spec_of(folded))))
    check("a job with the still camera sends it as before", spec_of({"camera_motion": "static"}).get("camera_motion") == "static")
    check("the field the core would refuse is exactly what an unfolded move would put in the spec (so the fold is what keeps the core quiet)",
          spec_of({"camera_motion": "zoom_in"}).get("camera_motion") == "zoom_in")


# ------------------------------------------------------------------------------------------------ E. the token stage and the dispatch's seams
BASE = {"model_id": LTX_ID, "prompt": "a lighthouse in fog", "resolution": "640x384", "steps": 2, "seed": 11}
BRIDGE_SRC = ROOT / "backend" / "app" / "engine" / "engine_bridge.py"


def stage(job: dict) -> dict:
    """What the dispatch's text stage makes of a job: the folded job through the core's own pre-stage, the tokenizer stubbed to record its prompt."""
    from app.engine import gemma_tokens
    calls: list = []
    real_tokens = gemma_tokens.prompt_token_ids
    gemma_tokens.prompt_token_ids = lambda encoder, prompt, window=gemma_tokens.WINDOW: (calls.append(prompt) or [2, 11, 12])
    try:
        staged = bridge.core_text_prestage(bridge.fold_camera_move(job), emit=None, flush=lambda note: {"policy": "injected"}, encoder_file="enc.safetensors")
    finally:
        gemma_tokens.prompt_token_ids = real_tokens
    staged["_tokenizer_saw"] = calls
    return staged


def seams(src: str) -> tuple[bool, bool]:
    """(the fold precedes both pre-stage calls exactly once, the result returns through the record's stamp) in a copy of the dispatch's source."""
    body = src[src.index("def _dispatch_generate("):]
    folds = [m.start() for m in re.finditer(r"^\s*job = fold_camera_move\(job\)\s*$", body, re.M)]
    stages = [body.index(s) for s in ("core_text_prestage(job, emit=emit)", "hybrid_prestage(job, emit=emit") if s in body]
    return (len(folds) == 1 and len(stages) == 2 and all(s > folds[0] for s in stages)), "return stamp_camera_record(" in body


def section_dispatch() -> None:
    src = read(BRIDGE_SRC)
    fold_first, stamped = seams(src)
    check("the dispatch folds the move once, before either pre-stage reads the prompt (nothing downstream sees the move or the prompt as typed)",
          fold_first, str(seams(src)))
    check("the dispatch returns its result through stamp_camera_record (the receipt carries what was typed, encoded and the words)", stamped)

    move = {"model_id": LTX_ID, "job_id": "cm_ids", "prompt": "a lighthouse in fog", "camera_motion": "roll_cw"}
    staged = stage(move)
    check("the core's own text stage tokenises the folded prompt, once",
          staged["_tokenizer_saw"] == ["a lighthouse in fog, camera rolls clockwise"], str(staged["_tokenizer_saw"]))
    check("...its receipt names the words that were encoded, and the staged job carries no move (the record of the move rides the result)",
          staged["staging"]["encoded_prompt"] == "a lighthouse in fog, camera rolls clockwise"
          and staged["staging"]["prompt"] == "a lighthouse in fog, camera rolls clockwise"
          and staged["staging"]["camera_motion"] is None)
    check("the ids ride to the core and nothing else is staged (no hidden states, no text cache)",
          staged["text_token_ids"] == [2, 11, 12] and staged["hybrid_components"] == []
          and not any(k in staged for k in ("text_hidden_states", "negative_text_hidden_states")), str(sorted(staged)))


# ------------------------------------------------------------------------------------------------ F. mutants
def section_mutants() -> None:
    move = {"camera_motion": "zoom_in"}
    job = {**BASE, "job_id": "cm_m", **move}
    real_refused, real_fold, real_words = routing._refused_input, bridge.fold_camera_move, bridge.camera_motion_prompt

    routing._refused_input = lambda e, inputs, **kw: real_refused({**e, "accepts": {k: v for k, v in e["accepts"].items() if k != "camera_motion"}}, inputs, **kw)
    try:
        ignored = decide(move, LTX_CAPS)
    finally:
        routing._refused_input = real_refused
    check("MUTANT: the declaration ignored refuses every move by name, and the restore takes it again (B's check would go red)",
          ignored.mode == "legacy" and "the camera move 'zoom_in'" in ignored.reason and decide(move, LTX_CAPS).mode == "hybrid")

    eros = {**entry_of("h3_eros", "linux+sm120+single"), "accepts": {**entry_of("h3_eros", "linux+sm120+single")["accepts"], "camera_motion": True}}
    with _one_route_manifest(eros) as path:
        declared = routing.route_for("h3_eros", "h3_eros", hardware=NVIDIA, core_capabilities=H3_CAPS, manifest_path=path, inputs=routing.job_inputs(move))
    check("MUTANT: the flag published is the entry's declaration, not the family's: an H3 entry that declared the move would publish it (A's list of entries would go red)",
          declared.mode == "hybrid" and declared.camera_motion is True and decide(move, H3_CAPS, family="h3_eros").camera_motion is False)

    src = read(BRIDGE_SRC)
    no_fold, _ = seams(src.replace("        job = fold_camera_move(job)\n", "", 1))
    check("MUTANT: a dispatch without the fold turns the seam check red (the pre-stages would read the move and the prompt as typed)", not no_fold)
    late_fold, _ = seams(src.replace("        job = fold_camera_move(job)\n", "", 1).replace("            staged = hybrid_prestage(job, emit=emit",
                                                                                               "            job = fold_camera_move(job)\n            staged = hybrid_prestage(job, emit=emit", 1))
    check("MUTANT: a fold that comes after a pre-stage turns the seam check red", not late_fold)
    _, unstamped = seams(src.replace("return stamp_camera_record(", "return (", 1))
    check("MUTANT: a result that is not stamped turns the stamp check red", not unstamped)

    bridge.fold_camera_move = lambda j: j                                       # a dispatch that does not fold
    try:
        unfolded = stage(job)
    finally:
        bridge.fold_camera_move = real_fold
    check("MUTANT: no fold still tokenises the words (the text stage appends a move it is still handed) but the receipt keeps the move it was asked for",
          unfolded["_tokenizer_saw"] == ["a lighthouse in fog, camera pushes in"] and unfolded["staging"]["camera_motion"] == "zoom_in"
          and "_camera_record" not in unfolded, str(unfolded["staging"]))
    bridge.camera_motion_prompt = lambda prompt, motion: prompt                 # words that append nothing
    try:
        mute = stage(job)
    finally:
        bridge.camera_motion_prompt = real_words
    check("MUTANT: words that append nothing leave the prompt as typed on the ids (E's tokenizer check would go red)",
          mute["_tokenizer_saw"] == ["a lighthouse in fog"], str(mute["_tokenizer_saw"]))
    check("the originals are back", bridge.fold_camera_move is real_fold and routing._refused_input is real_refused
          and bridge.camera_motion_prompt is real_words)


def main() -> int:
    for title, section in (("A. the core's source", section_core_source), ("B. the route decision", section_route), ("C. the fold", section_fold),
                           ("D. the spec", section_spec), ("E. the dispatch, through a mock core", section_dispatch), ("F. mutants", section_mutants)):
        print(f"\n== {title}")
        section()
    print(f"\n{CHECKS['pass']} passed, {CHECKS['fail']} failed")
    return 1 if CHECKS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
