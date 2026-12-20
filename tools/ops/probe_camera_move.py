"""The gateway's half of the camera move on the native route (M1-048), on the CPU with no model, no card and no core.

The Director's camera move is conditioning, not a parameter: the old worker turns the id into words (``CAMERA_MOTION_TOKENS``) and appends them to the prompt
before the text encoder reads it. The core has no camera input and refuses every move but "static" (ipc_engine.cpp: "the staged text carries no move"), so a
job with a move used to go to the worker. A native route that declares ``accepts.camera_motion`` now does what the worker does, at the one place every text
stage reads from: the dispatch folds the words into the prompt before the pre-stage tokenises or encodes it, clears the field the core would refuse, and keeps
what was typed and what was encoded on the result (``camera_move``). This probe holds the contract that makes that safe:

  A. the core's source: its validators still refuse a move (the safety net behind the fold), the words are the worker's own, the route-input order still
     names the move for the routes that do not take it;
  B. the route decision: the two LTX entries of the 5070 Ti cell take a move (and a move with a first picture), publish it, and no other entry does; a route
     that does not declare it refuses by name exactly as before; "static" is no move on any route;
  C. the fold: the words are appended after what the user wrote, once; an unknown id is dropped and cleared; nothing is changed when there is no move; the
     caller's job is not touched;
  D. the spec: a folded job's spec carries no camera_motion, a job with the still camera carries "static" as before;
  E. the dispatch through a mock core: the text stage is handed the prompt WITH the words, the core is handed no move, the receipt carries the record, a job with
     the move chosen and a job with the same words typed in the prompt give the core the same spec, and a route that does not take the move is untouched;
  F. mutants: each guard removed turns a check red.

Run:  python tools/ops/probe_camera_move.py        (stdlib + numpy)
Exit: 0 every check passed, 1 one failed.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_first_frame as ff                                      # noqa: E402  (its helpers; importing it clears the route words and sets the mock core's endpoints)

ROOT, routing, bridge, native_client = ff.ROOT, ff.routing, ff.bridge, ff.native_client
NVIDIA, LTX_ID, B64 = ff.NVIDIA, ff.LTX_ID, ff.B64
check, read, decide = ff.check, ff.read, ff.decide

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
    claimed = {**LTX_CAPS, routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}
    held = decide(with_picture, claimed)
    check("a move with a first picture the core holds stays on the engine (the Director's row is drawn once a picture is there)",
          held.mode == "hybrid" and held.first_frame is True and held.camera_motion is True, held.reason[:200])
    unheld = decide(with_picture, LTX_CAPS)
    check("...and a first picture the core does not hold still goes to the worker, naming the picture (the move is not the reason)",
          unheld.mode == "legacy" and "first frame" in unheld.reason and "camera" not in unheld.reason, unheld.reason[:200])

    # a route that does not declare it refuses the move by name, exactly as before
    for family, caps in (("h3_eros", H3_CAPS), ("h3_fl2va_w4a8", H3_CAPS)):
        refused = decide(move, caps, family=family)
        check(f"{family}: the H3 route still sends a camera move to the worker and names it", refused.mode == "legacy" and "the camera move 'zoom_in'" in refused.reason
              and "is not defined by this route" in refused.reason and refused.camera_motion is False and "camera_motion" not in refused.as_dict(), refused.reason[:200])
        check(f"{family}: no move is decided as before", decide({}, caps, family=family).mode == "hybrid" and decide({"camera_motion": "static"}, caps, family=family).mode == "hybrid")
    entry = dict(entry_of("ltx25_distilled", "linux+sm120+single"))
    without = {**entry, "accepts": {k: v for k, v in entry["accepts"].items() if k != "camera_motion"}}
    with _one_route_manifest(without) as path:
        absent = routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=NVIDIA, core_capabilities=LTX_CAPS, manifest_path=path,
                                   inputs=routing.job_inputs(move))
        absent_static = routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=NVIDIA, core_capabilities=LTX_CAPS, manifest_path=path,
                                          inputs=routing.job_inputs({"camera_motion": "static"}))
    check("an LTX entry that does not declare the move sends it to the worker with the core's own sentence, and publishes nothing",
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


# ------------------------------------------------------------------------------------------------ E. the dispatch, through a mock core
EROS_ID = "10Eros_Max_H3_FL2VA-NVFP4-HQ"                           # resolve_family() takes the checkpoint's id: this one is the H3 Eros family's


class _Dispatch:
    """The dispatch through a live mock core, with the text stage's encoder injected: ``run(job)`` is one job through ``dispatch_generate`` and ``seen`` is what the
    text stage was handed (the prompt it would tokenise or encode, and the move still on the job)."""

    def __enter__(self):
        from app.engine.ipc import mock_core, protocol as P
        self.mock_core, self.P = mock_core, P
        self.root = Path(tempfile.mkdtemp(prefix="camera_move_dispatch_"))
        self.seen: list[dict] = []
        self.ended: list[str] = []
        self.real_text, self.real_flush = bridge.hybrid_prestage, bridge._flush_worker_vram

        def text_encode(job, note=None):
            self.seen.append({"job_id": job.get("job_id"), "prompt": job.get("prompt"), "camera_motion": job.get("camera_motion")})
            return {"text_hidden_states": ff.np.ones((1, 4, 8), dtype="<f4"), "negative_text_hidden_states": ff.np.zeros((1, 4, 8), dtype="<f4"),
                    "prompt": job.get("prompt"), "family": "ltx25_distilled"}

        bridge.hybrid_prestage = lambda job, *, emit, **_k: self.real_text(job, emit=emit, encode=text_encode, flush=lambda note=None: {"policy": "injected"}, staging_root=self.root)
        routing.connected_core_capabilities(refresh=True)
        return self

    def __exit__(self, *exc) -> None:
        bridge.hybrid_prestage, bridge._flush_worker_vram = self.real_text, self.real_flush
        shutil.rmtree(self.root, ignore_errors=True)

    def run(self, job: dict, caps: dict = LTX_CAPS, hardware: dict = NVIDIA):
        """(result, the route the job was granted, events, the specs the core received, the job as the caller gave it)."""
        mock = self.mock_core.MockZethusCore(self.P.control_endpoint(), self.P.event_endpoint(), capabilities=caps, steps=2, step_seconds=0.03)
        mock.start()
        time.sleep(0.2)
        routing.connected_core_capabilities(refresh=True)
        try:
            events: list = []
            given = dict(job)
            try:
                result = bridge.dispatch_generate(given, emit=events.append, hardware=hardware)
            except self.P.NativeCoreUnavailable as exc:
                # the core is the only executor: a decision it cannot take ends the job inside the dispatch, by the route's own reason
                result = None
                self.ended.append(str(exc))
            route = next((e for e in events if e.get("event") == "route_selected"), {}).get("route", {})
            return result, route, events, list(mock.received_specs), given
        finally:
            mock.stop()


BASE = {"model_id": LTX_ID, "prompt": "a lighthouse in fog", "resolution": "640x384", "steps": 2, "seed": 11}


def section_dispatch() -> None:
    with _Dispatch() as d:
        # the move chosen in the Studio
        result, route, events, specs, given = d.run({**BASE, "job_id": "cm_1", "camera_motion": "zoom_in"})
        spec = specs[0] if specs else {}
        check("a job with a move runs on the engine and the route it was granted says it takes the move",
              result is not None and route.get("mode") == "hybrid" and route.get("camera_motion") is True and len(specs) == 1, json.dumps(route)[:240])
        check("the text stage is handed the prompt with the words in it and no move (what it tokenises or encodes is what the worker's encoder would read)",
              d.seen and d.seen[-1]["prompt"] == "a lighthouse in fog, camera pushes in" and d.seen[-1]["camera_motion"] == "", str(d.seen[-1:]))
        check("the core is handed the move in no field (it would refuse one), and the prompt that was encoded",
              "camera_motion" not in spec and spec.get("prompt") == "a lighthouse in fog, camera pushes in", str(sorted(spec)))
        record = (result or {}).get("camera_move") or {}
        check("the result carries what was typed, what was encoded and the words (the receipt's camera_move)",
              record.get("move") == "zoom_in" and record.get("prompt_typed") == "a lighthouse in fog" and record.get("prompt_encoded") == "a lighthouse in fog, camera pushes in"
              and record.get("words") == "camera pushes in" and record.get("applied") is True, str(record))
        check("the caller's own job still says what the user asked (the dispatch worked on a copy)", given.get("camera_motion") == "zoom_in" and given.get("prompt") == "a lighthouse in fog")

        # the same words typed, no move chosen: the same job for the core
        typed_result, typed_route, _e, typed_specs, _g = d.run({**BASE, "job_id": "cm_2", "prompt": "a lighthouse in fog, camera pushes in", "camera_motion": "static"})
        typed = typed_specs[0] if typed_specs else {}
        differs = sorted(k for k in (set(spec) | set(typed)) if spec.get(k) != typed.get(k) and k not in ("job_id", "text_hidden_states", "negative_text_hidden_states", "camera_motion"))
        check("the move chosen and the same words typed in the prompt reach the text stage as one prompt and the core as one job (only the still camera's own field differs)",
              d.seen[-1]["prompt"] == d.seen[-2]["prompt"] and not differs and typed.get("camera_motion") == "static" and "camera_motion" not in spec, str(differs))
        check("...and a typed prompt with the still camera has no record (no move was folded)", "camera_move" not in (typed_result or {}) and typed_route.get("camera_motion") is True)

        # the move already in the prompt (a Regenerate of an animated shot)
        again, _r, _e, _s, _g = d.run({**BASE, "job_id": "cm_3", "prompt": "a lighthouse in fog, camera pushes in", "camera_motion": "zoom_in"})
        check("a Regenerate (the words already in the prompt, the move still chosen) encodes the prompt once, and the record says the words were there",
              d.seen[-1]["prompt"] == "a lighthouse in fog, camera pushes in" and (again or {}).get("camera_move", {}).get("already_in_prompt") is True)

        # no move: nothing changes
        plain, _r, _e, plain_specs, _g = d.run({**BASE, "job_id": "cm_4", "camera_motion": "static"})
        check("a job with the still camera is untouched: its prompt as typed, the field sent as before, no record",
              d.seen[-1]["prompt"] == "a lighthouse in fog" and d.seen[-1]["camera_motion"] == "static" and plain_specs and plain_specs[0].get("camera_motion") == "static"
              and "camera_move" not in (plain or {}), str(d.seen[-1]))

        # an unknown id
        odd, _r, _e, odd_specs, _g = d.run({**BASE, "job_id": "cm_5", "camera_motion": "wobble"})
        check("an id the build does not know is dropped (the prompt as typed) and not sent, and the record says it was not applied",
              d.seen[-1]["prompt"] == "a lighthouse in fog" and odd_specs and "camera_motion" not in odd_specs[0] and (odd or {}).get("camera_move", {}).get("applied") is False)

        # a route that does not take the move: the worker's, and the job is not touched
        n = len(d.seen)
        legacy_result, legacy_route, _e, legacy_specs, legacy_given = d.run(
            {"model_id": EROS_ID, "job_id": "cm_6", "prompt": "a fox", "camera_motion": "zoom_in", "resolution": "832x480"}, caps=H3_CAPS)
        check("an H3 job with a move ends at the dispatch by the route's reason, naming the move, and nothing is staged or sent",
              legacy_result is None and d.ended[-1:] == [legacy_route.get("reason")] and legacy_route.get("mode") == "legacy" and "camera move 'zoom_in'" in legacy_route.get("reason", "") and not legacy_specs and len(d.seen) == n,
              json.dumps(legacy_route)[:240])
        check("...and the job is left carrying the move and the prompt as typed (nothing folds it: the job has ended)",
              legacy_given.get("camera_motion") == "zoom_in" and legacy_given.get("prompt") == "a fox" and "_camera_record" not in legacy_given)

    # the core's own text stage tokenises the folded prompt: the ids are those of the worker's words
    from app.engine import gemma_tokens
    calls: list = []
    real_tokens, real_release = gemma_tokens.prompt_token_ids, bridge.release_warm_encoders
    gemma_tokens.prompt_token_ids = lambda encoder, prompt, window=gemma_tokens.WINDOW: (calls.append(prompt) or [2, 11, 12])
    bridge.release_warm_encoders = lambda *a, **k: 0
    try:
        folded = bridge.fold_camera_move({"model_id": LTX_ID, "job_id": "cm_ids", "prompt": "a lighthouse in fog", "camera_motion": "roll_cw"})
        staged = bridge.core_text_prestage(folded, emit=None, flush=lambda note: {"policy": "injected"}, encoder_file="enc.safetensors")
        worker_way = bridge.core_text_prestage({"model_id": LTX_ID, "job_id": "cm_ids2", "prompt": "a lighthouse in fog", "camera_motion": "roll_cw"}, emit=None,
                                               flush=lambda note: {"policy": "injected"}, encoder_file="enc.safetensors")
        check("the core's own text stage tokenises the folded prompt, and the ids' digest is the one the worker's way of folding gives (the same words)",
              calls == ["a lighthouse in fog, camera rolls clockwise", "a lighthouse in fog, camera rolls clockwise"]
              and staged["staging"]["token_ids_sha256"] == worker_way["staging"]["token_ids_sha256"] and staged["text_token_ids"] == worker_way["text_token_ids"], str(calls))
        check("...and its receipt names the words that were encoded", staged["staging"]["encoded_prompt"] == "a lighthouse in fog, camera rolls clockwise"
              and staged["staging"]["prompt"] == "a lighthouse in fog, camera rolls clockwise")
    finally:
        gemma_tokens.prompt_token_ids, bridge.release_warm_encoders = real_tokens, real_release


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
    check("MUTANT: the declaration ignored sends every move to the worker (B's check would go red)", ignored.mode == "legacy" and decide(move, LTX_CAPS).mode == "hybrid")

    eros = {**entry_of("h3_eros", "linux+sm120+single"), "accepts": {**entry_of("h3_eros", "linux+sm120+single")["accepts"], "camera_motion": True}}
    with _one_route_manifest(eros) as path:
        declared = routing.route_for("h3_eros", "h3_eros", hardware=NVIDIA, core_capabilities=H3_CAPS, manifest_path=path, inputs=routing.job_inputs(move))
    check("MUTANT: the declaration is the entry's, not the family's: an H3 entry that declares the move would take it (A's list of entries would go red)",
          declared.mode == "hybrid" and declared.camera_motion is True and decide(move, H3_CAPS, family="h3_eros").mode == "legacy")

    with _Dispatch() as d:
        bridge.fold_camera_move = lambda j: j                                       # a dispatch that does not fold
        try:
            _r, _rt, _e, specs, _g = d.run(job)
        finally:
            bridge.fold_camera_move = real_fold
        check("MUTANT: no fold hands the text stage the prompt as typed and the core a move it refuses (E's checks would go red)",
              d.seen[-1]["prompt"] == "a lighthouse in fog" and specs and specs[0].get("camera_motion") == "zoom_in")

        bridge.fold_camera_move = lambda j: {**real_fold(j), "camera_motion": j.get("camera_motion")}      # a fold that keeps the field
        try:
            _r, _rt, _e, specs, _g = d.run(job)
        finally:
            bridge.fold_camera_move = real_fold
        check("MUTANT: a fold that keeps the field sends the core a move it refuses (E's checks would go red)", specs and specs[0].get("camera_motion") == "zoom_in")

        bridge.camera_motion_prompt = lambda prompt, motion: prompt                 # words that append nothing
        try:
            _r, _rt, _e, specs, _g = d.run(job)
        finally:
            bridge.camera_motion_prompt = real_words
        check("MUTANT: a fold that appends nothing leaves the prompt as typed (E's checks would go red)", d.seen[-1]["prompt"] == "a lighthouse in fog")

        bridge.stamp_camera_record = lambda result, j: result
        try:
            lost, _rt, _e, _s, _g = d.run(job)
        finally:
            bridge.stamp_camera_record = bridge_stamp
        check("MUTANT: a result that is not stamped loses the record (E's check would go red)", "camera_move" not in (lost or {}))
    check("the originals are back", bridge.fold_camera_move is real_fold and routing._refused_input is real_refused and bridge.camera_motion_prompt is real_words
          and bridge.stamp_camera_record is bridge_stamp)


bridge_stamp = bridge.stamp_camera_record


def main() -> int:
    for title, section in (("A. the core's source", section_core_source), ("B. the route decision", section_route), ("C. the fold", section_fold),
                           ("D. the spec", section_spec), ("E. the dispatch, through a mock core", section_dispatch), ("F. mutants", section_mutants)):
        print(f"\n== {title}")
        section()
    print(f"\n{ff.CHECKS['pass']} passed, {ff.CHECKS['fail']} failed")
    return 1 if ff.CHECKS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
