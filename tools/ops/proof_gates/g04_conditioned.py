"""G4. The same families, image conditioned (plan section 3; B3 sets the similarity bar; B12 and B16 say which route runs).

Reads the W4 manifest for the legs planned under G4 (first frame, first and last frame, and the guide clip), matches each
to a counted generation receipt by its fields (model, frames, size, steps and which conditioning the request carries),
and judges the G3 conditions on it plus the plan's own: the first output frame resembles the input image. The judge
measures that from the clip: it decodes the receipt's output file, reads the manifest's input image, checks the image
is the one the receipt printed (the sha256 prefix in the request), and takes SSIM, cosine similarity and PSNR; the bars
are B3's: SSIM at least 0.950, cosine at least 0.995, PSNR at least 30.0 dB. A first-and-last leg also prints the last
frame against the end image in the detail (not a bar: the plan sets none for it).

A route is shown, not judged: on LTX 2.5 a conditioned job runs the Python route by reason (Z-411), so the receipt's
execution_mode reads legacy there and that is not red. The guide leg passes when it completed and the receipt's request
names the guide mode.
"""
from __future__ import annotations

import re
from pathlib import Path

from .bridge_support import (NR, RED, GREEN, check_generation, crit, fmt, load_manifest, match_leg, missing,
                             receipt_family, result, rget)
from . import bridge_fixtures as bf

GATE = "G04"
NAME = "The same families, image conditioned"
PRIORITY = "P1"

SSIM_MIN, COSINE_MIN, PSNR_MIN_DB = 0.950, 0.995, 30.0          # plan B3


def _has_gate(job: dict, gate: str) -> bool:
    return gate in re.split(r"[/, ]+", str(job.get("gate", "")))


def _printed_sha(s) -> str | None:
    m = re.search(r"sha256\s+([0-9a-f]{6,64})", str(s or ""))
    return m.group(1) if m else None


def _similarity_criteria(r, job, label):
    from . import media_measure as mm
    fn = r.filename
    rq = job["request"]
    img = rq.get("image_path")
    out = rget(r.data, "result.output_file")
    names = ("similarity SSIM", "similarity cosine", "similarity PSNR")
    bars = (f"SSIM >= {SSIM_MIN}", f"cosine >= {COSINE_MIN}", f"PSNR >= {PSNR_MIN_DB} dB")
    why = None
    if not img or not Path(img).is_file():
        why = f"the manifest's input image {fmt(img)} is not on disk"
    elif not out or not Path(out).is_file():
        why = f"{fn}: result.output_file {fmt(out)} is not on disk"
    if why is None:
        printed, actual = _printed_sha(rget(r.data, "request.image_b64")), mm.file_sha256_prefix(img, 12)
        if printed and not printed.startswith(actual[:len(printed)]) and not actual.startswith(printed):
            why = (f"the input image on disk (sha256 {actual}) is not the one the receipt printed (sha256 {printed}); "
                   f"the first frame cannot be compared with the image the job was given")
        elif not printed:
            why = f"{fn}: request.image_b64 carries no sha256, the input image cannot be identified"
    if why is not None:
        return [missing(f"{label}: first frame {n}", b, why) for n, b in zip(names, bars)]
    try:
        fr = mm.clip_frames(out, ["first", "last"])
        sim = mm.similarity(fr["first"], mm.read_image(img))
        extra = ""
        end = rq.get("image_end_path")
        if end and Path(end).is_file() and fr.get("last") is not None:
            s2 = mm.similarity(fr["last"], mm.read_image(end))
            extra = f"last frame against the end image: SSIM {s2['ssim']:.4f}, cosine {s2['cosine']:.4f}, PSNR {s2['psnr_db']:.2f} dB (no bar)"
    except Exception as exc:
        return [missing(f"{label}: first frame {n}", b, f"{fn}: clip or image unreadable ({exc})") for n, b in zip(names, bars)]
    route = rget(r.data, "result.execution_mode") or r.data.get("execution_mode")
    detail = f"route {route}" + (f"; {extra}" if extra else "")
    return [crit(f"{label}: first frame {names[0].split(' ', 1)[1]}", bars[0], f"{sim['ssim']:.4f}", sim["ssim"] >= SSIM_MIN, fn, detail),
            crit(f"{label}: first frame {names[1].split(' ', 1)[1]}", bars[1], f"{sim['cosine']:.4f}", sim["cosine"] >= COSINE_MIN, fn, detail),
            crit(f"{label}: first frame {names[2].split(' ', 1)[1]}", bars[2], f"{sim['psnr_db']:.2f} dB", sim["psnr_db"] >= PSNR_MIN_DB, fn, detail)]


def judge(ctx):
    criteria = []
    manifest = load_manifest(ctx)
    if manifest is None:
        return result(GATE, NAME, PRIORITY, [missing("manifest: the planned G4 legs", "the W4 manifest (Temp/gpu_manifests/proof_w4.json)",
                                                   "the manifest is not readable")], "no manifest")
    jobs = [j for j in manifest.get("jobs", []) if _has_gate(j, "G4")]
    guide = [b for b in manifest.get("by_hand", []) if _has_gate(b, "G4") and isinstance(b.get("request"), dict)]
    seen = set()
    for j in sorted(jobs + guide, key=lambda x: (x.get("tier", 1), x["id"])):
        label = f"{j.get('family') or rget(j, 'request.model_id')} ({j['id']})"
        rq = dict(j["request"])
        is_guide = bool(rq.get("guide_mode"))
        rs = match_leg(ctx, rq)
        if not rs:
            note = f"tier {j.get('tier')}" if j.get("tier") else "by hand"
            criteria.append(missing(f"{label}: W4 receipt", "a generation receipt at or after the freeze for this leg",
                                    f"no counted receipt carries model {rq.get('model_id')}, {rq.get('frames')} frames, {rq.get('resolution')} "
                                    f"and this conditioning ({note}; a cut leg is named here, not hidden)"))
            continue
        r = rs[-1]
        seen.add(j["id"])
        criteria.extend(check_generation(ctx, r, label, receipt_family(r.data, j)))
        if str(r.data.get("verdict", "")).upper() != "PASS":
            continue
        if is_guide:
            gm = rget(r.data, "request.guide_mode")
            criteria.append(crit(f"{label}: the receipt names the guide mode", "request.guide_mode is V or VG", fmt(gm), gm in ("V", "VG"), r.filename))
        else:
            criteria.extend(_similarity_criteria(r, j, label))
    head = f"{len(seen)} of {len(jobs) + len(guide)} planned conditioned legs have a counted receipt"
    return result(GATE, NAME, PRIORITY, criteria or [missing("G4", "receipts", "no G4 leg in the manifest")], head)


# ---------------------------------------------------------------------------------------------------- fixtures
def _world(clips, mutate=None):
    img = str(bf.FIX_DIR / "cond.png")
    end = str(bf.FIX_DIR / "cond_end.png")
    jobs = [bf.job("w4_ltx_first", "ltx25_distilled", "G4", image=True),
            bf.job("w4_h3_firstlast", "h3_fl2va", "G4", tier=2, image=True, image_end=True)]
    for j in jobs:
        j["request"]["image_path"] = img
        if "image_end_path" in j["request"]:
            j["request"]["image_end_path"] = end
    by_hand = [{"id": "w4_guide", "gate": "G4", "order": 4, "family": "ltx25_distilled", "request": {**bf.job("g", "ltx25_distilled", "G4", guide=True)["request"]}}]
    rc = {"first": bf.gen(jobs[0], clips, clip="good"), "fl": bf.gen(jobs[1], clips, clip="good"),
          "guide": bf.gen(bf.job("w4_guide", "ltx25_distilled", "G4", guide=True), clips)}
    if mutate:
        mutate(jobs, rc, clips)
    manifest = bf.manifest(jobs, by_hand)
    return [manifest] + [v for v in rc.values() if v is not None]


def _build():
    clips = bf._clips()

    def other_frame(jobs, rc, c):
        rc["first"]["data"]["result"]["output_file"] = str(c["other"])

    def absent(jobs, rc, c):
        rc["fl"] = None

    def stale(jobs, rc, c):
        for v in rc.values():
            v["data"]["created"] = bf.BEFORE

    def failed(jobs, rc, c):
        d = rc["first"]["data"]
        d["outcome"], d["verdict"], d["error"] = "job_failed", "FAIL", "ipc: the core refused the input"

    def wrong_image(jobs, rc, c):
        rc["first"]["data"]["request"]["image_b64"] = "<cond.png: 1 bytes, sha256 000000000000>"

    def no_guide_mode(jobs, rc, c):
        rc["guide"]["data"]["request"]["guide_mode"] = ""

    def legacy_route(jobs, rc, c):
        rc["first"]["data"]["result"]["execution_mode"] = "legacy"
        rc["first"]["data"]["execution_mode"] = "legacy"

    base = lambda **kw: dict(since=bf.FREEZE, **kw)
    return [
        base(name="green_conditioned_legs", receipts=_world(clips), expected_verdict="GREEN",
             description="first frame, first-and-last and guide legs, each with a frame resembling its input"),
        base(name="green_legacy_route_by_reason_is_not_red", receipts=_world(clips, legacy_route), expected_verdict="GREEN",
             description="a conditioned LTX leg on the legacy route (Z-411) passes on its own bars"),
        base(name="red_first_frame_is_another_picture", receipts=_world(clips, other_frame), expected_verdict="RED",
             description="the clip's first frame does not resemble the conditioning image"),
        base(name="no_receipt_leg_absent", receipts=_world(clips, absent), expected_verdict="NO RECEIPT",
             description="the first-and-last leg has no receipt"),
        base(name="no_receipt_older_than_freeze", receipts=_world(clips, stale), expected_verdict="NO RECEIPT",
             description="every receipt predates the freeze"),
        base(name="red_fail_receipt_with_passing_name", receipts=_world(clips, failed), expected_verdict="RED",
             description="a FAIL receipt whose file name says pass"),
        base(name="no_receipt_input_image_not_the_printed_one", receipts=_world(clips, wrong_image), expected_verdict="NO RECEIPT",
             description="the image on disk is not the one the receipt printed: no comparison is made"),
        base(name="no_receipt_guide_mode_not_named", receipts=_world(clips, no_guide_mode), expected_verdict="NO RECEIPT",
             description="a guide request that carries no guide mode matches no guide leg"),
    ]


try:
    FIXTURES = _build()
except Exception as _exc:
    FIXTURES = []
    FIXTURE_ERROR = str(_exc)
