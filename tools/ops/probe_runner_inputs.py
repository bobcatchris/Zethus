"""CPU-only unit probe (Z-665, Cursor): the generation runner's ``--guide-frame``, ``--guide-mode`` and ``--continue-video``.

Hygiene only. It proves what the runner SENDS and what it refuses before sending; it proves nothing about what a worker or an engine does
with a control picture, a guide mode or a start video (that is the judged GPU proof, from a receipt that carries ``conditioning_inputs`` and
the clip). The field names and shapes are the Studio's own, read off the request it posted in Temp/cursor/r3/z665_capture_after_held.json
and the gateway's own request model, which group G compares with the runner.

No gateway, no GPU, no model. Run it with the project interpreter, because group G imports the gateway's own request model::

    backend\\.venv\\Scripts\\python.exe tools/ops/probe_runner_inputs.py

  P  parse_picture_file() / parse_video_file(): the kinds the Studio sends are in (any case), a missing file or another kind is refused by name
  F  guide_payload_fields(): nothing given adds NOTHING; frames keep their order; frames with no mode send VG, a given mode is sent as given;
     a start video is a data URL that decodes to the file; the receipt block names each input by count, size and sha256 and never embeds it
  G  the runner's letters, its frame cap and its body agree with the gateway's own GenerateRequest and MAX_GUIDE_FRAMES
  W  the wiring in the source: the flags and their defaults, the payload update after the payload is built, the receipt block merge, the
     rejection-receipt condition
  C  the CLI refuses a mode with no frames, a missing or wrong-kind picture, a wrong-kind video and more frames than the gateway takes,
     each with exit 2 before anything is sent, naming the flag
  H  the runner's own main() on a command line with every wire call stubbed (nothing leaves the process): the POST body carries the frames in
     order with their mode, the start video, and the start picture beside them; a run without the flags carries none of the three keys and
     writes no receipt on a refusal (what it always did); a refused request that carries one of them leaves a ``*_rejected.json`` receipt that
     names it by sha256 and never holds the bytes
  M  mutants: each wrong runner below must fail at least one check of P, F, G, W or H, or the probe is not testing what it claims
       M1 frames with no mode send ""     M2 the frame order reversed        M3 the start video sent without the data: prefix
       M4 the receipt drops the inputs    M5 a refused guide request leaves no receipt     M6 the frame cap widened to 65
       M7 an extra guide letter           M8 the receipt's request embeds the video        M9 any file name accepted as a picture

Exit: 0 all green, 1 any failure.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNNER = HERE / "run_generation_test.py"
sys.path.insert(0, str(HERE))

from probe_runner_denoise import capture, load_from_source          # noqa: E402 - the stub harness that runs the runner's own main()

RESULTS: list[tuple[str, bool, str]] = []
QUIET = False        # set while a mutant is judged: its own failures are the expected result, not output
REFUSAL = json.dumps({"detail": "probe stub: refused"}).encode()


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    if not QUIET:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    return bool(ok)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_files(tmp: Path) -> dict:
    """Small stand-in files; the bytes differ per file so an order or content mistake shows."""
    files = {}
    for i, ext in enumerate((".png", ".jpg", ".webp")):
        p = tmp / f"frame{i}{ext}"
        p.write_bytes(bytes([i + 1]) * (40 + i))
        files[f"f{i}"] = p
    (tmp / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + bytes(range(64)))
    (tmp / "clip.webm").write_bytes(b"\x1aE\xdf\xa3" + bytes(range(32)))
    (tmp / "clip.MOV").write_bytes(b"\x00\x00\x00\x14ftypqt  " + bytes(range(16)))
    (tmp / "note.gif").write_bytes(b"GIF89a")
    files.update(mp4=tmp / "clip.mp4", webm=tmp / "clip.webm", mov=tmp / "clip.MOV", gif=tmp / "note.gif")
    return files


def refused(fn, text):
    try:
        return fn(text), None
    except argparse.ArgumentTypeError as exc:
        return None, str(exc)
    except Exception as exc:                                    # noqa: BLE001 - anything but the argparse error is a bug a check names
        return None, f"UNEXPECTED {type(exc).__name__}: {exc}"


def group_p(R, tag="") -> list[bool]:
    with tempfile.TemporaryDirectory(prefix="probe_runner_inputs_p_") as tmp:
        files = make_files(Path(tmp))
        (Path(tmp) / "UP.PNG").write_bytes(b"x")
        good = [refused(R.parse_picture_file, str(files[k]))[0] for k in ("f0", "f1", "f2")] + [refused(R.parse_picture_file, str(Path(tmp) / "UP.PNG"))[0]]
        ok1 = check(f"{tag}P1 a PNG, JPEG, WebP and an upper-case suffix are taken as given", all(g is not None for g in good), str(good))
        bad = [(str(files["gif"]), "not a PNG"), (str(files["mp4"]), "not a PNG"), (str(Path(tmp) / "none.png"), "no such file"), ("", "not a PNG")]
        wrong = []
        for text, keyword in bad:
            got, err = refused(R.parse_picture_file, text)
            if got is not None or err is None or err.startswith("UNEXPECTED") or keyword not in err or "--guide-frame" not in err:
                wrong.append(f"{text!r}: got {got}, said {err!r}")
        ok2 = check(f"{tag}P2 a wrong kind, a missing file and an empty name are refused with argparse's own error naming the flag", not wrong, "; ".join(wrong)[:300] or f"{len(bad)} values")
        vgood = [refused(R.parse_video_file, str(files[k]))[0] for k in ("mp4", "webm", "mov")]
        ok3 = check(f"{tag}P3 an MP4, a WebM and an upper-case MOV are taken", all(g is not None for g in vgood), str(vgood))
        vbad = [(str(files["f0"]), "not an MP4"), (str(Path(tmp) / "none.mp4"), "no such file"), ("", "not an MP4")]
        wrong = []
        for text, keyword in vbad:
            got, err = refused(R.parse_video_file, text)
            if got is not None or err is None or err.startswith("UNEXPECTED") or keyword not in err or "--continue-video" not in err:
                wrong.append(f"{text!r}: got {got}, said {err!r}")
        ok4 = check(f"{tag}P4 a picture, a missing file and an empty name are refused as a video, naming the flag", not wrong, "; ".join(wrong)[:300] or f"{len(vbad)} values")
    return [ok1, ok2, ok3, ok4]


def group_f(R, tag="") -> list[bool]:
    with tempfile.TemporaryDirectory(prefix="probe_runner_inputs_f_") as tmp:
        files = make_files(Path(tmp))
        three = [str(files[k]) for k in ("f0", "f1", "f2")]
        ok1 = check(f"{tag}F1 nothing given adds nothing at all (a run without the flags is the request it always was)", R.guide_payload_fields([], "", "") == ({}, {}, {}))
        fields, shown, inputs = R.guide_payload_fields(three, "", "")
        raws = [files[k].read_bytes() for k in ("f0", "f1", "f2")]
        urls = fields.get("guide_frames", [])
        decoded = [base64.b64decode(u.split(",", 1)[1]) if isinstance(u, str) and "," in u else b"" for u in urls]
        ok2 = check(f"{tag}F2 frames go in the order given, as data URLs of their own bytes, and with no mode the mode is VG",
                    decoded == raws and all(u.startswith(("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")) for u in urls)
                    and urls[0].startswith("data:image/png") and urls[1].startswith("data:image/jpeg") and urls[2].startswith("data:image/webp")
                    and fields.get("guide_mode") == "VG" and sorted(fields) == ["guide_frames", "guide_mode"],
                    f"keys={sorted(fields)} mode={fields.get('guide_mode')!r} urls={[u[:22] for u in urls]}")
        ok3 = check(f"{tag}F3 a given mode is sent as given (V stays V)", R.guide_payload_fields(three[:1], "V", "")[0].get("guide_mode") == "V")
        block = inputs.get("guide_frames", {})
        want = sha("\n".join(sha(r) for r in raws).encode("ascii"))
        ok4 = check(f"{tag}F4 the receipt block names the frames by count, bytes, first and last file and sha256, and one hash over the ordered set",
                    block.get("count") == 3 and block.get("bytes") == sum(len(r) for r in raws) and block.get("first") == "frame0.png" and block.get("last") == "frame2.webp"
                    and block.get("sha256_first") == sha(raws[0]) and block.get("sha256_last") == sha(raws[2]) and block.get("sha256_of_hashes") == want
                    and block.get("sent_as") == "guide_frames" and block.get("mode") == "VG", str(block)[:300])
        flat = json.dumps(shown)
        ok5 = check(f"{tag}F5 the console and receipt text name the frames and never embed them", "base64" not in flat and "frame0.png" in flat and "frame2.webp" in flat, flat[:200])
        vf, vs, vi = R.guide_payload_fields([], "", str(files["mp4"]))
        raw = files["mp4"].read_bytes()
        url = vf.get("continue_video_b64", "")
        ok6 = check(f"{tag}F6 a start video is one data URL that decodes to the file, and the frame keys stay absent",
                    url.startswith("data:video/mp4;base64,") and base64.b64decode(url.split(",", 1)[1]) == raw and sorted(vf) == ["continue_video_b64"]
                    and vi.get("continue_video", {}).get("sha256") == sha(raw) and vi["continue_video"].get("sent_as") == "continue_video_b64"
                    and "base64" not in json.dumps(vs), f"keys={sorted(vf)} url={url[:30]!r} shown={vs}")
        wf = R.guide_payload_fields([], "", str(files["webm"]))[0].get("continue_video_b64", "")
        mf = R.guide_payload_fields([], "", str(files["mov"]))[0].get("continue_video_b64", "")
        ok7 = check(f"{tag}F7 a WebM and a MOV carry their own media type", wf.startswith("data:video/webm;base64,") and mf.startswith("data:video/quicktime;base64,"), f"{wf[:26]!r} {mf[:30]!r}")
    return [ok1, ok2, ok3, ok4, ok5, ok6, ok7]


def group_g(R, tag="") -> list[bool]:
    sys.path.insert(0, str(ROOT / "backend"))
    try:
        import app.main as gw
        from pydantic import ValidationError
        letters = set(gw.GenerateRequest.model_fields["guide_mode"].annotation.__args__)
    except Exception as exc:                                    # noqa: BLE001
        return [check(f"{tag}G1 the runner agrees with the gateway's own request model", False,
                      f"the gateway module did not import ({type(exc).__name__}: {exc}); run this probe with backend\\.venv\\Scripts\\python.exe")]
    ok1 = check(f"{tag}G1 the runner's guide letters are the gateway's own, less the empty one", set(R.GUIDE_MODES) | {""} == letters, f"runner {sorted(R.GUIDE_MODES)} gateway {sorted(letters)}")
    ok2 = check(f"{tag}G2 the runner's frame cap is the gateway's MAX_GUIDE_FRAMES", R.GUIDE_FRAMES_MAX == gw.MAX_GUIDE_FRAMES, f"runner {R.GUIDE_FRAMES_MAX} gateway {gw.MAX_GUIDE_FRAMES}")
    with tempfile.TemporaryDirectory(prefix="probe_runner_inputs_g_") as tmp:
        files = make_files(Path(tmp))
        fields = {**R.guide_payload_fields([str(files["f0"]), str(files["f1"])], "", str(files["mp4"]))[0]}
        try:
            req = gw.GenerateRequest(model_id="m", prompt="p", **fields)
            ok = req.guide_frames == fields["guide_frames"] and req.guide_mode == "VG" and req.continue_video_b64 == fields["continue_video_b64"]
            detail = "accepted"
        except ValidationError as exc:
            ok, detail = False, f"the gateway's request model refused the runner's body: {str(exc)[:200]}"
        ok3 = check(f"{tag}G3 the body the runner builds validates against GenerateRequest and keeps the three fields as sent", ok, detail)
    return [ok1, ok2, ok3]


def group_w(src: str, tag="") -> list[bool]:
    flags = ['"--guide-frame"', '"--guide-mode"', '"--continue-video"']
    ok1 = check(f"{tag}W1 the three flags exist", all(f in src for f in flags))
    i_gf = src.find('"--guide-frame"')
    i_gm = src.find('"--guide-mode"')
    i_cv = src.find('"--continue-video"')
    ok2 = check(f"{tag}W2 the flags default to nothing (an empty list, no mode, no video)",
                "action=\"append\", default=[], type=parse_picture_file" in src[i_gf:i_gf + 120] and 'default="", choices=("",) + GUIDE_MODES' in src[i_gm:i_gm + 120]
                and "default=None, type=parse_video_file" in src[i_cv:i_cv + 120])
    i_payload = src.find('payload = {"model_id": args.model')
    i_update = src.find("payload.update(_guide_fields)")
    i_tag = src.find("tag = args.tag or re.sub")
    ok3 = check(f"{tag}W3 the guide fields join the payload after it is built and before the run's tag is made", 0 < i_payload < i_update < i_tag, f"payload@{i_payload} update@{i_update} tag@{i_tag}")
    ok4 = check(f"{tag}W4 the receipt block takes the guide inputs", "_conditioning_inputs = {**_conditioning_inputs, **_guide_inputs}" in src)
    ok5 = check(f"{tag}W5 a refused request that carries a guide input leaves a receipt (the condition names it)", "or _guide_fields or accept_released" in src)
    body = src.split("def guide_payload_fields", 1)[1].split("\ndef ", 1)[0] if "def guide_payload_fields" in src else ""
    code = body.split('"""', 2)[2] if body.count('"""') >= 2 else body
    ok6 = check(f"{tag}W6 no family or model name is pre-judged in the helper (the gateway decides)", bool(code) and all(w not in code.lower() for w in ("ltx", "h3", "family", "model_id", "uncensored", "wan")))
    return [ok1, ok2, ok3, ok4, ok5, ok6]


def group_c() -> None:
    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="probe_runner_inputs_c_") as tmp:
        files = make_files(Path(tmp))
        many = []
        for i in range(65):
            many += ["--guide-frame", str(files["f0"])]
        cases = [("a mode with no frames", ["--guide-mode", "VG"], "--guide-mode"),
                 ("a missing picture", ["--guide-frame", str(Path(tmp) / "none.png")], "--guide-frame"),
                 ("a GIF as a picture", ["--guide-frame", str(files["gif"])], "--guide-frame"),
                 ("a PNG as a video", ["--continue-video", str(files["f0"])], "--continue-video"),
                 ("a missing video", ["--continue-video", str(Path(tmp) / "none.mp4")], "--continue-video"),
                 ("a letter the gateway does not have", ["--guide-frame", str(files["f0"]), "--guide-mode", "G"], "--guide-mode"),
                 ("65 frames", many, "--guide-frame")]
        rows = []
        for name, extra, flag in cases:
            r = subprocess.run([py, str(RUNNER), "--model", "x", *extra], capture_output=True, text=True, timeout=60)
            rows.append((name, r.returncode, flag in r.stderr))
        check("C1 the CLI refuses each of these with exit 2 before anything is sent, naming the flag", all(rc == 2 and named for _, rc, named in rows), str(rows))


def group_h(R, tag="") -> list[bool]:
    base = ["--model", "ltx25_uncensored_v1.1-Q6_K", "--resolution", "832x512", "--frames", "17", "--steps", "8", "--seed", "424242"]
    with tempfile.TemporaryDirectory(prefix="probe_runner_inputs_h_") as tmp:
        tmp = Path(tmp)
        files = make_files(tmp)
        raws = [files[k].read_bytes() for k in ("f0", "f1", "f2")]

        def case(name: str, extra: list[str]) -> dict:
            return capture(R, base + extra + ["--tag", name], tmp / name, reply=REFUSAL, status=422)

        def body(c): return c["posts"][0][1] if len(c["posts"]) == 1 else {}
        def receipt(c): return json.loads(c["receipts"][0].read_text(encoding="utf-8")) if len(c["receipts"]) == 1 else {}

        g = [x for k in ("f0", "f1", "f2") for x in ("--guide-frame", str(files[k]))]
        clip = case("h1", g)
        b = body(clip)
        urls = b.get("guide_frames") or []
        decoded = [base64.b64decode(u.split(",", 1)[1]) if isinstance(u, str) and "," in u else b"" for u in urls]
        ok1 = check(f"{tag}H1 three --guide-frame: one POST with guide_frames in order and guide_mode VG, and no other new key",
                    len(clip["posts"]) == 1 and decoded == raws and b.get("guide_mode") == "VG" and "continue_video_b64" not in b and "image_b64" not in b,
                    f"keys={sorted(b)} n={len(urls)}")
        r = receipt(clip)
        shown = json.dumps(r.get("request") or {})
        blk = (r.get("conditioning_inputs") or {}).get("guide_frames") or {}
        ok2 = check(f"{tag}H2 its refusal leaves one *_rejected.json receipt that names the frames by sha256, holds no bytes and records the block",
                    len(clip["receipts"]) == 1 and clip["receipts"][0].name.endswith("_h1_rejected.json") and "base64" not in shown
                    and blk.get("count") == 3 and blk.get("sha256_first") == sha(raws[0]) and (r.get("request") or {}).get("guide_mode") == "VG",
                    f"receipts={[p.name for p in clip['receipts']]} block={str(blk)[:160]}")
        everything = case("h2", g[:2] + ["--guide-mode", "V", "--continue-video", str(files["mp4"]), "--image", str(files["f2"])])
        b = body(everything)
        ok3 = check(f"{tag}H3 frames with mode V, a start video and a start picture travel together as sent",
                    b.get("guide_mode") == "V" and len(b.get("guide_frames") or []) == 1 and str(b.get("continue_video_b64", "")).startswith("data:video/mp4;base64,")
                    and str(b.get("image_b64", "")).startswith("data:image/webp;base64,"), f"keys={sorted(b)} mode={b.get('guide_mode')!r}")
        r = receipt(everything)
        ci = r.get("conditioning_inputs") or {}
        ok4 = check(f"{tag}H4 that receipt records all three inputs under conditioning_inputs",
                    {"image_start", "guide_frames", "continue_video"} <= set(ci) and ci["continue_video"].get("sha256") == sha(files["mp4"].read_bytes()),
                    f"blocks={sorted(ci)}")
        plain = case("h3", [])
        b = body(plain)
        ok5 = check(f"{tag}H5 a run WITHOUT the flags sends none of the three keys and writes no receipt on a refusal (what it always did)",
                    len(plain["posts"]) == 1 and not ({"guide_frames", "guide_mode", "continue_video_b64"} & set(b)) and plain["receipts"] == [] and plain["code"] == 3,
                    f"keys={sorted(b)} receipts={[p.name for p in plain['receipts']]} code={plain['code']}")
        vid = case("h4", ["--continue-video", str(files["mp4"])])
        b = body(vid)
        r = receipt(vid)
        ok6 = check(f"{tag}H6 a start video alone sends only continue_video_b64 (no guide_mode), and its refusal leaves a receipt naming it by sha256",
                    sorted(set(b) & {"guide_frames", "guide_mode", "continue_video_b64"}) == ["continue_video_b64"] and len(vid["receipts"]) == 1
                    and (r.get("request") or {}).get("continue_video_b64", "").startswith("<clip.mp4: ") and "base64" not in json.dumps(r.get("request") or {}),
                    f"keys={sorted(b)} request={ (r.get('request') or {}).get('continue_video_b64')!r}")
    return [ok1, ok2, ok3, ok4, ok5, ok6]


def run_mutants(src: str) -> None:
    global QUIET
    mutants = {
        "M1 frames with no mode send an empty mode": ("use = mode or GUIDE_MODE_DEFAULT", "use = mode"),
        "M2 the frame order reversed": ("paths = [Path(f) for f in frames]", "paths = [Path(f) for f in reversed(frames)]"),
        "M3 the start video sent without the data: prefix": ("""return f"data:{VIDEO_KINDS.get(path.suffix.lower(), 'video/mp4')};base64," + base64""", """return "" + base64"""),
        "M4 the receipt drops the inputs": ("        _conditioning_inputs = {**_conditioning_inputs, **_guide_inputs}\n", ""),
        "M5 a refused guide request leaves no receipt": ("or _guide_fields or accept_released", "or accept_released"),
        "M6 the frame cap widened to 65": ("GUIDE_FRAMES_MAX = 64 ", "GUIDE_FRAMES_MAX = 65 "),
        "M7 an extra guide letter": ('GUIDE_MODES = ("V", "VG") ', 'GUIDE_MODES = ("V", "VG", "G") '),
        "M8 the receipt's request embeds the video": ("""shown["continue_video_b64"] = f"<{clip.name}: {len(raw)} bytes, sha256 {hashlib.sha256(raw).hexdigest()[:12]}>\"""",
                                                      """shown["continue_video_b64"] = fields["continue_video_b64"]"""),
        "M9 any file name accepted as a picture": ("if path.suffix.lower() not in PICTURE_SUFFIXES:", "if False:"),
    }
    for name, (old, new) in mutants.items():
        if old not in src:
            check(f"{name} is catchable", False, "the text this mutant replaces is not in the runner (the probe is stale)")
            continue
        msrc = src.replace(old, new, 1)
        before = len(RESULTS)
        mod = load_from_source(msrc, "mutant")
        QUIET = True
        try:
            outcomes = group_p(mod, "mutant ") + group_f(mod, "mutant ") + group_g(mod, "mutant ") + group_w(msrc, "mutant ") + group_h(mod, "mutant ")
        finally:
            QUIET = False
        del RESULTS[before:]
        check(f"{name}: at least one check goes RED on it", any(o is False for o in outcomes), f"{outcomes.count(False)} of {len(outcomes)} checks failed")


def main() -> int:
    src = RUNNER.read_text(encoding="utf-8", errors="replace")
    import run_generation_test as R
    check("importing the runner does not pull in torch (a gateway-side tool)", "torch" not in sys.modules)
    group_p(R)
    group_f(R)
    group_g(R)
    group_w(src)
    group_h(R)
    group_c()
    run_mutants(src)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print()
    print(f"probe_runner_inputs: {len(failed)} failures of {len(RESULTS)}" if failed else f"probe_runner_inputs: all {len(RESULTS)} green")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
