"""CPU-only unit probe (Z-668 proof tooling, Cursor): the generation runner's ``--image-ref`` and ``--image-ref-size``.

Hygiene only. It proves what the runner SENDS and what it refuses before sending; it proves nothing about what the gateway's worker or the
engine does with a reference picture (that is the judged GPU proof, from a receipt that carries ``conditioning_inputs`` and the clip). The
field names, the cap and the size range are the gateway's own (``GenerateRequest.image_refs``, ``MAX_IMAGE_REFS``,
``image_refs_relative_size`` from 50 to 400), which group G compares with the runner, and the Studio's own default of 100.

No gateway, no GPU, no model. Run it with the project interpreter, because group G imports the gateway's own request model::

    backend\\.venv\\Scripts\\python.exe tools/ops/probe_runner_refs.py

  P  parse_image_ref_file() / parse_image_ref_size(): the picture kinds the Studio sends are in (any case), a missing file, a GIF or an empty name
     is refused by name; whole percents 50 to 400 are taken, 49, 401, a word and a fraction are refused naming the flag
  F  reference_payload_fields(): nothing given adds NOTHING; pictures keep their order and travel as data URLs of their own bytes; pictures with no
     size send 100 and a given size is sent as given; a size alone is sent alone; the receipt block names the set by count, bytes, names and sha256
     and the text shown never embeds the bytes
  G  the runner's cap and range are the gateway's own, the body the runner builds validates against GenerateRequest, and the gateway's own
     check_image_refs accepts it for FastH3 and answers 422 for another family (the runner pre-judges no family)
  W  the wiring in the source: the flags and their defaults, the payload update after the payload is built, the receipt block merge, the
     rejection-receipt condition (beside the guide fields' condition, which probe_runner_inputs pins), the cap check
  C  the CLI refuses a wrong-kind or missing picture, ten pictures and a size outside the range, each with exit 2 before anything is sent, naming the flag
  H  the runner's own main() on a command line with every wire call stubbed (nothing leaves the process): the POST body carries the pictures in
     order with the size, nothing else new; a run without the flags carries neither key and writes no receipt on a refusal (what it always did); a
     refused request that carries pictures leaves a ``*_rejected.json`` receipt that names them by sha256 and never holds the bytes; references,
     a guide clip and a start picture travel together
  M  mutants: each wrong runner below must fail at least one check of P, F, G, W or H, or the probe is not testing what it claims
       M1 pictures with no size send nothing     M2 the picture order reversed      M3 the cap widened to 10
       M4 the receipt drops the inputs           M5 a refused reference request leaves no receipt    M6 the size range widened to 500
       M7 only the first picture sent            M8 any file name accepted as a picture              M9 the size parsed as a float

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
MODEL = "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot"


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
        p = tmp / f"ref{i}{ext}"
        p.write_bytes(bytes([i + 1]) * (40 + i))
        files[f"r{i}"] = p
    (tmp / "UP.PNG").write_bytes(b"x")
    (tmp / "note.gif").write_bytes(b"GIF89a")
    (tmp / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + bytes(range(64)))
    files.update(up=tmp / "UP.PNG", gif=tmp / "note.gif", mp4=tmp / "clip.mp4")
    return files


def taken(fn, text):
    try:
        return fn(text), None
    except argparse.ArgumentTypeError as exc:
        return None, str(exc)
    except Exception as exc:                                    # noqa: BLE001 - anything but the argparse error is a bug a check names
        return None, f"UNEXPECTED {type(exc).__name__}: {exc}"


def group_p(R, tag="") -> list[bool]:
    with tempfile.TemporaryDirectory(prefix="probe_runner_refs_p_") as tmp:
        tmp = Path(tmp)
        files = make_files(tmp)
        good = [taken(R.parse_image_ref_file, str(files[k]))[0] for k in ("r0", "r1", "r2", "up")]
        ok1 = check(f"{tag}P1 a PNG, JPEG, WebP and an upper-case suffix are taken as given", all(g is not None for g in good), str(good))
        bad = [(str(files["gif"]), "not a PNG"), (str(files["mp4"]), "not a PNG"), (str(tmp / "none.png"), "no such file"), ("", "not a PNG")]
        wrong = []
        for text, keyword in bad:
            got, err = taken(R.parse_image_ref_file, text)
            if got is not None or err is None or err.startswith("UNEXPECTED") or keyword not in err or "--image-ref" not in err:
                wrong.append(f"{text!r}: got {got}, said {err!r}")
        ok2 = check(f"{tag}P2 a wrong kind, a missing file and an empty name are refused with argparse's own error naming the flag", not wrong,
                    "; ".join(wrong)[:300] or f"{len(bad)} values")
    spellings = [("50", 50), ("100", 100), ("400", 400), (" 150 ", 150), ("051", 51)]
    wrong = [f"{t!r} -> {taken(R.parse_image_ref_size, t)}" for t, w in spellings
             if taken(R.parse_image_ref_size, t)[0] != w or not isinstance(taken(R.parse_image_ref_size, t)[0], int)]
    ok3 = check(f"{tag}P3 whole percents from 50 to 400 are taken as ints, both bounds in", not wrong, "; ".join(wrong)[:300] or f"{len(spellings)} spellings")
    refuse = [("49", "outside"), ("401", "outside"), ("0", "outside"), ("-100", "outside"), ("abc", "not a whole"), ("1.5", "not a whole"), ("", "not a whole"),
              ("100.0", "not a whole")]
    wrong = []
    for text, keyword in refuse:
        got, err = taken(R.parse_image_ref_size, text)
        if got is not None or err is None or err.startswith("UNEXPECTED") or keyword not in err or "--image-ref-size" not in err:
            wrong.append(f"{text!r}: got {got}, said {err!r}")
    ok4 = check(f"{tag}P4 49, 401, 0, a negative, a word, a fraction and an empty value are refused, naming the flag", not wrong,
                "; ".join(wrong)[:300] or f"{len(refuse)} values")
    return [ok1, ok2, ok3, ok4]


def group_f(R, tag="") -> list[bool]:
    with tempfile.TemporaryDirectory(prefix="probe_runner_refs_f_") as tmp:
        files = make_files(Path(tmp))
        three = [str(files[k]) for k in ("r0", "r1", "r2")]
        raws = [files[k].read_bytes() for k in ("r0", "r1", "r2")]
        ok1 = check(f"{tag}F1 nothing given adds nothing at all (a run without the flags is the request it always was)",
                    R.reference_payload_fields([], None) == ({}, {}, {}))
        fields, shown, inputs = R.reference_payload_fields(three, None)
        urls = fields.get("image_refs", [])
        decoded = [base64.b64decode(u.split(",", 1)[1]) if isinstance(u, str) and "," in u else b"" for u in urls]
        ok2 = check(f"{tag}F2 pictures go in the order given, as data URLs of their own bytes, and with no size the size is 100",
                    decoded == raws and len(urls) == 3 and urls[0].startswith("data:image/png;base64,") and urls[1].startswith("data:image/jpeg;base64,")
                    and urls[2].startswith("data:image/webp;base64,") and fields.get("image_refs_relative_size") == 100
                    and sorted(fields) == ["image_refs", "image_refs_relative_size"],
                    f"keys={sorted(fields)} size={fields.get('image_refs_relative_size')!r} urls={[u[:22] for u in urls]}")
        ok3 = check(f"{tag}F3 a given size is sent as given (150 stays 150, 50 stays 50)",
                    R.reference_payload_fields(three[:1], 150)[0].get("image_refs_relative_size") == 150
                    and R.reference_payload_fields(three[:1], 50)[0].get("image_refs_relative_size") == 50)
        block = inputs.get("image_refs", {})
        want = sha("\n".join(sha(r) for r in raws).encode("ascii"))
        ok4 = check(f"{tag}F4 the receipt block names the set by count, bytes, every name in order, the end hashes and one hash over the ordered set",
                    block.get("count") == 3 and block.get("bytes") == sum(len(r) for r in raws) and block.get("names") == ["ref0.png", "ref1.jpg", "ref2.webp"]
                    and block.get("sha256_first") == sha(raws[0]) and block.get("sha256_last") == sha(raws[2]) and block.get("sha256_of_hashes") == want
                    and block.get("sent_as") == "image_refs" and block.get("relative_size") == 100, str(block)[:300])
        flat = json.dumps(shown)
        ok5 = check(f"{tag}F5 the console and receipt text name the pictures and never embed them",
                    "base64" not in flat and "ref0.png" in flat and "ref2.webp" in flat and shown.get("image_refs_relative_size") == 100, flat[:200])
        sf, ss, si = R.reference_payload_fields([], 200)
        ok6 = check(f"{tag}F6 a size alone is sent alone (the gateway decides), and the pictures key stays absent",
                    sf == {"image_refs_relative_size": 200} and "image_refs" not in si and si.get("image_refs_relative_size", {}).get("pictures") == 0, f"{sf} {si}")
    return [ok1, ok2, ok3, ok4, ok5, ok6]


def group_g(R, tag="") -> list[bool]:
    sys.path.insert(0, str(ROOT / "backend"))
    try:
        import app.main as gw
        from fastapi import HTTPException
        from pydantic import ValidationError
        field = gw.GenerateRequest.model_fields["image_refs_relative_size"]
        bounds = {type(m).__name__: m for m in field.metadata}
        lo = getattr(bounds.get("Ge"), "ge", None)
        hi = getattr(bounds.get("Le"), "le", None)
    except Exception as exc:                                    # noqa: BLE001
        return [check(f"{tag}G1 the runner agrees with the gateway's own request model", False,
                      f"the gateway module did not import ({type(exc).__name__}: {exc}); run this probe with backend\\.venv\\Scripts\\python.exe")]
    ok1 = check(f"{tag}G1 the runner's picture cap is the gateway's MAX_IMAGE_REFS", R.IMAGE_REFS_MAX == gw.MAX_IMAGE_REFS, f"runner {R.IMAGE_REFS_MAX} gateway {gw.MAX_IMAGE_REFS}")
    ok2 = check(f"{tag}G2 the runner's size range is the request field's own bounds", (lo, hi) == tuple(R.IMAGE_REF_SIZE_RANGE), f"runner {R.IMAGE_REF_SIZE_RANGE} gateway {(lo, hi)}")
    with tempfile.TemporaryDirectory(prefix="probe_runner_refs_g_") as tmp:
        files = make_files(Path(tmp))
        fields = {**R.reference_payload_fields([str(files["r0"]), str(files["r1"])], None)[0]}
        try:
            req = gw.GenerateRequest(model_id="m", prompt="p", **fields)
            ok = req.image_refs == fields["image_refs"] and req.image_refs_relative_size == 100
            detail = "accepted"
        except ValidationError as exc:
            req, ok, detail = None, False, f"the gateway's request model refused the runner's body: {str(exc)[:200]}"
        ok3 = check(f"{tag}G3 the body the runner builds validates against GenerateRequest and keeps both fields as sent", ok, detail)
        try:
            gw.check_image_refs(req, {"engine_family": "h3_fasth3_omni"})
            took = True
        except Exception as exc:                                # noqa: BLE001
            took = False
        try:
            gw.check_image_refs(req, {"engine_family": "ltx25_uncensored"})
            refused_other = False
            status = None
        except HTTPException as exc:
            refused_other, status = True, exc.status_code
        ok4 = check(f"{tag}G4 the gateway's own check accepts the runner's body for FastH3 and answers 422 for another family",
                    took and refused_other and status == 422, f"fasth3 accepted={took}; ltx refused={refused_other} status={status}")
    return [ok1, ok2, ok3, ok4]


def group_w(src: str, tag="") -> list[bool]:
    flags = ['"--image-ref"', '"--image-ref-size"']
    ok1 = check(f"{tag}W1 the two flags exist", all(f in src for f in flags))
    i_r = src.find('"--image-ref"')
    i_s = src.find('"--image-ref-size"')
    ok2 = check(f"{tag}W2 the flags default to nothing (an empty list, no size)",
                'action="append", default=[], type=parse_image_ref_file' in src[i_r:i_r + 120] and "default=None, type=parse_image_ref_size" in src[i_s:i_s + 120])
    i_payload = src.find('payload = {"model_id": args.model')
    i_update = src.find("payload.update(_ref_fields)")
    i_tag = src.find("tag = args.tag or re.sub")
    ok3 = check(f"{tag}W3 the reference fields join the payload after it is built and before the run's tag is made", 0 < i_payload < i_update < i_tag,
                f"payload@{i_payload} update@{i_update} tag@{i_tag}")
    ok4 = check(f"{tag}W4 the receipt block takes the reference inputs", "_conditioning_inputs = {**_conditioning_inputs, **_ref_inputs}" in src)
    ok5 = check(f"{tag}W5 a refused request that carries a reference leaves a receipt, beside the guide condition probe_runner_inputs pins",
                "or _ref_fields or _guide_fields or accept_released" in src)
    body = src.split("def reference_payload_fields", 1)[1].split("\ndef ", 1)[0] if "def reference_payload_fields" in src else ""
    code = body.split('"""', 2)[2] if body.count('"""') >= 2 else body
    ok6 = check(f"{tag}W6 no family or model name is pre-judged in the helper (the gateway decides)",
                bool(code) and all(w not in code.lower() for w in ("ltx", "h3", "family", "model_id", "uncensored", "wan", "fasth3")))
    ok7 = check(f"{tag}W7 the cap is checked before anything is sent", "if len(args.image_ref) > IMAGE_REFS_MAX:" in src and src.find("if len(args.image_ref) > IMAGE_REFS_MAX:") < src.find("return asyncio.run(run(args))"))
    return [ok1, ok2, ok3, ok4, ok5, ok6, ok7]


def group_c() -> None:
    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="probe_runner_refs_c_") as tmp:
        tmp = Path(tmp)
        files = make_files(tmp)
        many = []
        for _ in range(10):
            many += ["--image-ref", str(files["r0"])]
        cases = [("a missing picture", ["--image-ref", str(tmp / "none.png")], "--image-ref"),
                 ("a GIF as a picture", ["--image-ref", str(files["gif"])], "--image-ref"),
                 ("a video as a picture", ["--image-ref", str(files["mp4"])], "--image-ref"),
                 ("a size below the range", ["--image-ref", str(files["r0"]), "--image-ref-size", "49"], "--image-ref-size"),
                 ("a size above the range", ["--image-ref", str(files["r0"]), "--image-ref-size", "401"], "--image-ref-size"),
                 ("a size that is a word", ["--image-ref-size", "big"], "--image-ref-size"),
                 ("ten pictures", many, "--image-ref")]
        rows = []
        for name, extra, flag in cases:
            r = subprocess.run([py, str(RUNNER), "--model", "x", *extra], capture_output=True, text=True, timeout=60)
            rows.append((name, r.returncode, flag in r.stderr))
        check("C1 the CLI refuses each of these with exit 2 before anything is sent, naming the flag", all(rc == 2 and named for _, rc, named in rows), str(rows))


def group_h(R, tag="") -> list[bool]:
    base = ["--model", MODEL, "--resolution", "832x512", "--frames", "17", "--steps", "8", "--seed", "424242"]
    with tempfile.TemporaryDirectory(prefix="probe_runner_refs_h_") as tmp:
        tmp = Path(tmp)
        files = make_files(tmp)
        raws = [files[k].read_bytes() for k in ("r0", "r1", "r2")]

        def case(name: str, extra: list[str]) -> dict:
            return capture(R, base + extra + ["--tag", name], tmp / name, reply=REFUSAL, status=422)

        def body(c): return c["posts"][0][1] if len(c["posts"]) == 1 else {}
        def receipt(c): return json.loads(c["receipts"][0].read_text(encoding="utf-8")) if len(c["receipts"]) == 1 else {}

        refs = [x for k in ("r0", "r1", "r2") for x in ("--image-ref", str(files[k]))]
        three = case("h1", refs)
        b = body(three)
        urls = b.get("image_refs") or []
        decoded = [base64.b64decode(u.split(",", 1)[1]) if isinstance(u, str) and "," in u else b"" for u in urls]
        ok1 = check(f"{tag}H1 three --image-ref: one POST with image_refs in order and image_refs_relative_size 100, and no other new key",
                    len(three["posts"]) == 1 and decoded == raws and b.get("image_refs_relative_size") == 100
                    and not ({"guide_frames", "guide_mode", "continue_video_b64", "image_b64", "image_end_b64"} & set(b)), f"keys={sorted(b)} n={len(urls)}")
        r = receipt(three)
        shown = json.dumps(r.get("request") or {})
        blk = (r.get("conditioning_inputs") or {}).get("image_refs") or {}
        ok2 = check(f"{tag}H2 its refusal leaves one *_rejected.json receipt that names the pictures by sha256, holds no bytes and records the block",
                    len(three["receipts"]) == 1 and three["receipts"][0].name.endswith("_h1_rejected.json") and "base64" not in shown
                    and blk.get("count") == 3 and blk.get("sha256_first") == sha(raws[0]) and blk.get("names") == ["ref0.png", "ref1.jpg", "ref2.webp"]
                    and (r.get("request") or {}).get("image_refs_relative_size") == 100,
                    f"receipts={[p.name for p in three['receipts']]} block={str(blk)[:160]}")
        sized = case("h2", ["--image-ref", str(files["r0"]), "--image-ref-size", "250"])
        b = body(sized)
        ok3 = check(f"{tag}H3 a given size travels as given with one picture", len(b.get("image_refs") or []) == 1 and b.get("image_refs_relative_size") == 250,
                    f"keys={sorted(b)} size={b.get('image_refs_relative_size')!r}")
        plain = case("h3", [])
        b = body(plain)
        ok4 = check(f"{tag}H4 a run WITHOUT the flags sends neither key and writes no receipt on a refusal (what it always did)",
                    len(plain["posts"]) == 1 and not ({"image_refs", "image_refs_relative_size"} & set(b)) and plain["receipts"] == [] and plain["code"] == 3,
                    f"keys={sorted(b)} receipts={[p.name for p in plain['receipts']]} code={plain['code']}")
        everything = case("h4", ["--image-ref", str(files["r1"]), "--guide-frame", str(files["r0"]), "--guide-frame", str(files["r2"]), "--image", str(files["r2"])])
        b = body(everything)
        r = receipt(everything)
        ci = r.get("conditioning_inputs") or {}
        ok5 = check(f"{tag}H5 references, a guide clip and a start picture travel together, and the receipt records all three blocks",
                    len(b.get("image_refs") or []) == 1 and len(b.get("guide_frames") or []) == 2 and str(b.get("image_b64", "")).startswith("data:image/webp;base64,")
                    and b.get("image_refs_relative_size") == 100 and {"image_start", "guide_frames", "image_refs"} <= set(ci), f"keys={sorted(b)} blocks={sorted(ci)}")
        alone = case("h5", ["--image-ref-size", "75"])
        b = body(alone)
        r = receipt(alone)
        ok6 = check(f"{tag}H6 a size alone sends only image_refs_relative_size, and its refusal leaves a receipt that records it",
                    sorted(set(b) & {"image_refs", "image_refs_relative_size"}) == ["image_refs_relative_size"] and b.get("image_refs_relative_size") == 75
                    and len(alone["receipts"]) == 1 and (r.get("request") or {}).get("image_refs_relative_size") == 75, f"keys={sorted(b)} receipts={len(alone['receipts'])}")
    return [ok1, ok2, ok3, ok4, ok5, ok6]


def run_mutants(src: str) -> None:
    global QUIET
    mutants = {
        "M1 pictures with no size send nothing": ("use = IMAGE_REF_SIZE_DEFAULT if size is None else size", "use = size"),
        "M2 the picture order reversed": ("paths = [Path(r) for r in refs]", "paths = [Path(r) for r in reversed(refs)]"),
        "M3 the cap widened to 10": ("IMAGE_REFS_MAX = 9 ", "IMAGE_REFS_MAX = 10 "),
        "M4 the receipt drops the inputs": ("        _conditioning_inputs = {**_conditioning_inputs, **_ref_inputs}\n", ""),
        "M5 a refused reference request leaves no receipt": ("or _ref_fields or _guide_fields or accept_released", "or _guide_fields or accept_released"),
        "M6 the size range widened to 500": ("IMAGE_REF_SIZE_RANGE = (50, 400) ", "IMAGE_REF_SIZE_RANGE = (50, 500) "),
        "M7 only the first picture sent": ('fields["image_refs"] = [picture_data_url(p) for p in paths]', 'fields["image_refs"] = [picture_data_url(p) for p in paths][:1]'),
        "M8 any file name accepted as a picture": ("""raise argparse.ArgumentTypeError(f"--image-ref {text!r}: not a PNG, JPEG or WebP file name")""", "pass"),
        "M9 the size parsed as a float": ("value = int(str(text).strip())\n    except ValueError:\n        raise argparse.ArgumentTypeError(f\"--image-ref-size", "value = float(str(text).strip())\n    except ValueError:\n        raise argparse.ArgumentTypeError(f\"--image-ref-size"),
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
    src = RUNNER.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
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
    print(f"probe_runner_refs: {len(failed)} failures of {len(RESULTS)}" if failed else f"probe_runner_refs: all {len(RESULTS)} green")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
