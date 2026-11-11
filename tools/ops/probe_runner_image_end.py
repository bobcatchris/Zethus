"""CPU-only unit probe (Z-407, msg-219 s7): the runner's ``--image-end`` last-frame input.

Pins the real code path in `run_generation_test.py` against a STUB gateway answer - no gateway, no GPU,
no card: `image_payload_fields` builds the payload fields, the shown redaction and the receipt's
``conditioning_inputs`` from two real temp files, and `rejection_receipt` records a stubbed refusal
(the sentence a family that takes no last frame returns) as the answer, with both inputs still named.

``--self-test`` proves the checks are load-bearing (the rule every mutated probe here follows): it
imports mutated COPIES of the runner under other names and requires each mutant to flip its target
check red - m1 loses the ``image_end_b64`` field, m2 truncates the recorded sha256, m3 masks the
gateway's refusal sentence behind a generic dispatch failure. A mutant that stays green is the
probe's own failure, not a pass.

    python tools/ops/probe_runner_image_end.py [--self-test]
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def main() -> int:
    import run_generation_test as R

    check("importing the runner does not pull in torch (gateway-side tool)",
          "torch" not in sys.modules)

    # Two real temp pictures, bytes the probe chooses so the hashes are known.
    start_bytes = b"\x89PNG\r\n\x1a\n start frame bytes"
    end_bytes = b"\x89PNG\r\n\x1a\n end frame bytes"
    with tempfile.TemporaryDirectory() as td:
        start = Path(td) / "first_frame.png"
        end = Path(td) / "last_frame.png"
        start.write_bytes(start_bytes)
        end.write_bytes(end_bytes)

        fields, shown, inputs = R.image_payload_fields(str(start), str(end))

        check("the start picture travels as image_b64, the studio's Animate field",
              fields.get("image_b64", "").startswith("data:image/png;base64,"))
        check("the end picture travels as image_end_b64, the studio's last-frame field (gateway.ts)",
              fields.get("image_end_b64", "").startswith("data:image/png;base64,"))
        check("the payload fields are data URLs, never raw bytes",
              all(v.startswith("data:") for v in fields.values()), str(sorted(fields)))
        check("the shown redaction names the start file, never the raw bytes",
              "first_frame.png" in str(shown.get("image_b64", "")) and start_bytes not in tuple(shown.values()))
        check("the shown redaction names the end file and its byte count",
              "last_frame.png" in str(shown.get("image_end_b64", "")) and str(len(end_bytes)) in str(shown.get("image_end_b64", "")))

        check("conditioning_inputs names the start input",
              inputs["image_start"]["name"] == "first_frame.png", json.dumps(inputs.get("image_start")))
        check("conditioning_inputs names the end input",
              inputs["image_end"]["name"] == "last_frame.png", json.dumps(inputs.get("image_end")))
        check("both inputs carry their FULL sha256, the G4 comparison's need",
              inputs["image_start"]["sha256"] == hashlib.sha256(start_bytes).hexdigest()
              and inputs["image_end"]["sha256"] == hashlib.sha256(end_bytes).hexdigest())
        check("both inputs name the field each travelled as",
              inputs["image_start"]["sent_as"] == "image_b64" and inputs["image_end"]["sent_as"] == "image_end_b64")

        # A start frame alone: no end field, no half-empty block.
        fields1, shown1, inputs1 = R.image_payload_fields(str(start), "")
        check("no --image-end means no image_end_b64 anywhere",
              "image_end_b64" not in fields1 and "image_end_b64" not in json.dumps(inputs1))
        check("one input alone still records itself with its sha256",
              inputs1["image_start"]["sha256"] == hashlib.sha256(start_bytes).hexdigest())

        # Neither: nothing is added to the payload (a plain text-to-video run stays byte-identical in shape).
        fields0, shown0, inputs0 = R.image_payload_fields("", "")
        check("no pictures means empty fields, empty shown, empty block",
              fields0 == {} and shown0 == {} and inputs0 == {})

        # A family that refuses the end frame: the gateway's sentence comes back as the answer, and the
        # runner records it (the dispatch-fail path builds the refusal receipt from the shown redaction).
        stub_body = json.dumps({"detail": "this family is reference-to-video: it takes no last frame"}).encode()
        refused = R.rejection_receipt("http://stub:31100", {"gpu": {"name": "stub"}}, shown, 422, stub_body, None)
        check("the stub refusal is recorded as the answer, naming the refusal sentence",
              refused["outcome"] == "dispatch_rejected" and "takes no last frame" in refused["error"], refused["error"])
        check("the refusal receipt still names both inputs (the shown redaction rides along)",
              "first_frame.png" in json.dumps(refused["request"]) and "last_frame.png" in json.dumps(refused["request"]))

    # The wiring lives in the source: the argument, the call, the receipt block, and no per-family pre-judgement.
    src = (HERE / "run_generation_test.py").read_text(encoding="utf-8", errors="replace")
    check("the runner takes --image-end", '"--image-end"' in src)
    check("the payload block calls image_payload_fields with both arguments",
          "image_payload_fields(args.image, args.image_end)" in src)
    check("the receipt carries conditioning_inputs only when there are inputs",
          '**({"conditioning_inputs": _conditioning_inputs} if _conditioning_inputs else {})' in src)
    check("a refused --image-end gets a rejection receipt",      # the guard may carry further `or` terms (M458 adds the Denoise value); it must keep both
          re.search(r"if args\.lora or args\.image_end( or [^:\n]+)?:", src) is not None)
    _body = src.split("def image_payload_fields", 1)[1].split("def ", 1)[0]
    _body_code = _body.split('"""', 2)[2] if _body.count('"""') >= 2 else _body
    check("no family name is pre-judged in the payload code (the gateway decides)",
          all(word not in _body_code.lower() for word in ("fasth3", "h3_", "model_id", "family")))

    print()
    print(f"probe_runner_image_end: {len(FAIL)} failures" if FAIL else "probe_runner_image_end: all green")
    return 1 if FAIL else 0


# -------------------------------------------------------------------------------- self-test (mutants)
# Each mutant: (name, anchor text in run_generation_test.py, its mutation, the probe check that must go red).
# The anchor must appear exactly once in the runner source, or the mutant would hit the wrong line.
MUTANTS = (
    ("m1_end_field_lost",
     'field = "image_b64" if slot == "image_start" else "image_end_b64"',
     'field = "image_b64"',
     "end_field"),
    ("m2_sha256_truncated",
     '"sha256": hashlib.sha256(raw).hexdigest(), "sent_as": field',
     '"sha256": hashlib.sha256(raw).hexdigest()[:12], "sent_as": field',
     "full_sha"),
    ("m3_refusal_masked",
     '"outcome": "dispatch_rejected", "error": f"HTTP {status}: {reason}"',
     '"outcome": "dispatch_failed", "error": "dispatch failed"',
     "refusal_sentence"),
)


def mutant_battery(mod) -> dict[str, bool]:
    """The three behaviour answers the mutants must be able to flip, asked of one runner module."""
    answers: dict[str, bool] = {}
    start_bytes = b"\x89PNG\r\n\x1a\n start frame bytes"
    end_bytes = b"\x89PNG\r\n\x1a\n end frame bytes"
    with tempfile.TemporaryDirectory() as td:
        start = Path(td) / "first_frame.png"
        end = Path(td) / "last_frame.png"
        start.write_bytes(start_bytes)
        end.write_bytes(end_bytes)

        fields, _shown, inputs = mod.image_payload_fields(str(start), str(end))
        answers["end_field"] = fields.get("image_end_b64", "").startswith("data:image/png;base64,")
        answers["full_sha"] = (inputs["image_start"]["sha256"] == hashlib.sha256(start_bytes).hexdigest()
                               and inputs["image_end"]["sha256"] == hashlib.sha256(end_bytes).hexdigest())

        stub_body = json.dumps({"detail": "this family is reference-to-video: it takes no last frame"}).encode()
        refused = mod.rejection_receipt("http://stub:31100", {"gpu": {"name": "stub"}}, _shown, 422, stub_body, None)
        answers["refusal_sentence"] = (refused["outcome"] == "dispatch_rejected"
                                       and "takes no last frame" in refused["error"])
    return answers


def self_test() -> int:
    """Every mutant is caught (its target answer goes red on the mutated copy) and the battery itself
    reads True on a clean copy - a green mutant or an inverted battery is this probe's failure."""
    import importlib.util

    src = (HERE / "run_generation_test.py").read_text(encoding="utf-8")
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        clean_path = Path(td) / "rge_clean.py"
        clean_path.write_text(src, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("rge_clean", clean_path)
        clean = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(clean)
        clean_answers = mutant_battery(clean)
        if not all(clean_answers.values()):
            print(f"[FAIL] the battery reads False on the CLEAN runner copy: {clean_answers} "
                  "(the battery, not a mutant, is broken)")
            return 1

        for name, old, new, target in MUTANTS:
            hits = src.count(old)
            if hits != 1:
                print(f"[FAIL] {name}: its anchor appears {hits} times in the runner source "
                      "(the mutant would hit the wrong line)")
                bad += 1
                continue
            mpath = Path(td) / f"rge_{name}.py"
            mpath.write_text(src.replace(old, new), encoding="utf-8")
            spec = importlib.util.spec_from_file_location(f"rge_{name}", mpath)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            answers = mutant_battery(mod)
            if answers.get(target) is False:
                print(f"[PASS] {name}: the mutant is caught -- red on {target}  -- {answers}")
            else:
                print(f"[FAIL] {name}: the mutant stays GREEN on {target} (the check it targets is not load-bearing)")
                bad += 1

    print()
    print(f"probe_runner_image_end self-test: {len(MUTANTS) - bad} of {len(MUTANTS)} mutants caught")
    return 1 if bad else 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        code = main()
        if code != 0:
            raise SystemExit(code)
        raise SystemExit(self_test())
    raise SystemExit(main())
