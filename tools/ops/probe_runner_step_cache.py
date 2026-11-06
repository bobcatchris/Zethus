"""CPU-only unit probe (M458, Z-642, Cursor): the generation runner's ``--step-cache`` and ``--step-cache-strength``.

Hygiene only. It proves what the runner SENDS and what it refuses before sending; it proves nothing about what an engine does with the
cache (that is the judged GPU leg G-C, from receipts that carry ``request.step_cache`` and a clip that differs from the Off run).

No gateway, no GPU, no model. Run it with the project interpreter, because group G imports the gateway's own request model::

    backend\\.venv\\Scripts\\python.exe tools/ops/probe_runner_step_cache.py

  P  parse_step_cache() takes none and first_block and nothing else; parse_step_cache_strength() takes the gateway's five values by the
     gateway's own test (round(value, 2) in the list: 0.081 passes at both ends) and refuses every other number, nan and the infinities,
     each by name with argparse's own error
  F  step_cache_payload_fields(): a flag not given adds NO key (a run without the flags sends the request it always did); `none` given on
     purpose IS sent; a strength is sent as a float; a strength without a kind is sent as it is (the gateway refuses it by name)
  G  the runner's two lists equal the gateway's: the kinds of GenerateRequest.step_cache and the strengths check_step_cache accepts.
     Reported as SKIPPED, and not counted as a pass, while the gateway has no step_cache field (Z-642 not landed); the leg driver
     compares the lists again on the tree it runs
  W  the wiring in the source: both flags, their defaults and parsers, the payload line after the payload is built and BEFORE the receipt's
     `shown` copy is taken, the refusal receipt condition names both
  C  the CLI refuses a bad kind and bad strengths with exit 2 before anything is sent
  H  the runner's own main() with every wire call stubbed (nothing leaves the process, nothing is written outside a scratch folder): the
     POST body carries both fields as sent; a run without the flags carries neither key and writes no receipt on a refusal; `none` given on
     purpose is in the body; a strength alone is in the body with no kind; the first-and-last-picture request of leg G-C carries both
     pictures AND the cache, and a refused request that carried a cache leaves a `*_rejected.json` receipt naming the value and the 422
  M  mutants: each wrong runner below must fail at least one check of P, F, W or H, or the probe is not testing what it claims
       M1 a sixth strength     M2 a third kind     M3 a missing kind sends none     M4 a strength sent as text     M5 the payload line after `shown`
       M6 a refusal that only carries a strength leaves no receipt     M7 a refusal that carries a cache leaves no receipt
       M8 the strength test without the rounding

Exit: 0 all green, 1 any failure.
"""
from __future__ import annotations

import argparse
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
SKIPPED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    if not QUIET:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    return bool(ok)


def parsed(fn, text):
    try:
        return fn(text), None
    except argparse.ArgumentTypeError as exc:
        return None, str(exc)
    except Exception as exc:                                    # noqa: BLE001 - anything but the argparse error is a bug a check names
        return None, f"UNEXPECTED {type(exc).__name__}: {exc}"


def group_p(R, tag="") -> list[bool]:
    ok = []
    good_kind = [("none", "none"), ("first_block", "first_block"), ("  first_block ", "first_block")]
    wrong = [f"{t!r} -> {parsed(R.parse_step_cache, t)}" for t, w in good_kind if parsed(R.parse_step_cache, t)[0] != w]
    ok.append(check(f"{tag}P1 both kinds are taken (surrounding blanks too)", not wrong, "; ".join(wrong)[:300] or f"{len(good_kind)} spellings"))
    bad_kind = ["", "First_Block", "teacache", "spectrum", "1", "off", "first block"]
    wrong = []
    for text in bad_kind:
        got, err = parsed(R.parse_step_cache, text)
        if got is not None or err is None or err.startswith("UNEXPECTED") or "not one of" not in err or repr(text) not in err:
            wrong.append(f"{text!r}: got {got}, said {err!r}")
    ok.append(check(f"{tag}P2 every other kind is refused with argparse's own error naming the text and the flag", not wrong, "; ".join(wrong)[:300] or f"{len(bad_kind)} values"))
    good = [("0.06", 0.06), ("0.08", 0.08), (".1", 0.1), ("0.10", 0.1), ("0.12", 0.12), ("0.14", 0.14), ("1.2e-1", 0.12), (" 0.14 ", 0.14), ("0.081", 0.081), ("0.0751", 0.0751)]
    wrong = [f"{t!r} -> {parsed(R.parse_step_cache_strength, t)}" for t, w in good if parsed(R.parse_step_cache_strength, t)[0] != w or not isinstance(parsed(R.parse_step_cache_strength, t)[0], float)]
    ok.append(check(f"{tag}P3 the five listed strengths are taken as floats, and a value the gateway's round(value, 2) maps onto one passes here too", not wrong, "; ".join(wrong)[:300] or f"{len(good)} spellings"))
    bad = [("", "not a number"), ("abc", "not a number"), ("0,08", "not a number"), ("0.05", "not one of"), ("0.15", "not one of"), ("0.2", "not one of"),
           ("0", "not one of"), ("1", "not one of"), ("-0.08", "not one of"), ("nan", "not one of"), ("inf", "not one of"), ("-inf", "not one of"), ("0.0749", "not one of")]
    wrong = []
    for text, keyword in bad:
        got, err = parsed(R.parse_step_cache_strength, text)
        if got is not None or err is None or err.startswith("UNEXPECTED") or keyword not in err or repr(text) not in err or "--step-cache-strength" not in err:
            wrong.append(f"{text!r}: got {got}, said {err!r}")
    ok.append(check(f"{tag}P4 every other value is refused with argparse's own error naming the text and the flag", not wrong, "; ".join(wrong)[:300] or f"{len(bad)} values"))
    return ok


def group_f(R, tag="") -> list[bool]:
    f = R.step_cache_payload_fields
    ok1 = check(f"{tag}F1 no flags add no key at all (a run without them is the request it always was)", f(None, None) == {})
    ok2 = check(f"{tag}F2 a kind alone is sent as given, and `none` given on purpose is a request of its own", f("first_block", None) == {"step_cache": "first_block"} and f("none", None) == {"step_cache": "none"})
    got = f("first_block", 0.08)
    ok3 = check(f"{tag}F3 a strength is sent as a float next to the kind", got == {"step_cache": "first_block", "step_cache_strength": 0.08} and isinstance(got["step_cache_strength"], float), str(got))
    got = f(None, 0.1)
    ok4 = check(f"{tag}F4 a strength without a kind is sent as it is (the gateway refuses it by name; the runner does not pre-judge)", got == {"step_cache_strength": 0.1} and isinstance(got["step_cache_strength"], float), str(got))
    return [ok1, ok2, ok3, ok4]


def group_g(R) -> None:
    text = (ROOT / "backend" / "app" / "main.py").read_text(encoding="utf-8", errors="replace")
    if "STEP_CACHE_STRENGTHS" not in text:
        SKIPPED.append("G1")
        print("[SKIP] G1 the runner's lists equal the gateway's -- this tree's gateway has no step_cache field yet (Z-642 not landed); NOT counted as a pass. "
              "The leg driver compares the lists on the tree it runs.")
        return
    sys.path.insert(0, str(ROOT / "backend"))
    try:
        import typing
        from fastapi import HTTPException
        from app.main import GenerateRequest, STEP_CACHE_STRENGTHS, check_step_cache
    except Exception as exc:                                    # noqa: BLE001
        check("G1 the runner's lists equal the gateway's", False, f"the gateway module did not import ({type(exc).__name__}: {exc}); run this probe with backend\\.venv\\Scripts\\python.exe")
        return
    kinds = tuple(typing.get_args(GenerateRequest.model_fields["step_cache"].annotation))
    check("G1 the runner's kinds equal the gateway's step_cache values", tuple(R.STEP_CACHE_KINDS) == kinds, f"runner {R.STEP_CACHE_KINDS} gateway {kinds}")
    check("G2 the runner's strength list equals the gateway's", tuple(R.STEP_CACHE_STRENGTHS) == tuple(STEP_CACHE_STRENGTHS), f"runner {R.STEP_CACHE_STRENGTHS} gateway {STEP_CACHE_STRENGTHS}")

    def gateway_takes(v) -> bool:
        try:
            check_step_cache(GenerateRequest(model_id="m", prompt="p", step_cache="first_block", step_cache_strength=v), {"engine_family": "h3_eros"})
            return True
        except HTTPException:
            return False
        except Exception:                                       # noqa: BLE001 - a different failure is not a verdict on the value
            return False

    values = [0.06, 0.08, 0.1, 0.12, 0.14, 0.081, 0.0751, 0.0749, 0.05, 0.15, 0.2, 0.0, 1.0, -0.08, float("nan"), float("inf")]
    differ = [v for v in values if (parsed(R.parse_step_cache_strength, repr(v))[0] is not None) != gateway_takes(v)]
    check("G3 the runner accepts exactly the strengths the gateway's check_step_cache accepts", not differ, f"disagree on {differ}" if differ else f"{len(values)} values agree")


def group_w(src: str, tag="") -> list[bool]:
    i_kind = src.find('"--step-cache"')
    i_str = src.find('"--step-cache-strength"')
    i_payload = src.find('payload = {"model_id": args.model')
    i_update = src.find("payload.update(step_cache_payload_fields(args.step_cache, args.step_cache_strength))")
    i_shown = src.find("shown = dict(payload)")
    ok1 = check(f"{tag}W1 both flags exist, default None, parsed by their parsers",
                i_kind > 0 and "type=parse_step_cache, default=None" in src[i_kind:i_kind + 120] and i_str > 0 and "type=parse_step_cache_strength, default=None" in src[i_str:i_str + 140])
    ok2 = check(f"{tag}W2 the payload line comes after the payload is built and before the receipt's shown copy", 0 < i_payload < i_update < i_shown, f"payload@{i_payload} update@{i_update} shown@{i_shown}")
    cond = [ln for ln in src.splitlines() if "if args.lora or args.image_end" in ln]
    ok3 = check(f"{tag}W3 the refusal receipt condition names the kind and the strength", len(cond) == 1 and "args.step_cache is not None" in cond[0] and "args.step_cache_strength is not None" in cond[0], str(cond)[:200])
    body = src.split("def step_cache_payload_fields", 1)[1].split("\ndef ", 1)[0] if "def step_cache_payload_fields" in src else ""
    code = body.split('"""', 2)[2] if body.count('"""') >= 2 else body
    ok4 = check(f"{tag}W4 no family or model name is pre-judged in the helper (the gateway decides)", bool(code) and all(w not in code.lower() for w in ("ltx", "h3", "eros", "family", "model_id", "uncensored")))
    return [ok1, ok2, ok3, ok4]


def group_c() -> None:
    py = sys.executable
    rows = []
    for flag in ("--step-cache=spectrum", "--step-cache=", "--step-cache-strength=0.2", "--step-cache-strength=nan", "--step-cache-strength=abc"):
        r = subprocess.run([py, str(RUNNER), "--model", "x", flag], capture_output=True, text=True, timeout=60)
        rows.append((flag, r.returncode, flag.split("=")[0] in r.stderr))
    check("C1 the CLI refuses each bad value with exit 2 before anything is sent, naming the flag", all(rc == 2 and named for _, rc, named in rows), str(rows))


REFUSAL_422 = json.dumps({"detail": "x has no first-block step cache; pick one of: h3_eros"}).encode()


def group_h(R, tag="") -> list[bool]:
    base = ["--model", "10Eros_Max_H3_FL2VA-NVFP4-HQ", "--resolution", "832x480", "--frames", "124", "--steps", "20", "--seed", "424242"]
    with tempfile.TemporaryDirectory(prefix="probe_runner_step_cache_") as tmp:
        tmp = Path(tmp)
        first, last = tmp / "first_frame.png", tmp / "last_frame.png"
        first.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)))
        last.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(reversed(range(256))))

        def case(name: str, extra: list[str]) -> dict:
            return capture(R, base + extra + ["--tag", name], tmp / name, reply=REFUSAL_422, status=422)

        def body(c): return c["posts"][0][1] if len(c["posts"]) == 1 else {}
        def receipt(c): return json.loads(c["receipts"][0].read_text(encoding="utf-8")) if len(c["receipts"]) == 1 else {}

        on = case("h1", ["--step-cache", "first_block", "--step-cache-strength", "0.08"])
        plain = case("h2", [])
        none = case("h3", ["--step-cache", "none"])
        strength = case("h4", ["--step-cache-strength", "0.1"])
        gc = case("h5", ["--image", str(first), "--image-end", str(last), "--step-cache", "first_block"])

        r = receipt(on)
        ok1 = check(f"{tag}H1 the POST carries both fields as sent (first_block, 0.08), one POST to /api/v1/generate, exit 3 on the refusal",
                    len(on["posts"]) == 1 and on["posts"][0][0].endswith("/api/v1/generate") and body(on).get("step_cache") == "first_block" and body(on).get("step_cache_strength") == 0.08 and on["code"] == 3,
                    f"posts={[(u, sorted(p)) for u, p in on['posts']]} code={on['code']}")
        ok2 = check(f"{tag}H2 a refused request that carried a cache leaves one *_rejected.json receipt naming both values and the 422",
                    len(on["receipts"]) == 1 and on["receipts"][0].name.endswith("_h1_rejected.json") and r.get("outcome") == "dispatch_rejected" and (r.get("http") or {}).get("status") == 422
                    and (r.get("request") or {}).get("step_cache") == "first_block" and (r.get("request") or {}).get("step_cache_strength") == 0.08 and r.get("verdict") == "FAIL",
                    f"receipts={[p.name for p in on['receipts']]} outcome={r.get('outcome')} request={ {k: (r.get('request') or {}).get(k) for k in ('step_cache', 'step_cache_strength')} }")
        ok3 = check(f"{tag}H3 a run WITHOUT the flags sends neither key and writes no receipt on a refusal (what it always did)",
                    len(plain["posts"]) == 1 and "step_cache" not in body(plain) and "step_cache_strength" not in body(plain) and plain["receipts"] == [] and plain["code"] == 3,
                    f"keys={sorted(body(plain))} receipts={[p.name for p in plain['receipts']]} code={plain['code']}")
        ok4 = check(f"{tag}H4 `--step-cache none` is sent as 'none' with no strength key, and its refusal leaves a receipt (a value given on purpose is a result)",
                    body(none).get("step_cache") == "none" and "step_cache_strength" not in body(none) and len(none["receipts"]) == 1,
                    f"body={ {k: body(none).get(k) for k in ('step_cache', 'step_cache_strength')} } receipts={[p.name for p in none['receipts']]}")
        ok5 = check(f"{tag}H5 a strength alone is sent as 0.1 with no kind (the gateway names the refusal) and leaves a receipt",
                    body(strength).get("step_cache_strength") == 0.1 and "step_cache" not in body(strength) and len(strength["receipts"]) == 1,
                    f"body={ {k: body(strength).get(k) for k in ('step_cache', 'step_cache_strength')} } receipts={[p.name for p in strength['receipts']]}")
        rg = receipt(gc)
        shown = (rg.get("request") or {})
        ok6 = check(f"{tag}H6 leg G-C's request shape (first picture, last picture, the cache) sends both pictures as data URLs and the cache; the receipt shows the pictures by name and hash",
                    str(body(gc).get("image_b64", "")).startswith("data:image/png;base64,") and str(body(gc).get("image_end_b64", "")).startswith("data:image/png;base64,") and body(gc).get("step_cache") == "first_block"
                    and "step_cache_strength" not in body(gc) and str(shown.get("image_b64", "")).startswith("<first_frame.png: ") and str(shown.get("image_end_b64", "")).startswith("<last_frame.png: ") and shown.get("step_cache") == "first_block",
                    f"body keys={sorted(body(gc))} shown={ {k: str(shown.get(k))[:40] for k in ('image_b64', 'image_end_b64', 'step_cache')} }")
        return [ok1, ok2, ok3, ok4, ok5, ok6]


def run_mutants(src: str) -> None:
    global QUIET
    helper_if = 'if kind is not None:\n        fields["step_cache"] = kind'
    mutants = {
        "M1 a sixth strength": ("STEP_CACHE_STRENGTHS = (0.06, 0.08, 0.10, 0.12, 0.14)", "STEP_CACHE_STRENGTHS = (0.06, 0.08, 0.10, 0.12, 0.14, 0.2)"),
        "M2 a third kind": ('STEP_CACHE_KINDS = ("none", "first_block")', 'STEP_CACHE_KINDS = ("none", "first_block", "spectrum")'),
        "M3 a missing kind sends none": (helper_if, 'fields["step_cache"] = kind or "none"\n    if False:\n        pass'),
        "M4 a strength sent as text": ('fields["step_cache_strength"] = float(strength)', 'fields["step_cache_strength"] = str(strength)'),
        "M5 the payload line after `shown`": ("    payload.update(step_cache_payload_fields(args.step_cache, args.step_cache_strength))\n", ""),
        "M6 a refusal that only carries a strength leaves no receipt": (" or args.step_cache_strength is not None:", ":"),
        "M7 a refusal that carries a cache leaves no receipt": (" or args.step_cache is not None or args.step_cache_strength is not None:", ":"),
        "M8 the strength test without the rounding": ("if round(value, 2) not in STEP_CACHE_STRENGTHS:", "if value not in STEP_CACHE_STRENGTHS:"),
    }
    for name, (old, new) in mutants.items():
        if old not in src:
            check(f"{name} is catchable", False, "the text this mutant replaces is not in the runner (the probe is stale)")
            continue
        msrc = src.replace(old, new, 1)
        if name.startswith("M5"):
            msrc = msrc.replace("shown = dict(payload)", "shown = dict(payload)\n    payload.update(step_cache_payload_fields(args.step_cache, args.step_cache_strength))", 1)
        before = len(RESULTS)
        mod = load_from_source(msrc, "mutant")
        QUIET = True
        try:
            outcomes = group_p(mod, "mutant ") + group_f(mod, "mutant ") + group_w(msrc, "mutant ") + group_h(mod, "mutant ")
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
    print(f"probe_runner_step_cache: {len(failed)} failures of {len(RESULTS)}" if failed else f"probe_runner_step_cache: all {len(RESULTS)} green"
          + (f" ({len(SKIPPED)} skipped and not counted: {', '.join(SKIPPED)})" if SKIPPED else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
