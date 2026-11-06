"""CPU-only unit probe (M458, Z-644, Cursor): the generation runner's ``--denoising-strength``.

Hygiene only. It proves what the runner SENDS and what it refuses before sending; it proves nothing about what an engine does
with the value (that is the judged GPU leg G-A, from a receipt that carries ``request.denoising_strength``).

No gateway, no GPU, no model. Run it with the project interpreter, because group G imports the gateway's own request model::

    backend\\.venv\\Scripts\\python.exe tools/ops/probe_runner_denoise.py

  P  parse_denoise(): every valid spelling (the bounds 0 and 1 are in), every malformed or out-of-range one refused by name
  F  denoise_payload_fields(): None adds NO key (a run without the flag sends the request it always did), and a given value is
     sent as a float, 0.0 included (an absent flag and a zero are different requests)
  G  the runner accepts exactly the values the gateway's GenerateRequest.denoising_strength accepts (0.0 to 1.0, finite)
  W  the wiring in the source: the flag, its default, the payload line sits after the payload is built and BEFORE the receipt's
     `shown` copy is taken (so the receipt names what was sent)
  C  the CLI refuses 2, -0.1, nan, abc with exit 2 before anything is sent
  H  the runner's own main() on a command line with every wire call stubbed (nothing leaves the process, nothing is written outside a
     scratch folder): the POST body carries `denoising_strength` as sent (0.0 included), a run without the flag carries no such key and
     writes no receipt on a refusal (what it always did), and a refused request that carried a Denoise value leaves a `*_rejected.json`
     receipt that names the value, the 422 and the picture's hash (a text-to-video refusal is a result, not a silent exit 3)
  M  mutants: each wrong runner below must fail at least one check of P, F, W or H, or the probe is not testing what it claims
       M1 the bound widened to 2      M2 a missing flag sends 1.0      M3 the helper drops a zero      M4 the payload line moved after `shown`
       M5 a refused request that only carries a Denoise value leaves no receipt

Exit: 0 all green, 1 any failure.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNNER = HERE / "run_generation_test.py"
sys.path.insert(0, str(HERE))

RESULTS: list[tuple[str, bool, str]] = []
QUIET = False        # set while a mutant is judged: its own failures are the expected result, not output


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    if not QUIET:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    return bool(ok)


def load_from_source(src: str, name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__file__ = str(RUNNER)
    exec(compile(src, str(RUNNER), "exec"), mod.__dict__)       # noqa: S102 - a probe executing the runner's own text, mutated or not
    return mod


def parsed(R, text):
    try:
        return R.parse_denoise(text), None
    except argparse.ArgumentTypeError as exc:
        return None, str(exc)
    except Exception as exc:                                    # noqa: BLE001 - anything but the argparse error is a bug a check names
        return None, f"UNEXPECTED {type(exc).__name__}: {exc}"


def group_p(R, tag="") -> list[bool]:
    good = [("0", 0.0), ("0.0", 0.0), ("1", 1.0), ("1.0", 1.0), ("0.5", 0.5), (".5", 0.5), ("1e0", 1.0), ("  0.25 ", 0.25), ("0.999", 0.999)]
    wrong = [f"{t!r} -> {parsed(R, t)}" for t, w in good if parsed(R, t)[0] != w or not isinstance(parsed(R, t)[0], float)]
    ok1 = check(f"{tag}P1 every valid spelling gives a float, the bounds 0 and 1 are in", not wrong, "; ".join(wrong)[:300] or f"{len(good)} spellings")
    bad = [("", "not a number"), ("abc", "not a number"), ("0,5", "not a number"), ("nan", "outside"), ("inf", "outside"), ("-inf", "outside"),
           ("1.0001", "outside"), ("-0.0001", "outside"), ("2", "outside"), ("-1", "outside"), ("1e9", "outside")]
    wrong = []
    for text, keyword in bad:
        got, err = parsed(R, text)
        if got is not None or err is None or err.startswith("UNEXPECTED") or keyword not in err or repr(text) not in err:
            wrong.append(f"{text!r}: got {got}, said {err!r}")
    ok2 = check(f"{tag}P2 every malformed or out-of-range value is refused with argparse's own error naming the text", not wrong,
                "; ".join(wrong)[:300] or f"{len(bad)} values")
    return [ok1, ok2]


def group_f(R, tag="") -> list[bool]:
    ok1 = check(f"{tag}F1 no value adds no key at all (a run without the flag is the request it always was)", R.denoise_payload_fields(None) == {})
    got = {v: R.denoise_payload_fields(v) for v in (0.0, 0.5, 1.0)}
    ok2 = check(f"{tag}F2 a given value is sent as a float, zero included", all(got[v] == {"denoising_strength": v} and isinstance(got[v]["denoising_strength"], float) for v in got),
                str(got))
    return [ok1, ok2]


def group_w(src: str, tag="") -> list[bool]:
    i_flag = src.find('"--denoising-strength"')
    i_payload = src.find('payload = {"model_id": args.model')
    i_update = src.find("payload.update(denoise_payload_fields(args.denoising_strength))")
    i_shown = src.find("shown = dict(payload)")
    ok1 = check(f"{tag}W1 the flag exists, default None, parsed by parse_denoise", i_flag > 0 and "type=parse_denoise, default=None" in src[i_flag:i_flag + 120])
    ok2 = check(f"{tag}W2 the payload line comes after the payload is built and before the receipt's shown copy", 0 < i_payload < i_update < i_shown,
                f"payload@{i_payload} update@{i_update} shown@{i_shown}")
    body = src.split("def denoise_payload_fields", 1)[1].split("\ndef ", 1)[0] if "def denoise_payload_fields" in src else ""
    code = body.split('"""', 2)[2] if body.count('"""') >= 2 else body
    ok3 = check(f"{tag}W3 no family or model name is pre-judged in the helper (the gateway decides)", bool(code) and all(w not in code.lower() for w in ("ltx", "h3", "family", "model_id", "uncensored")))
    return [ok1, ok2, ok3]


def group_g(R) -> None:
    sys.path.insert(0, str(ROOT / "backend"))
    try:
        from app.main import GenerateRequest
        from pydantic import ValidationError
    except Exception as exc:                                    # noqa: BLE001
        check("G1 the runner accepts exactly the values the gateway's GenerateRequest accepts", False,
              f"the gateway module did not import ({type(exc).__name__}: {exc}); run this probe with backend\\.venv\\Scripts\\python.exe")
        return

    def gateway_takes(v) -> bool:
        try:
            GenerateRequest(model_id="m", prompt="p", denoising_strength=v)
            return True
        except ValidationError:
            return False
        except Exception:                                       # noqa: BLE001 - a different failure (a required field) is not a verdict on the value
            return False

    values = [0.0, 0.25, 0.5, 1.0, -0.0001, 1.0001, 2.0, -1.0, float("nan"), float("inf")]
    differ = [v for v in values if (parsed(R, repr(v))[0] is not None) != gateway_takes(v)]
    check("G1 the runner accepts exactly the values the gateway's GenerateRequest accepts", not differ, f"disagree on {differ}" if differ else f"{len(values)} values agree")


def group_c() -> None:
    py = sys.executable
    bad = ["2", "-0.1", "nan", "abc"]
    rows = []
    for v in bad:
        r = subprocess.run([py, str(RUNNER), "--model", "x", f"--denoising-strength={v}"], capture_output=True, text=True, timeout=60)
        rows.append((v, r.returncode, "--denoising-strength" in r.stderr))
    check("C1 the CLI refuses each bad value with exit 2 before anything is sent, naming the flag", all(rc == 2 and named for _, rc, named in rows), str(rows))


FAKE_HEALTH = {"status": "ok", "gpu": "probe stub", "active_job_id": None, "limits": {"vram_dedicated_cap_mb": 24560.0, "vram_shared_limit_mb": 0.0}}
REFUSAL = json.dumps({"detail": "denoising_strength below 1.0 needs an input image on this model"}).encode()


def capture(R, argv: list[str], outputs: Path, reply: bytes = REFUSAL, status: int = 422) -> dict:
    """The runner's own ``main()`` on ``argv`` with every wire call stubbed. Returns the exit code, what it POSTed to the
    gateway (url, body), the receipts it wrote under ``outputs`` and what it printed. Also the way Temp/cursor/m458_keydiff.py
    reads the request a leg would send, before the leg runs."""
    posts: list[tuple[str, dict]] = []

    def fake_http(method, url, payload=None, headers=None, timeout=30.0, read=True):
        if method == "POST":
            posts.append((url, payload))
            return status, {}, reply
        return 200, {}, json.dumps(FAKE_HEALTH).encode()

    async def fake_collect(ws_url, events, ready, stop):
        ready.set()
        await stop.wait()

    printed = io.StringIO()
    with contextlib.ExitStack() as stack:
        for patch in (mock.patch.object(R, "http", fake_http), mock.patch.object(R, "get_json", lambda url, timeout=15.0: dict(FAKE_HEALTH)),
                      mock.patch.object(R, "collect", fake_collect), mock.patch.object(R, "adapter_counters", lambda: {}),
                      mock.patch.object(R, "host_ram", lambda: {}), mock.patch.object(R, "OUTPUTS", outputs),
                      mock.patch.object(R, "CPU_BASELINE_S", 0.0),
                      mock.patch.dict(sys.modules, {"cpu_load": types.ModuleType("cpu_load")}),      # the sampler is optional: its import fails soft
                      mock.patch.object(sys, "argv", ["run_generation_test.py", *argv]),
                      contextlib.redirect_stdout(printed)):
            stack.enter_context(patch)
        code = R.main()
    receipts = sorted((outputs / "receipts").glob("*.json")) if (outputs / "receipts").is_dir() else []
    return {"code": code, "posts": posts, "receipts": receipts, "stdout": printed.getvalue()}


def group_h(R, tag="") -> list[bool]:
    base = ["--model", "ltx25_uncensored_v1.1-Q6_K", "--resolution", "832x512", "--frames", "17", "--steps", "8", "--seed", "424242"]
    with tempfile.TemporaryDirectory(prefix="probe_runner_denoise_") as tmp:
        tmp = Path(tmp)
        picture = tmp / "first_frame.png"
        picture.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)))

        def case(name: str, extra: list[str]) -> dict:
            out = tmp / name
            return capture(R, base + extra + ["--tag", name], out)

        t2v = case("h1", ["--denoising-strength", "0.5"])
        plain = case("h2", [])
        img = case("h3", ["--denoising-strength", "0.5", "--image", str(picture)])
        zero = case("h4", ["--denoising-strength", "0.0"])

        def body(c): return c["posts"][0][1] if len(c["posts"]) == 1 else {}
        def receipt(c): return json.loads(c["receipts"][0].read_text(encoding="utf-8")) if len(c["receipts"]) == 1 else {}

        ok1 = check(f"{tag}H1 the POST carries the value as sent: one POST to /api/v1/generate with denoising_strength 0.5, exit 3 on the refusal",
                    len(t2v["posts"]) == 1 and t2v["posts"][0][0].endswith("/api/v1/generate") and body(t2v).get("denoising_strength") == 0.5 and t2v["code"] == 3,
                    f"posts={[(u, sorted(p)) for u, p in t2v['posts']]} code={t2v['code']}")
        r = receipt(t2v)
        ok2 = check(f"{tag}H2 a refused text-to-video request that carried a Denoise value leaves one *_rejected.json receipt naming the value and the 422",
                    len(t2v["receipts"]) == 1 and t2v["receipts"][0].name.endswith("_h1_rejected.json") and r.get("outcome") == "dispatch_rejected"
                    and (r.get("http") or {}).get("status") == 422 and "denoising_strength" in str((r.get("http") or {}).get("reason"))
                    and (r.get("request") or {}).get("denoising_strength") == 0.5 and r.get("verdict") == "FAIL",
                    f"receipts={[p.name for p in t2v['receipts']]} outcome={r.get('outcome')} http={r.get('http')} request.denoising_strength={(r.get('request') or {}).get('denoising_strength')}")
        ok3 = check(f"{tag}H3 a run WITHOUT the flag sends no denoising_strength key and writes no receipt on a refusal (what it always did)",
                    len(plain["posts"]) == 1 and "denoising_strength" not in body(plain) and plain["receipts"] == [] and plain["code"] == 3,
                    f"keys={sorted(body(plain))} receipts={[p.name for p in plain['receipts']]} code={plain['code']}")
        r = receipt(img)
        shown = (r.get("request") or {}).get("image_b64", "")
        ok4 = check(f"{tag}H4 an image job: the body carries the picture as a data URL, the receipt shows it by name, size and sha256 and records it under conditioning_inputs",
                    str(body(img).get("image_b64", "")).startswith("data:image/png;base64,") and shown.startswith("<first_frame.png: ") and "sha256" in shown
                    and ((r.get("conditioning_inputs") or {}).get("image_start") or {}).get("sent_as") == "image_b64" and body(img).get("denoising_strength") == 0.5,
                    f"body keys={sorted(body(img))} shown={shown!r}")
        ok5 = check(f"{tag}H5 a Denoise of 0.0 is sent as 0.0 and its refusal still leaves a receipt (zero is a value, not an absent flag)",
                    body(zero).get("denoising_strength") == 0.0 and len(zero["receipts"]) == 1 and receipt(zero).get("request", {}).get("denoising_strength") == 0.0,
                    f"body={body(zero).get('denoising_strength')!r} receipts={[p.name for p in zero['receipts']]}")
        return [ok1, ok2, ok3, ok4, ok5]


def run_mutants(src: str) -> None:
    global QUIET
    mutants = {
        "M1 bound widened to 2": ("if not 0.0 <= value <= 1.0:", "if not 0.0 <= value <= 2.0:"),
        "M2 a missing flag sends 1.0": ('return {} if value is None else {"denoising_strength": float(value)}',
                                        'return {"denoising_strength": 1.0 if value is None else float(value)}'),
        "M3 the helper drops a zero": ('return {} if value is None else {"denoising_strength": float(value)}',
                                       'return {} if not value else {"denoising_strength": float(value)}'),
        "M4 the payload line moved after `shown`": ("    payload.update(denoise_payload_fields(args.denoising_strength))\n", ""),
        "M5 a refused request that only carries a Denoise value leaves no receipt": ("if args.lora or args.image_end or args.denoising_strength is not None:",
                                                                                    "if args.lora or args.image_end:"),
    }
    for name, (old, new) in mutants.items():
        if old not in src:
            check(f"{name} is catchable", False, "the text this mutant replaces is not in the runner (the probe is stale)")
            continue
        msrc = src.replace(old, new, 1)
        if name.startswith("M4"):
            msrc = msrc.replace("shown = dict(payload)", "shown = dict(payload)\n    payload.update(denoise_payload_fields(args.denoising_strength))", 1)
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
    print(f"probe_runner_denoise: {len(failed)} failures of {len(RESULTS)}" if failed else f"probe_runner_denoise: all {len(RESULTS)} green")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
