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
  M  mutants: each wrong runner below must fail at least one check of P, F or W, or the probe is not testing what it claims
       M1 the bound widened to 2      M2 a missing flag sends 1.0      M3 the helper drops a zero      M4 the payload line moved after `shown`

Exit: 0 all green, 1 any failure.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import types
from pathlib import Path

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


def run_mutants(src: str) -> None:
    global QUIET
    mutants = {
        "M1 bound widened to 2": ("if not 0.0 <= value <= 1.0:", "if not 0.0 <= value <= 2.0:"),
        "M2 a missing flag sends 1.0": ('return {} if value is None else {"denoising_strength": float(value)}',
                                        'return {"denoising_strength": 1.0 if value is None else float(value)}'),
        "M3 the helper drops a zero": ('return {} if value is None else {"denoising_strength": float(value)}',
                                       'return {} if not value else {"denoising_strength": float(value)}'),
        "M4 the payload line moved after `shown`": ("    payload.update(denoise_payload_fields(args.denoising_strength))\n", ""),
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
            outcomes = group_p(mod, "mutant ") + group_f(mod, "mutant ") + group_w(msrc, "mutant ")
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
    group_c()
    run_mutants(src)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print()
    print(f"probe_runner_denoise: {len(failed)} failures of {len(RESULTS)}" if failed else f"probe_runner_denoise: all {len(RESULTS)} green")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
