"""Judge for the runner's --camera-motion flag (Z-665, Cursor). CPU only: the runner's own main() runs against stubs, no gateway, no card.

The Z-665 proof sends its control-clip jobs with a named camera move (Argon msg-517: pan_left), and a proof job has to carry the move the way the
Studio's Director does, as the request's `camera_motion`. The Studio sends one on every run (static when none is chosen), so the runner's request
carries one on every run too, static by default: the gateway's own default, so a run without the flag behaves as it did.

  K1  --camera-motion pan_left: one POST whose body carries camera_motion "pan_left" and differs from a plain run's body in that key only
  K2  without the flag the body carries camera_motion "static" (the Studio's own value, the gateway's own default), and nothing else new
  K3  every move the flag takes is sent as given, one POST each
  K4  an unknown move, and the empty string, are refused by argparse (exit 2) before anything is sent, naming the flag
  K5  the flag's moves equal the gateway's own list, and its default equals the gateway's own default (read off backend/app/main.py)
  K6  the move shows in the receipt's request next to the control inputs (a refused control run leaves a receipt)
  M   mutants: each wrong runner below must fail at least one check, or the probe is not testing what it claims
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNNER = HERE / "run_generation_test.py"
MAIN_PY = ROOT / "backend" / "app" / "main.py"
sys.path.insert(0, str(HERE))

from probe_runner_denoise import capture, load_from_source          # noqa: E402 - the stub harness that runs the runner's own main()

RESULTS: list[tuple[str, bool, str]] = []
QUIET = False
REFUSAL = json.dumps({"detail": "probe stub: refused"}).encode()
BASE = ["--model", "ltx25_uncensored_v1.1-Q6_K", "--resolution", "832x480", "--frames", "17", "--steps", "8", "--seed", "424242"]


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    if not QUIET:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    return bool(ok)


def gateway_camera() -> tuple[list[str], str]:
    """(the moves GenerateRequest.camera_motion's description lists, in its own order; the field's default) read off main.py."""
    text = MAIN_PY.read_text(encoding="utf-8", errors="replace")
    start = text.find("camera move for this run:")
    end = text.find(". Video families", start)
    moves: list[str] = []
    if start >= 0 and end >= 0:
        raw = text[start + len("camera move for this run:"):end]
        raw = re.sub(r'"\s*\n\s*"', " ", raw)             # the description is several adjacent string literals: join them
        moves = [w for w in re.split(r"[,\s]+", raw) if re.fullmatch(r"[a-z_]+", w)]
    m = re.search(r"camera_motion:\s*str\s*=\s*Field\(\s*\"([a-z_]*)\"", text)
    return moves, (m.group(1) if m else "")


def judge(R, tag="") -> list[bool]:
    out: list[bool] = []
    with tempfile.TemporaryDirectory(prefix="probe_runner_camera_") as tmp:
        tmp = Path(tmp)
        (tmp / "f0.png").write_bytes(b"\x01" * 40)

        def case(name: str, extra: list[str]) -> dict:
            return capture(R, BASE + extra + ["--tag", name], tmp / name, reply=REFUSAL, status=422)

        def body(c): return c["posts"][0][1] if len(c["posts"]) == 1 else {}

        plain = case("k0", [])
        pan = case("k1", ["--camera-motion", "pan_left"])
        b0, b1 = body(plain), body(pan)
        changed = {k for k in set(b0) | set(b1) if b0.get(k) != b1.get(k)}
        out.append(check(f"{tag}K1 --camera-motion pan_left: one POST, camera_motion 'pan_left', no other key different from a plain run",
                         len(pan["posts"]) == 1 and b1.get("camera_motion") == "pan_left" and changed == {"camera_motion"},
                         f"differs in {sorted(changed)} value={b1.get('camera_motion')!r}"))
        want_moves, want_default = gateway_camera()
        out.append(check(f"{tag}K2 without the flag the body carries camera_motion {want_default!r} (the Studio's own value), one POST",
                         len(plain["posts"]) == 1 and want_default != "" and b0.get("camera_motion") == want_default,
                         f"camera_motion={b0.get('camera_motion')!r} keys={sorted(b0)}"))
        sent = {}
        for move in R.CAMERA_MOTIONS:
            c = case(f"kx_{move}", ["--camera-motion", move])
            sent[move] = (len(c["posts"]), body(c).get("camera_motion"))
        out.append(check(f"{tag}K3 every move the flag takes is sent as given, one POST each",
                         bool(sent) and all(v == (1, k) for k, v in sent.items()), str({k: v for k, v in sent.items() if v != (1, k)})))
        refusals = []
        for bad in ("dolly_zoom_9000", ""):
            err = io.StringIO()
            saved = sys.argv
            sys.argv = ["run_generation_test.py", "--base", "http://127.0.0.1:1", "--wait-ready", "1", "--timeout", "2", *BASE,
                        "--camera-motion", bad, "--tag", "k4"]     # a runner that lets the move past the parser fails fast on the dead port
            code, other = None, None
            try:
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    R.main()
            except SystemExit as exc:                              # argparse's refusal: before any connection is tried
                code = exc.code
            except Exception as exc:                               # noqa: BLE001 - anything else means the move got past the parser
                other = f"{type(exc).__name__}: {exc}"
            finally:
                sys.argv = saved
            refusals.append((bad, code, other, "--camera-motion" in err.getvalue()))
        out.append(check(f"{tag}K4 an unknown move and an empty one are refused by argparse (exit 2) before anything is sent, naming the flag",
                         all(code == 2 and named for _, code, _, named in refusals), str(refusals)))
        out.append(check(f"{tag}K5 the flag's moves and default equal the gateway's own (main.py GenerateRequest.camera_motion)",
                         bool(want_moves) and list(R.CAMERA_MOTIONS) == want_moves and R.CAMERA_MOTION_DEFAULT == want_default,
                         f"flag={list(R.CAMERA_MOTIONS)} default={R.CAMERA_MOTION_DEFAULT!r} gateway={want_moves} default={want_default!r}"))
        ctl = case("k6", ["--guide-frame", str(tmp / "f0.png"), "--camera-motion", "zoom_in"])
        rec = json.loads(ctl["receipts"][0].read_text(encoding="utf-8")) if len(ctl["receipts"]) == 1 else {}
        out.append(check(f"{tag}K6 the move is in the receipt's request beside the control inputs",
                         (rec.get("request") or {}).get("camera_motion") == "zoom_in" and len(ctl["receipts"]) == 1,
                         f"request camera_motion={(rec.get('request') or {}).get('camera_motion')!r} receipts={len(ctl['receipts'])}"))
    return out


def mutants(src: str) -> None:
    global QUIET
    send = '    payload["camera_motion"] = args.camera_motion             # Z-665: the Director\'s move on every run, static unless named, as the Studio sends it\n'
    table = {
        "M1 the flag is parsed and never sent": (send, ""),
        "M2 the move is ignored, every run sends static": (send, '    payload["camera_motion"] = "static"\n'),
        "M3 the wrong key name": ('payload["camera_motion"] = args.camera_motion', 'payload["camera"] = args.camera_motion'),
        "M4 the move list widened by one": ('"orbit_left", "orbit_right")   # GenerateRequest', '"orbit_left", "orbit_right", "dolly")   # GenerateRequest'),
        "M5 the move list loses one": ('"roll_cw", "roll_ccw",\n', '"roll_cw",\n'),
        "M6 any move accepted": ('choices=CAMERA_MOTIONS, metavar="NAME"', 'metavar="NAME"'),
        "M7 the default is a move, not static": ('CAMERA_MOTION_DEFAULT = "static" ', 'CAMERA_MOTION_DEFAULT = "pan_left" '),
        "M8 a run without the flag sends nothing": (send, '    if args.camera_motion != CAMERA_MOTION_DEFAULT:\n        payload["camera_motion"] = args.camera_motion\n'),
    }
    for name, (old, new) in table.items():
        if old not in src:
            check(f"{name} is catchable", False, "the text this mutant replaces is not in the runner (the probe is stale)")
            continue
        mod = load_from_source(src.replace(old, new, 1), "mutant")
        before = len(RESULTS)
        QUIET = True
        try:
            outcomes = judge(mod, "mutant ")
        finally:
            QUIET = False
        del RESULTS[before:]
        check(f"{name}: at least one check goes RED on it", any(o is False for o in outcomes), f"{outcomes.count(False)} of {len(outcomes)} checks failed")


def main() -> int:
    src = RUNNER.read_text(encoding="utf-8", errors="replace")
    import run_generation_test as R
    judge(R)
    mutants(src)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print()
    print(f"probe_runner_camera: {len(failed)} failures of {len(RESULTS)}" if failed else f"probe_runner_camera: all {len(RESULTS)} green")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
