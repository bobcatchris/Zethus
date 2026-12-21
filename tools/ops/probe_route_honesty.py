"""Route honesty (Argon msg-602, ZCode-1 slice): three answers the gateway and the route now give plainly.

  A  the gateway refuses a V control clip on h3_fl2va, h3_eros and h3_fasth3_omni (msg-604) whose picture count is not
     5 + 17n (5, 22, 39, 56 inside the 64-picture cap), with the count and the rule in the text; it never snaps the user's
     pictures; VG is unchanged on the masked pair; FastH3 keeps refusing VG by the letter rule; reference pictures do not
     hide the count refusal
  B  Prompt+ is not a route input: a job that asks for it gets the same route as one that does not (the core's enhancer
     rewrites the prompt before the text stage), and nothing about it moves a job off the core
  C  with no core connected the decision is the one the core cannot take, and the reason says only that - no worker runs it,
     and the source carries no worker wording
  D  source pins: the gateway's 5 + 17n count rule itself (the Python pipeline it mirrored, and the bridge's H3 branch that
     handed a guide clip to it, are deleted, handoff 2026-12-20), and the no-core wording is the one checked above

CPU and torch-free: it calls app.main's check_conditioning and routing.route_for with the manifest on disk. Nothing is
dispatched, no lease, no worker, no GPU. Each mutant is run in process and must go RED.

    S:\\Zethus\\backend\\.venv\\Scripts\\python.exe tools\\ops\\probe_route_honesty.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app import main as gateway                        # noqa: E402
from app.engine.ipc import routing                     # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

PNG = "data:image/jpeg;base64,AAAA"
STUDIO_NEGATIVE = "blurry, low quality, artifacts, watermark"   # frontend useSettingsStore.ts DEFAULT_NEGATIVE_PROMPT
HW = {"backend": "rocm", "device": "gfx1100", "arch": "gfx1100"}
CAPS = {"model.h3_fl2va": "e2e_verified", "model.h3_fasth3_omni": "e2e_verified"}
SHAPE = {"width": 832, "height": 480, "frames": 22}
COUNT_FAMILIES = ("h3_fl2va", "h3_eros", "h3_fasth3_omni")     # msg-604: FastH3 joins the count set
MASKED_FAMILIES = ("h3_fl2va", "h3_eros")                       # the families whose letters include VG
ACCEPTED_COUNTS = [5, 22, 39, 56]

passed = 0
failed = 0
_QUIET = False                               # the mutant runs print only their summary line
_ROUTING_SRC_OVERRIDE: str | None = None     # a mutant may set this to test the wording check against altered source


def check(ok: bool, label: str, detail: str = "") -> None:
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
    if not _QUIET:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def info(label: str) -> None:
    if not _QUIET:
        print(f"[INFO] {label}")


def gw_outcome(family: str, count: int | None = None, mode: str = "V", **extra):
    """(status, detail): status None when the gateway accepts the request, else 422 with its text."""
    body = {"model_id": "x", "prompt": "p", **extra}
    if count is not None:
        body["guide_frames"] = [PNG] * count
        body["guide_mode"] = mode
    try:
        gateway.check_conditioning(gateway.GenerateRequest(**body), {"engine_family": family})
        return None, ""
    except gateway.HTTPException as exc:
        return exc.status_code, str(exc.detail)


def hybrid_job(prompt_enhancer: str = "") -> dict:
    """A plain first-frame FL2VA-shaped request with the negative prompt cleared: the only case the hybrid route runs."""
    return {"job_id": "h", "model_id": "x", "prompt": "a test prompt", "negative_prompt": "", "resolution": "832x480",
            "frames": 22, "seed": 1, "steps": 8, "cfg": 1.0, "image_b64": PNG, "prompt_enhancer": prompt_enhancer}


def decide(family: str, job: dict, caps: dict | None = CAPS):
    return routing.route_for(family, family, hardware=HW, core_capabilities=caps, shape=SHAPE,
                             inputs=routing.job_inputs(job))


def routing_source() -> str:
    if _ROUTING_SRC_OVERRIDE is not None:
        return _ROUTING_SRC_OVERRIDE
    return Path(routing.__file__).read_text(encoding="utf-8")


def pipeline_source() -> str:
    return (ROOT / "backend" / "engine" / "models" / "minimax_h3" / "pipeline.py").read_text(encoding="utf-8")


def bridge_source() -> str:
    return (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")


def no_core_wording_ok(src: str) -> bool:
    return ("but no connected core advertises it" in src
            and "supervised Python worker" not in src and "never downgrades" not in src)


def run_suite() -> int:
    global passed, failed
    passed = failed = 0

    # -- A. the gateway: the count rule on the two families ---------------------------------------------------
    for family in COUNT_FAMILIES:
        accepted = []
        wrong = []
        for n in range(1, 65):
            status, _ = gw_outcome(family, n, "V")
            if status is None:
                accepted.append(n)
            if (status is None) != (n in ACCEPTED_COUNTS):
                wrong.append((n, status))
        check(not wrong, f"A {family}: a V clip is refused exactly when its count is not 5 + 17n, counts 1 to 64",
              f"accepted={accepted} mismatches={wrong}")
        check(accepted == ACCEPTED_COUNTS, f"A {family}: the accepted V counts are 5, 22, 39, 56", str(accepted))

    for family in COUNT_FAMILIES:
        status, detail = gw_outcome(family, 24, "V")
        check(status == 422 and "5 + 17n" in detail and "this clip sends 24" in detail
              and "The count is not changed for you" in detail,
              f"A {family}: the 422 names the count, the rule and the no-snap rule", detail)

    for family in MASKED_FAMILIES:
        ok_vg = all(gw_outcome(family, n, "VG")[0] is None for n in (1, 3, 22, 24, 64))
        check(ok_vg, f"A {family}: VG is not refused by the count rule (counts 1, 3, 22, 24, 64)")

    # FastH3 takes no VG (its letters are "" and V, CONDITIONING_GUIDE_LETTERS): the VG branch refuses it, naming the masked
    # pair, and the count rule never runs on a VG clip
    status, detail = gw_outcome("h3_fasth3_omni", 22, "VG")
    check(status == 422 and "use it on: h3_eros, h3_fl2va" in detail and "5 + 17n" not in detail,
          "A h3_fasth3_omni: VG is still refused by the letter rule (masked pair named), not the count rule", detail)

    check("h3_fasth3_omni" in gateway.H3_VIDEO_COUNT_FAMILIES,
          "A FastH3 is in the count set (msg-604: YES; same reference path as the two masked families)")

    # the reference pictures do not hide the count refusal: a FastH3 V clip with image_refs still gets the count 422
    status, detail = gw_outcome("h3_fasth3_omni", 24, "V", image_refs=[PNG, PNG])
    check(status == 422 and "this clip sends 24" in detail,
          "A h3_fasth3_omni: a V clip of 24 with reference pictures (image_refs) still gets the count 422", detail)
    status, _ = gw_outcome("h3_fasth3_omni", 22, "V", image_refs=[PNG, PNG])
    check(status is None, "A h3_fasth3_omni: a V clip of 22 with reference pictures is accepted by the count rule", str(status))

    # -- B. the route: Prompt+ on the native/hybrid route ------------------------------------------------------
    d = decide("h3_fl2va", hybrid_job(""))
    check(d.mode in ("hybrid", "native"), "B h3_fl2va, negative cleared, first frame, no Prompt+: stays hybrid or native", f"mode={d.mode}")
    plain, plus = decide("h3_fl2va", hybrid_job("")), decide("h3_fl2va", hybrid_job("T"))
    check(plus.mode == plain.mode in ("hybrid", "native") and "Prompt+" not in plus.reason,
          "B h3_fl2va, Prompt+ on: the same route as without it, and no Prompt+ in the reason", f"mode={plus.mode}: {plus.reason}")
    plain, plus = decide("h3_fasth3_omni", hybrid_job("")), decide("h3_fasth3_omni", hybrid_job("T"))
    check(plus.mode == plain.mode in ("hybrid", "native") and "Prompt+" not in plus.reason,
          "B h3_fasth3_omni, Prompt+ on: the same route as without it", f"mode={plus.mode}: {plus.reason}")
    check("prompt_enhancer" not in (routing.job_inputs({"prompt_enhancer": "T"}) or {}),
          "B Prompt+ is not a route input: nothing about it is handed to the route as something the core must take")

    # -- C. the no-core reason names the mode it returns -----------------------------------------------------
    d = decide("h3_fl2va", hybrid_job(""), caps=None)
    check(d.mode == "legacy" and "no connected core advertises it" in d.reason and "worker" not in d.reason,
          "C no core connected: the decision the core cannot take, and the reason says only that", d.reason)
    check(no_core_wording_ok(routing_source()), "C the routing source carries the no-core wording and no worker wording")

    # -- D. source pins the gateway and the route depend on ---------------------------------------------------
    main_src = (ROOT / "backend" / "app" / "main.py").read_text(encoding="utf-8")
    check("return count >= 5 and (count - 5) % 17 == 0" in main_src,
          "D the gateway's own count rule is 5 + 17n, at least five pictures (the rule section A exercises)")
    check("def _conditioning_tensors(" not in bridge_source(),
          "D no Python conditioning tensors are built for a control clip any more (the core takes the pictures)")

    return failed


def main() -> int:
    global _ROUTING_SRC_OVERRIDE, _QUIET
    failures = run_suite()
    print()
    print("ALL PASS" if failures == 0 else f"FAILED {failures} check(s)")
    if failures:
        return 1

    # mutants: each one must turn the suite RED
    mutants = []

    def mutant(name, apply, restore):
        mutants.append((name, apply, restore))

    saved_set = gateway.H3_VIDEO_COUNT_FAMILIES
    saved_count = gateway.h3_video_count_ok
    saved_job_inputs = routing.job_inputs
    saved_refused = routing._refused_input

    def _apply_empty_set():
        gateway.H3_VIDEO_COUNT_FAMILIES = frozenset()

    def _apply_accept_24():
        gateway.h3_video_count_ok = lambda n: saved_count(n) or n == 24

    def _apply_prompt_is_a_route_input():
        # Prompt+ rides the job as a route input again, and an input the entry does not take moves the job off the core
        routing.job_inputs = lambda job: None if job is None else {**saved_job_inputs(job), "prompt_enhancer": bool(job.get("prompt_enhancer"))}

        def refuse(entry, inputs, *a, **k):
            if inputs and inputs.get("prompt_enhancer"):
                return "prompt_enhancer", "Prompt+ (prompt_enhancer)", "the core would skip it without a note"
            return saved_refused(entry, inputs, *a, **k)
        routing._refused_input = refuse

    def _apply_old_no_core_wording():
        global _ROUTING_SRC_OVERRIDE
        _ROUTING_SRC_OVERRIDE = routing_source().replace(
            "but no connected core advertises it", "but no connected core advertises it; the supervised Python worker runs it", 1)
        assert "supervised Python worker" in _ROUTING_SRC_OVERRIDE
    def _restore_all():
        global _ROUTING_SRC_OVERRIDE
        gateway.H3_VIDEO_COUNT_FAMILIES = saved_set
        gateway.h3_video_count_ok = saved_count
        routing.job_inputs = saved_job_inputs
        routing._refused_input = saved_refused
        _ROUTING_SRC_OVERRIDE = None

    def _apply_fasth3_left_out():
        gateway.H3_VIDEO_COUNT_FAMILIES = frozenset({"h3_fl2va", "h3_eros"})

    mutant("M1 the count set emptied (no V count refusal)", _apply_empty_set, _restore_all)
    mutant("M2 the count rule accepts 24", _apply_accept_24, _restore_all)
    mutant("M6 FastH3 left out of the count set (msg-604)", _apply_fasth3_left_out, _restore_all)
    mutant("M3 Prompt+ is a route input again (a job that asks for it leaves the core)", _apply_prompt_is_a_route_input, _restore_all)
    mutant("M5 the old no-core wording comes back", _apply_old_no_core_wording, _restore_all)

    caught = 0
    print()
    for name, apply, restore in mutants:
        apply()
        _QUIET = True
        crashed = ""
        try:
            red = run_suite()
        except Exception as exc:        # a mutant that breaks the call itself is caught too: the suite cannot pass on it
            red = max(failed, 1)
            crashed = f" (crashed: {type(exc).__name__})"
        finally:
            restore()
            _QUIET = False
        if red:
            caught += 1
        print(f"[{'RED' if red else 'MISSED'}] {name}: {red} check(s) failed{crashed}")
    print()
    print(f"mutants caught {caught} of {len(mutants)}")
    return 0 if caught == len(mutants) else 1


if __name__ == "__main__":
    sys.exit(main())
