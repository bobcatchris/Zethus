"""M458 Z-641 and Z-643: the gateway takes a control clip, with the letters each family offers (CPU, torch-free).

Static and CPU-only: it calls ``gateway.check_conditioning`` with entries and never builds a job, a worker or a model.
Rulings: Argon msg-459 (10) letters by family set; (5) ltx23_uncensored joins the list (same ltx2 pipeline).

  A  h3_fasth3_omni (Z-641) takes a control clip with no guide mode and with V (5 pictures: the msg-604 count rule)
  B  ltx25_uncensored (Z-643) takes a control clip with no guide mode and with VG (Raw Format); V is refused (not offered)
  C  h3_fasth3_omni refuses VG: masked denoising is for the families that draw their own masks
  D  ltx23_uncensored takes "" and VG, refuses V (same set as ltx25_uncensored)
  E  a family off the list (qwen21_turbo) stays refused with 422
  F  the 64-picture cap still applies to the new families
  G  a last frame is not widened to h3_fasth3_omni (Z-645 is the start frame, not the last); the uncensored pair takes one (Z-673)
  H  the transfer letters (PVG, DVG, EVG, OVG, MVG) and the other letters are refused by the request type itself
  I  the masked families are unchanged: h3_eros takes VG, ltx25_distilled refuses VG with 422
  J  mutants: the pre-change list refuses the six accept cases of A, B and D; widening the uncensored letter set to
     V accepts the two refusals of B and D; both must be caught

    python tools/ops/probe_m458_guide_lists.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from pydantic import ValidationError                           # noqa: E402
from app import main as gateway                                # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

OLD_GUIDE = {"wan22", "h3_eros", "h3_fl2va", "ltx25_distilled", "ltx23_distilled", "sulphur"}
NEW_GUIDE = set(gateway.CONDITIONING_GUIDE)
NEW_LETTERS = dict(gateway.CONDITIONING_GUIDE_LETTERS)
FRAMES = ["data:image/jpeg;base64,AAAA"] * 3
PNG = "data:image/png;base64,AA"
NEW_FAMILIES = ("h3_fasth3_omni", "ltx25_uncensored", "ltx23_uncensored")
UNCENSORED = ("ltx25_uncensored", "ltx23_uncensored")

passed = 0
failed = 0


def req(**kw):
    body = {"model_id": "x", "prompt": "p"}
    body.update(kw)
    return gateway.GenerateRequest(**body)


def outcome(family: str, **kw):
    """None when the rack accepts the request, else the HTTP status it refuses with."""
    try:
        gateway.check_conditioning(req(**kw), {"engine_family": family})
        return None
    except gateway.HTTPException as exc:
        return exc.status_code


def check(ok: bool, label: str, detail: str = "") -> None:
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


# -- A. h3_fasth3_omni takes a control clip, plain and V ----------------------------------------------
# msg-604: a V clip on FastH3 must be 5 + 17n pictures (the pipeline's reference-video rule), so the V case uses 5
FRAMES5 = ["data:image/jpeg;base64,AAAA"] * 5
for mode, frames in (("", FRAMES), ("V", FRAMES5)):
    got = outcome("h3_fasth3_omni", guide_frames=frames, guide_mode=mode)
    check(got is None, f"A h3_fasth3_omni takes a control clip, guide mode {mode!r}", str(got))

# -- B. ltx25_uncensored: plain and VG are offered, V is not -------------------------------------------
for mode in ("", "VG"):
    got = outcome("ltx25_uncensored", guide_frames=FRAMES, guide_mode=mode)
    check(got is None, f"B ltx25_uncensored takes a control clip, guide mode {mode!r}", str(got))
got = outcome("ltx25_uncensored", guide_frames=FRAMES, guide_mode="V")
check(got == 422, "B ltx25_uncensored refuses guide mode 'V' with 422 (not one of its letters)", str(got))

# -- C. VG stays refused on the non-masked H3 family ---------------------------------------------------
got = outcome("h3_fasth3_omni", guide_frames=FRAMES, guide_mode="VG")
check(got == 422, "C h3_fasth3_omni refuses guide mode VG with 422", str(got))

# -- D. ltx23_uncensored: the same set as ltx25_uncensored ---------------------------------------------
for mode in ("", "VG"):
    got = outcome("ltx23_uncensored", guide_frames=FRAMES, guide_mode=mode)
    check(got is None, f"D ltx23_uncensored takes a control clip, guide mode {mode!r}", str(got))
got = outcome("ltx23_uncensored", guide_frames=FRAMES, guide_mode="V")
check(got == 422, "D ltx23_uncensored refuses guide mode 'V' with 422", str(got))

# -- E. a family off the list stays refused -----------------------------------------------------------
got = outcome("qwen21_turbo", guide_frames=FRAMES, guide_mode="")
check(got == 422, "E qwen21_turbo still refuses a control clip with 422", str(got))

# -- F. the picture cap ------------------------------------------------------------------------------
for fam in NEW_FAMILIES:
    got = outcome(fam, guide_frames=["data:image/jpeg;base64,AA"] * 65, guide_mode="")
    check(got == 422, f"F {fam} refuses 65 control pictures with 422", str(got))

# -- G. no last frame on the new families (Z-673 later gave the uncensored pair an end frame) ----------
got = outcome("h3_fasth3_omni", image_end_b64=PNG)
check(got == 422, "G h3_fasth3_omni still refuses a last frame with 422 (Z-645 is the start frame)", str(got))
for fam in UNCENSORED:
    got = outcome(fam, image_end_b64=PNG)
    check(got is None, f"G {fam} takes an end frame (Z-673, msg-529: in CONDITIONING_IMAGE_END)", str(got))

# -- H. transfer letters never reach the rack ---------------------------------------------------------
for letter in ("PVG", "DVG", "EVG", "OVG", "MVG", "I", "KFI", "V&G"):
    try:
        req(guide_frames=FRAMES, guide_mode=letter)
        check(False, f"H the request type refuses guide mode {letter!r}")
    except ValidationError:
        check(True, f"H the request type refuses guide mode {letter!r}")

# -- I. masked families unchanged ---------------------------------------------------------------------
got = outcome("h3_eros", guide_frames=FRAMES, guide_mode="VG")
check(got is None, "I h3_eros still takes VG (masked denoising, it draws its own masks)", str(got))
got = outcome("ltx25_distilled", guide_frames=FRAMES, guide_mode="VG")
check(got == 422, "I ltx25_distilled still refuses VG with 422", str(got))

# -- L. the masked-denoising refusal names the masked-denoising families only ----------------------------
def refusal_detail(family: str, **kw):
    """None when the rack accepts the request, else the 422's detail text."""
    try:
        gateway.check_conditioning(req(**kw), {"engine_family": family})
        return None
    except gateway.HTTPException as exc:
        return exc.detail


detail = refusal_detail("wan22", guide_frames=FRAMES, guide_mode="VG")
check(isinstance(detail, str) and detail.endswith("use it on: h3_eros, h3_fl2va"),
      "L the VG refusal on a non-masked family names h3_eros and h3_fl2va only (the uncensored pair takes VG as Raw Format)",
      str(detail))

# -- J. mutants ---------------------------------------------------------------------------------------
gateway.CONDITIONING_GUIDE = OLD_GUIDE
try:
    red = sum(outcome(fam, guide_frames=(FRAMES5 if mode == "V" else FRAMES), guide_mode=mode) == 422 for fam, mode in
              (("h3_fasth3_omni", ""), ("h3_fasth3_omni", "V"), ("ltx25_uncensored", ""), ("ltx25_uncensored", "VG"),
               ("ltx23_uncensored", ""), ("ltx23_uncensored", "VG")))
finally:
    gateway.CONDITIONING_GUIDE = NEW_GUIDE
check(red == 6, "J mutant: the pre-change list refuses the six accept cases of A, B and D", f"{red} of 6 refused")

wide = dict(NEW_LETTERS)
wide["ltx25_uncensored"] = frozenset({"", "V", "VG"})
wide["ltx23_uncensored"] = frozenset({"", "V", "VG"})
gateway.CONDITIONING_GUIDE_LETTERS = wide
try:
    accepted = sum(outcome(fam, guide_frames=FRAMES, guide_mode="V") is None for fam in UNCENSORED)
finally:
    gateway.CONDITIONING_GUIDE_LETTERS = NEW_LETTERS
check(accepted == 2, "J mutant: widening the uncensored letters to V accepts the two refusals of B and D",
      f"{accepted} of 2 accepted by the widened set")

# -- K. the list and the letters as shipped -----------------------------------------------------------
check(NEW_GUIDE == OLD_GUIDE | set(NEW_FAMILIES), "K the list is the old list plus the three families",
      str(sorted(NEW_GUIDE)))
check(NEW_LETTERS["ltx25_uncensored"] == {"", "VG"} and NEW_LETTERS["ltx23_uncensored"] == {"", "VG"},
      "K the uncensored pair offers No Video Process and VG, nothing else")

print(f"\n{passed} of {passed + failed} hold, {failed} failing")
sys.exit(1 if failed else 0)
