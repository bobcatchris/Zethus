"""Unit probe (CPU only): verifies per-model Prompt+ instruction templates (Z-160).

The reference sheets are imported here from the vendored engine by module - the oracle - and compared with what
``prompt_plus.instructions()`` returns, which reads them from their files (ast, never imported). ``shared.prompt_enhancer`` loads
torch at import, so this probe needs an interpreter that has torch (CPU is enough); tools/ops/probe_mmgp_free.py B5 is the
run under the blocker that refuses the vendored engine.

Asserts that prompt_plus.instructions() returns the exact expected template across families:
- h3_fl2va / FastH3: 3-line FL2VA structure (integrated_multimodal_description, overall_soundscape, non_diegetic_music)
- ltx25_uncensored: 60-100w cinematic audiovisual paragraph (and image-to-video variant)
- wan22: cinematic director prompt (T2V / IT2V)
- qwen21_turbo: visual artist prompt (and cutout RGBA variant)
- krea_noct: visual artist prompt
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
zethus_path = Path("G:/1ai/Zethus")
if zethus_path.exists() and str(zethus_path) not in sys.path:
    sys.path.insert(0, str(zethus_path))

from app.engine import prompt_plus

# the vendored engine's root, for this probe's own reference imports (importing `app` no longer puts it on the path)
sys.path.insert(0, str(ROOT / "backend" / "engine"))
from models.qwen21.enhancer import COMMON, GENERATION  # noqa: E402
from shared.prompt_enhancer.prompt_enhance_utils import (  # noqa: E402
    IT2I_VISUAL_PROMPT,
    IT2V_CINEMATIC_PROMPT,
    T2I_VISUAL_PROMPT,
    T2V_CINEMATIC_PROMPT,
)


def test_h3_template():
    t_text = prompt_plus.instructions(family="h3_fl2va", kind="video")
    assert "integrated_multimodal_description:" in t_text, "H3 text must contain integrated_multimodal_description"
    assert "overall_soundscape:" in t_text, "H3 text must contain overall_soundscape"
    assert "non_diegetic_music:" in t_text, "H3 text must contain non_diegetic_music"
    assert t_text == prompt_plus.H3_FL2VA_PROMPT_INFOS

    # FastH3 also resolves to H3 template
    t_fasth3 = prompt_plus.instructions(family="h3_fasth3_omni", kind="video")
    assert t_fasth3 == prompt_plus.H3_FL2VA_PROMPT_INFOS


def test_h3_image_template():
    """The three H3 image families are STILLS: no video fields, thinking on, output-only answer."""
    families = ("ph3_image", "minimax_h3_image", "minimax_h3_image_hybrid")
    assert set(families) <= set(prompt_plus.H3_IMAGE_FAMILIES), "H3 image families are not named as a group"
    for fam in families:
        t = prompt_plus.instructions(family=fam, kind="image")
        assert t == prompt_plus.H3_IMAGE_PROMPT_INSTRUCTIONS, f"{fam} must use the still-image template"
        assert "NEVER include thinking" in t, f"{fam} must forbid any reasoning in the reply"
        assert "exactly one paragraph of the final prompt and nothing else" in t, f"{fam} must be output-only"
        assert "Follow the user's prompt exactly" in t, f"{fam} must adhere to the requested details"
        for video_only in ("overall_soundscape", "non_diegetic_music", "[Shot", "<d>"):
            assert video_only not in t, f"{fam} got the FL2VA video template ({video_only})"
        assert prompt_plus.thinking_enabled_for(fam) is True, f"{fam} must run the enhancer with thinking"
        params = prompt_plus.gen_params_for(fam)
        assert params["max_new_tokens"] == prompt_plus.H3_IMAGE_MAX_NEW_TOKENS, f"{fam} token limit"
        assert params["temperature"] == prompt_plus.H3_IMAGE_TEMPERATURE, f"{fam} temperature"
        assert params["thinking_max_tokens"] == prompt_plus.H3_IMAGE_THINKING_MAX_TOKENS, f"{fam} thinking cap"
        assert 0 < params["thinking_max_tokens"] <= 128, "the H3 image thinking cap must stay short"

    # a closed think block and one cut short by the cap both leave only the prompt
    assert prompt_plus.strip_any_thinking("<think>secret</think>a red cube") == "a red cube"
    assert prompt_plus.strip_any_thinking("<thinking>half a thought") == ""
    assert prompt_plus.strip_any_thinking("a red cube") == "a red cube"

    # scope guard: the video H3 families and every other family keep the old behaviour
    assert prompt_plus.thinking_enabled_for("h3_fl2va") is False
    assert prompt_plus.gen_params_for("h3_fl2va")["max_new_tokens"] == prompt_plus.MAX_NEW_TOKENS
    assert prompt_plus.instructions(family="h3_fl2va", kind="video") == prompt_plus.H3_FL2VA_PROMPT_INFOS


def test_ltx_template():
    t_t2v = prompt_plus.instructions(family="ltx25_uncensored", kind="video")
    assert "LTX-2" in t_t2v
    assert "60 to 100 words" in t_t2v
    assert t_t2v == prompt_plus.LTX2_ENHANCED_PROMPT

    t_i2v = prompt_plus.instructions(family="ltx25_uncensored", kind="video", is_i2v=True)
    assert "LTX-2 image-to-video" in t_i2v
    assert t_i2v == prompt_plus.LTX2_ENHANCED_IMAGE_PROMPT

    t_has_img = prompt_plus.instructions(family="ltx25_uncensored", kind="video", has_image=True)
    assert t_has_img == prompt_plus.LTX2_ENHANCED_IMAGE_PROMPT


def test_wan_template():
    t_t2v = prompt_plus.instructions(family="wan22", kind="video")
    assert t_t2v == T2V_CINEMATIC_PROMPT

    t_i2v = prompt_plus.instructions(family="wan22", kind="video", is_i2v=True)
    assert t_i2v == IT2V_CINEMATIC_PROMPT


def test_qwen_template():
    t_t2i = prompt_plus.instructions(family="qwen21_turbo", kind="image")
    assert t_t2i == GENERATION

    t_cutout = prompt_plus.instructions(family="qwen21_turbo", kind="image", cutout=True)
    assert t_cutout == COMMON + prompt_plus.CUTOUT_TARGET

    t_i2i = prompt_plus.instructions(family="qwen21_turbo", kind="image", has_image=True)
    assert t_i2i == IT2I_VISUAL_PROMPT


def test_krea_template():
    t_t2i = prompt_plus.instructions(family="krea_noct", kind="image")
    assert t_t2i == T2I_VISUAL_PROMPT

    t_i2i = prompt_plus.instructions(family="krea_noct", kind="image", has_image=True)
    assert t_i2i == IT2I_VISUAL_PROMPT


def main() -> int:
    tests = [
        ("H3 FL2VA / FastH3 template", test_h3_template),
        ("H3 image stills template, thinking, output-only", test_h3_image_template),
        ("LTX-Video 2.5 templates (T2V & I2V)", test_ltx_template),
        ("Wan 2.2 templates (T2V & I2V)", test_wan_template),
        ("Qwen 2.1 templates (standard, cutout, image)", test_qwen_template),
        ("Krea Nocturne templates", test_krea_template),
    ]
    failed = 0
    for name, test_fn in tests:
        try:
            test_fn()
            print(f"PASS  {name}")
        except Exception as exc:
            print(f"FAIL  {name}: {exc}")
            failed += 1
    if failed == 0:
        print(f"\nALL {len(tests)} TESTS PASSED.")
        return 0
    print(f"\n{failed} TESTS FAILED.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
