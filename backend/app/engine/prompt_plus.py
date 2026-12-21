"""Prompt+: the reference text of the prompt rewrite, for the probes that hold the core's enhancer to it.

The rewrite itself is the native core's (``native/core/src/qwen9b_text.cpp``, the ``enhance_prompt`` command): on a core route the core's
own enhancer rewrites the prompt before a pre-stage tokenizes it, and the standalone rewrite goes to the same command. The Python writer
that lived here - the language model loaded under its own short-lived memory profile - is gone (handoff 2026-12-20).

What remains is the text and the numbers the core's enhancer mirrors, kept as the reference ``probe_prompt_plus_instructions.py`` holds:
the per-family instruction sheets (:func:`instructions`), the cut-out paragraph (:data:`CUTOUT_TARGET`), the decode limits
(:func:`gen_params_for`, :data:`MAX_NEW_TOKENS`), :func:`strip_any_thinking` and :func:`duration_sentence` (Z-648; the native route does
not carry a clip length to the enhancer yet, see ``probe_z648_enhancer_duration.py``).

Pure Python: no torch, and nothing of the reference engine is imported - its sheets are read from their files with
:func:`reference_sheet` (they live in modules that load torch and loaded the memory manager).
"""
from __future__ import annotations

import ast

from .. import config


# Z-387: the settled cap (Argon 00:41) - the 768 was the model card's limit, not a budget
MAX_NEW_TOKENS = 320         # the Qwen Image 2.1 definition's limit for a rewritten prompt
TEMPERATURE, TOP_P = 1.0, 0.9

# The generation paragraph for a picture that is a cut-out on a transparent background. The image model's own
# paragraph asks the writer to develop "background" into a full frame; given that, the writer dresses the
# subject in an invented setting (a cafe, patrons, a window), the image model draws what the prompt
# describes, and the alpha channel comes out solid (measured: 97 % opaque). The trained opening and closing
# lines are asked for in so many words, so the rewrite already has the shape the image model was trained on.
CUTOUT_TARGET = (
    "\nThe target is a NEW IMAGE drawn as an isolated CUT-OUT: an RGBA image with transparency whose "
    "background is fully transparent. Write a present-tense description of the finished image, as an observer "
    "looking at it. Open with \"This is an RGBA image with transparency.\" and close with \"The image has alpha "
    "channel and the background is transparent.\" Between them describe only the subject and whatever it holds "
    "or touches: its pose and placement in the frame, materials, colors, the light on its surfaces and fine "
    "detail. Nothing exists around the subject, so write no room, scenery, ground, horizon, sky, backdrop, "
    "blurred background, atmosphere or background figures. Keep fixed user details unchanged. Describe "
    "observable content instead of issuing commands. Use one natural paragraph, usually 60-150 words, shorter "
    "when the request is already precise.")


# The three H3 still-image families. `instructions()` below used to match every family whose name
# contains "h3", so these still models were handed the FL2VA *video* template - shots, a soundscape
# and dialogue tags - and Prompt+ wrote an audiovisual scene for a picture. They are scoped here and
# nowhere else: the H3 video families keep FL2VA, and every other family keeps its own template.
H3_IMAGE_FAMILIES = frozenset({"ph3_image", "minimax_h3_image", "minimax_h3_image_hybrid"})

# Hidden reasoning helps these short, often underspecified prompts, but it spends the same token
# budget as the answer: the limit leaves headroom for the thinking block that `clean_enhanced_text`
# strips before the text reaches the image model. The answer itself is instructed to be one paragraph.
H3_IMAGE_MAX_NEW_TOKENS = 384
H3_IMAGE_TEMPERATURE = 0.85
H3_IMAGE_TOP_P = 0.9
# The engine's default thinking budget is 2000 tokens (plus 3000 extra headroom). A short prompt
# does not need that: 128 hidden tokens are enough to check the rewrite, and ~2 s of decode on this
# card instead of half a minute. The answer token budget is unchanged; thinking is stripped after.
H3_IMAGE_THINKING_MAX_TOKENS = 128

H3_IMAGE_PROMPT_INSTRUCTIONS = (
    "You are writing the prompt for a STILL IMAGE. Rewrite the user's idea into a single, present-tense "
    "description of the finished picture, as an observer looking at it.\n\n"
    "Preserve the user's subject, intent, setting, language, and every exact word they put in quotes. "
    "Describe only what can be seen: the subject and its pose, appearance and materials, the composition "
    "and framing, the light and colour, and fine surface detail. Expand a vague idea with concrete visual "
    "detail; never replace the user's idea with a different one.\n\n"
    "Rules:\n"
    "- Write one natural paragraph of about 60 to 120 words. Start directly with the scene.\n"
    "- Spell out who is present, their pose and what they hold, and the state of every object. Never rely on "
    "the model to infer them: an underspecified 'rowing boat' defaults to oars out with nobody aboard.\n"
    "- No camera moves, cuts, timestamps, shots, motion over time, sound, dialogue, music or soundscape.\n"
    "- Do not invent proper names, brands, or backstory for unnamed subjects.\n"
    "- Follow the user's prompt exactly: keep every named subject, count, colour, material, pose and "
    "quoted word. Do not drop, soften or replace a requested detail.\n"
    "- Think privately and briefly, then discard it. NEVER include thinking, reasoning, analysis, "
    "<think> blocks or any trace of them in your reply - not even one short line. Your entire reply must "
    "be exactly one paragraph of the final prompt and nothing else: no headings, labels, bullet points, "
    "code fences, explanations, notes, apologies, or commentary about the task."
)


def strip_any_thinking(text: str) -> str:
    """Defence in depth for the H3 image families: drop a think block, closed or cut off by the cap."""
    import re
    cleaned = re.sub(r"^\s*<think(?:ing)?>.*?(?:</think(?:ing)?>|\Z)", "", str(text or ""),
                     flags=re.IGNORECASE | re.DOTALL).strip()
    return cleaned


def thinking_enabled_for(family: str) -> bool:
    """Private reasoning is on for the three H3 still-image families only; every other family is unchanged."""
    return (family or "").lower() in H3_IMAGE_FAMILIES


def gen_params_for(family: str) -> dict:
    """The decode limits for one family: tuned only for the H3 image families, global defaults otherwise."""
    if (family or "").lower() in H3_IMAGE_FAMILIES:
        return {"max_new_tokens": H3_IMAGE_MAX_NEW_TOKENS,
                "temperature": H3_IMAGE_TEMPERATURE, "top_p": H3_IMAGE_TOP_P,
                "thinking_max_tokens": H3_IMAGE_THINKING_MAX_TOKENS}
    return {"max_new_tokens": MAX_NEW_TOKENS, "temperature": TEMPERATURE, "top_p": TOP_P,
            "thinking_max_tokens": None}


# MiniMax H3 FL2VA instruction template
H3_FL2VA_PROMPT_INFOS = (
    "Describe the resulting audiovisual scene chronologically in English: subjects, actions, camera, light and sound. "
    "Preserve exact requested speech/lettering in its original language. With control video, describe the desired result and "
    "retained context; with start/end images, describe the motion connecting them.\n\n"
    "Use these three fields together, with no blank lines inside a window:\n"
    "integrated_multimodal_description: [Shot 1] The courier stops, turns to camera and says (S1) <d>[English] Made it.</d>\n"
    "overall_soundscape: Rain on the awning and wet footsteps.\n"
    "non_diegetic_music: N/A\n\n"
    "For supplied frame anchors, prepend: `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.` "
    "Start-only uses Picture 1 at zero; end-only uses Picture 1 at the exact end and final shot; both use Picture 1 at zero and Picture 2 at the end. "
    "Keep identity, clothes, layout and lighting consistent.\n\n"
    "Shot 1 has no timestamp. Later cuts use `[Shot N] At MM:SS.mmm, ...` with increasing times. Keep speaker IDs stable and exact speech/lyrics inside `<d>[Language] ...</d>`. "
    "A line crossing a cut uses `<scenetrans>` at both connecting points; `<cutoff>` marks speech interrupted by the ending. Quote visible lettering separately. "
    "Ambience goes in `overall_soundscape`; audience-only score in `non_diegetic_music` (`N/A` for none)."
)

# LTX-Video 2.5 instruction templates
LTX2_ENHANCED_PROMPT = (
    "You are an expert cinematic director writing a single enhanced prompt for LTX-2, a model that generates video and synchronized audio together.\n\n"
    "Rewrite the user's idea into one chronological audiovisual scene. Preserve the user's subject, intent, setting, language, and any exact spoken words. "
    "Expand only with what matters on screen and in the mix: appearance, ordered action, camera, light, ambience, and who says what.\n\n"
    "Rules:\n"
    "- Write one tight paragraph of about 60 to 100 words. Turn the idea into a scene; do not summarise or restate the user's wording back to them.\n"
    "- Do not invent proper names, brands, or backstory for unnamed subjects. Add dialogue only when the user's idea includes speech or a speaker; otherwise describe ambience and action.\n"
    "- Keep one continuous shot unless the user asks for cuts.\n"
    "- Put spoken words in double quotes and name the speaker and delivery.\n"
    "- Say what should be heard. Do not leave the soundtrack implicit.\n"
    "- Start directly with the scene. No title, headings, bullet points, notes, explanations, or commentary about the task.\n"
    "- Output only the final prompt."
)

LTX2_ENHANCED_IMAGE_PROMPT = (
    "You are an expert cinematic director writing a single enhanced prompt for LTX-2 image-to-video, a model that generates video and synchronized audio together.\n\n"
    "You receive the user's idea and a caption or view of the start image. Treat the image as the source of truth for visible identity, wardrobe, subject count, environment, framing, lighting, and style. "
    "If the user text conflicts with the image, keep the image's identity and scene setup while following the user's requested action and mood.\n\n"
    "Write one tight paragraph of about 60 to 100 words describing how the image's scene moves forward. Preserve the image's framing and light direction. "
    "Add ordered action, camera movement, ambience, and exact quoted dialogue.\n\n"
    "Rules:\n"
    "- Describe motion and change, not the whole image as a still.\n"
    "- Do not invent proper names, brands, or backstory for unnamed subjects. Add dialogue only when the user's idea or the image includes a speaker; otherwise describe ambience and action.\n"
    "- Keep one continuous shot unless the user asks for cuts.\n"
    "- Put spoken words in double quotes and name the speaker and delivery.\n"
    "- Say what should be heard. Do not leave the soundtrack implicit.\n"
    "- Start directly with the action. No title, headings, bullet points, notes, explanations, or commentary about the task.\n"
    "- Output only the final prompt."
)


def reference_sheet(relative: str, name: str) -> str:
    """One sheet of the reference engine's prompt text: the module-level string called ``name`` in
    ``backend/engine/<relative>``, read from the file with ast and never imported.

    A sheet is a string literal, or a name already read joined to one (``GENERATION = COMMON + '...'``). Anything
    else a module assigns (a compiled pattern, a call) is skipped: no sheet reads it."""
    path = config.REFERENCE_ENGINE_ROOT / relative
    values: dict[str, str] = {}

    def text_of(node: ast.AST) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return text_of(node.left) + text_of(node.right)
        raise ValueError("not plain text")

    for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            targets = [node.target.id]
        else:
            continue
        try:
            value = text_of(node.value)
        except (ValueError, KeyError):
            continue
        for target in targets:
            values[target] = value
    if name not in values:
        raise LookupError(f"{path}: no plain-text sheet named {name}")
    return values[name]


QWEN_ENHANCER = "models/qwen21/enhancer.py"
PROMPT_UTILS = "shared/prompt_enhancer/prompt_enhance_utils.py"


def instructions(family: str = "qwen21_turbo", kind: str = "image", is_i2v: bool = False, cutout: bool = False, has_image: bool = False) -> str:
    """What the writer is told: model-specific and kind-specific instructions (Z-160)."""
    if cutout:
        return reference_sheet(QWEN_ENHANCER, "COMMON") + CUTOUT_TARGET

    fam = (family or "").lower()

    # MiniMax H3 STILL images: these models draw one picture, not an audiovisual scene. Checked before
    # the broad "h3" match below, which used to hand them the FL2VA video template.
    if fam in H3_IMAGE_FAMILIES:
        return H3_IMAGE_PROMPT_INSTRUCTIONS

    # MiniMax H3 FL2VA / FastH3 (video)
    if fam.startswith("h3_") or "h3" in fam:
        return H3_FL2VA_PROMPT_INFOS

    # LTX-Video 2.3 / 2.5
    if fam.startswith("ltx") or "ltx" in fam or fam == "sulphur":
        return LTX2_ENHANCED_IMAGE_PROMPT if (is_i2v or has_image) else LTX2_ENHANCED_PROMPT

    # Qwen 2.1 Image
    if fam.startswith("qwen"):
        if has_image:
            return reference_sheet(PROMPT_UTILS, "IT2I_VISUAL_PROMPT")
        return reference_sheet(QWEN_ENHANCER, "GENERATION")

    # Wan 2.1 / 2.2 and default video
    if kind == "video" or is_i2v or fam.startswith("wan"):
        return reference_sheet(PROMPT_UTILS, "IT2V_CINEMATIC_PROMPT" if (is_i2v or has_image) else "T2V_CINEMATIC_PROMPT")
    return reference_sheet(PROMPT_UTILS, "IT2I_VISUAL_PROMPT" if has_image else "T2I_VISUAL_PROMPT")


def duration_sentence(seconds) -> str:
    """Z-648: the clip length the writer is told, in the reference engine's words (wgp.py): the video seconds at two decimals,
    trailing zeros stripped, appended to the system prompt. Empty when there is no clip length to write."""
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return ""
    if not (0.0 < value < float("inf")):             # also refuses NaN
        return ""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"\n\nThe video duration is {text} seconds. Keep the described action within this duration."