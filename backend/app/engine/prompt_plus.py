"""Prompt+: the language-model stage that rewrites a short image prompt before the picture is drawn.

It is a stage of its own with a short-lived memory profile. The language model is loaded, writes the prompt
and is released again before the image pipeline needs the card, so it never sits next to the transformer in
VRAM or in host RAM, and a job that does not ask for Prompt+ never pays for it.

* Model: the engine's enhancer table entry 6 (Qwen3.8 9B, uncensored, GGUF Q4_K_M, 5.4 GB), decoded with the
  CUDA-graph loop. It is the language model the reference setup on this machine already runs, so the first
  rewrite reads the same way an owner of that setup expects.
* Instructions: the image model's own generation instructions (its model definition ships them), at the
  limit that definition sets for rewritten prompts (768 new tokens). Those instructions ask the writer to
  develop "background" into a full frame, which is the opposite of what a transparent cut-out needs, so a
  cut-out job (RGBA) gets :data:`CUTOUT_TARGET` in place of the generation paragraph.
* Memory: Profile 4 through ``engine_bridge._profile_pipe``, the same single profile call every family uses.
* Seed: the job seed, so a job that is run again with the same seed and prompt gets the same rewrite.

Torch-free to import; everything heavy loads inside :func:`rewrite`.
"""
from __future__ import annotations

import gc
import os
import time

MODEL_NO = 6                 # enhancer table: Qwen3.8 9B uncensored, GGUF
DECODER = "cg"               # CUDA-graph decode loop
MAX_NEW_TOKENS = 768         # the Qwen Image 2.1 definition's limit for a rewritten prompt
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


class PromptPlusUnavailable(RuntimeError):
    """The language-model stage could not run; the caller renders with the original prompt and says so."""


def _load():
    """Language model + its own Profile 4 manager, loaded under the CPU default device like every family."""
    import torch
    from shared.prompt_enhancer.qwen35_text import load_qwen35_text_prompt_enhancer
    from shared.prompt_enhancer.qwen35_vl import (enhancer_quantization_GGUF, get_qwen35_assets_dir_name,
                                                  get_qwen35_prompt_enhancer_variant, get_qwen35_text_gguf_path)
    from shared.qtypes.gguf import get_gguf_compute_dtype
    from shared.utils import files_locator as fl
    from . import engine_bridge
    variant = get_qwen35_prompt_enhancer_variant(MODEL_NO)
    assets_dir = fl.locate_folder(get_qwen35_assets_dir_name(variant), error_if_none=False)
    if not assets_dir:
        raise PromptPlusUnavailable("the Prompt+ language model files are not installed")
    weights = get_qwen35_text_gguf_path(assets_dir, variant=variant, backend=enhancer_quantization_GGUF)
    if not os.path.isfile(weights):
        raise PromptPlusUnavailable(f"Prompt+ language model weights missing: {os.path.basename(weights)}")
    previous = torch.get_default_device()
    torch.set_default_device(None)
    try:
        model = load_qwen35_text_prompt_enhancer(
            model_path=weights, assets_dir=assets_dir, default_dtype=get_gguf_compute_dtype(),
            backend=enhancer_quantization_GGUF, attn_implementation="sdpa", requested_lm_engine=DECODER,
            variant=variant, speculative_decoding=False, kv_cache_int8=False)
        model.eval()
        manager = engine_bridge._profile_pipe({"prompt_enhancer_llm_model": model})
    finally:
        torch.set_default_device(previous)
    return model, manager


def _release(model, manager) -> None:
    """Give back everything the stage held: the decode engine and its graphs, the profile's blocks and staging."""
    import torch
    for step in (lambda: model.unload(), lambda: manager.release()):
        try:
            step()
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass


def instructions(family: str = "qwen21_turbo", kind: str = "image", is_i2v: bool = False, cutout: bool = False) -> str:
    """What the writer is told: model-specific and kind-specific instructions."""
    if cutout:
        from models.qwen21.enhancer import COMMON
        return COMMON + CUTOUT_TARGET
    if family.startswith("qwen21"):
        from models.qwen21.enhancer import GENERATION
        return GENERATION
    from shared.prompt_enhancer.prompt_enhance_utils import (
        IT2V_CINEMATIC_PROMPT,
        T2I_VISUAL_PROMPT,
        T2V_CINEMATIC_PROMPT,
    )
    if kind == "video" or is_i2v:
        return IT2V_CINEMATIC_PROMPT if is_i2v else T2V_CINEMATIC_PROMPT
    return T2I_VISUAL_PROMPT


def _write(model, prompt: str, seed: int, instruction_text: str, cancel_flag=None, on_progress=None,
           video_prompt: bool = False) -> str:
    """One rewrite on a loaded language model; returns the cleaned text.

    Raises :class:`PromptPlusUnavailable` for an empty answer and the engine's cancel exception when the
    cancel flag is seen. The seed makes the same prompt and seed write the same text."""
    from shared.prompt_enhancer.progress import EnhancementProgress
    from shared.prompt_enhancer.prompt_enhance_utils import clean_enhanced_text, generate_cinematic_prompt

    def report(counts, desc="", total=0, unit="tokens"):
        if on_progress is not None:
            on_progress(int(counts[0]), int(counts[1]), "Prompt+")

    def stop_requested():
        return bool(cancel_flag is not None and cancel_flag.is_set())

    texts = generate_cinematic_prompt(
        None, None, model, model._prompt_enhancer_tokenizer, [prompt], None,
        video_prompt=video_prompt, max_new_tokens=MAX_NEW_TOKENS, prompt_enhancer_instructions=instruction_text,
        do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, seed=int(seed), thinking_enabled=False,
        generation_callbacks={"stop_requested": stop_requested,
                              "enhancement_progress": EnhancementProgress(callback=report)})
    if stop_requested():
        from .engine_bridge import GenerationCancelled
        raise GenerationCancelled()
    text = clean_enhanced_text(texts[0] if texts else "")
    if not text:
        raise PromptPlusUnavailable("the Prompt+ language model returned no text")
    return text


def rewrite(prompt: str, seed: int, cancel_flag=None, on_progress=None, note=None, cutout: bool = False,
            family: str = "qwen21_turbo", kind: str = "image", is_i2v: bool = False) -> dict:
    """Rewrite ``prompt`` for the given family/kind. Returns ``{"text", "seconds", "load_s"}``.

    ``on_progress(done, total, title)`` reports the decode (tokens); ``note(message)`` reports the load;
    ``cutout``: the picture is drawn on a transparent background (see :func:`instructions`).
    Raises :class:`PromptPlusUnavailable` when the stage cannot run and the engine's cancel exception when
    the cancel flag is seen."""
    started = time.perf_counter()
    notify = note or (lambda _message: None)
    try:
        instruction_text = instructions(family=family, kind=kind, is_i2v=is_i2v, cutout=cutout)
        notify("Prompt+: loading the language model")
        model, manager = _load()
    except PromptPlusUnavailable:
        raise
    except Exception as exc:                                    # noqa: BLE001 - detail goes to the log, not the UI
        print(f"[prompt+] load failed: {type(exc).__name__}: {exc}")
        raise PromptPlusUnavailable("the Prompt+ language model could not be loaded") from exc
    load_s = time.perf_counter() - started
    try:
        notify("Prompt+: writing the prompt")
        text = _write(model, prompt, seed, instruction_text, cancel_flag, on_progress,
                      video_prompt=(kind == "video" or is_i2v))
        return {"text": text, "seconds": round(time.perf_counter() - started, 2), "load_s": round(load_s, 2)}
    except (PromptPlusUnavailable, KeyboardInterrupt):
        raise
    except Exception as exc:                                    # noqa: BLE001
        from .engine_bridge import GenerationCancelled
        if isinstance(exc, GenerationCancelled):
            raise
        print(f"[prompt+] rewrite failed: {type(exc).__name__}: {exc}")
        raise PromptPlusUnavailable("the Prompt+ language model could not write a prompt") from exc
    finally:
        _release(model, manager)
