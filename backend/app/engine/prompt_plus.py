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
  On a CUDA card the engine's dense-weight cache for GGUF weights is switched off for the stage's lifetime
  (:func:`_bound_dense_weight_cache`): left on, it fills the card past the cap.
* Seed: the job seed, so a job that is run again with the same seed and prompt gets the same rewrite.

Torch-free to import; everything heavy loads inside :func:`rewrite`.
"""
from __future__ import annotations

import gc
import os
import time

MODEL_NO = 6                 # enhancer table: Qwen3.8 9B uncensored, GGUF
DECODER = "eager"            # native Triton paged eager decode on ROCm (~60 tok/s)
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


class PromptPlusUnavailable(RuntimeError):
    """The language-model stage could not run; the caller renders with the original prompt and says so."""


_DENSE_CACHE_WAS = None      # the engine's own setting, while this stage has the dense-weight cache switched off


def _bound_dense_weight_cache(gguf_qtypes, hip, environ=None) -> bool:
    """Keep the GGUF fallback from filling the card: True when the engine's dense-weight cache was switched off.

    A GGUF weight the engine has no fast kernel for is dequantised to a dense copy per call, and the engine keeps
    every copy it has room for: it asks the card for 4 GB of headroom, not for this project's cap. A 9 GB Q4_K_M
    model is 18 GB dense, so on the CUDA cell (no llama.cpp kernels; the Triton Q4_K/Q6_K kernels now serve the
    prompt enhancer's modules there by default and keep no dense copy, but ``WGP_Q4K_TRITON=0``, a kernel that fails and
    the weights it does not take all end on this fallback) the first forward pass took the card from 1.1 GB to 14.2 GB in two
    seconds and the VRAM guard cancelled the job at 13,586 MB. With the cache off the same rewrite peaks at 9.3 GB. Untouched on HIP (the
    ROCm cell serves these weights with its own Triton kernels), when llama.cpp's kernels are present (they take
    the linear before the fallback), and when ``WGP_GGUF_DENSE_CACHE`` is set (that is the owner's choice)."""
    global _DENSE_CACHE_WAS
    environ = os.environ if environ is None else environ
    if hip is not None or "WGP_GGUF_DENSE_CACHE" in environ or _DENSE_CACHE_WAS is not None:
        return False
    if gguf_qtypes._gguf_cuda_kernels_enabled():
        return False
    _DENSE_CACHE_WAS = bool(gguf_qtypes._GGUF_DENSE_CACHE)
    gguf_qtypes._GGUF_DENSE_CACHE = False
    return True


def _restore_dense_weight_cache() -> None:
    """Give the engine its own cache setting back once the stage has released its model (or failed to load it)."""
    global _DENSE_CACHE_WAS
    if _DENSE_CACHE_WAS is None:
        return
    try:
        from shared.qtypes import gguf as gguf_qtypes
        gguf_qtypes._GGUF_DENSE_CACHE = _DENSE_CACHE_WAS
    finally:
        _DENSE_CACHE_WAS = None


def _load(with_vision: bool = False):
    """Language model + its own Profile 4 manager, loaded under the CPU default device like every family."""
    import torch
    from shared.prompt_enhancer.qwen35_text import load_qwen35_text_prompt_enhancer
    from shared.prompt_enhancer.qwen35_vl import (enhancer_quantization_GGUF, enhancer_quantization_QUANTO_INT8,
                                                  get_qwen35_assets_dir_name, get_qwen35_prompt_enhancer_variant,
                                                  get_qwen35_text_gguf_path, alias_qwen35_text_embedding_for_mmgp,
                                                  load_qwen35_vl_prompt_enhancer)
    from shared.qtypes import gguf as gguf_qtypes
    from shared.qtypes.gguf import get_gguf_compute_dtype
    from shared.utils import files_locator as fl
    from . import engine_bridge
    engine_bridge.prepare_environment()
    _bound_dense_weight_cache(gguf_qtypes, torch.version.hip)
    variant = get_qwen35_prompt_enhancer_variant(MODEL_NO)
    assets_dir = fl.locate_folder(get_qwen35_assets_dir_name(variant), error_if_none=False)
    if not assets_dir:
        raise PromptPlusUnavailable("the Prompt+ language model files are not installed")
    backend = enhancer_quantization_QUANTO_INT8 if MODEL_NO == 4 else enhancer_quantization_GGUF
    if backend == enhancer_quantization_GGUF:
        weights = get_qwen35_text_gguf_path(assets_dir, variant=variant, backend=backend)
        if not weights or not os.path.isfile(weights):
            raise PromptPlusUnavailable(f"Prompt+ language model weights missing: {os.path.basename(weights or '')}")
        default_dtype = get_gguf_compute_dtype()
    else:
        weights = None
        default_dtype = torch.bfloat16
    previous = torch.get_default_device()
    torch.set_default_device(None)
    try:
        import inspect
        sig = inspect.signature(load_qwen35_text_prompt_enhancer)
        call_kwargs = {
            "model_path": weights,
            "assets_dir": assets_dir,
            "default_dtype": default_dtype,
            "backend": backend,
            "attn_implementation": "sdpa",
            "variant": variant,
            "speculative_decoding": False,
            "kv_cache_int8": False,
        }
        if "requested_lm_engine" in sig.parameters:
            call_kwargs["requested_lm_engine"] = DECODER
        filtered = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
        model = load_qwen35_text_prompt_enhancer(**filtered)
        model.eval()
        # ROCm HIP optimization: whole-model static graph replay for single-token decode.
        # model._budget = 0 keeps all weights resident in VRAM (~5.4 GB within cap, 0.0 MB spill),
        # so TextEngine captures and replays the whole model in 1 driver call (eliminating 800+ CPU launches).
        model._prompt_enhancer_enable_cudagraph = True
        model._prompt_enhancer_speculative_decoding = False
        model._lm_engine_mmgp_graphs = False
        # Argon Z-151: Prompt+ is a transient pre-stage running before DiT denoise.
        # Setting _budget = 0 directs MMGP to keep all Qwen weights resident in VRAM (~5.4 GB
        # within 20,876 MB cap, 0.0 MB spill), eliminating PCIe layer-streaming thrash and
        # achieving ~60 tok/s hardware decode throughput on gfx1100.
        model._budget = 0
        pipe_dict = {"prompt_enhancer_llm_model": model}
        image_caption_model = None
        if with_vision:
            try:
                caption_embedding_model = alias_qwen35_text_embedding_for_mmgp(model)
                image_caption_model, vision_tower_model = load_qwen35_vl_prompt_enhancer(
                    assets_dir=assets_dir,
                    attn_implementation="sdpa",
                    text_model=model,
                    input_embedding_model=caption_embedding_model,
                    backend=enhancer_quantization_GGUF,
                    variant=variant,
                )
                image_caption_model.eval()
                if vision_tower_model is not None:
                    vision_tower_model._budget = 0
                if caption_embedding_model is not None:
                    caption_embedding_model._budget = 0
                pipe_dict["prompt_enhancer_image_caption_vision_tower_model"] = vision_tower_model
                pipe_dict["prompt_enhancer_image_caption_embedding_model"] = caption_embedding_model
            except Exception as exc:
                print(f"[prompt+] vision tower loading skipped or failed: {exc}")
                image_caption_model = None
        manager = engine_bridge._profile_pipe(pipe_dict)
    finally:
        torch.set_default_device(previous)
    return model, manager, image_caption_model


def _release(model, manager, image_caption_model=None) -> None:
    """Give back everything the stage held: the decode engine and its graphs, the profile's blocks and staging."""
    import torch
    steps = [lambda: model.unload()]
    if image_caption_model is not None and hasattr(image_caption_model, "unload"):
        steps.append(lambda: image_caption_model.unload())
    steps.append(lambda: manager.release())
    for step in steps:
        try:
            step()
        except Exception:
            pass
    _restore_dense_weight_cache()
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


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


def instructions(family: str = "qwen21_turbo", kind: str = "image", is_i2v: bool = False, cutout: bool = False, has_image: bool = False) -> str:
    """What the writer is told: model-specific and kind-specific instructions (Z-160)."""
    if cutout:
        from models.qwen21.enhancer import COMMON
        return COMMON + CUTOUT_TARGET

    fam = (family or "").lower()

    # MiniMax H3 FL2VA / FastH3
    if fam.startswith("h3_") or "h3" in fam:
        return H3_FL2VA_PROMPT_INFOS

    # LTX-Video 2.3 / 2.5
    if fam.startswith("ltx") or "ltx" in fam or fam == "sulphur":
        return LTX2_ENHANCED_IMAGE_PROMPT if (is_i2v or has_image) else LTX2_ENHANCED_PROMPT

    # Qwen 2.1 Image
    if fam.startswith("qwen"):
        if has_image:
            from shared.prompt_enhancer.prompt_enhance_utils import IT2I_VISUAL_PROMPT
            return IT2I_VISUAL_PROMPT
        from models.qwen21.enhancer import GENERATION
        return GENERATION

    # Wan 2.1 / 2.2 and default video
    from shared.prompt_enhancer.prompt_enhance_utils import (
        IT2V_CINEMATIC_PROMPT,
        IT2I_VISUAL_PROMPT,
        T2I_VISUAL_PROMPT,
        T2V_CINEMATIC_PROMPT,
    )
    if kind == "video" or is_i2v or fam.startswith("wan"):
        return IT2V_CINEMATIC_PROMPT if (is_i2v or has_image) else T2V_CINEMATIC_PROMPT
    return IT2I_VISUAL_PROMPT if has_image else T2I_VISUAL_PROMPT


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


def _write(model, prompt: str, seed: int, instruction_text: str, cancel_flag=None, on_progress=None,
           video_prompt: bool = False, image_caption_model=None, image=None, duration_seconds=None) -> str:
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

    processor = getattr(image_caption_model, "_prompt_enhancer_processor", None) if image_caption_model else None
    images_list = [image] if image is not None else None

    texts = generate_cinematic_prompt(
        image_caption_model, processor, model, model._prompt_enhancer_tokenizer, [prompt], images_list,
        video_prompt=video_prompt, max_new_tokens=MAX_NEW_TOKENS, prompt_enhancer_instructions=instruction_text,
        do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, seed=int(seed), thinking_enabled=False,
        duration_instructions=duration_sentence(duration_seconds),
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
            family: str = "qwen21_turbo", kind: str = "image", is_i2v: bool = False, image=None,
            duration_seconds: float | None = None) -> dict:
    """Rewrite ``prompt`` for the given family/kind. Returns ``{"text", "seconds", "load_s"}``.

    ``on_progress(done, total, title)`` reports the decode (tokens); ``note(message)`` reports the load;
    ``cutout``: the picture is drawn on a transparent background (see :func:`instructions`).
    Raises :class:`PromptPlusUnavailable` when the stage cannot run and the engine's cancel exception when
    the cancel flag is seen."""
    started = time.perf_counter()
    notify = note or (lambda _message: None)
    if kind != "video":                                  # Z-648: only a video family is told its clip length
        duration_seconds = None
    has_image = image is not None
    model, manager, image_caption_model = None, None, None
    try:
        instruction_text = instructions(family=family, kind=kind, is_i2v=is_i2v, cutout=cutout, has_image=has_image)
        notify("Prompt+: loading the language model")
        model, manager, image_caption_model = _load(with_vision=has_image)
    except PromptPlusUnavailable:
        _restore_dense_weight_cache()
        raise
    except Exception as exc:                                    # noqa: BLE001 - detail goes to the log, not the UI
        print(f"[prompt+] load failed: {type(exc).__name__}: {exc}")
        _restore_dense_weight_cache()
        raise PromptPlusUnavailable("the Prompt+ language model could not be loaded") from exc
    load_s = time.perf_counter() - started
    try:
        notify("Prompt+: writing the prompt")
        text = _write(model, prompt, seed, instruction_text, cancel_flag, on_progress,
                      video_prompt=(kind == "video" or is_i2v),
                      image_caption_model=image_caption_model, image=image, duration_seconds=duration_seconds)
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
        if model is not None and manager is not None:
            _release(model, manager, image_caption_model)
