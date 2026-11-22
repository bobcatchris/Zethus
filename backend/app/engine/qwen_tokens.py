"""A prompt's token ids for the MiniMax H3 text encoder, with no torch: the gateway's half of the core's Qwen3-VL encoder.

The engine's H3 text encoder (``backend/engine/models/minimax_h3/text_encoder.py``, ``MiniMaxH3TextEncoder``) tokenises the prompt with a
Hugging Face ``AutoTokenizer`` over the Qwen3-VL checkpoint folder's own ``tokenizer.json``: ``tokenizer(text, add_special_tokens=False)``, no
stripping, no BOS, no padding, and a job with nothing to show the encoder but an empty prompt is the single pad token (``entries or [TEXT_PAD]``).
A prompt that only has text is exactly those ids, so what the core's text encoder takes is ``encode(prompt)`` and nothing else: the core runs the 50
layers over them and the rows it returns are the engine's ``last_hidden_state``.

A prompt with pictures (the first and last frame of a clip) is the engine's own presentation: for each picture N, in the order first then last, the
tokens of ``"<Picture N>: "`` (each text segment is tokenised on its own), the vision start marker, ONE image placeholder and the vision end marker; then
the prompt's tokens. :meth:`QwenPromptTokenizer.encode_with_pictures` makes exactly that, and the core (IPC 1.6, the capability ``pictures.h3``) repeats each
placeholder for the rows its picture takes at the job's size (:func:`picture_rows` is the same arithmetic, so that the gateway knows the expanded length
before it sends the job).

Only the ``tokenizers`` library (Rust, no torch) is needed, imported when a tokenizer is made, so the gateway can import this module and stay
torch-free (AGENTS.md rule 3). ``tools/ops/probe_qwen_tokens.py`` compares it with the engine's own Hugging Face tokenizer on a set of prompts,
long ones and odd ones included, and is the proof that the two agree.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

# The most tokens the core's encoder takes (native/core/include/zethus/core/h3_text.hpp, kTextMaxTokens). A longer prompt stays on the worker's encoder.
MAX_TOKENS = 2048
TOKENIZER_FILE = "tokenizer.json"
TEXT_PAD = 151643                                    # <|endoftext|>: what the engine encodes for an empty presentation
VISION_START = 151652                                # <|vision_start|>, <|image_pad|>, <|vision_end|>: a picture's markers and its placeholder
IMAGE_PAD = 151655
VISION_END = 151653
# What the vision tower makes of a picture (native/core/src/h3_vision.cpp picture_grid, and the engine's _visual_patches): the picture is scaled to a
# multiple of 32 on each side inside these bounds, one row of the prompt for every 32 x 32 block.
PICTURE_FACTOR = 32
PICTURE_MIN_SAMPLES = 65536
PICTURE_MAX_SAMPLES = 16777216


class QwenPromptTokenizer:
    """The ids of a prompt as the engine's tokenizer makes them."""

    def __init__(self, tokenizer_json: str | os.PathLike):
        from tokenizers import Tokenizer                              # noqa: PLC0415 (no torch; imported when one is made)

        path = Path(tokenizer_json)
        if not path.is_file():
            raise FileNotFoundError(f"the Qwen tokenizer file is missing: {path}")
        self._tokenizer = Tokenizer.from_file(str(path))
        pad = self._tokenizer.token_to_id("<|endoftext|>")
        if pad is None or int(pad) != TEXT_PAD:
            raise RuntimeError(f"{path} does not have <|endoftext|> as token {TEXT_PAD}; it is not the Qwen3-VL tokenizer the engine uses")
        self.path = str(path)

    def tokens(self, text: str) -> list[int]:
        """The tokens of one text segment (``add_special_tokens=False``), none for an empty one."""
        return [int(i) for i in self._tokenizer.encode(str(text), add_special_tokens=False).ids]

    def encode(self, prompt: str) -> list[int]:
        """The tokens of ``prompt`` (``add_special_tokens=False``); an empty prompt is the one pad token, as the engine's presentation makes it."""
        return self.tokens(prompt) or [TEXT_PAD]

    # Krea 2 text conditioning, mirroring backend/engine/models/krea2/krea2_main.py
    # (Qwen3VLConditioner). The prefix is 34 tokens and the suffix 5 tokens with this tokenizer.
    KREA_CONDITION_PREFIX = (
        "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, "
        "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
        "<|im_start|>user\n"
    )
    KREA_CONDITION_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
    KREA_PREFIX_TOKENS = 34
    KREA_SUFFIX_TOKENS = 5

    def encode_krea_conditioning(self, prompt: str, max_length: int = 512) -> list[int]:
        """The token ids the Krea 2 Qwen3-VL 4B conditioner feeds its language model, text-only.

        Mirrors ``Qwen3VLConditioner._tokenize``'s *content*: the 34-token system/user prefix, the
        prompt, then the 5-token assistant suffix. The worker pads the middle to a fixed 541 rows
        because it batches several prompts at once; the native core runs one prompt at a time, so
        those masked padding rows are omitted (they carry no signal in the worker either). The
        native core captures layers 1,4,...,34 and drops the 34 prefix rows, so the result is the
        real [tokens, 12, 2560] mid-layer stack for the Krea DiT.
        """
        prefix_ids = self.tokens(self.KREA_CONDITION_PREFIX)
        prompt_ids = self.tokens(str(prompt))[: max(1, int(max_length))]
        suffix_ids = self.tokens(self.KREA_CONDITION_SUFFIX)[: self.KREA_SUFFIX_TOKENS]
        return prefix_ids + prompt_ids + suffix_ids

    # Qwen-Image 2.1 text conditioning, mirroring backend/engine/models/qwen21/pipeline.py
    # (QwenImage21Pipeline): the t2i template is the system prompt, the user prompt, the assistant
    # turn; the states the DiT takes are the encoder's last-layer output with the 14 system rows
    # dropped (the native core drops them - dit2d_pipeline.cpp kQwen21Prefix).
    QWEN21_SYS_PROMPT = "Comprehend and analyze the provided prompt."
    QWEN21_CONDITION_PREFIX = "<|im_start|>system\n" + QWEN21_SYS_PROMPT + "<|im_end|>\n"
    QWEN21_CONDITION_USER = "<|im_start|>user\n"
    QWEN21_CONDITION_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
    QWEN21_PREFIX_TOKENS = 14

    def encode_qwen21_conditioning(self, prompt: str, max_length: int = 512) -> list[int]:
        """The token ids the Qwen-Image 2.1 8B encoder is fed, text-only (the reference's t2i template).

        The system prefix is exactly the reference's 14 tokens (asserted at construction by
        ``test_qwen_tokens``); the native core drops those rows before the states reach the DiT,
        exactly as the reference's ``_drop_idx`` slice does.
        """
        prefix_ids = self.tokens(self.QWEN21_CONDITION_PREFIX)
        if len(prefix_ids) != self.QWEN21_PREFIX_TOKENS:
            raise RuntimeError(f"the Qwen21 template prefix is {len(prefix_ids)} tokens, not {self.QWEN21_PREFIX_TOKENS}: "
                               f"{self.path} is not the tokenizer the engine uses")
        user_ids = self.tokens(self.QWEN21_CONDITION_USER + str(prompt))[: max(1, int(max_length))]
        suffix_ids = self.tokens(self.QWEN21_CONDITION_SUFFIX)
        return prefix_ids + user_ids + suffix_ids

    def encode_with_pictures(self, prompt: str, pictures: int) -> list[int]:
        """The engine's presentation of ``prompt`` with ``pictures`` pictures (first, then last): per picture its label, the markers and one placeholder, then the
        prompt. The placeholders are not expanded here: the core repeats each for the rows its picture takes."""
        ids: list[int] = []
        for number in range(1, int(pictures) + 1):
            ids.extend(self.tokens(f"<Picture {number}>: "))
            ids.extend((VISION_START, IMAGE_PAD, VISION_END))
        ids.extend(self.tokens(prompt))
        return ids or [TEXT_PAD]


@functools.lru_cache(maxsize=4)
def _load(path: str) -> QwenPromptTokenizer:
    return QwenPromptTokenizer(path)


def tokenizer_for(encoder_checkpoint: str | os.PathLike) -> QwenPromptTokenizer:
    """The tokenizer that sits beside the encoder checkpoint (``<dir of the file>/tokenizer.json``), made once per file. The folder is the one the file
    is *named* in: the checkpoint can be a link into another program's folder of models on a machine that shares them, and that folder has no tokenizer."""
    return _load(str(Path(os.path.abspath(os.fspath(encoder_checkpoint))).parent / TOKENIZER_FILE))


def prompt_token_ids(encoder_checkpoint: str | os.PathLike, prompt: str) -> list[int]:
    """The token ids of ``prompt`` for the encoder whose checkpoint file is given (any length: ``fits`` says whether the core takes it)."""
    return tokenizer_for(encoder_checkpoint).encode(prompt)


def fits(ids) -> bool:
    """Whether the core's encoder takes this many tokens."""
    return 1 <= len(ids) <= MAX_TOKENS


def prompt_token_ids_with_pictures(encoder_checkpoint: str | os.PathLike, prompt: str, pictures: int) -> list[int]:
    """The token ids of ``prompt`` shown with ``pictures`` pictures, for the encoder whose checkpoint file is given (one placeholder per picture)."""
    return tokenizer_for(encoder_checkpoint).encode_with_pictures(prompt, pictures)


def picture_rows(height: int, width: int) -> int:
    """The rows of the prompt a picture of ``height`` x ``width`` takes once the vision tower has seen it: the picture is scaled to the nearest multiple of 32 on
    each side (halves to the even one, as Python's round does), scaled down into 16.8 megasamples or up to 65,536, and every 32 x 32 block is one row."""
    import math

    height, width = int(height), int(width)
    if height <= 0 or width <= 0:
        raise ValueError(f"a picture of {height} x {width} has no size")
    factor = PICTURE_FACTOR
    target_h = max(factor, round(height / factor) * factor)
    target_w = max(factor, round(width / factor) * factor)
    if target_h * target_w > PICTURE_MAX_SAMPLES:
        scale = math.sqrt((height * width) / PICTURE_MAX_SAMPLES)
        target_h = max(factor, math.floor(height / scale / factor) * factor)
        target_w = max(factor, math.floor(width / scale / factor) * factor)
    elif target_h * target_w < PICTURE_MIN_SAMPLES:
        scale = math.sqrt(PICTURE_MIN_SAMPLES / (height * width))
        target_h = math.ceil(height * scale / factor) * factor
        target_w = math.ceil(width * scale / factor) * factor
    return (target_h // factor) * (target_w // factor)


def expanded_size(ids, pictures: int, height: int, width: int) -> int:
    """How many tokens the core's encoder reads for ``ids`` (with ``pictures`` placeholders) once each placeholder is repeated for its picture's rows."""
    return len(ids) - int(pictures) + int(pictures) * picture_rows(height, width)
