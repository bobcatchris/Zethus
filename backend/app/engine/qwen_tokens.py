"""A prompt's token ids for the MiniMax H3 text encoder, with no torch: the gateway's half of the core's Qwen3-VL encoder.

The engine's H3 text encoder (``backend/engine/models/minimax_h3/text_encoder.py``, ``MiniMaxH3TextEncoder``) tokenises the prompt with a
Hugging Face ``AutoTokenizer`` over the Qwen3-VL checkpoint folder's own ``tokenizer.json``: ``tokenizer(text, add_special_tokens=False)``, no
stripping, no BOS, no padding, and a job with nothing to show the encoder but an empty prompt is the single pad token (``entries or [TEXT_PAD]``).
A prompt that only has text (no first/last picture: a picture's presentation needs the vision tower, which the core does not run) is exactly
those ids, so what the core's text encoder takes is ``encode(prompt)`` and nothing else: the core runs the 50 layers over them and the rows it
returns are the engine's ``last_hidden_state``.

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

    def encode(self, prompt: str) -> list[int]:
        """The tokens of ``prompt`` (``add_special_tokens=False``); an empty prompt is the one pad token, as the engine's presentation makes it."""
        ids = [int(i) for i in self._tokenizer.encode(str(prompt), add_special_tokens=False).ids]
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
