"""A prompt's token ids for the LTX 2.5 text encoder, with no torch: the gateway's half of the core's Gemma 4 encoder.

The engine's text encoder tokenises with ``LTXVGemmaTokenizer(path, 1024, fix_mistral_regex=True)``
(backend/engine/models/ltx2/ltx_core/text_encoders/gemma/tokenizer.py), a Hugging Face ``GemmaTokenizerFast`` over the
checkpoint's own ``tokenizer.json``: the prompt is stripped, tokenised, ``<bos>`` goes in front (the file's own post-processor
adds nothing; the Hugging Face class adds the BOS), the ids are cut to the 1024-token window, and the result is padded on the
LEFT with ``<pad>`` up to the window. The padding is the engine's business and nobody downstream reads a padded row (the core's
text head masks it, the connector replaces it with registers, and RoPE only sees differences of positions), so what the core's
text encoder takes is the real tokens alone: ``encode`` gives exactly those, in order, and the core puts them at the positions
``window - n .. window - 1`` where the engine's padded run had them.

Only the ``tokenizers`` library (Rust, no torch) is needed, imported when a tokenizer is made, so the gateway can import this
module and stay torch-free (AGENTS.md rule 3). ``tools/ops/probe_gemma_tokens.py`` compares it with the engine's own wrapper on
a set of prompts, long ones and odd ones included, and is the proof that the two agree.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

# The prompt window of the engine's encoder: LTXVGemmaTokenizer(tokenizer_path, 1024), and the most real tokens a prompt can have.
WINDOW = 1024
TOKENIZER_FILE = "tokenizer.json"
BOS_TOKEN = "<bos>"


class GemmaPromptTokenizer:
    """The ids of a prompt as the engine's tokenizer makes them, the padding left out."""

    def __init__(self, tokenizer_json: str | os.PathLike, window: int = WINDOW):
        if not 1 <= int(window) <= WINDOW:
            raise ValueError(f"the prompt window is 1 to {WINDOW} tokens, not {window}")
        from tokenizers import Tokenizer                              # noqa: PLC0415 (no torch; imported when one is made)

        path = Path(tokenizer_json)
        if not path.is_file():
            raise FileNotFoundError(f"the Gemma tokenizer file is missing: {path}")
        self._tokenizer = Tokenizer.from_file(str(path))
        bos = self._tokenizer.token_to_id(BOS_TOKEN)
        if bos is None:
            raise RuntimeError(f"{path} has no {BOS_TOKEN} token; it is not the Gemma tokenizer the engine uses")
        self._bos = int(bos)
        self.window = int(window)
        self.path = str(path)

    @property
    def bos_id(self) -> int:
        return self._bos

    def encode(self, prompt: str) -> list[int]:
        """``[<bos>] + the tokens of prompt.strip()``, cut to the window (1 to ``window`` ids; an empty prompt is ``[<bos>]``)."""
        text = str(prompt).strip()
        body = self._tokenizer.encode(text, add_special_tokens=False).ids
        return ([self._bos] + [int(i) for i in body])[: self.window]


@functools.lru_cache(maxsize=4)
def _load(path: str, window: int) -> GemmaPromptTokenizer:
    return GemmaPromptTokenizer(path, window)


def tokenizer_for(encoder_checkpoint: str | os.PathLike, window: int = WINDOW) -> GemmaPromptTokenizer:
    """The tokenizer that sits beside the encoder checkpoint (``<dir of the file>/tokenizer.json``), made once per file."""
    return _load(str(Path(encoder_checkpoint).resolve().parent / TOKENIZER_FILE), int(window))


def prompt_token_ids(encoder_checkpoint: str | os.PathLike, prompt: str, window: int = WINDOW) -> list[int]:
    """The real token ids of ``prompt`` for the encoder whose checkpoint file is given."""
    return tokenizer_for(encoder_checkpoint, window).encode(prompt)
