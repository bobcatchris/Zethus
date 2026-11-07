#!/usr/bin/env python3
"""Golden file for the core's MiniMax H3 text encoder (native/core/include/zethus/core/h3_text.hpp).

The golden is what the ENGINE's own encoder (backend/engine/models/minimax_h3/text_encoder.py, MiniMaxH3TextEncoder.encode) makes for a prompt: the
Qwen3-VL language model cut after layer 50, no final norm, as bfloat16 [tokens, 5120]. The core's native encoder is judged against it by
native/tests/models/cuda_h3_text_test.cpp (it needs the card). The file is written to Temp/golden/ (never committed):

    h3_text_<name>.safetensors     ids            I32  [tokens]          the prompt's token ids
                                   hidden_states  BF16 [tokens, 5120]    the engine's states for them
                                   metadata "zethus": {"schema": "zethus.native.h3_text_golden/1", "prompt": ..., "source": ..., "ids_sha256": ...}

Where the engine's states come from:

  --from-cache DIR   the worker's own text cache entry for the prompt (Temp/ipc_text_cache/<family>/<key>/text_hidden_states.safetensors, a
                     [1, tokens, 5120] bfloat16 tensor the worker wrote when a job ran with that prompt). The token count must be the prompt's
                     (the check that the entry is for this prompt: a cache entry carries no text).

The tokens are the engine's: tokenizer(prompt, add_special_tokens=False) of the Qwen3-VL tokenizer, here by the `tokenizers` library on the same
tokenizer.json (the way the gateway will tokenize it, torch free).

    venv-cuda/bin/python native/tools/h3_text_golden.py beach --prompt "A calm beach at sunrise, ..." --from-cache Temp/ipc_text_cache/h3_eros/<key>
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

TOKENIZER = "encoders/Qwen3-VL-32B-Instruct/tokenizer.json"
SCHEMA = "zethus.native.h3_text_golden/1"
HIDDEN = 5120


def checkpoint_root() -> Path:
    env = os.environ.get("ZETHUS_CKPTS_DIR")
    return Path(env) if env else Path.home() / "zethus-ckpts"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="the golden's name (h3_text_<name>.safetensors)")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--from-cache", required=True, metavar="DIR", help="a worker text cache entry holding text_hidden_states.safetensors")
    parser.add_argument("--out-dir", default=None, help="default: ZETHUS_GOLDEN_DIR or <repo>/Temp/golden")
    args = parser.parse_args()

    from safetensors.torch import load_file, save_file
    from tokenizers import Tokenizer
    import torch

    repo = Path(__file__).resolve().parents[2]
    out_dir = Path(args.out_dir or os.environ.get("ZETHUS_GOLDEN_DIR") or repo / "Temp" / "golden")
    tokenizer_path = checkpoint_root() / TOKENIZER
    if not tokenizer_path.is_file():
        print(f"no tokenizer at {tokenizer_path} (set ZETHUS_CKPTS_DIR)", file=sys.stderr)
        return 2
    ids = Tokenizer.from_file(str(tokenizer_path)).encode(args.prompt, add_special_tokens=False).ids

    entry = Path(args.from_cache) / "text_hidden_states.safetensors"
    states = load_file(str(entry))["hidden_states"]
    if states.dtype != torch.bfloat16 or states.dim() not in (2, 3) or states.shape[-1] != HIDDEN:
        print(f"{entry}: expected bfloat16 [tokens, {HIDDEN}] or [1, tokens, {HIDDEN}], got {states.dtype} {tuple(states.shape)}", file=sys.stderr)
        return 2
    states = states.reshape(-1, HIDDEN).contiguous()
    if states.shape[0] != len(ids):
        print(f"{entry} holds {states.shape[0]} rows but the prompt is {len(ids)} tokens: this entry is not for this prompt", file=sys.stderr)
        return 2
    if not torch.isfinite(states.float()).all():
        print(f"{entry} holds values that are not finite", file=sys.stderr)
        return 2

    meta = {
        "schema": SCHEMA,
        "prompt": args.prompt,
        "source": f"worker text cache entry {Path(args.from_cache).name}",
        "ids_sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest(),
        "tokens": len(ids),
        "abs_max": float(states.float().abs().max()),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"h3_text_{args.name}.safetensors"
    save_file({"ids": torch.tensor(ids, dtype=torch.int32), "hidden_states": states}, str(out), metadata={"zethus": json.dumps(meta)})
    print(f"wrote {out}: {len(ids)} tokens, abs max {meta['abs_max']:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
