"""Generate the committed chat-template parity golden (Z-840 Step 1b.4).

The native Jinja-subset engine (native/tokenizers/jinja) must reproduce HF apply_chat_template's
rendered prompt bit-for-bit, and the existing native tokenizer must then encode it to the same IDs.
This script is the reference side: it loads each family's real tokenizer with HF AutoTokenizer and
calls apply_chat_template (the truest reference, including HF's special-token injection), capturing
both the rendered string (tokenize=False) and the IDs (tokenize=True). The host ctest reads the
committed golden, renders natively, and compares the string then the IDs.

The golden is committed; refresh by hand when a spec or the battery changes. Checkpoints resolve
through ZETHUS_CKPTS_DIR or <repo>/ckpts (same convention as gen_tokenizer_parity.py).

Run:  backend/.venv/Scripts/python.exe tools/ops/gen_chat_template_parity.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "native" / "tests" / "data" / "chat_template_parity.json"


def ckpts_root() -> Path:
    env = os.environ.get("ZETHUS_CKPTS_DIR")
    if env:
        return Path(env)
    return ROOT / "ckpts"


# name -> (encoder dir, template file). The template file is chat_template.jinja, chat_template.json
# ({"chat_template": "..."}), or tokenizer_config.json (embedded chat_template).
# Increment 1: Gemma 3. Later increments add Qwen3-VL, Qwen3.5, Gemma 4.
SPECS = [
    ("gemma3_12b", "encoders/gemma-3-12b-it-qat-q4_0-unquantized", "chat_template.json"),
]


def gemma3_battery() -> list[dict]:
    return [
        {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": False},
        {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "a courier stops in the rain"}], "add_generation_prompt": True},
        {"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}], "add_generation_prompt": True},
        {"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}], "add_generation_prompt": False},
        {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Bye"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "  padded  "}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "café naïve 中文 😀"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": ""}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "Describe this."}]}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "Describe"}, {"type": "image"}, {"type": "text", "text": "please"}]}], "add_generation_prompt": True},
        {"messages": [{"role": "system", "content": [{"type": "text", "text": "Sys."}]}, {"role": "user", "content": "Q"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "line1\nline2"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "a<bos>b<start_of_turn>c"}], "add_generation_prompt": True},
    ]


BATTERIES = {"gemma3_12b": gemma3_battery}


def main() -> int:
    from transformers import AutoTokenizer

    root = ckpts_root()
    specs = []
    for name, enc_dir, tmpl_file in SPECS:
        enc_path = root / enc_dir
        tk = AutoTokenizer.from_pretrained(str(enc_path))
        cases = []
        for shape in BATTERIES[name]():
            messages = shape["messages"]
            agp = shape["add_generation_prompt"]
            extra = shape.get("extra", {})
            rendered = tk.apply_chat_template(messages, tokenize=False, add_generation_prompt=agp, **extra)
            ids = tk.apply_chat_template(messages, tokenize=True, add_generation_prompt=agp, **extra)
            kwargs = {"add_generation_prompt": agp}
            kwargs.update(extra)
            for attr in ("bos_token", "eos_token", "unk_token", "pad_token"):
                val = getattr(tk, attr, None)
                if val is not None:
                    kwargs[attr] = str(val)
            cases.append({"messages": messages, "kwargs": kwargs, "rendered": rendered, "ids": ids})
        specs.append({"name": name, "encoder": enc_dir, "template": tmpl_file,
                      "tokenizer": f"{enc_dir}/tokenizer.json", "cases": cases})
        print(f"  {name}: {len(cases)} cases")
        for c in cases[:2]:
            print(f"    rendered={c['rendered']!r}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"specs": specs}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(specs)} specs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())