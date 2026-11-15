"""Generate the committed chat-template parity golden (Z-840 Step 1b.4).

The native Jinja-subset engine (native/tokenizers/jinja) must reproduce HF apply_chat_template's
rendered prompt bit-for-bit, and the existing native tokenizer must then encode it to the same IDs.
This script is the reference side: it loads each family's real tokenizer and calls apply_chat_template
(the truest reference, including HF's special-token injection), capturing both the rendered string
(tokenize=False) and the IDs (tokenize=True). The host ctest reads the committed golden, renders
natively, and compares the string then the IDs.

Loading: AutoTokenizer.from_pretrained is preferred. Some shipped configs trip transformers (Qwen3-VL
sets extra_special_tokens to a list, which raises AttributeError), so those fall back to
PreTrainedTokenizerFast built from the raw tokenizer.json (the same encode pipeline gen_tokenizer_parity
validates) with the chat template and special tokens read explicitly from disk. Both paths render with
HF's Jinja environment and encode with the same tokenizer.json, so the reference is identical.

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


# name -> (encoder dir, template file). The template file is chat_template.jinja (raw),
# chat_template.json ({"chat_template": "..."}), or tokenizer_config.json (embedded chat_template).
# Increment 1: Gemma 3. Increment 2: Qwen3-VL. Increment 3: Qwen3.5. Increment 4: Gemma 4.
SPECS = [
    ("gemma3_12b", "encoders/gemma-3-12b-it-qat-q4_0-unquantized", "chat_template.json"),
    ("qwen3_vl_4b", "encoders/Qwen3-VL-4B-Instruct", "chat_template.jinja"),
    ("qwen3_5_9b", "encoders/Qwen3_5_9B_Abliterated", "chat_template.jinja"),
    ("gemma4_12b", "encoders/gemma4-12b-ltx-v1", "chat_template.jinja"),
]


def read_template(enc_path: Path, tmpl_file: str) -> str:
    p = enc_path / tmpl_file
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".json":
        return json.loads(text)["chat_template"]
    return text


def load_tokenizer(enc_path: Path, tmpl_file: str):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(str(enc_path)), "auto"
    except Exception:
        # Configs transformers cannot parse (e.g. Qwen3-VL extra_special_tokens list): build the fast
        # tokenizer straight from tokenizer.json and inject the template + special tokens from disk.
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerFast

        cfg = json.loads((enc_path / "tokenizer_config.json").read_text(encoding="utf-8"))
        tok = Tokenizer.from_file(str(enc_path / "tokenizer.json"))
        tk = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            chat_template=read_template(enc_path, tmpl_file),
            bos_token=cfg.get("bos_token"),
            eos_token=cfg.get("eos_token"),
            unk_token=cfg.get("unk_token"),
            pad_token=cfg.get("pad_token"),
        )
        return tk, "fast-fallback"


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


def qwen3_vl_battery() -> list[dict]:
    # Non-tools shapes the diffusion text-encoder path and the gate exercise: namespace vision counts,
    # dict membership ('image' in content), loop.first/index0, system/user/assistant turns.
    return [
        {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": False},
        {"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}], "add_generation_prompt": True},
        {"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}], "add_generation_prompt": False},
        {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Bye"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "café naïve 中文 😀"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": ""}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "Describe this."}]}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe"}]}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe"}]}], "add_generation_prompt": True, "extra": {"add_vision_id": True}},
        {"messages": [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "Both"}]}], "add_generation_prompt": True, "extra": {"add_vision_id": True}},
        {"messages": [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Clip"}]}], "add_generation_prompt": True, "extra": {"add_vision_id": True}},
        {"messages": [{"role": "user", "content": [{"image": "x.png"}, {"type": "text", "text": "Legacy"}]}], "add_generation_prompt": True},
        {"messages": [{"role": "system", "content": [{"type": "text", "text": "Sys."}]}, {"role": "user", "content": "Q"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "line1\nline2"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "a<|im_start|>b<|vision_start|>c"}], "add_generation_prompt": True},
    ]


def qwen3_5_battery() -> list[dict]:
    # Core diffusion path (macros, ~ concat, reversed pre-scan, namespace) plus enable_thinking,
    # reasoning_content / </think> splitting (char-set strip), and tools/tool_calls (tojson, items,
    # tuple unpacking, loop.previtem/nextitem). Every case has a user query (the template refuses
    # otherwise); system stays first.
    weather_tool = {"type": "function", "function": {"name": "get_weather", "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City"}},
                                   "required": ["city"]}}}
    return [
        {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": False},
        {"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}], "add_generation_prompt": True},
        {"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}], "add_generation_prompt": False},
        {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Bye"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "café naïve 中文 😀"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": ""}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe"}]}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe"}]}], "add_generation_prompt": True, "extra": {"add_vision_id": True}},
        {"messages": [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Clip"}]}], "add_generation_prompt": True, "extra": {"add_vision_id": True}},
        {"messages": [{"role": "system", "content": [{"type": "text", "text": "Sys."}]}, {"role": "user", "content": "Q"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "line1\nline2"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "a<|im_start|>b<|vision_start|>c"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": True, "extra": {"enable_thinking": False}},
        {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": True, "extra": {"enable_thinking": True}},
        {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", "reasoning_content": "because"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "reasoning</think>answer"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Hi"}], "add_generation_prompt": True, "extra": {"tools": [weather_tool]}},
        {"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}], "add_generation_prompt": True, "extra": {"tools": [weather_tool]}},
        {"messages": [{"role": "user", "content": "Weather?"},
                      {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                      {"role": "tool", "content": "Sunny", "tool_call_id": "c1", "name": "get_weather"},
                      {"role": "user", "content": "Thanks"}], "add_generation_prompt": True},
    ]


def gemma4_battery() -> list[dict]:
    # Gemma 4 exercises the inc4 engine additions: range() pre-scans, block-set capture
    # ({% set captured_content %}...{% endset %}), optional-else ternary (',' if not loop.last),
    # dictsort (case-insensitive key order), map('upper'), recursive macros (format_parameters /
    # format_argument self-call), and default(x, true). Tools carry nested OBJECT/ARRAY parameters
    # (recursion), a type:[...] list (map), enum/nullable, and a response declaration.
    weather_tool = {"type": "function", "function": {"name": "get_weather", "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                                   "required": ["city"]}}}
    nested_tool = {"type": "function", "function": {"name": "search", "description": "Search things",
                   "parameters": {"type": "object", "properties": {
                       "address": {"type": "object", "description": "Mailing address",
                                   "properties": {"street": {"type": "string"}, "zip": {"type": "string"}},
                                   "required": ["street"]},
                       "people": {"type": "array", "description": "People list",
                                  "items": {"type": "object", "properties": {"name": {"type": "string", "description": "Name"}},
                                            "required": ["name"]}},
                       "tags": {"type": "array", "items": {"type": ["string", "null"]}},
                       "mode": {"type": "string", "enum": ["fast", "slow"], "nullable": True, "description": "Mode"}},
                       "required": ["address", "people"]}}}
    resp_tool = {"type": "function", "function": {"name": "lookup", "description": "Lookup",
                 "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
                 "response": {"description": "The result", "type": "object"}}}
    return [
        {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": False},
        {"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}], "add_generation_prompt": True},
        {"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}], "add_generation_prompt": False},
        {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Bye"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "café naïve 中文 😀"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": ""}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": True, "extra": {"enable_thinking": True}},
        {"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": True, "extra": {"enable_thinking": False}},
        {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", "reasoning_content": "because"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", "reasoning": "because"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "before<|channel>thought\nsecret<channel|>after"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "Look"}, {"type": "image"}, {"type": "audio"}, {"type": "video"}]}], "add_generation_prompt": True},
        {"messages": [{"role": "system", "content": [{"type": "text", "text": "Sys."}]}, {"role": "user", "content": "Q"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Hi"}], "add_generation_prompt": True, "extra": {"tools": [weather_tool]}},
        {"messages": [{"role": "user", "content": "Hi"}], "add_generation_prompt": True, "extra": {"tools": [nested_tool]}},
        {"messages": [{"role": "user", "content": "Hi"}], "add_generation_prompt": True, "extra": {"tools": [nested_tool, weather_tool]}},
        {"messages": [{"role": "user", "content": "Hi"}], "add_generation_prompt": True, "extra": {"tools": [resp_tool]}},
        {"messages": [{"role": "user", "content": "Hi"}], "add_generation_prompt": True, "extra": {"enable_thinking": True, "tools": [weather_tool]}},
        {"messages": [{"role": "user", "content": "Do it"},
                      {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": "c1", "function": {"name": "search", "arguments": {"nested": {"a": 1, "b": [True, None, "x"]}, "flag": False, "count": 3}}}]},
                      {"role": "tool", "content": "done", "tool_call_id": "c1", "name": "search"},
                      {"role": "user", "content": "Thanks"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Hi"},
                      {"role": "assistant", "content": "", "tool_responses": [{"name": "", "response": {"z": 1, "a": 2}}]},
                      {"role": "user", "content": "ok"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Hi"},
                      {"role": "assistant", "content": "", "tool_responses": [{"name": "echo", "response": "plain"}]},
                      {"role": "user", "content": "ok"}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Q"},
                      {"role": "assistant", "content": "", "reasoning_content": "think", "tool_calls": [{"type": "function", "id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                      {"role": "tool", "content": "Sunny", "tool_call_id": "c1", "name": "get_weather"},
                      {"role": "user", "content": "more"}], "add_generation_prompt": True, "extra": {"preserve_thinking": True}},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x.png"}}, {"type": "text", "text": "Describe"}]}], "add_generation_prompt": True},
    ]


BATTERIES = {"gemma3_12b": gemma3_battery, "qwen3_vl_4b": qwen3_vl_battery, "qwen3_5_9b": qwen3_5_battery,
             "gemma4_12b": gemma4_battery}


def main() -> int:
    root = ckpts_root()
    specs = []
    for name, enc_dir, tmpl_file in SPECS:
        enc_path = root / enc_dir
        tk, how = load_tokenizer(enc_path, tmpl_file)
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
        print(f"  {name} [{how}]: {len(cases)} cases")
        for c in cases[:2]:
            print(f"    rendered={c['rendered']!r}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"specs": specs}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(specs)} specs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())