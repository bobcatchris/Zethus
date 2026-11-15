"""Generate the committed tokenizer parity golden (Z-839 Step 1b).

The native tokenizer (native/tokenizers) must reproduce HF AutoTokenizer's token IDs bit-for-bit. This
script is the reference side: it loads each spec's real tokenizer.json with the `tokenizers` library and
encodes a fixed battery, writing native/tests/data/tokenizer_parity.json. The host ctest tokenizer_test
reads that committed golden and the same tokenizer.json files, encodes natively, and compares every ID.

The golden is committed; this generator is run by hand to refresh it (e.g. when a spec or the battery
changes). The ctest needs no Python and no HF at run time. Checkpoints resolve through ZETHUS_CKPTS_DIR
or <repo>/ckpts, the same convention the native side uses; the encoder dirs are junctions, resolved by
the direct path.

Run:  backend/.venv/Scripts/python.exe tools/ops/gen_tokenizer_parity.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "native" / "tests" / "data" / "tokenizer_parity.json"


def ckpts_root() -> Path:
    env = os.environ.get("ZETHUS_CKPTS_DIR")
    if env:
        return Path(env)
    return ROOT / "ckpts"


# name -> tokenizer.json path relative to the checkpoint root. Step 1b.1 covers the Qwen families
# (Qwen3-VL shares one tokenizer across 4B/8B/32B; Qwen3.5 uses the marks-in-word Split regex). Step 1b.2
# adds Gemma 3/4 SentencePiece BPE (Replace " "->U+2581, byte_fallback/fuse_unk, TemplateProcessing BOS).
# Step 1b.3 adds UMT5-XXL Unigram (Replace-regex " {2,}"->" ", Metaspace, Viterbi, TemplateProcessing EOS).
SPECS = [
    ("qwen3_vl_4b", "encoders/Qwen3-VL-4B-Instruct/tokenizer.json"),
    ("qwen3_vl_32b", "encoders/Qwen3-VL-32B-Instruct/tokenizer.json"),
    ("qwen3_5_9b", "encoders/Qwen3_5_9B_Abliterated/tokenizer.json"),
    ("qwen3_5_4b", "encoders/Qwen3_5_4B_Abliterated/tokenizer.json"),
    ("gemma3_12b", "encoders/gemma-3-12b-it-qat-q4_0-unquantized/tokenizer.json"),
    ("gemma4_12b", "encoders/gemma4-12b-ltx-v1/tokenizer.json"),
    ("umt5_xxl", "encoders/umt5-xxl/tokenizer.json"),
]

# ASCII, Unicode (CJK/Cyrillic/Greek/Hangul/emoji/ligatures/fullwidth/combining marks), punctuation,
# whitespace runs and newlines, dialogue contractions, and every Qwen vision/chat special tag.
BATTERY = [
    "Hello, world!",
    "don't stop",
    "  trailing  ",
    "line1\nline2\r\n",
    "a1b22c333",
    "x  y\tz",
    "end   ",
    "I'll we're they've",
    "a\n\nb",
    "  \n\n  ",
    "tab\there",
    "café naïve",
    "中文",
    "a courier stops in the rain",
    "",
    " ",
    "  ",
    "\n",
    "\r\n",
    "x",
    "x y",
    "x 1",
    "\n  x",
    "'something",
    "'S 'T 'RE 'VE 'M 'LL 'D",
    "it's a test",
    "rock 'n' roll",
    "hello...world",
    "a,b;c:d!",
    "  hello  world  ",
    "foo\tbar\nbaz",
    "emoji 😀 test",
    "naïve café résumé",
    "Ωmega αβγ",
    "Привет мир",
    "こんにちは世界",
    "안녕하세요",
    "mix中文abc123",
    "trailing space ",
    " leading space",
    "multiple   spaces",
    "punctuation!!!???...",
    "url https://example.com/path?q=1",
    "code: x = foo(bar, baz);",
    "<|vision_start|><|image_pad|><|vision_end|>",
    "a<|im_start|>b",
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
    "1234567890",
    "3.14159",
    "-42 +17",
    "C++ C# F#",
    "e-mail e_mail",
    "MiXeD CaSe",
    "a\u0301b",
    "\u00A0nbsp\u00A0",
    "zero\u200bwidth",
    "line\rbreak",
    "vtab\vhere",
    "form\ffeed",
    "  \t  \n  \t  ",
    "end.",
    "'tis 'twas",
    "y'all'd've",
    "The quick brown fox jumps over the lazy dog.",
    "Supercalifragilisticexpialidocious antidisestablishmentarianism",
    "def foo(x):\n    return x * 2\n",
    "json {\"key\": \"value\", \"n\": 42}",
    "<|endoftext|>",
    "<|fim_prefix|>code<|fim_suffix|>more<|fim_middle|>",
    "tool <|tool_call|>args<|tool_response|>",
    "object <|object_ref_start|>thing<|object_ref_end|> box <|box_start|>(1,2),(3,4)<|box_end|>",
    "quad <|quad_start|>points<|quad_end|>",
    "think <|think_start|>reasoning<|think_end|>",
    "repeat repeat repeat repeat repeat",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "\U0001F600\U0001F601\U0001F602 emoji sequence",
    "naïve vs naive precomposed",
    "ﬁle ligature",
    "①②③ circled",
    "½ ¼ fractions",
    "ＡＢＣ fullwidth",
    "q\u0301r noncomposing acute",
    "a\u0327b noncomposing cedilla",
    "x\u0301\u0302y stacked marks",
    # Gemma SentencePiece: chat/special tags (added tokens for Gemma 3, literal text elsewhere), the
    # TemplateProcessing BOS, the U+2581 metaspace, and byte_fallback for characters absent from vocab.
    "<bos>Hello<eos>",
    "<start_of_turn>user\nHi<end_of_turn>",
    "<start_of_turn>model\nSure<end_of_turn>",
    "a<bos>b",
    "<pad><unk><mask>",
    "<start_of_image>image<end_of_image>",
    "\u2581",
    "hello\u2581world",
    "\u2581leading metaspace",
    "a\u00A0b",
    "\u0000null\u0000",
    "\u0080control",
    "nbsp\u00A0tail",
    "mix\u2581\u4e2d\u6587\u2581abc",
    "<bos>",
    "<eos>",
    "text<end_of_turn>",
    # UMT5 Unigram: the Replace-regex " {2,}"->" " normalizer (collapse space runs), Metaspace edges, the
    # Viterbi unk run (consecutive unknown chars fuse to one <unk>), and the UMT5 special/extra-id tokens.
    "a b  c   d    e",
    "a\tb",
    "\t",
    "a\nb\nc",
    "ab\n\ncd",
    "a\u0000\u0000b",
    "</s>",
    "<pad>",
    "<unk>",
    "<s>",
    "a</s>b",
    "<extra_id_0>",
    "x<extra_id_5>y",
    "a\u2581b",
]


def main() -> int:
    root = ckpts_root()
    specs = []
    for name, rel in SPECS:
        path = root / rel
        if not path.is_file():
            raise SystemExit(f"gen_tokenizer_parity: missing tokenizer for {name}: {path}")
        tk = Tokenizer.from_file(str(path))
        cases = [{"input": s, "ids": tk.encode(s, add_special_tokens=True).ids} for s in BATTERY]
        specs.append({"name": name, "tokenizer": rel, "cases": cases})
        print(f"  {name}: {len(cases)} cases")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"specs": specs}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(specs)} specs, {len(BATTERY)} cases each)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())