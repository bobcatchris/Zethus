"""Generate the committed Wan 2.2 staging-input parity golden (Z-842 increment 2a).

The native route (native/tokenizers prompt_clean + Tokenizer) must reproduce the gateway's Wan
staging preprocessing bit-for-bit: engine_bridge._native_wan22_prestage cleans both texts with
  regex.sub(r"\\s+", " ", html.unescape(html.unescape(ftfy.fix_text(text))).strip()).strip()
then encodes them with the UMT5 tokenizer (truncation 512, padding 512, pad_id 0,
add_special_tokens=True). This script is the reference side: it replays that chain with the real
ftfy/html/regex/tokenizers on this interpreter over a fixed battery, and writes
native/tests/data/wan22_inputs_parity.json with, per case and per side (prompt, negative):

  - refuse: whether the native cleaner refuses (the honest fix_encoding boundary — the script
    simulates it by running ftfy's own fixer loop with the fix_encoding call replaced by the same
    first-step guard fix_encoding applies, and re-checking that guard every loop pass);
  - cleaned: the reference chain's output (present when not refused; asserted equal to the
    simulated loop's output, so the two definitions of the boundary cannot drift);
  - ids / mask: the staged token IDs (length 512, attention_mask) when not refused.

The committed golden is checked by the host ctest tokenizer_test (wan22_inputs_parity): the cleaned
strings and refusal flags need no checkpoints; the IDs additionally need umt5-xxl/tokenizer.json
under ckpts/ (skipped, exit 77, without it). The golden is committed; refresh by hand.

Run:  backend/.venv/Scripts/python.exe tools/ops/gen_wan22_inputs_parity.py
"""
from __future__ import annotations

import html
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import ftfy
import ftfy.badness
import ftfy.chardata
import ftfy.fixes as fixes
import regex
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "native" / "tests" / "data" / "wan22_inputs_parity.json"
MAX_TOKENS = 512


def ckpts_root() -> Path:
    env = os.environ.get("ZETHUS_CKPTS_DIR")
    if env:
        return Path(env)
    return ROOT / "ckpts"


# --------------------------------------------------------------------------- the reference chain


def clean_reference(text: str) -> str:
    """engine_bridge._native_wan22_prestage's text line, verbatim."""
    return regex.sub(r"\s+", " ", html.unescape(html.unescape(ftfy.fix_text(text))).strip()).strip()


# --------------------------------------------------------------------------- the refusal boundary


def clean_native_boundary(text: str) -> tuple[bool, str | None]:
    """Simulate the native cleaner: ftfy's fix_text loop with fix_encoding replaced by the refusal.
    Returns (refused, cleaned) — cleaned is None when refused."""
    out_segments: list[str] = []
    unescape_html = True  # TextFixerConfig.unescape_html == "auto", global across segments
    pos = 0
    while pos < len(text):
        textbreak = text.find("\n", pos) + 1
        if textbreak == 0:
            textbreak = len(text)
        if textbreak - pos > 1_000_000:
            textbreak = pos + 1_000_000
        segment = text[pos:textbreak]
        if unescape_html and "<" in segment:
            unescape_html = False
        current = segment
        while True:
            original = current
            if unescape_html:
                current = fixes.unescape_html(current)
            if not ftfy.chardata.possible_encoding(current, "ascii") and ftfy.badness.is_bad(current):
                return True, None
            for fixer in (
                fixes.fix_c1_controls,
                fixes.fix_latin_ligatures,
                fixes.fix_character_width,
                fixes.uncurl_quotes,
                fixes.fix_line_breaks,
                fixes.fix_surrogates,
                fixes.remove_terminal_escapes,
                fixes.remove_control_chars,
            ):
                current = fixer(current)
            current = unicodedata.normalize("NFC", current)
            if current == original:
                break
        out_segments.append(current)
        pos = textbreak
    fixed = "".join(out_segments)
    cleaned = regex.sub(r"\s+", " ", html.unescape(html.unescape(fixed)).strip()).strip()
    return False, cleaned


# --------------------------------------------------------------------------- battery
# Every literal is \\u-escaped so the source survives any transport round-trip intact.

REDACTED_PROMPT = (
    "a cinematic drone shot over a foggy pine forest at dawn, volumetric light, 35mm"
)
CASES: list[tuple[str, str, str]] = [
    ("empty_both", "", ""),
    ("plain_prompt", REDACTED_PROMPT, ""),
    ("negative", REDACTED_PROMPT, "blurry, low quality, watermark, text, oversaturated"),
    ("whitespace", "   a  cinematic\nshot\twith   odd   spacing\n\n   ", "  \t negative \n with spaces  "),
    ("entities", "P&amp;EACUTE;REZ &lt;hero&gt; &#62;&#x2019;s tale &amp; more &notin; list", ""),
    ("entities_no_semicolon", "this&notin that &copy 2026 &amp&amp &Atilde", ""),
    ("numeric_charrefs", "&#72;&#x65;llo &#960; &#128077; &#x1F600; &#0; &#13; &#x110000;", ""),
    ("curly_quotes_ligatures", "\u201chere\u2019s \ufb02ubberi\ufb01c\u201d", "\u2019til"),
    ("width", "\uff2c\uff2f\uff35\uff24\u3000\uff2e\uff2f\uff29\uff33\uff25\uff33", "\uff35\uff73\uff70\uff9d"),
    ("line_breaks", "line one\r\nline two\u2029line three\u2028line four", ""),
    ("line_breaks_c1_refused", "line one\r\nline two\u2029line three\u0085line four", ""),
    ("ansi", "\x1b[36;44mI'm blue\x1b[0m, da ba dee \x1b[0mda ba doo", ""),
    ("control_chars", "keep this\x00\x08\x0b\x1c\x1f\x7f keep that\u206a\u206f\ufeff", ""),
    ("html_auto_rule", "<b>bold</b> dream &amp; &copy; 2026 &lt;tag&gt;", "second &amp; line"),
    ("html_multiline_rule", "first <b>line</b>\nsecond &amp; line &quot;quoted&quot;", ""),
    ("nfc_decompose", "e\u0301xpression cafe\u0301 \ufb01n\ufb02", ""),
    ("c1_refused", "caf\u0085 latte", ""),
    # The native JSON refuses lone-surrogate escapes at the frame level, so the honest traversal-real
    # surrogate case is the paired one (fix_surrogates' pairing cannot arise through the wire).
    ("surrogates_paired", "paired \U0001f4a9 emoji", ""),
    ("mixed", "\u201c\u00d6\ufb01\u201d\x1b[0m caf\u00e9 \uff2c\uff2f\uff35\uff24 &macr;\\_(\u00e3\u0083\u0084)_/&macr;",
              "clean negative \u2014 no mojibake"),
    ("truncated", " ".join(["a red fox sleeps under the pale winter snow"] * 50), "short negative"),
    # Refusal battery: real-world mojibake the reference would repair with ftfy.fix_encoding.
    ("mojibake_prompt", "\u00c3\u00a9", ""),
    ("mojibake_negative", REDACTED_PROMPT, "\u00c3\u00b3"),
    ("mojibake_checkmark", "\u00e2\u0153\u009d No problems", ""),
    ("mojibake_quotes", "\u00e2\u20ac\u0153quoted\u00e2\u20ac\u009d", ""),
    ("mojibake_tm", "\u00c2\u2122 brand", ""),
    ("mojibake_degree", "\u00c2\u00b0 five", ""),
    ("mojibake_lone", "\u00e2\u20ac", ""),
    ("mojibake_kaomoji", "&macr;\\_(\u00e3\u0083\u0084)_/&macr;", ""),
    ("mojibake_cyrillic", "\u0432\u0402\u2122 \u2014 \u0432\u0402\u044c", ""),
    ("mojibake_arabic", "\u00d8\u00a7\u00d9\u201e\u00d8\u00a7\u00d9\u2026 \u00d8\u00b4\u00d8", ""),
    # Not refused: accented prose, CJK, emoji pass through (badness says clean).
    ("accented_ok", "caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u2014 \u00e8\u00e9\u00ea", ""),
    ("cjk_emoji", "\u4e2d\u6587\U0001f600 \u65e5\u672c\u8a9e", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"),
    ("space_only", "   ", "\n\t "),
]

# --------------------------------------------------------------------------- build the golden


def side(text: str) -> dict:
    refused, simulated = clean_native_boundary(text)
    entry: dict = {"refuse": refused}
    if refused:
        return entry
    reference = clean_reference(text)
    if reference != simulated:
        raise SystemExit(
            f"boundary disagreement for {text!r}: reference {reference!r} vs simulated {simulated!r}")
    entry["cleaned"] = reference
    return entry


specs: list[dict] = []
tokenizer_path = ckpts_root() / "umt5-xxl" / "tokenizer.json"
tokenizer: Tokenizer | None = None
if tokenizer_path.is_file():
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    tokenizer.enable_padding(length=MAX_TOKENS, pad_id=0, pad_token="<pad>")
else:
    print(f"warning: {tokenizer_path} absent; golden will carry no IDs", file=sys.stderr)

for name, prompt, negative in CASES:
    case: dict = {"name": name, "prompt_text": prompt, "negative_text": negative}
    for side_name, text in (("prompt", prompt), ("negative", negative)):
        case[side_name] = side(text)
    if tokenizer is not None:
        for side_name, text in (("prompt", prompt), ("negative", negative)):
            refused, simulated = clean_native_boundary(text)
            if refused:
                continue
            encoded = tokenizer.encode(simulated, add_special_tokens=True)
            case[side_name]["ids"] = encoded.ids
            case[side_name]["mask"] = encoded.attention_mask
    specs.append(case)

golden = {"kind": "wan22_inputs_parity", "max_tokens": MAX_TOKENS, "cases": specs}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(golden, ensure_ascii=True, indent=1), encoding="utf-8")
n_ids = sum(1 for c in specs for s in ("prompt", "negative") if "ids" in c[s])
print(f"wrote {OUT}: {len(specs)} cases, {n_ids} encoded sides "
      f"({sum(1 for c in specs for s in ('prompt', 'negative') if c[s]['refuse'])} refused sides)")
