"""Generate prompt_clean_tables.{hpp,cpp} and the badness-corpus golden (Z-842 increment 2a).

The native Wan prompt cleaner (native/tokenizers/src/prompt_clean.cpp) reproduces the gateway's
staging preprocessing bit-for-bit for everything except ftfy.fix_encoding (mojibake repair), which
is refused instead of ported (a prompt that is not all-ASCII and that ftfy's badness heuristic
flags is refused with Errc::Unsupported). This script emits every data table the port needs, taken
straight from the Python sources of truth on this interpreter:

  - ftfy 6.3 chardata (HTML_ENTITIES, WIDTH_MAP, LIGATURES, CONTROL_CHARS) and badness
    (MOJIBAKE_CATEGORIES -> the BADNESS_RE alternatives, transcribed from badness.py and verified
    here against the compiled BADNESS_RE on a 15k-case corpus),
  - the stdlib html module (_invalid_charrefs, _invalid_codepoints, html.entities.html5),
  - the re module's \\s and \\w sets and the regex module's \\s set, and str.isspace (Python
    whitespace, for the collapse and the two strips).

It also writes native/tests/data/prompt_clean_badness.json, a corpus the host test replays through
the emitted tables so the generated data itself is checked against this interpreter, not just the
hand-written matcher.

The generated files are committed; run this by hand to refresh them. The test needs no Python.

Run:  backend/.venv/Scripts/python.exe native/tokenizers/tools/gen_prompt_clean_tables.py
"""
from __future__ import annotations

import html
import html.entities
import json
import random
import re
import sys
from pathlib import Path

import regex

import ftfy.badness
import ftfy.chardata

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "native" / "tokenizers" / "src"
DATA = ROOT / "native" / "tests" / "data"

# --------------------------------------------------------------------------- class parsing


def parse_class(s: str) -> set[int]:
    """Regex character-class contents (the MOJIBAKE_CATEGORIES values) as a codepoint set. The
    categories mix single characters with X-Y ranges and contain no literal hyphens."""
    out: set[int] = set()
    i = 0
    while i < len(s):
        if i + 2 < len(s) and s[i + 1] == "-":
            for cp in range(ord(s[i]), ord(s[i + 2]) + 1):
                out.add(cp)
            i += 3
        else:
            out.add(ord(s[i]))
            i += 1
    return out


CAT = {name: parse_class(value) for name, value in ftfy.badness.MOJIBAKE_CATEGORIES.items()}
BAD, C1, LAW, CUR = CAT["bad"], CAT["c1"], CAT["law"], CAT["currency"]
SP, EP, NUM, BOX = CAT["start_punctuation"], CAT["end_punctuation"], CAT["numeric"], CAT["box"]
LA, UA = CAT["lower_accented"], CAT["upper_accented"]
LC, UC, KAOMOJI, COMMON = CAT["lower_common"], CAT["upper_common"], CAT["kaomoji"], CAT["common"]

RE_WS = re.compile(r"\s")
RE_WORD = re.compile(r"\w")
REGEX_WS = regex.compile(r"\s")


def scan_set(pattern) -> set[int]:
    """The codepoints a compiled single-character pattern matches, over the whole range."""
    out = set()
    for cp in range(0x110000):
        if pattern.match(chr(cp)):
            out.add(cp)
    return out


print("scanning re \\s ...", file=sys.stderr)
RE_WS_SET = scan_set(RE_WS)
print("scanning re \\w ...", file=sys.stderr)
RE_WORD_SET = scan_set(RE_WORD)
print("scanning regex \\s ...", file=sys.stderr)
REGEX_WS_SET = scan_set(REGEX_WS)
STRIP_WS_SET = {cp for cp in range(0x110000) if chr(cp).isspace()}

AZ = set(range(0x41, 0x5B)) | set(range(0x61, 0x7B))
AZ_LOWER = set(range(0x61, 0x7B))

# --------------------------------------------------------------------------- alternatives
# The BADNESS_RE alternatives, transcribed from ftfy/badness.py (the verbose format string) as
# node lists. Node kinds: ("set", cps) | ("lit", cp) | "ws" | "word" | "notaz" | "any" | "anchor"
# | "wsopt". Verified against the compiled regex below; the C++ tables are emitted from these.


def union(*parts) -> set[int]:
    out: set[int] = set()
    for part in parts:
        if isinstance(part, int):
            out.add(part)
        else:
            out |= part
    return out


U_ALL9 = union(BAD, LA, UA, BOX, SP, EP, CUR, NUM, LAW)
U_5 = union(LA, LC, BOX, EP, CUR, NUM)
U_6 = union(BOX, EP, CUR, NUM)
U_7 = union(LA, BOX, EP)
U_9 = union(UA, BOX)
U_10 = union(NUM, LAW)
U_12 = union(LA, UA, BOX, CUR, EP)
U_13 = union(LA, UA, CUR, NUM, BOX, LAW)
U_14 = union(CUR, NUM, BOX)
U_15 = union(SP, CUR)
U_17 = union(LA, UA, CUR, NUM, SP, EP, LAW)
U_18 = union(LA, UA)
U_19 = union(SP, EP)
L_320B = union(0x20AC, 0x0153, 0x0160, 0x0161, 0x00A2, 0x00A3, 0x0178, 0x017E, 0x00A0, 0x00AD,
               0x00AE, 0x00A9, 0x00B0, 0x00B7, 0x00BB, 0x2013, 0x2014, 0x00B4, SP, EP)
U_22 = union(COMMON, CUR, BAD, NUM, SP, 0x0178, 0x0160, 0x00AE, 0x00B0, 0x00B5, 0x00BB)
L_340 = union(0x00EC, 0x00EE, 0x00EF, 0x00F2, 0x00F4, 0x00FA, 0x00F9, 0x00FB, 0x2020, 0x00B0,
              0x00A2, 0x03C0)
U_29 = union(C1, BAD, SP, EP, CUR, 0x00B0, 0x00B5)
U_35 = union(C1, BAD, SP, EP, CUR, 0x00B0)
L_370 = union(0x0020, SP, EP)
L_374 = union(0x2122, 0x00A0, 0x0385, 0x00AD, 0x00AE, 0x00B0)

ALTERNATIVES: list[list[object]] = [
    [("set", C1)],
    [("set", U_ALL9), ("set", BAD)],
    [("set", AZ), ("set", union(LC, UC)), ("set", BAD)],
    [("set", BAD), ("set", U_ALL9)],
    [("set", U_5), ("set", UA)],
    [("set", U_6), ("set", LA)],
    [("set", U_7), ("set", CUR)],
    ["ws", ("set", UA), ("set", CUR)],
    [("set", U_9), ("set", U_10)],
    [("set", U_12), ("set", SP), ("set", NUM)],
    [("set", U_13), ("set", EP), ("set", SP)],
    [("set", U_14), ("set", SP)],
    [("set", AZ_LOWER), ("set", UA), ("set", U_15)],
    [("set", BOX), ("set", KAOMOJI)],
    [("set", U_17), ("set", BOX)],
    [("set", BOX), ("set", EP)],
    [("set", U_18), ("set", U_19), "word"],
    [("set", union(0x0152, 0x0153)), "notaz"],
    [("set", UA), ("lit", 0x00B0)],
    [("set", union(0x00C2, 0x00C3, 0x00CE, 0x00D0)), ("set", L_320B)],
    [("lit", 0x00D7), ("set", union(0x00B2, 0x00B3))],
    [("set", union(0x00D8, 0x00D9)), ("set", U_22), ("set", union(0x00D8, 0x00D9)), ("set", U_22)],
    [("lit", 0x00E0), ("set", union(0x00B2, 0x00B5, 0x00B9, 0x00BC, 0x00BD, 0x00BE))],
    [("lit", 0x221A), ("set", union(0x00B1, 0x2202, 0x2020, 0x2260, 0x00AE, 0x2122, 0x00B4,
                                    0x2264, 0x2265, 0x00A5, 0x00B5, 0x00F8))],
    [("lit", 0x2248), ("set", union(0x00B0, 0x00A2))],
    [("lit", 0x201A), ("lit", 0x00C4), ("set", L_340)],
    [("lit", 0x201A), ("set", union(0x00E2, 0x00F3)), ("set", union(0x00E0, 0x00E4, 0x00B0, 0x00EA))],
    [("lit", 0x0432), ("lit", 0x0402)],
    [("set", union(0x0412, 0x0413, 0x0420, 0x0421)), ("set", U_29),
     ("set", union(0x0412, 0x0413, 0x0420, 0x0421))],
    [("lit", 0x0413), ("lit", 0x044E), ("lit", 0x0412), ("lit", 0x0402), ("lit", 0x0412),
     "any", ("set", union(AZ, {0x20}))],
    [("lit", 0x00C3), ("set", union(0x00A0, 0x00A1))],
    [("set", AZ_LOWER), "wsopt", ("set", union(0x00C3, 0x00C2)), ("lit", 0x0020)],
    ["anchor", ("set", union(0x00C3, 0x00C2)), ("lit", 0x0020)],
    [("set", union(AZ, {0x2E, 0x2C, 0x3F, 0x21}, EP)), ("lit", 0x00C2), ("set", L_370)],
    [("lit", 0x03B2), ("lit", 0x20AC), ("set", L_374)],
    [("set", union(0x0392, 0x0393, 0x039E, 0x039F)), ("set", U_35),
     ("set", union(0x0392, 0x0393, 0x039E, 0x039F))],
    [("lit", 0x0101), ("lit", 0x20AC)],
]


def node_match(node: object, text: str, i: int) -> bool:
    if isinstance(node, tuple):
        kind, payload = node
        if kind == "set":
            return i < len(text) and ord(text[i]) in payload
        return i < len(text) and text[i] == chr(payload)
    if node == "ws":
        return i < len(text) and RE_WS.match(text[i]) is not None
    if node == "word":
        return i < len(text) and RE_WORD.match(text[i]) is not None
    if node == "notaz":
        return i < len(text) and not (("A" <= text[i] <= "Z") or ("a" <= text[i] <= "z"))
    if node == "any":
        return i < len(text)
    if node == "anchor":
        return i == 0
    if node == "wsopt":
        return True  # optional: consumed below
    raise AssertionError(f"unknown node {node!r}")


def alternative_matches(alt: list[object], text: str, pos: int) -> bool:
    i = pos
    for node in alt:
        if node == "wsopt":
            if i < len(text) and RE_WS.match(text[i]) is not None:
                i += 1
            continue
        if i == 0 and node == "anchor":
            continue
        if not node_match(node, text, i):
            return False
        if node != "anchor":
            i += 1
    return True


def my_is_bad(text: str) -> bool:
    for pos in range(len(text) + 1):
        for alt in ALTERNATIVES:
            if alternative_matches(alt, text, pos):
                return True
    return False


# --------------------------------------------------------------------------- corpus + verify

LITERALS = (
    "ÂÃÎÐ€œŠš¢£Ÿž®©°·»–—´ØÙà²µ¹¼½¾√±∂†≠™≤≥¥ø≈¢‚ÄìîïòôúùûπâóäêвЂВГРСΒΓΞΟβŒ×¡™Άā"
    "ÃÂ" "ÅÎËÏÒÙÚÜÝòöøüĤĥĴĵŜŝĜĝŴŵŶŷ"
)
CHARS = sorted(set().union(*CAT.values()) | {ord(c) for c in LITERALS} | AZ
               | {0x20, 0x2E, 0x2C, 0x3F, 0x21, 0x27, 0x22, 0x2D, 0x3A, 0x3B, 0x2F, 0x5F,
                  0x263A, 0x4E2D, 0xFF21, 0x1F600, 0x03B1, 0x0430, 0x0100, 0x0174, 0x00FF})

PAIRS = [(a, b) for a in CHARS for b in CHARS]
rng = random.Random(0x5A)
TRIPLES = [(rng.choice(CHARS), rng.choice(CHARS), rng.choice(CHARS)) for _ in range(6000)]
FIXED = [
    "", "a", " ", "  ", "\n", "café naïve résumé", "ＬＯＵＤ　ＮＯＩＳＥＳ", "here\u2019s",
    "a\x1cb", "\x1b[36mblue\x1b[0m", "ﬁne", "Ã©", "Ã³", "sÃ³", "Ã©Ã¨", "âœ” No problems",
    "voilÃ le travail", "sÃ³", "&macr;\\_(ã\x83\x84)_/&macr;", "Ã\xa0", "Ã¡", "Ã‚",
    "â€", "â€œ", "вЂ", "вЂ™", "ā€", "β€", "× ²", "×²", "à²", "√±", "≈°", "‚Äì", "‚âà",
    "ГўВЂВa", "ВГРС\x80В", "ΒΓΞΟ\x80Β", "Å€", "Ò€", "aÂ b", "Â b", "abcÂ", "Ã© © œ",
    "the quick brown fox", "中文😀", "&amp;", "e\u0301", "\u0301", "İ", "ı",
]

CORPUS: list[str] = []
CORPUS += [chr(a) + chr(b) for a, b in PAIRS]
CORPUS += ["".join(chr(c) for c in t) for t in TRIPLES]
CORPUS += FIXED
print(f"verifying {len(CORPUS)} corpus cases against BADNESS_RE ...", file=sys.stderr)
MISMATCH = 0
for text in CORPUS:
    want = ftfy.badness.BADNESS_RE.search(text) is not None
    got = my_is_bad(text)
    if want != got:
        MISMATCH += 1
        if MISMATCH <= 20:
            print(f"  mismatch {text!r}: regex={want} mine={got}", file=sys.stderr)
if MISMATCH:
    raise SystemExit(f"alternative transcription does not match BADNESS_RE ({MISMATCH} mismatches)")
print("alternatives verified against BADNESS_RE", file=sys.stderr)

# --------------------------------------------------------------------------- helpers


def coalesce(cps: set[int]) -> list[tuple[int, int]]:
    out = []
    for cp in sorted(cps):
        if out and out[-1][1] == cp - 1:
            out[-1] = (out[-1][0], cp)
        else:
            out.append((cp, cp))
    return out


def c_escape(cp: int) -> str:
    if 0x20 <= cp <= 0x7E:
        ch = chr(cp)
        if ch in ("\\", '"', "?"):
            return "\\" + ch
        return ch
    return f"\\U{cp:08X}"


def u32_literal(cps, per_line: int = 24) -> str:
    parts = []
    for start in range(0, len(cps), per_line):
        chunk = "".join(c_escape(cp) for cp in cps[start:start + per_line])
        parts.append(f'  U"{chunk}"')
    return "\n".join(parts) if parts else '  U""'


def pack(strings: list[str]) -> tuple[list[int], list[tuple[int, int]]]:
    data: list[int] = []
    spans = []
    for s in strings:
        spans.append((len(data), len(s)))
        data.extend(ord(c) for c in s)
    return data, spans


def name_literal(s: str) -> str:
    out = []
    for ch in s:
        cp = ord(ch)
        if 0x20 <= cp <= 0x7E:
            out.append("\\" + ch if ch in ('\\', '"', "?") else ch)
        else:
            out.append(f"\\x{cp:02X}")
    return '"' + "".join(out) + '"'


# --------------------------------------------------------------------------- tables

HTML5_NAMES = sorted(html.entities.html5)
FTFY_NAMES = sorted(ftfy.chardata.HTML_ENTITIES)

HTML5_STRS = [html.entities.html5[n] for n in HTML5_NAMES]
FTFY_STRS = [ftfy.chardata.HTML_ENTITIES[n] for n in FTFY_NAMES]

WIDTH_ITEMS = sorted(ftfy.chardata.WIDTH_MAP.items())
WIDTH_STRS = [v for _, v in WIDTH_ITEMS]
LIG_ITEMS = sorted((int(k), v if isinstance(v, str) else chr(int(v)))
                   for k, v in ftfy.chardata.LIGATURES.items())
LIG_STRS = [v for _, v in LIG_ITEMS]

INVALID_CHARREFS = sorted(html._invalid_charrefs.items())
INVALID_CODEPOINTS = coalesce(set(html._invalid_codepoints))
CONTROL_RANGES = coalesce(set(ftfy.chardata.CONTROL_CHARS))
C1_REPL = [chr(cp).encode("latin-1").decode("sloppy-windows-1252") for cp in range(0x80, 0xA0)]

TABLES = {
    "kHtml5Values": HTML5_STRS,
    "kFtfyValues": FTFY_STRS,
    "kWidthValues": WIDTH_STRS,
    "kLigValues": LIG_STRS,
}

HTML5_DATA, HTML5_SPANS = pack(HTML5_STRS)
FTFY_DATA, FTFY_SPANS = pack(FTFY_STRS)
WIDTH_DATA, WIDTH_SPANS = pack(WIDTH_STRS)
LIG_DATA, LIG_SPANS = pack(LIG_STRS)

# Badness sets: every multi-codepoint payload the alternatives reference, deduplicated by frozenset,
# emitted in first-use order. Single codepoints become LITERAL nodes and need no set.
SET_INDEX: dict[frozenset, int] = {}
SETS: list[set[int]] = []


def set_ref(cps: set[int]) -> int:
    key = frozenset(cps)
    if key not in SET_INDEX:
        SET_INDEX[key] = len(SETS)
        SETS.append(cps)
    return SET_INDEX[key]


ALT_NODES: list[list[dict]] = []
for alt in ALTERNATIVES:
    nodes = []
    for node in alt:
        if isinstance(node, tuple):
            kind, payload = node
            if kind == "set":
                if len(payload) == 1:
                    nodes.append({"kind": "LIT", "a": next(iter(payload))})
                else:
                    nodes.append({"kind": "SET", "a": set_ref(payload)})
            else:
                nodes.append({"kind": "LIT", "a": payload})
        elif node == "ws":
            nodes.append({"kind": "WS", "a": 0})
        elif node == "word":
            nodes.append({"kind": "WORD", "a": 0})
        elif node == "notaz":
            nodes.append({"kind": "NOTAZ", "a": 0})
        elif node == "any":
            nodes.append({"kind": "ANY", "a": 0})
        elif node == "anchor":
            nodes.append({"kind": "ANCHOR", "a": 0})
        elif node == "wsopt":
            nodes.append({"kind": "WSOPT", "a": 0})
        else:
            raise AssertionError(node)
    ALT_NODES.append(nodes)

SET_RANGES = [coalesce(s) for s in SETS]
# Every alternative is emitted as its own node array; empty alternatives do not exist.
NODE_FLAT: list[dict] = []
ALTS: list[tuple[int, int]] = []
for nodes in ALT_NODES:
    ALTS.append((len(NODE_FLAT), len(nodes)))
    NODE_FLAT.extend(nodes)

# --------------------------------------------------------------------------- emit hpp

HPP = f"""// GENERATED by native/tokenizers/tools/gen_prompt_clean_tables.py from ftfy 6.3, the stdlib html
// module, and the re/regex modules of this interpreter. Regenerate with
//   backend/.venv/Scripts/python.exe native/tokenizers/tools/gen_prompt_clean_tables.py
// Never hand-edit. The Wan prompt cleaner (prompt_clean.cpp) consumes these; the badness
// alternatives were verified against ftfy's compiled BADNESS_RE before emission.
#pragma once

#include <cstddef>
#include <cstdint>

namespace zethus::tokenizers::prompt_clean_tables {{

struct CpRange {{ std::uint32_t lo; std::uint32_t hi; }};
struct NameEntry {{ std::uint32_t name; std::uint32_t value_off; std::uint32_t value_len; }};
struct CpValue {{ std::uint32_t cp; std::uint32_t value_off; std::uint32_t value_len; }};
struct CpChar {{ std::uint32_t cp; char32_t repl; }};
struct AltNode {{ std::uint8_t kind; std::uint32_t a; }};  // kind: see the enums in prompt_clean.cpp
struct Alt {{ const AltNode* nodes; std::uint32_t count; }};
struct Span {{ std::uint32_t offset; std::uint32_t count; }};

// stdlib html.entities.html5: names (without the leading '&', ';' included when the key has it)
// and their packed char32 values.
extern const char* const kHtml5Names[];
extern const std::size_t kHtml5NamesN;
extern const NameEntry kHtml5Entries[];

// ftfy.chardata.HTML_ENTITIES: keys carry the leading '&', values packed.
extern const char* const kFtfyNames[];
extern const std::size_t kFtfyNamesN;
extern const NameEntry kFtfyEntries[];

// Packed char32 value stores for the four NameEntry/CpValue tables.
extern const char32_t kHtml5Data[];
extern const char32_t kFtfyData[];
extern const char32_t kWidthData[];
extern const char32_t kLigData[];

// ftfy.chardata.WIDTH_MAP and LIGATURES: codepoint -> packed replacement.
extern const CpValue kWidthMap[];
extern const std::size_t kWidthMapN;
extern const CpValue kLigatures[];
extern const std::size_t kLigaturesN;

// stdlib html._invalid_charrefs (sorted by codepoint) and _invalid_codepoints (coalesced).
extern const CpChar kInvalidCharrefs[];
extern const std::size_t kInvalidCharrefsN;
extern const CpRange kInvalidCodepoints[];
extern const std::size_t kInvalidCodepointsN;

// ftfy.chardata.CONTROL_CHARS (coalesced) and the sloppy-windows-1252 render of every C1
// control character (fix_c1_controls' replacement, index = codepoint - 0x80).
extern const CpRange kControlChars[];
extern const std::size_t kControlCharsN;
extern const char32_t kC1Replacements[32];

// The whitespace sets: regex-module \\s (the staging collapse), str.isspace (the two strips),
// re-module \\s and \\w (used inside BADNESS_RE).
extern const CpRange kCollapseWs[];
extern const std::size_t kCollapseWsN;
extern const CpRange kStripWs[];
extern const std::size_t kStripWsN;
extern const CpRange kReWs[];
extern const std::size_t kReWsN;
extern const CpRange kWordChars[];
extern const std::size_t kWordCharsN;

// The BADNESS_RE alternatives (badness.py), as flat node arrays. Sets are coalesced ranges.
extern const AltNode kAltNodes[];
extern const Alt kAlternatives[];
extern const std::size_t kAlternativesN;
extern const CpRange kBadSets[];
extern const Span kBadSetSpans[];  // (offset, count) per set, parallel to AltNode SET refs
extern const std::size_t kBadSetsN;

}}  // namespace zethus::tokenizers::prompt_clean_tables
"""

# --------------------------------------------------------------------------- emit cpp


def emit_ranges(name: str, ranges: list[tuple[int, int]]) -> str:
    body = ", ".join(f"{{{lo:#x}, {hi:#x}}}" for lo, hi in ranges)
    return f"const CpRange {name}[] = {{{body}}};\nconst std::size_t {name}N = {len(ranges)};\n"


def emit_names(name: str, names: list[str]) -> str:
    rows = ", ".join(name_literal(n) for n in names)
    return f"const char* const {name}[] = {{{rows}}};\nconst std::size_t {name}N = {len(names)};\n"


def emit_name_entries(name: str, names: list[str], spans: list[tuple[int, int]], names_arr: str) -> str:
    name_index = {n: i for i, n in enumerate(names)}
    rows = []
    for i, (off, ln) in enumerate(spans):
        rows.append(f"{{{name_index[names[i]]}, {off}, {ln}}}")
    body = ", ".join(rows)
    return f"const NameEntry {name}[] = {{{body}}};\n"


def emit_packed(name: str, data: list[int]) -> str:
    return f"const char32_t {name}[] =\n{u32_literal(data)};\n"


def emit_cpvalues(name: str, items: list[tuple[int, str]], spans: list[tuple[int, int]],
                  data_name: str) -> str:
    rows = ", ".join(f"{{{cp:#x}, {off}, {ln}}}" for (cp, _), (off, ln) in zip(items, spans))
    return f"const CpValue {name}[] = {{{rows}}};\nconst std::size_t {name}N = {len(items)};\n"


def emit_cpchars(name: str, items: list[tuple[int, int]]) -> str:
    rows = ", ".join(f"{{{cp:#x}, U'{c_escape(ord(v))}'}}" for cp, v in items)
    return f"const CpChar {name}[] = {{{rows}}};\nconst std::size_t {name}N = {len(items)};\n"


KIND_VALUES = {"SET": 0, "LIT": 1, "WS": 2, "WORD": 3, "NOTAZ": 4, "ANY": 5, "ANCHOR": 6, "WSOPT": 7}

nodes_body = ", ".join(f"{{{KIND_VALUES[n['kind']]}, {n['a']}}}" for n in NODE_FLAT)
alts_body = ", ".join(f"{{kAltNodes + {off}, {count}}}" for off, count in ALTS)
set_spans_body: list[str] = []
offset = 0
for ranges in SET_RANGES:
    set_spans_body.append(f"{{{offset}, {len(ranges)}}}")
    offset += len(ranges)
all_bad_ranges = [r for ranges in SET_RANGES for r in ranges]

CPP_PARTS = [
    "// GENERATED by native/tokenizers/tools/gen_prompt_clean_tables.py — see prompt_clean_tables.hpp.\n"
    "#include \"prompt_clean_tables.hpp\"\n\n"
    "namespace zethus::tokenizers::prompt_clean_tables {\n\n",
    emit_names("kHtml5Names", HTML5_NAMES),
    emit_packed("kHtml5Data", HTML5_DATA),
    emit_name_entries("kHtml5Entries", HTML5_NAMES, HTML5_SPANS, "kHtml5Names"),
    "\n",
    emit_names("kFtfyNames", FTFY_NAMES),
    emit_packed("kFtfyData", FTFY_DATA),
    emit_name_entries("kFtfyEntries", FTFY_NAMES, FTFY_SPANS, "kFtfyNames"),
    "\n",
    emit_packed("kWidthData", WIDTH_DATA),
    emit_cpvalues("kWidthMap", WIDTH_ITEMS, WIDTH_SPANS, "kWidthData"),
    emit_packed("kLigData", LIG_DATA),
    emit_cpvalues("kLigatures", LIG_ITEMS, LIG_SPANS, "kLigData"),
    "\n",
    emit_cpchars("kInvalidCharrefs", INVALID_CHARREFS),
    emit_ranges("kInvalidCodepoints", INVALID_CODEPOINTS),
    emit_ranges("kControlChars", CONTROL_RANGES),
    "const char32_t kC1Replacements[32] = {"
    + ", ".join(f"U'{c_escape(ord(c))}'" for c in C1_REPL) + "};\n",
    "\n",
    emit_ranges("kCollapseWs", coalesce(REGEX_WS_SET)),
    emit_ranges("kStripWs", coalesce(STRIP_WS_SET)),
    emit_ranges("kReWs", coalesce(RE_WS_SET)),
    emit_ranges("kWordChars", coalesce(RE_WORD_SET)),
    "\n",
    f"const AltNode kAltNodes[] = {{{nodes_body}}};\n",
    f"const Alt kAlternatives[] = {{{alts_body}}};\n"
    f"const std::size_t kAlternativesN = {len(ALTS)};\n",
    emit_ranges("kBadSets", all_bad_ranges),
    "const Span kBadSetSpans[] = {" + ", ".join(set_spans_body) + "};\n"
    f"const std::size_t kBadSetSpansN = {len(set_spans_body)};\n",
    "\n}  // namespace zethus::tokenizers::prompt_clean_tables\n",
]
CPP = "".join(CPP_PARTS)

# --------------------------------------------------------------------------- badness corpus golden

# Pairs are the dense verification; keep the committed file bounded by striding the full sweep.
stride = max(1, len(PAIRS) // 9000)
PAIR_CASES = ["".join(chr(c) for c in pair) for pair in PAIRS[::stride]]
CASES = PAIR_CASES + ["".join(chr(c) for c in t) for t in TRIPLES[:3000]] + FIXED
badness_json = {
    "cases": [{"t": t, "bad": my_is_bad(t)} for t in CASES],
}
(DATA / "prompt_clean_badness.json").write_text(
    json.dumps(badness_json, ensure_ascii=True, separators=(",", ":")), encoding="utf-8")

SRC.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
(SRC / "prompt_clean_tables.hpp").write_text(HPP, encoding="utf-8")
(SRC / "prompt_clean_tables.cpp").write_text(CPP, encoding="utf-8")
print(f"wrote {SRC / 'prompt_clean_tables.hpp'}", file=sys.stderr)
print(f"wrote {SRC / 'prompt_clean_tables.cpp'} ({len(CPP)} bytes)", file=sys.stderr)
print(f"wrote {DATA / 'prompt_clean_badness.json'} ({len(CASES)} cases)", file=sys.stderr)
