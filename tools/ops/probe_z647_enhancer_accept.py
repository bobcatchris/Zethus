"""Z-647: accepting an enhanced prompt clears the Prompt Enhancer toggle in the same action.

The defect (m458 Phase 0, WorkBuddy audit): an accept door set the prompt to the rewritten text and never
called `setPromptPlus(false)`. The toggle stayed on, so the next Animate or Generate click enhanced the
already-enhanced text again.

There are two accept doors in `InspectorDeck.tsx`:
  D1  `handleAcceptDraft`, the accept of the enhancer draft card (line ~443)
  D2  the "Use as prompt" button under "Prompt+ wrote" (line ~1228)

This probe reads the source. Each door gets its own pin and its own mutant, so a fix on one door cannot
hide a missing fix on the other:

  [PIN]  D1 clears `promptPlus` in its body
  [PIN]  D2 clears `promptPlus` in its onClick body
  [PIN]  the save handler does NOT clear it (saving a rewrite to the library is not an accept)
  [MUT]  a copy with D1's clearing removed turns the D1 pin red
  [MUT]  a copy with D2's clearing removed turns the D2 pin red

Run: python tools/ops/probe_z647_enhancer_accept.py   (CPU only, no GPU, no network)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "frontend" / "src" / "components" / "inspector" / "InspectorDeck.tsx"

ACCEPT = re.compile(r"const handleAcceptDraft = \(\) => \{(?P<body>.*?)\n  \};", re.S)
SAVE = re.compile(r"const handleSaveDraft = \(\) => \{(?P<body>.*?)\n  \};", re.S)
USE_AS_PROMPT = re.compile(r"onClick=\{\(\) => \{(?P<body>[^}]*?setPrompt\(rewrittenPrompt\)[^}]*?)\}\}")
CLEAR = "setPromptPlus(false)"


def door_d1_clears(src: str) -> bool:
    m = ACCEPT.search(src)
    return bool(m) and CLEAR in m.group("body")


def door_d2_clears(src: str) -> bool:
    m = USE_AS_PROMPT.search(src)
    return bool(m) and CLEAR in m.group("body")


def save_clears(src: str) -> bool:
    m = SAVE.search(src)
    return bool(m) and CLEAR in m.group("body")


D1_CLEAR = "    setPromptPlus(false);\n    setEnhanceDraft(null);"
D2_CLEAR = "                      setPromptPlus(false);\n"


def main() -> int:
    src = SRC.read_text(encoding="utf-8")
    results: list[tuple[str, bool]] = []
    results.append(("D1 accept handler clears promptPlus", door_d1_clears(src)))
    results.append(("D2 Use as prompt clears promptPlus", door_d2_clears(src)))
    results.append(("save handler leaves promptPlus alone", not save_clears(src)))

    m1 = src.replace(D1_CLEAR, "    setEnhanceDraft(null);", 1)
    results.append(("MUTANT D1 (clearing removed) is RED", m1 != src and not door_d1_clears(m1)))

    m2 = src.replace(D2_CLEAR, "", 1)
    results.append(("MUTANT D2 (clearing removed) is RED", m2 != src and not door_d2_clears(m2)))

    ok = True
    for name, passed in results:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
        ok = ok and passed
    print("VERDICT:", "GREEN" if ok else "RED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
