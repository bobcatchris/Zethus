"""The torch-free prompt tokenizer (backend/app/engine/gemma_tokens.py) against the engine's own, on the real tokenizer files.

The core's Gemma 4 text encoder takes the prompt's real token ids and nothing else, so the ids are the contract: if the
gateway's tokenizer and the engine's ``LTXVGemmaTokenizer`` ever disagree by one id, the conditioning of every clip is
wrong in a way no later check can see. This probe makes the engine's wrapper (loaded from its file, without the package's
heavy ``__init__``; it needs ``transformers``) and the torch-free one tokenise the same prompts and demands the same ids:

  * the ordinary prompts of the Studio, whitespace and newlines around and inside them, unicode, emoji, digits, code, the model's
    special-token spellings, an empty prompt;
  * the window's edges: prompts of 1022, 1023, 1024, 1025 and 1030 tokens and one far over it (the cut is the right end, the BOS
    stays), at which the engine pads to nothing, to one, and truncates;
  * the layout the core relies on: the engine's 1024-long result is left padding (id 0, mask 0) followed by the real tokens,
    contiguous to the end, and the real tokens are exactly what ``encode`` returns.

Run:  python tools/ops/probe_gemma_tokens.py [--dir DIR]      (DIR holds tokenizer.json; default
      $ZETHUS_CKPTS_DIR/encoders/gemma4-12b-ltx-v1, else ~/zethus-ckpts/encoders/gemma4-12b-ltx-v1)
Exit: 0 every prompt agrees (or the tokenizer files / transformers are not on this machine: a skip is printed and is not a
      pass); 1 a prompt differs. CPU only, no GPU, no lease; it needs about 1 GiB of RAM for the 262144-entry vocabulary.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "backend"))

CHECKS = {"pass": 0, "fail": 0}


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def default_dir() -> Path:
    root = os.environ.get("ZETHUS_CKPTS_DIR", "").strip() or str(Path.home() / "zethus-ckpts")
    return Path(root) / "encoders" / "gemma4-12b-ltx-v1"


def load_engine_wrapper():
    path = ROOT / "backend" / "engine" / "models" / "ltx2" / "ltx_core" / "text_encoders" / "gemma" / "tokenizer.py"
    spec = importlib.util.spec_from_file_location("gemma_tokenizer_under_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LTXVGemmaTokenizer


def prompts(mine) -> list[tuple[str, str]]:
    base = "A golden retriever runs along a quiet beach at sunset, waves breaking, soft light, cinematic. "
    cases = [
        ("plain", "A red fox runs through the snow."),
        ("studio default", "A lighthouse on a rocky cliff at dawn with gulls circling and waves crashing below."),
        ("padded with spaces", "   a cat on a roof   \n"),
        ("inner spaces", "hello  world   and   more"),
        ("newlines", "line one\nline two\n\nline three\r\nline four"),
        ("tabs", "a\tb\t\tc"),
        ("unicode", "caf\u00e9 na\u00efve \u65e5\u672c\u8a9e \u0645\u0631\u062d\u0628\u0627 \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"),
        ("emoji", "a smiling face \U0001F600 and a rocket \U0001F680 \u2603 \u2764\ufe0f"),
        ("digits", "12345 67890 3.14159 1e-6 2026-11-04 10:30"),
        ("code", "def f(x):\n    return {'a': [1, 2, 3]}  # comment\n"),
        ("special spellings", "<bos> <eos> <pad> <|video|> <|image|> <start_of_turn> <turn|>"),
        ("video token", "<|video|> a clip"),
        ("only whitespace", " \n\t "),
        ("empty", ""),
        ("one word", "dog"),
        ("long word", "a" * 300),
        ("repeated", base * 3),
    ]
    # the window's edges, counted in tokens by the tokenizer under test: grow a prompt until it has the wanted length
    unit = "river "
    for wanted in (1022, 1023, 1024, 1025, 1030, 2500):
        n = max(1, wanted - 1)
        text = unit * n
        for _ in range(8):                                            # a few corrections: the count is exact once the unit is one token
            have = len(mine.encode(text))
            if have == wanted or wanted > 1024 and have > 1024:
                break
            n += wanted - have
            text = unit * max(1, n)
        cases.append((f"about {wanted} tokens", text))
    return cases


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dir", type=Path, default=default_dir(), help="the folder with tokenizer.json (and tokenizer_config.json)")
    args = parser.parse_args(argv)

    if not (args.dir / "tokenizer.json").is_file():
        print(f"SKIP: {args.dir / 'tokenizer.json'} is not on this machine; nothing was compared")
        return 0
    try:
        import transformers                                          # noqa: F401, PLC0415
    except ImportError:
        print("SKIP: transformers is not installed here; the engine's own tokenizer cannot be made, nothing was compared")
        return 0

    from app.engine import gemma_tokens                              # noqa: PLC0415

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    engine = load_engine_wrapper()(str(args.dir), gemma_tokens.WINDOW, fix_mistral_regex=True)
    mine = gemma_tokens.GemmaPromptTokenizer(args.dir / gemma_tokens.TOKENIZER_FILE)
    # the gateway's half must not link torch (AGENTS.md rule 3): make it in a process of its own and ask what was imported
    code = ("import sys; sys.path.insert(0, %r); from app.engine import gemma_tokens as g; "
            "t = g.GemmaPromptTokenizer(%r); t.encode('a cat'); "
            "print('torch' in sys.modules, 'transformers' in sys.modules)") % (str(ROOT / "backend"), str(args.dir / gemma_tokens.TOKENIZER_FILE))
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    check("the torch-free module imports and runs without torch or transformers", run.returncode == 0 and run.stdout.split() == ["False", "False"],
          (run.stderr.strip().splitlines() or [run.stdout.strip()])[-1] if run.returncode or run.stdout.split() != ["False", "False"] else "")

    for name, text in prompts(mine):
        pairs = engine.tokenize_with_weights(text)["gemma"]
        ids = [int(t) for t, _ in pairs]
        mask = [int(w) for _, w in pairs]
        real = [t for t, w in zip(ids, mask) if w == 1]
        n = len(real)
        # the engine's own layout: the window long, left padded with id 0, the real tokens contiguous at the end
        layout = (len(pairs) == gemma_tokens.WINDOW and mask == [0] * (len(mask) - n) + [1] * n
                  and ids[: len(ids) - n] == [0] * (len(ids) - n))
        got = mine.encode(text)
        check(f"{name}: the same {n} ids", got == real,
              "" if got == real else f"engine {real[:12]}... ({n}), here {got[:12]}... ({len(got)})")
        check(f"{name}: the engine's window is left padding then the real tokens", layout)
        check(f"{name}: starts with <bos> and fits the window", bool(got) and got[0] == mine.bos_id and len(got) <= gemma_tokens.WINDOW)
    print(f"{CHECKS['pass']} passed, {CHECKS['fail']} failed")
    return 1 if CHECKS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
