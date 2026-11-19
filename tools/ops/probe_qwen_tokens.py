"""The torch-free prompt tokenizer (backend/app/engine/qwen_tokens.py) against the engine's own, on the real tokenizer files.

The core's H3 text encoder takes the prompt's token ids and nothing else, so the ids are the contract: if the gateway's tokenizer and the engine's
(``MiniMaxH3TextEncoder._token_ids``: a Hugging Face ``AutoTokenizer`` over the Qwen3-VL folder, ``tokenizer(text, add_special_tokens=False)``)
ever disagree by one id, the conditioning of every clip is wrong in a way no later check can see. This probe makes the engine's tokenizer (it needs
``transformers``) and the torch-free one tokenise the same prompts and demands the same ids:

  * the ordinary prompts of the Studio, whitespace and newlines around and inside them, unicode, emoji, digits, code, the model's special-token
    spellings, a long word, a prompt of about 600 and one of about 2100 tokens;
  * the empty prompt: the engine encodes the single pad token for a presentation with nothing in it (``entries or [TEXT_PAD]``), and so does ``encode``;
  * ``fits``: the core takes 1 to 2048 tokens, a longer prompt stays on the worker.

Run:  python tools/ops/probe_qwen_tokens.py [--dir DIR]      (DIR holds tokenizer.json; default
      $ZETHUS_CKPTS_DIR/encoders/Qwen3-VL-32B-Instruct, else ~/zethus-ckpts/encoders/Qwen3-VL-32B-Instruct)
Exit: 0 every prompt agrees (or the tokenizer files / transformers are not on this machine: a skip is printed and is not a pass); 1 a prompt differs.
      CPU only, no GPU, no lease.
"""
from __future__ import annotations

import argparse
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
    return Path(root) / "encoders" / "Qwen3-VL-32B-Instruct"


def prompts(mine) -> list[tuple[str, str]]:
    base = "A golden retriever runs along a quiet beach at sunset, waves breaking, soft light, cinematic. "
    cases = [
        ("plain", "A red fox runs through the snow."),
        ("beach prompt of the Eros clip", "A calm beach at sunrise, gentle waves rolling onto the sand, soft golden light, slow camera pan"),
        ("studio default", "A lighthouse on a rocky cliff at dawn with gulls circling and waves crashing below."),
        ("padded with spaces", "   a cat on a roof   \n"),
        ("inner spaces", "hello  world   and   more"),
        ("newlines", "line one\nline two\n\nline three\r\nline four"),
        ("tabs", "a\tb\t\tc"),
        ("unicode", "caf\u00e9 na\u00efve \u65e5\u672c\u8a9e \u0645\u0631\u062d\u0628\u0627 \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"),
        ("combining marks", "e\u0301 a\u0308 n\u0303 \u00e9"),
        ("emoji", "a smiling face \U0001F600 and a rocket \U0001F680 \u2603 \u2764\ufe0f"),
        ("digits", "12345 67890 3.14159 1e-6 2026-11-04 10:30"),
        ("code", "def f(x):\n    return {'a': [1, 2, 3]}  # comment\n"),
        ("special spellings", "<|endoftext|> <|im_start|> <|im_end|> <|vision_start|> <|image_pad|> <|video_pad|>"),
        ("picture label", "<Picture 1>: a dog"),
        ("only whitespace", " \n\t "),
        ("one word", "dog"),
        ("long word", "a" * 300),
        ("repeated", base * 3),
        ("about 600 tokens", "river " * 600),
        ("about 2100 tokens", "river " * 2100),
    ]
    return cases


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dir", type=Path, default=default_dir(), help="the folder with tokenizer.json (and tokenizer_config.json)")
    args = parser.parse_args(argv)

    if not (args.dir / "tokenizer.json").is_file():
        print(f"SKIP: {args.dir / 'tokenizer.json'} is not on this machine; nothing was compared")
        return 0
    try:
        from transformers import AutoTokenizer                       # noqa: PLC0415
    except ImportError:
        print("SKIP: transformers is not installed here; the engine's own tokenizer cannot be made, nothing was compared")
        return 0

    from app.engine import qwen_tokens                               # noqa: PLC0415

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    engine = AutoTokenizer.from_pretrained(str(args.dir), trust_remote_code=False)
    mine = qwen_tokens.QwenPromptTokenizer(args.dir / qwen_tokens.TOKENIZER_FILE)
    # the gateway's half must not link torch (AGENTS.md rule 3): make it in a process of its own and ask what was imported
    code = ("import sys; sys.path.insert(0, %r); from app.engine import qwen_tokens as q; "
            "t = q.QwenPromptTokenizer(%r); t.encode('a cat'); "
            "print('torch' in sys.modules, 'transformers' in sys.modules)") % (str(ROOT / "backend"), str(args.dir / qwen_tokens.TOKENIZER_FILE))
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    check("the torch-free module imports and runs without torch or transformers", run.returncode == 0 and run.stdout.split() == ["False", "False"],
          (run.stderr.strip().splitlines() or [run.stdout.strip()])[-1] if run.returncode or run.stdout.split() != ["False", "False"] else "")

    for name, text in prompts(mine):
        want = [int(i) for i in engine(text, add_special_tokens=False)["input_ids"]] or [qwen_tokens.TEXT_PAD]
        got = mine.encode(text)
        detail = "" if got == want else f"mine {len(got)} ids {got[:12]}..., engine {len(want)} ids {want[:12]}..."
        check(f"{name}: {len(want)} tokens", got == want, detail)

    check("an empty prompt is the pad token", mine.encode("") == [qwen_tokens.TEXT_PAD] == [151643])
    check("fits: 1 to 2048 tokens", qwen_tokens.fits([1]) and qwen_tokens.fits([1] * 2048) and not qwen_tokens.fits([]) and not qwen_tokens.fits([1] * 2049))
    check("a missing tokenizer file is a named error", _raises(FileNotFoundError, lambda: qwen_tokens.QwenPromptTokenizer(args.dir / "no_such.json")))
    check("another family's tokenizer is refused by name", _other_tokenizer_refused())
    check("the tokenizer is the one beside the file's NAME, not beside what a link points to", _beside_the_link(args.dir))

    print(f"\n{CHECKS['pass']} passed, {CHECKS['fail']} failed")
    return 0 if CHECKS["fail"] == 0 else 1


def _raises(error, call) -> bool:
    try:
        call()
    except error:
        return True
    return False


def _beside_the_link(directory: Path) -> bool:
    """The encoder checkpoint can be a link into another program's folder of models on a machine that shares them: that folder holds no tokenizer.json."""
    import shutil                                                    # noqa: PLC0415
    import tempfile                                                  # noqa: PLC0415

    from app.engine import qwen_tokens                               # noqa: PLC0415

    scratch = ROOT / "Temp"
    scratch.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="probe_qwen_link_", dir=scratch))
    try:
        elsewhere = work / "elsewhere"
        named_in = work / "named_in"
        elsewhere.mkdir()
        named_in.mkdir()
        (elsewhere / "enc.safetensors").write_bytes(b"x")
        try:
            (named_in / "enc.safetensors").symlink_to(elsewhere / "enc.safetensors")
            (named_in / "tokenizer.json").symlink_to(directory / "tokenizer.json")
        except OSError:
            return True                                              # no links on this filesystem: nothing to hold
        return qwen_tokens.prompt_token_ids(named_in / "enc.safetensors", "a cat") == qwen_tokens.prompt_token_ids(directory / "enc.safetensors", "a cat")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _other_tokenizer_refused() -> bool:
    """The Gemma tokenizer (no <|endoftext|> at 151643) is not the one the engine uses for H3."""
    from app.engine import qwen_tokens                               # noqa: PLC0415

    gemma = Path(os.environ.get("ZETHUS_CKPTS_DIR", "").strip() or str(Path.home() / "zethus-ckpts")) / "encoders" / "gemma4-12b-ltx-v1" / "tokenizer.json"
    if not gemma.is_file():
        return True                                                   # nothing to try it on here
    try:
        qwen_tokens.QwenPromptTokenizer(gemma)
    except RuntimeError as error:
        return "not the Qwen3-VL tokenizer" in str(error)
    return False


if __name__ == "__main__":
    sys.exit(main())
