"""One CPU-only reader for the bytes a probe judges (Z-283).

The failure this closes. The sweep (`tools/ops/run_probes.py`) and the lane probes each re-derived the same
idioms - `path.read_bytes()` for a digest, `path.read_text(encoding=...)` for text, `json.loads(...)` for a
receipt, a dump read with `errors="replace"` for captured stdout/stderr - and two readers can disagree about
the same file (a BOM, a byte the code page cannot decode, an unreadable path) while both call themselves
"the receipt's bytes". This module owns the decoding rules in one place. `probe_bytes_reader.py` proves, per
folded consumer, that the bytes read here are byte-identical to the bytes that consumer's own idiom read,
and writes the equality receipt the board row asks for.

Rules, stated once:
  * text files (receipts, plans, manifests) are UTF-8 and read strict - a malformed file raises, it is not
    silently replaced;
  * a BOM is the caller's choice (`encoding="utf-8-sig"`), because some lane code says so and some does not;
  * captured stdout/stderr is read with `errors="replace"`: undecodable bytes must not stop a sweep;
  * a source scan uses `errors="ignore"`: a byte the code page cannot decode is not a marker either way.

Nothing here touches the card, the lease, the gateway or a subprocess.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "zethus.bytes-reader/1"
TEXT_ENCODING = "utf-8"          # what the project writes: receipts, manifests, plans
REPLACE = "replace"              # captured stdout/stderr
IGNORE = "ignore"                # source scanning


class ReaderError(ValueError):
    """A file that could not be read as the shape asked for; the message names the path."""


def read_bytes(path: str | Path) -> bytes:
    return Path(path).read_bytes()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(read_bytes(path))


def digest(path: str | Path) -> dict[str, Any]:
    """The byte shape of a file: size and sha256, the two figures a receipt cites."""
    data = read_bytes(path)
    return {"path": str(path), "size": len(data), "sha256": sha256_bytes(data)}


def read_text(path: str | Path, *, encoding: str = TEXT_ENCODING, errors: str = "strict") -> str:
    return Path(path).read_text(encoding=encoding, errors=errors)


def read_source(path: str | Path) -> str:
    """A probe's own source, as the sweep classifies it: undecodable bytes are not markers."""
    return read_text(path, errors=IGNORE)


def read_dump(path: str | Path) -> dict[str, Any]:
    """A captured stdout/stderr dump: its bytes, their digest, and the text a judge reads.

    The text is decoded with `errors="replace"` and then given universal newlines (`\\r\\n` and `\\r` to `\\n`),
    because that is what `path.read_text(...)` returns for the same file: `bytes.decode` alone keeps CRLF, so a
    judge folded onto this reader would compare a lane's lines and find one long line, or vice versa. The sha256
    stays over the raw bytes - the digest is the file, the text is the reading.
    """
    data = read_bytes(path)
    text = data.decode(TEXT_ENCODING, errors=REPLACE).replace("\r\n", "\n").replace("\r", "\n")
    return {"path": str(path), "size": len(data), "sha256": sha256_bytes(data), "text": text}


def read_json(path: str | Path, *, encoding: str = TEXT_ENCODING) -> dict:
    """A JSON document (a receipt, a plan, a manifest) through the one text rule."""
    text = read_text(path, encoding=encoding)
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise ReaderError(f"{path}: not JSON ({exc})") from exc
    if not isinstance(value, dict):
        raise ReaderError(f"{path}: the document is a {type(value).__name__}, not an object")
    return value


# The consumers folded onto this reader, named so the sweep receipt can carry the set (the Z-283 done-when).
# A lane that folds its own probe adds one entry here in the same change; a lane that cannot says why on the row.
FOLDS = (
    {"consumer": "tools/ops/run_probes.py", "function": "classify()",
     "reads": "probe source text, to find a torch import or a real-worker call", "errors": IGNORE},
    {"consumer": "tools/ops/probe_bytes_reader.py", "function": "its equality checks",
     "reads": "receipts and plans (strict JSON), captured dumps (replace), manifest and source bytes (digest)",
     "errors": "strict / replace / ignore, per shape"},
)


def describe() -> dict[str, Any]:
    """What a sweep receipt names: the one reader, its version, and the consumers folded onto it."""
    return {"schema": SCHEMA, "module": "tools/ops/bytes_reader.py",
            "rules": {"text": f"{TEXT_ENCODING}, strict", "dumps": f"{TEXT_ENCODING}, {REPLACE}",
                      "source": f"{TEXT_ENCODING}, {IGNORE}", "digest": "sha256 over the file's bytes"},
            "folds": [dict(fold) for fold in FOLDS]}


def self_test() -> int:
    """The reader against the lane-local idioms it replaces, on fixtures built here."""
    passed = failed = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"[PASS] {name}" + (f"  -- {detail}" if detail else ""))
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f"  -- {detail}" if detail else ""))

    # rule 2: scratch never goes to the system drive. No ROOT constant here, so the repository is
    # found by walking up to .git rather than by counting parents.
    _repo = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
    (_repo / "Temp").mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="bytes_reader_selftest_", dir=str(_repo / "Temp")))
    try:
        plain = tmp / "receipt.json"
        body = '{"receipt": "zethus.test/1", "value": 7, "note": "h\u00e9llo \u2014 \u00fcncode \u2713"}'
        plain.write_text(body, encoding="utf-8")

        check("sha256_file is the lane-local digest (hashlib over read_bytes)",
              sha256_file(plain) == hashlib.sha256(plain.read_bytes()).hexdigest())
        check("digest names the size and the same sha256",
              digest(plain)["sha256"] == sha256_file(plain) and digest(plain)["size"] == plain.stat().st_size)
        check("read_json is json.loads(read_text(utf-8))",
              read_json(plain) == json.loads(plain.read_text(encoding="utf-8")))
        check("read_text strict is path.read_text(utf-8) on valid text",
              read_text(plain) == plain.read_text(encoding="utf-8"))

        bom = tmp / "bom.json"
        bom.write_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))
        try:
            read_json(bom)
            check("a BOM is refused by the strict rule (it is a decoding choice, not a default)", False, "read succeeded")
        except ReaderError:
            check("a BOM is refused by the strict rule (it is a decoding choice, not a default)", True)
        check("a BOM reads only when the caller names utf-8-sig",
              read_json(bom, encoding="utf-8-sig") == json.loads(body))

        bad = tmp / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        try:
            read_json(bad)
            check("a malformed JSON file raises ReaderError naming the path", False, "read succeeded")
        except ReaderError as exc:
            check("a malformed JSON file raises ReaderError naming the path", str(bad) in str(exc))

        dump = tmp / "core_stderr.log"
        dump.write_bytes(b"[core] job x device_memory {\"counted\":true}\n\xff\xfe undecodable \x80 bytes\n")
        got = read_dump(dump)
        check("a captured dump is read with errors=replace, never raised on",
              got["text"] == dump.read_text(encoding="utf-8", errors="replace")
              and got["sha256"] == hashlib.sha256(dump.read_bytes()).hexdigest())
        check("the dump's digest is over the raw bytes, not the replacement text",
              got["size"] == dump.stat().st_size)

        crlf = tmp / "crlf.log"
        crlf.write_bytes(b"line one\r\nline two\r\n\xff tail\r\n")
        check("a CRLF dump reads with the same universal newlines as Path.read_text (the fold's own defect)",
              read_dump(crlf)["text"] == crlf.read_text(encoding="utf-8", errors="replace"))

        src = tmp / "probe_x.py"
        src.write_bytes(b"import torch\n# \xff byte the code page cannot decode\n")
        check("a source scan ignores undecodable bytes (the sweep's own rule)",
              read_source(src) == src.read_text(encoding="utf-8", errors="ignore")
              and "import torch" in read_source(src))

        check("describe() names the schema, the module and every fold",
              describe()["schema"] == SCHEMA and describe()["module"].endswith("bytes_reader.py")
              and [f["consumer"] for f in describe()["folds"]] == [f["consumer"] for f in FOLDS])
        check("no fold entry is empty (a named consumer with no function or shape is not a fold)",
              all(f.get("consumer") and f.get("function") and f.get("reads") for f in FOLDS))
        text = str(tmp / "missing.json")
        try:
            read_json(text)
            check("a missing file raises rather than reading as empty", False, "read succeeded")
        except OSError:
            check("a missing file raises rather than reading as empty", True)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{passed} PASS / {failed} FAIL")
    return 0 if failed == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="the reader against the idioms it replaces, on fixtures")
    parser.add_argument("--describe", action="store_true", help="print what a sweep receipt names (JSON)")
    args = parser.parse_args(argv)
    if args.describe:
        print(json.dumps(describe(), indent=1))
        return 0
    if args.self_test:
        return self_test()
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
