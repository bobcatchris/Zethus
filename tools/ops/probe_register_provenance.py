"""The gap register's citations resolve: every path it names is in the tree, every commit in the object database.

Z-790's register (docs/TEST_GAP_REGISTER_V8.md) is the ledger a worker reads to pick up an open gap, so a citation that
cannot be opened is worse than no citation: GAP-01 and GAP-02 were filed as "mutant proof needed" and "test coverage gap"
against `tools/ops/proof_gates/g06_single_leg.py`, and no commit in any ref has ever added that file. The gaps were
unworkable as written.

This probe reads the register, resolves what it cites, and fails on the difference:

  PATHS   every backticked repository path the register names must exist. `Temp/...` and `outputs/receipts/...` citations
          are reported, not failed: the scratch tree and the receipts a run wrote are local to one machine and absent from a
          worktree, so their presence is not the register's claim about the tree.
  ABSENT  a path the register itself records as missing (section 6) is allowed to be missing - and fails if it appears,
          because then the record is stale. That list is the one below, mapped to the reason the register gives.
  COMMITS every 7-8 character hex token the register cites must resolve in the object database, asked in one
          `git cat-file --batch-check` so the gate stays cheap.

CPU only, no card, no gateway, writes nothing. `--mutants` plants a missing path, a resolving path, an unresolvable
commit and a reappeared "absent" path in synthetic text, and requires the right verdict for each.
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTER = "docs/TEST_GAP_REGISTER_V8.md"

# Paths the register records as ABSENT, with the reason it gives. A listed path that exists again means the record is stale.
# machine-local citations: the scratch tree, the receipts a run wrote, and the installed dependencies (a worktree has none
# of the three until it is installed into, so their absence is not a broken citation)
LOCAL_PREFIXES = ("Temp/", "outputs/receipts/")

ABSENT_BY_RECORD = {
    "tools/ops/proof_gates/g06_single_leg.py":
        "GAP-01/GAP-02 cite it as the single-leg judge; no ref ever added it (section 6, Provenance Audit)",
}

PATH_RE = re.compile(r"`([A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)+(?:/)?)`")
SHA_RE = re.compile(r"`([0-9a-f]{7,8})`")


def cited_paths(text: str) -> list[str]:
    out = []
    for match in PATH_RE.finditer(text):
        token = match.group(1)
        if token.startswith("swarm/") or token.startswith("native/../"):
            continue
        if token not in out:
            out.append(token)
    return out


def cited_shas(text: str) -> list[str]:
    out = []
    for match in SHA_RE.finditer(text):
        token = match.group(1)
        if token not in out:
            out.append(token)
    return out


def resolve_shas(shas: list[str]) -> dict[str, bool]:
    """One git call for every cited commit; a token git cannot parse is simply not resolved."""
    if not shas:
        return {}
    try:
        proc = subprocess.run(["git", "cat-file", "--batch-check"], cwd=str(ROOT), input="\n".join(shas) + "\n",
                              capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {sha: False for sha in shas}
    if proc.returncode != 0:
        return {sha: False for sha in shas}
    found = {}
    for sha, line in zip(shas, (proc.stdout or "").splitlines()):
        found[sha] = " missing" not in line and " ambiguous" not in line
    return found


def check(text: str, repo: Path | None = None) -> tuple[list[str], list[str], list[str]]:
    """Return (failures, scratch notes, ok notes) for one register text."""
    repo = repo or ROOT
    failures: list[str] = []
    scratch: list[str] = []
    notes: list[str] = []
    for path in cited_paths(text):
        rel = path.rstrip("/")
        exists = (repo / rel).exists()
        if rel.startswith(LOCAL_PREFIXES) or "/Temp/" in rel or "node_modules" in rel:
            # machine-local evidence: the scratch tree and the receipts a run wrote. A worktree has neither, so their
            # absence says nothing about the register's citations; a present one is still named for a reader.
            scratch.append(f"{path} ({'present' if exists else 'not in this checkout'})")
            continue
        if rel in ABSENT_BY_RECORD:
            if exists:
                failures.append(f"{path}: the register records it as absent ({ABSENT_BY_RECORD[rel]}) but it is in the tree now")
            else:
                notes.append(f"{path}: absent, as section 6 records")
            continue
        if not exists:
            failures.append(f"{path}: cited by the register and not in the tree")
        else:
            notes.append(path)
    resolved = resolve_shas(cited_shas(text))
    for sha, ok in resolved.items():
        if not ok:
            failures.append(f"{sha}: cited by the register and not a commit in this repository")
    notes.append(f"{sum(1 for ok in resolved.values() if ok)}/{len(resolved)} cited commit(s) resolve")
    return failures, scratch, notes


MUTANTS = (
    ("a missing path", "see `tools/ops/proof_gates/no_such_judge.py` for the judge", False),
    ("a resolving path", "see `tools/ops/ci_check.py` for the gate", True),
    ("an unresolvable commit", "landed at `deadbeef` per the receipt", False),
)


def run_mutants() -> int:
    failures = 0
    for label, text, want_ok in MUTANTS:
        bad, _, _ = check(text)
        got_ok = not bad
        if got_ok == want_ok:
            print(f"[PASS] mutant {label}: {'clean' if got_ok else bad[0][:80]}")
        else:
            print(f"[FAIL] mutant {label}: expected {'clean' if want_ok else 'a failure'}, got {bad[:1] or 'clean'}")
            failures += 1
    # the record has to stay honest in the other direction: an absent-by-record path that is in the tree must say so
    ABSENT_BY_RECORD["tools/ops/ci_check.py"] = "mutant: this file is present, so the record would be stale"
    try:
        bad, _, _ = check("the gate is `tools/ops/ci_check.py`")
    finally:
        del ABSENT_BY_RECORD["tools/ops/ci_check.py"]
    if any("records it as absent" in line for line in bad):
        print("[PASS] mutant an absent-by-record path that exists: reported as a stale record")
    else:
        print(f"[FAIL] mutant an absent-by-record path that exists: {bad[:1] or 'clean'}")
        failures += 1
    if failures:
        print(f"{failures} of {len(MUTANTS) + 1} mutant(s) were not killed")
        return 1
    print(f"{len(MUTANTS) + 1}/{len(MUTANTS) + 1} mutants killed")
    return 0


def main(argv: list[str]) -> int:
    if "--mutants" in argv:
        return run_mutants()
    path = ROOT / REGISTER
    if not path.is_file():
        print(f"[FAIL] {REGISTER} is missing: the ledger this gate reads is not in the tree")
        return 1
    text = io.open(path, encoding="utf-8", errors="replace").read()
    failures, scratch, notes = check(text)
    paths = len(cited_paths(text))
    print(f"{REGISTER}: {paths} cited path(s), {len(cited_shas(text))} cited commit(s), "
          f"{len(scratch)} scratch citation(s)")
    for line in scratch:
        print(f"   [scratch] {line}")
    for line in failures:
        print(f"[FAIL] {line}")
    if failures:
        return 1
    print(f"{len(notes)} citation check(s) held: every non-scratch path resolves and every cited commit exists")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
