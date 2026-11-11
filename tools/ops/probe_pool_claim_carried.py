"""Z-827: the pool builder keeps a Claim cell that already carries a mark.

build_shared_pool.py rebuilds Temp/queues/SHARED_POOL.md from BOARD.md. Before this fix it
wrote every Claim cell empty, so a lane that marked a row lost the mark on the next rebuild
(ZCode-2's Z-153L at 00:55, DeepSeek-Harness's Z-823). The pool is a derived view and BOARD.md
is the record, so this is courtesy state - but a rebuild that erases it costs the lane a
re-mark every check.

What this proves, CPU only, by driving the real builder against a fixture board and a fixture
pool (the generator takes ZETHUS_POOL_BOARD and ZETHUS_POOL_OUT for exactly this):

  C1  a mark already in the pool survives a rebuild, cell for cell.
  C2  a row the pool did not carry (new, or blank) stays blank - no invented claims.
  C3  a row dropped from the board (no longer TODO/WAITING-to-land) leaves the pool entirely,
     so its mark cannot resurrect it.
  C4  the ported marks are the cells' LAST column, so a mark with spaces and punctuation
     survives intact rather than being split on the first space.
  C5  the builder still reports its counts, now with the carried number.

Exit 0 when all pass; 1 naming the first failure that does not. Where the generator is absent
(a checkout without Temp/build_shared_pool.py) it prints NOT RUN and exits 0.
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "Temp" / "build_shared_pool.py"
def _main_checkout(tree):
    """The checkout this worktree belongs to: git names it, so a probe run from a worktree finds
    the builder that lives in the main checkout's Temp/ rather than in its own tree."""
    try:
        out = subprocess.run(["git", "-C", str(tree), "worktree", "list", "--porcelain"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace")
        for line in out.stdout.splitlines():
            if line.startswith("worktree "):
                return Path(line.split(" ", 1)[1])
    except Exception:
        pass
    return tree


MAIN_CHECKOUT = _main_checkout(ROOT)


def _generator(argv):
    """The builder to drive: --generator names one; otherwise this tree then the main checkout.

    The builder lives in Temp/ (untracked scratch), so a probe run from a worktree finds it in
    the main checkout, not in its own tree."""
    if "--generator" in argv:
        return Path(argv[argv.index("--generator") + 1])
    for candidate in (GENERATOR, MAIN_CHECKOUT / "Temp" / "build_shared_pool.py"):
        if candidate.exists():
            return candidate
    return GENERATOR

FIXTURE_BOARD = """# fixture board

| Row | State | What | Claim |
| --- | --- | --- | --- |
| Z-901 | TODO | a row a lane marked | |
| Z-902 | TODO | a row nobody marked | |
| Z-903 | WAITING | another marked row | |
"""

FIXTURE_POOL = """# SHARED POOL - fixture

| Row | State | What | Claim |
| --- | --- | --- | --- |
| Z-901 | TODO | a row a lane marked | ZCode-2 01:20 (claimed, proof due) |
| Z-902 | TODO | a row nobody marked | |
"""


def build(generator: Path, board: Path, pool: Path):
    # The builder imports m4_sync and reads kb_titles/titles.tsv from lane scratch (Temp/).
    # A tracked copy under tools/ops/ needs to be told where that scratch is; the live builder
    # in Temp/ finds it beside itself. Unset stays unset, so the live builder behaves as before.
    env = dict(os.environ, ZETHUS_POOL_BOARD=str(board), ZETHUS_POOL_OUT=str(pool))
    if generator.resolve().parent != (MAIN_CHECKOUT / "Temp").resolve():
        scratch = os.environ.get("ZETHUS_POOL_SCRATCH") or str(MAIN_CHECKOUT / "Temp")
        env.setdefault("ZETHUS_POOL_SCRATCH", scratch)
    # the builder imports m4_sync from its own folder; run it as a script, not an import
    return subprocess.run(
        [sys.executable, "-B", str(generator)],
        cwd=str(generator.parent), env=env, capture_output=True, text=True, encoding="utf-8",
        errors="replace",
    )


def claims_in(pool_text):
    out = {}
    for line in pool_text.splitlines():
        if not line.startswith("| ") or line.startswith("| Row ") or line.startswith("| --- "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and re.fullmatch(r"Z-\d+[a-z]?", cells[0]):
            out[cells[0]] = cells[-1]
    return out


def main(argv):
    GENERATOR_RESOLVED = _generator(sys.argv)
    if not GENERATOR_RESOLVED.exists():
        print(f"[NOT RUN] no generator at {GENERATOR_RESOLVED} (this checkout has no Temp/build_shared_pool.py)")
        print("probe_pool_claim_carried: NOT RUN (generator absent), 0 PASS / 0 FAIL")
        return 0

    scratch_root = ROOT / "Temp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="z827_", dir=str(scratch_root)))
    try:
        board = work / "BOARD_fixture.md"
        pool = work / "SHARED_POOL.md"
        board.write_text(FIXTURE_BOARD, encoding="utf-8")
        pool.write_text(FIXTURE_POOL, encoding="utf-8")

        proc = build(GENERATOR_RESOLVED, board, pool)
        text = pool.read_text(encoding="utf-8") if pool.exists() else ""
        got = claims_in(text)

        checks = []

        def ck(name, ok, detail=""):
            checks.append((name, ok, detail))

        ck("the builder ran clean", proc.returncode == 0, proc.stderr.strip()[:200])
        ck(
            "C1 the mark already in the pool survives, cell for cell",
            got.get("Z-901") == "ZCode-2 01:20 (claimed, proof due)",
            repr(got.get("Z-901")),
        )
        ck("C2 a row nobody marked stays blank", got.get("Z-902") == "", repr(got.get("Z-902")))
        ck("C2 a row the pool did not carry stays blank", got.get("Z-903") == "", repr(got.get("Z-903")))
        ck("C3 every row the board still calls open is in the pool", {"Z-901", "Z-902"} <= set(got), repr(sorted(got)))
        ck(
            "C4 the mark is the last cell, not split on its first space",
            "ZCode-2 01:20 (claimed, proof due)" in text,
        )
        ck(
            "C5 the builder still reports its counts",
            re.search(r"\d+ to land, \d+ backlog", proc.stdout) is not None,
            proc.stdout.strip()[:160],
        )

        # C3, the other half: a board row that no longer qualifies leaves the pool and takes
        # its mark with it, so a stale claim cannot outlive the row.
        board2 = work / "BOARD_fixture2.md"
        board2.write_text(FIXTURE_BOARD.replace("| Z-902 | TODO | a row nobody marked | |\n", ""), encoding="utf-8")
        build(GENERATOR_RESOLVED, board2, pool)
        text2 = pool.read_text(encoding="utf-8")
        got2 = claims_in(text2)
        ck("C3 a row dropped from the board leaves the pool", "Z-902" not in got2, repr(sorted(got2)))
        ck("C1 the surviving mark is still carried after a second rebuild", got2.get("Z-901") == "ZCode-2 01:20 (claimed, proof due)")

        failures = 0
        for name, ok, detail in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail and not ok else ""))
            failures += 0 if ok else 1
        print(f"probe_pool_claim_carried: {len(checks) - failures} PASS / {failures} FAIL")
        return 1 if failures else 0
    finally:
        import shutil

        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv))