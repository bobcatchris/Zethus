"""The merge queue, read from the mailbox instead of from memory (Z-327).

Two offers sat unlanded for over two hours while letters listed them as another lane's to post, so
the queue is computed here rather than remembered: every `LAND:` line in `MAILBOX.md` is matched to
the land receipts in `outputs/receipts/` **by the offered hash** - a landing records `offered_head`,
a refusal records `head` - and never by clock time (header times are not always read from the
clock).

States, per offer line:
  LANDED as <hash>            a receipt for this branch names this hash and landed
  SUPERSEDED by line <n>      a later line offers the same Z-id on the same branch with another hash
  REFUSED: <verdict>          a receipt names this hash and refused it
  CLOSED: refused, then ...   the Z-id landed afterwards on any branch (covers the model's limit: a
                              refusal re-offered under a new branch name must not read as open)
  PENDING: no receipt ...     nothing names this hash

Exit 1 when any line is open (PENDING or REFUSED) longer than `--limit-min`, so the caller cannot
read a green exit as "the queue is clear" while something has been sitting.

    python tools/ops/land_queue.py                 # the current queue
    python tools/ops/land_queue.py --self-test     # synthetic mailbox and receipts, including a
                                                   # mutant that drops the hash match and must go RED
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

def _repo_root() -> Path:
    """The tree that holds the mailbox and the land receipts.

    A tool run from a worktree sees that worktree's `outputs/`, which has no land receipts - the
    same class of bug Z-331 files for the prestage gate's run root. So walk up for a tree that has
    both, and fall back to the tree `git rev-parse --git-common-dir` names (a worktree's common dir
    is `<main>/.git/worktrees/<lane>`, so the main tree is three levels up from it)."""
    # the git common dir first: a worktree checkout has its own (near-empty) outputs/receipts, so
    # a walk that accepts the first tree with the directory finds the wrong one - which is exactly
    # how this tool read 0 receipts the first time it ran here
    import subprocess
    try:
        common = subprocess.run(["git", "rev-parse", "--git-common-dir"],
                                capture_output=True, text=True, timeout=10,
                                cwd=str(Path(__file__).resolve().parent)).stdout.strip()
        if common:
            # a worktree's common dir is `<main>/.git/worktrees/<lane>` and a plain checkout's is
            # `<main>/.git`, so walk up from it for the tree rather than counting levels
            for parent in Path(common).resolve().parents:
                if (parent / "MAILBOX.md").is_file() and (parent / "outputs" / "receipts").is_dir():
                    return parent
    except Exception:
        pass
    for parent in Path(__file__).resolve().parents:
        if (parent / "MAILBOX.md").is_file() and (parent / "outputs" / "receipts").is_dir():
            return parent
    return Path(__file__).resolve().parents[2]


ROOT = _repo_root()
MAILBOX = ROOT / "MAILBOX.md"
RECEIPTS = ROOT / "outputs" / "receipts"
DEFAULT_LIMIT_MIN = 30

LAND = re.compile(r"LAND:\s+(\S+)\s+(Z-\d+)\s+(\S+)\s+([0-9a-f]{7,40})")
HEAD = re.compile(r"^### \[(.*?)\] (.*) \((\d{4}-\d{2}-\d{2} \d{2}:\d{2})\)\s*$")


def _same(a: str, b: str) -> bool:
    n = min(len(a), len(b))
    return n >= 7 and a[:n] == b[:n]


def parse_offers(text: str) -> list[dict]:
    """Every `LAND:` line inside a letter heading, with the letter's own timestamp."""
    offers, current = [], None
    for lineno, line in enumerate(text.split("\n"), 1):
        m = HEAD.match(line)
        if m:
            current = dt.datetime.strptime(m.group(3), "%Y-%m-%d %H:%M")
            continue
        if current is None:
            continue
        for lm in LAND.finditer(line):
            offers.append({"line": lineno, "at": current, "lane": lm.group(1), "z": lm.group(2),
                           "branch": lm.group(3).strip("`*,"), "hash": lm.group(4)})
    return offers


def parse_receipts(paths) -> list[dict]:
    out = []
    for path in paths:
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        verdict = d.get("verdict", "?")
        out.append({"name": Path(path).name, "created": str(d.get("created", "")),
                    "ticket": d.get("ticket", ""), "branch": d.get("branch", ""), "verdict": verdict,
                    "offered": d.get("offered_head") or d.get("head") or "",
                    "landed": d.get("head", "") if verdict == "landed" else ""})
    return out


def judge(offers, receipts, since: dt.datetime, now: dt.datetime, use_hash_match: bool = True) -> list[dict]:
    """One state per offer line since `since`, in the model's own order of checks.

    The order matters and is copied from `Temp/argon_land_queue.py`: a landing for this hash wins;
    then a later line for the same Z-id and branch supersedes; then a refusal, closed if the Z-id
    landed afterwards ON ANY BRANCH (which is the model's own handling of a re-offer under a new
    branch name - it matches by ticket, not by branch); otherwise the refusal stands. The mutant
    (`use_hash_match=False`) matches receipts by branch alone.
    """
    rows = []
    for offer in offers:
        if offer["at"] < since:
            continue
        mine = [r for r in receipts
                if r["branch"] == offer["branch"] and (not use_hash_match or _same(r["offered"], offer["hash"]))]
        landed = [r for r in mine if r["verdict"] == "landed"]
        later = [x for x in offers if x["z"] == offer["z"] and x["branch"] == offer["branch"]
                 and x["line"] > offer["line"] and not _same(x["hash"], offer["hash"])]
        if landed:
            state, open_ = f"LANDED as {landed[-1]['landed'][:8]} ({landed[-1]['created'][11:16]})", False
        elif later:
            state, open_ = (f"SUPERSEDED by line {later[-1]['line']} ({later[-1]['hash'][:8]})"
                            + (f"; last receipt {mine[-1]['verdict']}" if mine else "")), False
        elif mine:
            later_landed = [r for r in receipts if r["ticket"] == offer["z"] and r["verdict"] == "landed"
                            and r["created"] > mine[-1]["created"]]
            if later_landed:
                state = (f"REFUSED {mine[-1]['verdict']} ({mine[-1]['created'][11:16]}), then the Z-id LANDED "
                         f"as {later_landed[0]['landed'][:8]} ({later_landed[0]['created'][11:16]}): closed")
                open_ = False
            else:
                state, open_ = f"REFUSED: {mine[-1]['verdict']} ({mine[-1]['created'][11:16]})", True
        else:
            state, open_ = "PENDING: no receipt names this hash", True
        rows.append({"at": offer["at"], "line": offer["line"], "z": offer["z"], "hash": offer["hash"],
                     "branch": offer["branch"], "state": state, "open": open_,
                     "age_min": int((now - offer["at"]).total_seconds() // 60)})
    return rows


def report(rows, limit_min: int, now: dt.datetime) -> int:
    print(f"{len(rows)} LAND line(s); now {now:%m-%d %H:%M}; open limit {limit_min} min")
    for row in rows:
        flag = f"   <<<< OPEN {row['age_min']} min" if row["open"] else ""
        print(f"{row['at']:%m-%d %H:%M} L{row['line']:<6} {row['z']:<6} {row['hash'][:8]} "
              f"{row['branch'][:40]:<40} {row['state']}{flag}")
    stale = [r for r in rows if r["open"] and r["age_min"] > limit_min]
    if stale:
        print(f"\n{len(stale)} line(s) open longer than {limit_min} min: "
              + ", ".join(f"{r['z']}@{r['hash'][:8]} ({r['age_min']} min)" for r in stale))
        return 1
    return 0


def _self_test() -> int:
    failures = 0

    def check(what: str, good: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f" -- {detail}"))
        failures += 0 if good else 1

    now = dt.datetime(2026, 11, 2, 9, 0)
    mail = "\n".join([
        "### [A -> all] first (2026-11-02 05:05)",
        "**LAND: bridge Z-901 swarm/bridge/z901-aaa aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa, probes: [1] {python} x.py**",
        "### [A -> all] second (2026-11-02 05:23)",
        "**LAND: bridge Z-902 swarm/bridge/z902-bbb bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb**",
        "### [A -> all] third (2026-11-02 06:00)",
        "**LAND: bridge Z-903 swarm/bridge/z903-ccc cccccccccccccccccccccccccccccccccccccccc**",
        "### [A -> all] fourth (2026-11-02 06:30)",
        "**LAND: bridge Z-903 swarm/bridge/z903-ccc dddddddddddddddddddddddddddddddddddddddd**",
        "### [A -> all] fifth (2026-11-02 07:00)",
        "**LAND: bridge Z-904 swarm/bridge/z901-aaa ffffffffffffffffffffffffffffffffffffffff**",
    ])
    receipts = [{"name": "r1.json", "created": "2026-11-02 05:30", "ticket": "Z-901",
                 "branch": "swarm/bridge/z901-aaa", "verdict": "landed",
                 "offered": "a" * 40, "landed": "1" * 40},
                {"name": "r2.json", "created": "2026-11-02 05:40", "ticket": "Z-902",
                 "branch": "swarm/bridge/z902-bbb", "verdict": "needs-rebase",
                 "offered": "b" * 40, "landed": ""},
                {"name": "r3.json", "created": "2026-11-02 07:10", "ticket": "Z-902",
                 "branch": "swarm/bridge/z902-bbb-2", "verdict": "landed",
                 "offered": "e" * 40, "landed": "2" * 40}]
    offers = parse_offers(mail)
    check("five LAND lines parsed with their letter times", len(offers) == 5, str(len(offers)))
    rows = judge(offers, receipts, dt.datetime(2026, 11, 1, 18, 0), now)
    by_z = {r["z"]: r for r in rows}
    check("a landed hash reads LANDED", by_z["Z-901"]["state"].startswith("LANDED"), by_z["Z-901"]["state"])
    check("a refused hash whose Z-id landed on another branch reads closed, not open",
          "then the Z-id LANDED" in by_z["Z-902"]["state"] and not by_z["Z-902"]["open"],
          by_z["Z-902"]["state"])
    check("the later line for the same Z-id and branch reads SUPERSEDED",
          any(r["state"].startswith("SUPERSEDED") for r in rows), str([r["state"] for r in rows]))
    mutant_rows = judge(offers, receipts, dt.datetime(2026, 11, 1, 18, 0), now, use_hash_match=False)
    # the hash match is load-bearing: a line whose hash NO receipt names is PENDING, but a mutant
    # that matched by branch alone would call it LANDED off another hash's receipt
    check("a line whose hash no receipt names reads PENDING",
          by_z["Z-904"]["state"].startswith("PENDING"), by_z["Z-904"]["state"])
    check("MUTANT: dropping the hash match turns that PENDING line LANDED",
          {r["z"]: r for r in mutant_rows}["Z-904"]["state"].startswith("LANDED"),
          {r["z"]: r for r in mutant_rows}["Z-904"]["state"])
    code = report(rows, 30, now)
    check("the report exits 1 while a line is open past the limit", code == 1, f"exit {code}")
    print(f"\n[self-test] {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Z-327: the LAND queue, read from MAILBOX.md against the land receipts")
    ap.add_argument("--since", default="", help="only lines from this letter time (YYYY-MM-DD HH:MM)")
    ap.add_argument("--limit-min", type=int, default=DEFAULT_LIMIT_MIN, help="open longer than this exits 1")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mailbox", default=str(MAILBOX))
    ap.add_argument("--receipts", default=str(RECEIPTS),
                    help="the land receipts directory (default: the resolved tree's outputs/receipts)")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    now = dt.datetime.now()
    since = (dt.datetime.strptime(args.since, "%Y-%m-%d %H:%M") if args.since
             else now - dt.timedelta(days=1))
    text = Path(args.mailbox).read_text(encoding="utf-8")
    receipts_dir = Path(args.receipts)
    rows = judge(parse_offers(text), parse_receipts(sorted(receipts_dir.glob("*_land_Z-*_*.json"))), since, now)
    return report(rows, args.limit_min, now)


if __name__ == "__main__":
    raise SystemExit(main())
