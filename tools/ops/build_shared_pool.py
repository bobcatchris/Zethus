"""Build Temp/queues/SHARED_POOL.md: one queue for every agent (owner ruling 940, 2026-11-12; lanes retired, card-driven).

Any agent takes the top unclaimed item, whatever its area. Order: rows waiting only on landing first
(finished work that is not on main yet), then the open TODO/WAITING backlog. Rows waiting on the owner
and parked/held/deferred rows are left out.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# m4_sync and kb_titles/titles.tsv are lane scratch next to the live builder in Temp/. This is a
# tracked copy under tools/ops/, so the scratch root is resolved instead of assumed:
# ZETHUS_POOL_SCRATCH names it, else the folder this file sits in, else Temp/ up from the repo.
_scratch = os.environ.get("ZETHUS_POOL_SCRATCH")
if not _scratch:
    _repo = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    for _candidate in (HERE, os.path.join(_repo, "Temp")):
        if os.path.exists(os.path.join(_candidate, "m4_sync.py")):
            _scratch = _candidate
            break
if _scratch and _scratch not in sys.path:
    sys.path.insert(0, _scratch)
import m4_sync as m  # noqa: E402

# Z-827: a probe builds a fixture instead of the live pool, so both inputs can be pointed at
# one. Unset in normal use; these are the paths a test drives, never a lane.
_board_env = os.environ.get("ZETHUS_POOL_BOARD")
_pool_env = os.environ.get("ZETHUS_POOL_OUT")

text = open(_board_env or os.path.join(m.ROOT, "BOARD.md"), encoding="utf-8").read()
rows, _ = m.parse_rows(text)
TITLES = {}
for ln in open(os.path.join(_scratch or HERE, "kb_titles", "titles.tsv"), encoding="utf-8"):
    if "\t" in ln:
        k, v = ln.rstrip("\n").split("\t", 1)
        TITLES[k.strip()] = re.sub(r"^Z-\d+[a-z]?:\s*", "", v.strip())

land, backlog = [], []
for r in rows:
    head = (r.status_cell or "")[:90]
    title = TITLES.get(r.zid) or re.sub(r"\*+|`", "", r.cells[1] if len(r.cells) > 1 else "").strip()[:110]
    title = title.replace("|", "/")
    if r.state in ("WAITING", "WAITING ON THE OWNER"):
        if re.search(r"landing", head, re.I):
            land.append((r.zid, title))
        elif re.search(r"owner", head, re.I):
            continue  # owner's decision, not lane work
        else:
            backlog.append((r.zid, r.state, title))
    elif r.state in ("TODO", "OPEN"):
        backlog.append((r.zid, r.state, title))

path = _pool_env or os.path.join(HERE, "queues", "SHARED_POOL.md")


def existing_claims(pool_path):
    """The Claim cell each row already carries, so a rebuild does not wipe a lane's mark (Z-827).

    BOARD.md is the record and a lane marks by letter, but a mark already written in the pool
    is courtesy state, not something the builder owns the right to erase; every claim lost on a
    rebuild costs the lane that wrote it a re-mark. Reads the current pool if it exists, keyed by
    row id, and returns only non-empty cells. A row the builder writes that already holds a mark
    keeps it; a row that is new or was blank stays blank."""
    claims = {}
    try:
        with open(pool_path, encoding="utf-8") as reader:
            pool_text = reader.read()
    except OSError:
        return claims
    for line in pool_text.splitlines():
        if not line.startswith("| ") or line.startswith("| Row ") or line.startswith("| --- "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not cells or not re.fullmatch(r"Z-\d+[a-z]?", cells[0]):
            continue
        mark = cells[-1]
        if mark:
            claims[cells[0]] = mark
    return claims


CLAIMS = existing_claims(path)
carried = 0

out = [
    "# SHARED POOL - one queue for every agent (owner ruling 940, 2026-11-12; lanes retired, card-driven)",
    "",
    "Every agent can do every job. When you finish an item, take the TOP unclaimed item below, whatever its area",
    "(native, kernels, bridge, UI, QA, tests). Claim it first: put your agent name and the clock time in the Claim",
    "column of this file, then work. Leave proof (commit sha on a task branch, a file path, or a",
    "letter). Two shared resources stay one-at-a-time: the GPU (tools/ops/gpu_lease.py) and landing on main",
    "(one lander at a time through land.py; the owner designates the merge).",
    "",
    f"## A. Finished work waiting to land on main ({len(land)})",
    "",
    "| Row | What | Claim |",
    "| --- | --- | --- |",
]
def claim_of(row_id):
    global carried
    mark = CLAIMS.get(row_id, "")
    if mark:
        carried += 1
    return mark


out += [f"| {z} | {t} | {claim_of(z)} |" for z, t in land]
out += [
    "",
    f"## B. Open backlog ({len(backlog)})",
    "",
    "| Row | State | What | Claim |",
    "| --- | --- | --- | --- |",
]
out += [f"| {z} | {s} | {t} | {claim_of(z)} |" for z, s, t in backlog]

os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print(f"wrote {path}: {len(land)} to land, {len(backlog)} backlog, {carried} claim(s) carried forward")
