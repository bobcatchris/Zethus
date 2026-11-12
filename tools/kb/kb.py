#!/usr/bin/env python3
"""kb -- the one small command every agent (M1, M2, M3, M4) uses on the owner's Kanboard.  Stdlib only, no install.

  kb whoami                                  who am I, which board, is it reachable
  kb list [--project P] [--lane L] [--state todo|doing|waiting|landing|done|parked] [--all]   the cards that are not Done (--state done or --all: the Done ones too, also the closed old ones)
  kb show B-423                              one card with its text and comments
  kb add --lane M1 --title "..." [--id B-433] [--state todo] [--text "..."]   a new card (the id is the card's reference)
  kb move B-423 doing|todo|landing|parked|done   move a card (done = top of Done, stays open; landing = finished, not on main yet)
  kb done B-423                              same as: kb move B-423 done
  kb comment B-423 "text"                    write a comment as yourself
  kb sync-from-board [--board FILE | --main] [--project Starlight] [--dry-run] [--move] [--force-stale]   BOARD.md -> cards, one per row, by id, never a duplicate, never a delete; refuses a board older than origin/main's rows (B-458); a card someone moved stays where it is unless --move
  kb lane Z-319 M2                           put a card in your lane (M1 9070 XT + 5070 Ti, M2 dual 5060 Ti, M3 dual V340L + dual V540, M4 7900 XTX, or whole project)
  kb wait B-423 "the one question"           the card waits for the owner: his column "Waiting on Owner", red, your question as a comment
  kb retitle B-423 "Launcher - keep old photos"   a readable title (a later sync keeps it; sync --retitle resets all)
  kb lint-titles                             list the cards whose title is a sentence, a quote or an msg-number
  kb sync-from-board --zethus [--board FILE | --main] --project Zethus [--lane M2]   Zethus BOARD.md (Z-123 rows) -> cards
  kb setup [--dry-run]                       (admin only, once) create the projects Starlight and Zethus, their lanes and columns, one login per machine

Login: ~/.config/starlight-kb.json = {"url": "http://HOST/", "user": "m1-agent", "password": "..."}  (mode 600; or KB_URL, KB_USER, KB_PASSWORD).
THE FILE NEVER GOES INTO THE REPOSITORY, THE BOARD, A CARD OR A POST.  The owner gives each machine its file once (like the ssh keys).
Rules for the cards: docs/amd/KANBOARD_FOR_AGENTS.md.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import secrets
import subprocess
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import titles          # noqa: E402
import union_rows      # noqa: E402

CONFIG = os.path.expanduser("~/.config/starlight-kb.json")
PROJECTS = ("Starlight", "Zethus")
COLUMNS = ("To Do", "In Progress", "Waiting on Owner", "Ready to Land", "Done", "Parked")           # the owner's columns, in this order (Waiting on Owner added on his word, msg-834; Ready to Land: finished work that is not on main yet)
WAIT_COLUMN = "Waiting on Owner"
DONE_SHOWN = 20          # the newest finished cards of each lane stay OPEN in Done (a closed card is hidden from the board: owner msg-839 "nothing in any done lane"); older ones are closed so a lane stays short
STATE_COLUMN = {"todo": "To Do", "doing": "In Progress", "waiting": "Waiting on Owner", "landing": "Ready to Land", "done": "Done", "parked": "Parked"}
LANES = {"Starlight": ("M1", "M2", "M3", "M4", "whole project"), "Zethus": ("M1", "M2", "M3", "M4", "whole project")}   # lanes = Kanboard swimlanes = the machines (owner msg-823): M1 9070 XT + 5070 Ti, M2 dual 5060 Ti, M3 dual V340L + dual V540, M4 7900 XTX
AGENTS = ("m1-agent", "m2-agent", "m3-agent", "x-agent")
# themes (Kanboard categories): a FIRST GUESS from the card's title, first match wins; anybody may change a card's category by hand
THEMES = [
    ("Chat reliability", r"loop|repair|runaway|thinking|re-ask|reask|continue|recover|stops reading|client has gone|compact|tool call"),
    ("Launcher and pi", r"launcher|\bpi\b|checkbox|install|page'?s"),
    ("Face-off and agent tests", r"face-off|round \d|test 3|challenge|helper|hidden check|concurrency test|probe"),
    ("Quant and model files", r"\bIQ\b|IQ3|quant|model file|bake|catalog|GSQ|27B file|files? (that|we)"),
    ("Cache and memory", r"cache|prefix|\bKV\b|\btier\b|\bRAM\b|page-?lock|pinned|read-ahead|disk|memory"),
    ("Engine speed", r"kernel|decode|prefill|expert|speed|tok/s|chip|attention|matrix|router|routing|draft|guess|dflash|mtp|ladder|\bCAR\b|verify|fusion|optimi|faster|first word|window"),
    ("CI, gates and hygiene", r"\bCI\b|gate|hygiene|board|\btests?\b|cell|lint|land"),
    ("Plans and decisions", r"backlog|decision|public|plan|repository|first hour|only he can"),
]
OTHER_THEME = "Other"
PRIORITY = {"P0": 3, "P1": 2, "P2": 1}                  # the owner's labels on the old Issues cards -> Kanboard's task priority


class KbError(Exception):
    pass


def is_closed(t: dict) -> bool:
    """The live Kanboard returns is_active as an int (0/1); the first version compared it with the string "0" and saw every done card as changed."""
    return int(t["is_active"]) == 0


def load_config() -> dict:
    cfg: dict = {}
    if os.path.exists(CONFIG):
        if os.name != "nt":
            mode = os.stat(CONFIG).st_mode & 0o077
            if mode:
                raise KbError(f"{CONFIG} is readable by others (chmod 600 it): it holds a password")
        cfg = json.load(open(CONFIG, encoding="utf-8"))
    cfg["url"] = os.environ.get("KB_URL", cfg.get("url", ""))
    cfg["user"] = os.environ.get("KB_USER", cfg.get("user", ""))
    cfg["password"] = os.environ.get("KB_PASSWORD", cfg.get("password", ""))
    if not (cfg["url"] and cfg["user"] and cfg["password"]):
        raise KbError(f"no login: write {CONFIG} (url, user, password) or set KB_URL, KB_USER, KB_PASSWORD; the owner gives each machine its file")
    return cfg


class Kb:
    def __init__(self, url: str, user: str, password: str):
        self.url = url.rstrip("/") + "/jsonrpc.php"
        self.user = user
        self.auth = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()
        self._id = 0

    def rpc(self, method: str, **params):
        self._id += 1
        body = json.dumps({"jsonrpc": "2.0", "method": method, "id": self._id, "params": params}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json", "Authorization": self.auth})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.load(r)
        except urllib.error.HTTPError as e:
            raise KbError(f"{method}: HTTP {e.code} (" + ("wrong login" if e.code == 401 else "this login may not do that") + ")")
        except (urllib.error.URLError, TimeoutError) as e:
            raise KbError(f"{method}: cannot reach {self.url}: {e}")
        if "error" in out:
            raise KbError(f"{method}: {out['error'].get('message')}")
        return out.get("result")

    # ---- lookups -------------------------------------------------------------------------------------------------
    def project(self, name: str) -> dict:
        p = self.rpc("getProjectByName", name=name)      # a plain login may call this one; getAllProjects is admin-only (HTTP 403)
        if not p:
            raise KbError(f"no project '{name}' that this login may see (the owner runs: kb setup)")
        return p

    def columns(self, pid: int) -> dict[str, int]:
        return {c["title"]: int(c["id"]) for c in self.rpc("getColumns", project_id=pid)}

    def lanes(self, pid: int) -> dict[str, int]:
        return {s["name"]: int(s["id"]) for s in self.rpc("getAllSwimlanes", project_id=pid)}

    def tasks(self, pid: int, closed: bool = True) -> list[dict]:
        out = list(self.rpc("getAllTasks", project_id=pid, status_id=1) or [])
        if closed:
            out += list(self.rpc("getAllTasks", project_id=pid, status_id=0) or [])
        return out

    def by_reference(self, pid: int, ref: str) -> dict | None:
        t = self.rpc("getTaskByReference", project_id=pid, reference=ref)
        return t or None


# ---- BOARD.md parsing ------------------------------------------------------------------------------------------------------
LANE_OF_SECTION = [(r"M1\b", "M1"), (r"M2\b", "M2"), (r"M3\b", "M3"), (r"7900", "M4"), (r"whole project", "whole project")]


def finished_on_branch(where: str) -> bool:
    """A DOING row (BOARD.md: "not on main yet") whose Where says `finished:` is done work that waits for landing (M3's convention): its card stands in Ready to Land, not In Progress."""
    return bool(re.search(r"(^|[;,]\s*)finished:", where, re.I))


def parse_board(text: str) -> list[dict]:
    """Every row of every `## Board: ...` section: {id, lane, title, text, state, where, proof}."""
    rows: list[dict] = []
    lane = None
    for line in text.splitlines():
        if line.startswith("## "):
            lane = None
            if line.startswith("## Board:"):
                for pat, name in LANE_OF_SECTION:
                    if re.search(pat, line):
                        lane = name
                        break
            continue
        if lane is None or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 5 or not re.fullmatch(r"[A-Z]-\d{3}[a-z]?", cells[0]):
            continue
        state = cells[2].upper()
        if state not in STATE_COLUMN_UP:
            continue
        txt = cells[1]
        m = re.match(r"\*\*(.+?)\*\*", txt)
        title = (m.group(1) if m else txt).strip().rstrip(".")
        if state == "DOING" and finished_on_branch(cells[3]):       # BOARD.md has no word for it: DOING means "not on main yet"; the card goes to Ready to Land
            state = "LANDING"
        rows.append({"id": cells[0], "lane": lane, "title": title[:180], "text": txt, "state": state.lower(),
                     "where": cells[3], "proof": cells[4]})
    return rows


STATE_COLUMN_UP = {k.upper() for k in STATE_COLUMN}


def parse_zethus(text: str, lane: str = "whole project") -> list[dict]:
    """Zethus BOARD.md: rows `| Z-123 | text | STATUS [who] ... | where | proof |` under `## Active Board`; DEFERRED counts as parked.
    Every row lands in `lane` (default `whole project`); an agent moves its own cards to its lane with `kb lane`."""
    rows: list[dict] = []
    on = False
    for line in text.splitlines():
        if line.startswith("## "):
            on = line.startswith("## Active Board")
            continue
        if not on or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4 or not re.fullmatch(r"Z-\d{3}[a-z]?", cells[0]):
            continue
        word = (re.match(r"[A-Za-z]+", cells[2]) or [""])[0].lower()
        state = {"todo": "todo", "doing": "doing", "done": "done", "parked": "parked", "deferred": "parked"}.get(word, "todo")
        who = re.search(r"\[([^\]]{2,60})\]", cells[2])
        rows.append({"id": cells[0], "lane": lane, "title": re.sub(r"`", "", cells[1])[:180], "text": cells[1], "state": state,
                     "where": (f"{cells[2][:200]}  |  files: " if cells[2] else "files: ") + cells[3][:200], "proof": (cells[4] if len(cells) > 4 else "-")[:300], "who": who.group(1) if who else ""})
    return rows


OVERRIDES = titles.load_overrides()


def card_title(r: dict) -> str:
    """`B-123: Topic - what is done for machine`: a person's line in titles.tsv, else the cleaned words of the row."""
    return f"{r['id']}: {OVERRIDES.get(r['id']) or titles.auto_title(r['title'], r['text'])}"


def theme_of(title: str) -> str:
    for name, pat in THEMES:
        if re.search(pat, title, re.I):
            return name
    return OTHER_THEME


def id_number(ref: str) -> int:
    m = re.search(r"(\d+)", ref or "")
    return int(m.group(1)) if m else 0


def card_body(r: dict) -> str:
    return (f"{r['text']}\n\n---\nState on the board: **{r['state'].upper()}**\n\nWhere: {r['where']}\n\nProof: {r['proof']}\n\n"
            f"_Source: BOARD.md row {r['id']} (the board stays the agents' truth; edit the row, not this card's text)._")


# ---- commands --------------------------------------------------------------------------------------------------------------
def cmd_whoami(kb: Kb, a) -> int:
    print("Kanboard", kb.rpc("getVersion"), "at", kb.url, "as", kb.user)
    me = kb.rpc("getMe")
    print("login ok:", me.get("username"), "| role", me.get("role"))
    for name in PROJECTS:
        try:
            p = kb.project(name)
            n = len(kb.tasks(int(p["id"]), closed=False))
            print(f"project {name}: id {p['id']}, {n} open cards")
        except KbError as e:
            print(f"project {name}: {e}")
    return 0


def _pid(kb: Kb, a) -> int:
    return int(kb.project(a.project)["id"])


def _find(kb: Kb, pid: int, ref: str) -> dict:
    t = kb.by_reference(pid, ref)
    if not t:
        raise KbError(f"no card with id {ref} in this project")
    return t


def cmd_list(kb: Kb, a) -> int:
    pid = _pid(kb, a)
    cols = {v: k for k, v in kb.columns(pid).items()}
    lanes = {v: k for k, v in kb.lanes(pid).items()}
    n = 0
    for t in sorted(kb.tasks(pid, closed=a.all or a.state == "done"), key=lambda t: (lanes.get(int(t["swimlane_id"]), ""), t.get("reference") or "")):
        lane, col = lanes.get(int(t["swimlane_id"]), "?"), cols.get(int(t["column_id"]), "?")
        if a.lane and lane.lower() != a.lane.lower():
            continue
        if a.state and col != STATE_COLUMN[a.state]:
            continue
        if not a.all and not a.state and col == "Done":
            continue
        print(f"{t.get('reference') or ('#' + str(t['id'])):>8}  {lane:<13} {col:<12} {t['title'][:100]}")
        n += 1
    print(f"-- {n} cards")
    return 0


def cmd_show(kb: Kb, a) -> int:
    pid = _pid(kb, a)
    t = _find(kb, pid, a.id)
    cols = {v: k for k, v in kb.columns(pid).items()}
    lanes = {v: k for k, v in kb.lanes(pid).items()}
    print(f"{a.id}  [{lanes.get(int(t['swimlane_id']))} / {cols.get(int(t['column_id']))}]  {'CLOSED' if is_closed(t) else 'open'}  {t['title']}")
    print(t.get("description") or "")
    for c in kb.rpc("getAllComments", task_id=int(t["id"])) or []:
        print(f"\n-- comment by {c.get('username') or c.get('name')} ({c.get('date_creation')}):\n{c['comment']}")
    return 0


def _place(kb: Kb, pid: int, t: dict, state: str, lane: int | None = None, col: int | None = None) -> None:
    col = col or kb.columns(pid)[STATE_COLUMN[state]]
    kb.rpc("moveTaskPosition", project_id=pid, task_id=int(t["id"]), column_id=col, position=1, swimlane_id=lane or int(t["swimlane_id"]))
    if is_closed(t):                       # a finished card is shown in Done, on top; `kb organize` closes the ones past the newest DONE_SHOWN of the lane (B-463)
        kb.rpc("openTask", task_id=int(t["id"]))
    if state != "waiting" and t.get("color_id") == "red":        # red = "waits for the owner": a card that leaves his column stops being red (B-453)
        kb.rpc("updateTask", id=int(t["id"]), color_id="yellow")


def cmd_move(kb: Kb, a) -> int:
    pid = _pid(kb, a)
    t = _find(kb, pid, a.id)
    _place(kb, pid, t, a.state)
    print(f"{a.id} -> {STATE_COLUMN[a.state]}")
    return 0


def cmd_done(kb: Kb, a) -> int:
    a.state = "done"
    return cmd_move(kb, a)


def cmd_comment(kb: Kb, a) -> int:
    pid = _pid(kb, a)
    t = _find(kb, pid, a.id)
    me = kb.rpc("getMe")
    kb.rpc("createComment", task_id=int(t["id"]), user_id=int(me["id"]), content=a.text)
    print(f"comment written on {a.id} as {me['username']}")
    return 0


def cmd_add(kb: Kb, a) -> int:
    pid = _pid(kb, a)
    lanes = kb.lanes(pid)
    if a.lane not in lanes:
        raise KbError(f"no lane '{a.lane}'; lanes: {', '.join(lanes)}")
    if a.id and kb.by_reference(pid, a.id):
        raise KbError(f"a card with id {a.id} exists already")
    why = titles.lint(a.title)
    if why:
        raise KbError(f"title not readable ({'; '.join(why)}). Form: Topic - what is done for machine, at most {titles.MAX} characters, e.g. \"H3 Flash - port for RX 7900 XTX\"")
    me = kb.rpc("getMe")
    tid = kb.rpc("createTask", title=(f"{a.id}: " if a.id else "") + a.title, project_id=pid, column_id=kb.columns(pid)[STATE_COLUMN[a.state]],
                 swimlane_id=lanes[a.lane], creator_id=int(me["id"]), description=a.text or "", reference=a.id or "")
    print(f"card {a.id or '#' + str(tid)} created in {a.lane} / {STATE_COLUMN[a.state]}")
    return 0


def cmd_sync(kb: Kb, a) -> int:
    if a.main:
        subprocess.run(["git", "fetch", "-q", "origin"], check=False)
        text = subprocess.run(["git", "show", "origin/main:BOARD.md"], capture_output=True, text=True, check=True).stdout
    else:
        if not getattr(a, "force_stale", False):
            stale, _why = union_rows.stale_vs_main(a.board or "BOARD.md")
            if stale:
                msg = (f"{len(stale)} rows of {a.board or 'BOARD.md'} are older than origin/main's ({', '.join(stale[:8])}{', ...' if len(stale) > 8 else ''}): "
                       "a sync from here puts their cards back to the old state. Fix: python3 tools/kb/union_rows.py apply (or merge origin/main), then run this again; "
                       "--force-stale skips the check (B-458)")
                if not a.dry_run:
                    raise KbError(msg)
                print("WARNING: " + msg)
        text = open(a.board or "BOARD.md", encoding="utf-8").read()
    rows = parse_zethus(text, a.lane) if a.zethus else parse_board(text)
    pid = _pid(kb, a)
    cols, lanes = kb.columns(pid), kb.lanes(pid)
    existing = {t["reference"]: t for t in kb.tasks(pid) if t.get("reference")}
    me = kb.rpc("getMe")
    made = moved = retitled = same = 0
    for r in rows:
        title = card_title(r)
        body = card_body(r)
        t = existing.get(r["id"])
        col, lane = cols[STATE_COLUMN[r["state"]]], lanes[r["lane"]]
        if t is None:
            made += 1
            if not a.dry_run:
                kb.rpc("createTask", title=title, project_id=pid, column_id=col, swimlane_id=lane, creator_id=int(me["id"]), description=body, reference=r["id"])
            continue
        changed = False
        want_title = title if a.retitle else t["title"]          # a title somebody wrote by hand is never overwritten by a sync (only --retitle does)
        if t["title"] != want_title or (t.get("description") or "") != body:
            retitled += 1
            changed = True
            if not a.dry_run:
                kb.rpc("updateTask", id=int(t["id"]), title=want_title, description=body)
        in_wait = int(t["column_id"]) == cols.get(WAIT_COLUMN, -1) and r["state"] != "done"      # waiting for the owner beats the row's todo/doing/parked
        if (int(t["column_id"]) != col and not in_wait) or int(t["swimlane_id"]) != lane or (r["state"] != "done" and is_closed(t)):          # a closed Done card is the cap of `kb organize`, not a difference
            moved += 1
            changed = True
            if not a.dry_run and a.move:
                _place(kb, pid, t, r["state"], lane=lane, col=col)
        if not changed:
            same += 1
    print(f"{'DRY RUN: ' if a.dry_run else ''}board rows {len(rows)}: new cards {made}, text changed {retitled}, "
          f"{'moved' if a.move else 'in another column than the board row says (left alone; --move brings them over)'} {moved}, unchanged {same}")
    return 0


def _set_tags(kb: Kb, pid: int, t: dict, add: list[str]) -> bool:
    have = list((kb.rpc("getTaskTags", task_id=int(t["id"])) or {}).values())
    want = have + [x for x in add if x not in have]
    if want == have:
        return False
    kb.rpc("setTaskTags", project_id=pid, task_id=int(t["id"]), tags=want)
    return True


def cmd_sync_github(kb: Kb, a) -> int:
    """The owner's own marks on the old GitHub Issues cards (P0/P1/P2, 'waiting for you', his comments), from the file the cards workflow keeps on the branch `status`."""
    if a.inbox:
        data = json.load(open(a.inbox, encoding="utf-8"))
    else:
        subprocess.run(["git", "fetch", "-q", "origin", "status"], check=False)
        data = json.loads(subprocess.run(["git", "show", "origin/status:inbox.json"], capture_output=True, text=True, check=True).stdout)
    pid = _pid(kb, a)
    me = kb.rpc("getMe")
    existing = {t["reference"]: t for t in kb.tasks(pid) if t.get("reference")}
    marked = commented = missing = 0
    for c in data["cards"]:
        t = existing.get(c.get("row"))
        if t is None:
            missing += 1
            continue
        waits = "waiting for you" in c["labels"]
        prio = c.get("priority")
        owner_comments = [x for x in c["comments"] if x.get("by_owner")]
        tags = (["waits-for-you"] if waits else []) + ([prio] if prio in PRIORITY else []) + (["owner-commented"] if owner_comments else [])
        changed = False
        want_prio = PRIORITY.get(prio, int(t.get("priority") or 0))
        want_color = "red" if waits else ("orange" if prio in PRIORITY else t.get("color_id"))
        if int(t.get("priority") or 0) != want_prio or t.get("color_id") != want_color:
            changed = True
            if not a.dry_run:
                kb.rpc("updateTask", id=int(t["id"]), priority=want_prio, color_id=want_color)
        if tags and not a.dry_run:
            changed = _set_tags(kb, pid, t, tags) or changed
        elif tags:
            changed = True
        marked += changed
        if owner_comments:
            have_text = "\n".join(str(x.get("comment")) for x in kb.rpc("getAllComments", task_id=int(t["id"])) or [])   # the live API returns no `reference` of a comment: the marker lives in the text
            for x in owner_comments:
                ref = f"gh-{x['id']}"
                if f"[{ref}]" in have_text or (x.get("url") and x["url"] in have_text):   # comments written by the first version carry the link, not the marker
                    continue
                commented += 1
                if not a.dry_run:
                    kb.rpc("createComment", task_id=int(t["id"]), user_id=int(me["id"]), reference=ref,
                           content=f"**From the GitHub card, {x['author']}, {x['at']}:**\n\n{x['text']}\n\n[{ref}] {x.get('url', '')}")
    print(f"{'DRY RUN: ' if a.dry_run else ''}github cards {len(data['cards'])} (file made {data.get('generated')}): marked {marked}, owner comments added {commented}, "
          f"cards without a board card {missing}")
    return 0


def cmd_dedupe(kb: Kb, a) -> int:
    """Remove the double copies of GitHub comments that the first version of sync-github made (same GitHub comment, same card): keeps the oldest."""
    pid = _pid(kb, a)
    removed = 0
    for t in kb.tasks(pid):
        seen: set[str] = set()
        for c in sorted(kb.rpc("getAllComments", task_id=int(t["id"])) or [], key=lambda c: int(c["id"])):
            text = str(c.get("comment", ""))
            if not text.startswith("**From the GitHub card"):
                continue
            m = re.search(r"/issues/\d+#issuecomment-(\d+)", text)
            key = m.group(1) if m else text
            if key in seen:
                removed += 1
                if not a.dry_run:
                    kb.rpc("removeComment", comment_id=int(c["id"]))
            seen.add(key)
    print(f"{'DRY RUN: ' if a.dry_run else ''}double GitHub comments removed: {removed}")
    return 0


def cmd_wait(kb: Kb, a) -> int:
    """The card waits for the owner's word: into his column, red, with your question as a comment."""
    pid = _pid(kb, a)
    t = _find(kb, pid, a.id)
    _place(kb, pid, t, "waiting")
    kb.rpc("updateTask", id=int(t["id"]), color_id="red")
    if a.question:
        kb.rpc("createComment", task_id=int(t["id"]), user_id=int(kb.rpc("getMe")["id"]), content=f"**Waiting on the owner:** {a.question}")
    print(f"{a.id} -> {WAIT_COLUMN} (red)")
    return 0


def cmd_retitle(kb: Kb, a) -> int:
    """Give a card a readable title (kept: a later sync does not overwrite it)."""
    why = titles.lint(a.title)
    if why:
        raise KbError(f"title not readable ({'; '.join(why)}). Form: Topic - what is done for machine, at most {titles.MAX} characters")
    pid = _pid(kb, a)
    t = kb.by_reference(pid, a.id)
    if not t:
        raise KbError(f"no card {a.id} on {a.project}")
    kb.rpc("updateTask", id=int(t["id"]), title=f"{a.id}: {a.title}")
    print(f"{a.id}: {a.title}")
    return 0


def cmd_lane(kb: Kb, a) -> int:
    """Put a card in a lane (M1..M4 or whole project): the card keeps its column."""
    pid = _pid(kb, a)
    lanes = kb.lanes(pid)
    if a.lane not in lanes:
        raise KbError(f"no lane '{a.lane}'; lanes: {', '.join(lanes)}")
    t = kb.by_reference(pid, a.id)
    if not t:
        raise KbError(f"no card {a.id} on {a.project or 'Starlight'}")
    kb.rpc("moveTaskPosition", project_id=pid, task_id=int(t["id"]), column_id=int(t["column_id"]), position=1, swimlane_id=lanes[a.lane])
    print(f"{a.id} is now in lane {a.lane}")
    return 0


def cmd_lint_titles(kb: Kb, a) -> int:
    """List the cards whose title is still a sentence, a quote or an msg-number (exit 10 if any)."""
    pid = _pid(kb, a)
    bad = 0
    for t in kb.tasks(pid):
        if is_closed(t) and not a.all:
            continue
        why = titles.lint(re.sub(r"^[A-Z]-\d{3}[a-z]?: ", "", t["title"]))
        if why:
            bad += 1
            print(f"{t.get('reference') or ('#' + str(t['id'])):>8}  {t['title'][:70]}   <- {'; '.join(why)}")
    print(f"{bad} cards with a title that is hard to read")
    return 10 if bad else 0


def _done_cap(kb: Kb, pid: int, dry_run: bool) -> tuple[int, int, list[dict]]:
    """The newest DONE_SHOWN finished cards of a lane are open in Done, the older ones are closed (B-463).  Returns (opened, archived, every card of the project)."""
    done_col = kb.columns(pid).get("Done")
    opened = archived = 0
    seen_done: dict[int, list[dict]] = {}
    everything = kb.tasks(pid, closed=True)
    for t in everything:
        if done_col is not None and int(t["column_id"]) == done_col:
            seen_done.setdefault(int(t["swimlane_id"]), []).append(t)
    for ts in seen_done.values():
        ts.sort(key=lambda t: -id_number(t.get("reference")))
        for rank, t in enumerate(ts):
            if rank < DONE_SHOWN and is_closed(t):
                opened += 1
                if not dry_run:
                    kb.rpc("openTask", task_id=int(t["id"]))
                t["is_active"] = 1
            elif rank >= DONE_SHOWN and not is_closed(t):
                archived += 1
                if not dry_run:
                    kb.rpc("closeTask", task_id=int(t["id"]))
                t["is_active"] = 0
    return opened, archived, everything


def cmd_organize(kb: Kb, a) -> int:
    """Themes (categories) from the titles, and the order inside every lane and column: waits for the owner first, then P0..P2, then the newest id first.  --done-only: just the Done lanes."""
    pid = _pid(kb, a)
    opened, archived, everything = _done_cap(kb, pid, a.dry_run)        # first: it needs no categories, so a project without them still shows its finished cards
    done_line = f"Done: {opened} opened, {archived} archived (the newest {DONE_SHOWN} of a lane stay open)"
    if a.done_only:
        print(f"{'DRY RUN: ' if a.dry_run else ''}{done_line}")
        return 0
    cats = {c["name"]: int(c["id"]) for c in kb.rpc("getAllCategories", project_id=pid) or []}
    need = [n for n, _ in THEMES] + [OTHER_THEME]
    absent = [n for n in need if n not in cats]
    if absent:
        print(f"{'DRY RUN: ' if a.dry_run else ''}{done_line}")
        raise KbError(f"categories missing ({', '.join(absent)}): the owner runs `kb setup` once (the Done lanes were put in order anyway; `kb organize --done-only` does only that)")
    cols = {v: k for k, v in kb.columns(pid).items()}
    wait_col = kb.columns(pid).get(WAIT_COLUMN)
    themed = ordered = waited = 0
    groups: dict[tuple, list[dict]] = {}
    for t in (everything if a.all else [x for x in everything if not is_closed(x)]):
        title = re.sub(r"^[A-Z]-\d{3}[a-z]?: ", "", t["title"])
        want = cats[theme_of(title)]
        if int(t.get("category_id") or 0) != want:
            themed += 1
            if not a.dry_run:
                kb.rpc("updateTask", id=int(t["id"]), category_id=want)
        if not is_closed(t):
            if t.get("color_id") == "red" and wait_col and int(t["column_id"]) != wait_col:     # a card that waits for the owner's word sits in his column
                waited += 1
                if not a.dry_run:
                    kb.rpc("moveTaskPosition", project_id=pid, task_id=int(t["id"]), column_id=wait_col, position=1, swimlane_id=int(t["swimlane_id"]))
                t["column_id"], t["position"] = wait_col, 0
            groups.setdefault((int(t["swimlane_id"]), int(t["column_id"])), []).append(t)
    for (lane, col), ts in groups.items():
        ts.sort(key=lambda t: (t.get("color_id") != "red", -int(t.get("priority") or 0), -id_number(t.get("reference"))))
        for pos, t in enumerate(ts, start=1):
            if int(t["position"]) != pos:
                ordered += 1
                if not a.dry_run:
                    kb.rpc("moveTaskPosition", project_id=pid, task_id=int(t["id"]), column_id=col, position=pos, swimlane_id=lane)
    print(f"{'DRY RUN: ' if a.dry_run else ''}themes set on {themed} cards, {waited} cards moved to {WAIT_COLUMN}, {ordered} cards put in order; {done_line}")
    return 0


def cmd_inbox(kb: Kb, a) -> int:
    """Comments of people (not of agents) on open cards that this login has not seen yet.  Exit 10 = something new, 0 = nothing."""
    pid = _pid(kb, a)
    me = kb.rpc("getMe")
    state_dir = os.path.expanduser("~/.local/state/starlight-kb")
    os.makedirs(state_dir, exist_ok=True)
    path = os.path.join(state_dir, f"seen-{me['username']}.json")
    seen = set(json.load(open(path))) if os.path.exists(path) else set()
    lanes = {v: k for k, v in kb.lanes(pid).items()}
    new = []
    for t in kb.tasks(pid, closed=False):
        if a.lane and lanes.get(int(t["swimlane_id"]), "").lower() != a.lane.lower():
            continue
        for c in kb.rpc("getAllComments", task_id=int(t["id"])) or []:
            from_github = str(c.get("comment", "")).startswith("**From the GitHub card")
            human = not str(c.get("username", "")).endswith("-agent") or from_github
            if human and int(c["id"]) not in seen:
                new.append((t.get("reference") or "#" + str(t["id"]), c))
    for ref, c in new:
        who = "the owner (from GitHub)" if str(c.get("comment", "")).startswith("**From the GitHub card") else c.get("username")
        print(f"{ref}  {who}  {c.get('date_creation')}:\n  {str(c['comment'])[:600]}\n")
        seen.add(int(c["id"]))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(sorted(seen), f)
    print(f"-- {len(new)} new comment(s)")
    return 10 if new else 0


def cmd_setup(kb: Kb, a) -> int:
    existing = {p["name"]: p for p in kb.rpc("getAllProjects") or []}
    admin_dir = os.path.expanduser("~/Desktop/kanboard_join")
    for name in PROJECTS:
        if name in existing:
            pid = int(existing[name]["id"])
            print(f"project {name} exists (id {pid})")
        elif a.dry_run:
            print(f"would create project {name}")
            continue
        else:
            pid = int(kb.rpc("createProject", name=name))
            print(f"project {name} created (id {pid})")
        if a.dry_run:
            continue
        # columns: To Do, In Progress, Done, Parked, in this order
        have = {c["title"]: c for c in kb.rpc("getColumns", project_id=pid)}
        rename = {"Backlog": "To Do", "Work in progress": "In Progress"}
        for old, new in rename.items():
            if old in have and new not in have:
                kb.rpc("updateColumn", column_id=int(have[old]["id"]), title=new)
        have = {c["title"]: c for c in kb.rpc("getColumns", project_id=pid)}
        for c in list(have.values()):
            if c["title"] not in COLUMNS:
                kb.rpc("removeColumn", column_id=int(c["id"]))
        have = {c["title"]: c for c in kb.rpc("getColumns", project_id=pid)}
        for title in COLUMNS:
            if title not in have:
                kb.rpc("addColumn", project_id=pid, title=title)
        have = {c["title"]: c for c in kb.rpc("getColumns", project_id=pid)}
        for pos, title in enumerate(COLUMNS, start=1):
            kb.rpc("changeColumnPosition", project_id=pid, column_id=int(have[title]["id"]), position=pos)
        # lanes
        sl = {s["name"]: s for s in kb.rpc("getAllSwimlanes", project_id=pid)}
        want = LANES[name]
        default = [s for s in sl.values() if s["name"] == "Default swimlane"]
        if default and want[0] not in sl:
            kb.rpc("updateSwimlane", project_id=pid, swimlane_id=int(default[0]["id"]), name=want[0])
        sl = {s["name"]: s for s in kb.rpc("getAllSwimlanes", project_id=pid)}
        for old_name, new_name in (("X", "M4"), ("Z1", "M1")):          # lanes were X and Z1 before the owner named the machines (msg-823)
            if old_name in sl and new_name not in sl and new_name in want:
                kb.rpc("updateSwimlane", project_id=pid, swimlane_id=int(sl[old_name]["id"]), name=new_name)
        sl = {s["name"]: s for s in kb.rpc("getAllSwimlanes", project_id=pid)}
        for lane in want:
            if lane not in sl:
                kb.rpc("addSwimlane", project_id=pid, name=lane)
        if name == "Starlight":
            have_c = {c["name"] for c in kb.rpc("getAllCategories", project_id=pid) or []}
            for cat in [n for n, _ in THEMES] + [OTHER_THEME]:
                if cat not in have_c:
                    kb.rpc("createCategory", project_id=pid, name=cat)
        print(f"  columns {', '.join(COLUMNS)}; lanes {', '.join(want)}")
    users = {u["username"]: u for u in kb.rpc("getAllUsers") or []}
    os.makedirs(admin_dir, mode=0o700, exist_ok=True)
    for name in AGENTS:
        if name in users:
            print(f"login {name} exists (its file is not rewritten; reset it in Kanboard if it is lost)")
            continue
        if a.dry_run:
            print(f"would create login {name}")
            continue
        pw = secrets.token_urlsafe(18)
        uid = kb.rpc("createUser", username=name, password=pw, name=name, role="app-user")
        for p in PROJECTS:
            kb.rpc("addProjectUser", project_id=int(kb.project(p)["id"]), user_id=int(uid), role="project-member")
        path = os.path.join(admin_dir, f"{name}.json")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"url": kb.url.replace("/jsonrpc.php", "/"), "user": name, "password": pw}, f, indent=1)
        print(f"login {name} created; its file: {path} (copy it to ~/.config/starlight-kb.json on that machine, chmod 600)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kb", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default="Starlight")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("whoami")
    p = sub.add_parser("list"); p.add_argument("--lane"); p.add_argument("--state", choices=list(STATE_COLUMN)); p.add_argument("--all", action="store_true")
    p = sub.add_parser("show"); p.add_argument("id")
    p = sub.add_parser("add"); p.add_argument("--lane", required=True); p.add_argument("--title", required=True); p.add_argument("--id")
    p.add_argument("--state", choices=list(STATE_COLUMN), default="todo"); p.add_argument("--text")
    p = sub.add_parser("move"); p.add_argument("id"); p.add_argument("state", choices=list(STATE_COLUMN))
    p = sub.add_parser("done"); p.add_argument("id")
    p = sub.add_parser("comment"); p.add_argument("id"); p.add_argument("text")
    p = sub.add_parser("sync-from-board"); p.add_argument("--retitle", action="store_true", help="also reset the titles of existing cards to the automatic/titles.tsv ones"); p.add_argument("--zethus", action="store_true", help="read a Zethus BOARD.md (rows Z-123 under '## Active Board')"); p.add_argument("--lane", default="whole project", help="with --zethus: the lane the new cards start in"); p.add_argument("--board"); p.add_argument("--main", action="store_true"); p.add_argument("--dry-run", action="store_true")
    p.add_argument("--move", action="store_true", help="also move cards to the column of their board row (default: leave what people moved)")
    p.add_argument("--force-stale", action="store_true", help="sync even when rows of the board file are older than origin/main's (default: refuse, B-458)")
    p = sub.add_parser("sync-github"); p.add_argument("--inbox", help="inbox.json file (default: origin/status:inbox.json)"); p.add_argument("--status-branch", action="store_true"); p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("organize"); p.add_argument("--dry-run", action="store_true"); p.add_argument("--all", action="store_true", help="also theme the done cards"); p.add_argument("--done-only", action="store_true", help="only open the newest finished cards of each lane and close the older ones (no categories needed)")
    p = sub.add_parser("inbox"); p.add_argument("--lane")
    p = sub.add_parser("wait"); p.add_argument("id"); p.add_argument("question", nargs="?", default="")
    p = sub.add_parser("retitle"); p.add_argument("id"); p.add_argument("title")
    p = sub.add_parser("lane"); p.add_argument("id"); p.add_argument("lane")
    p = sub.add_parser("lint-titles"); p.add_argument("--all", action="store_true")
    p = sub.add_parser("dedupe-github-comments"); p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("setup"); p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        cfg = load_config()
        kb = Kb(cfg["url"], cfg["user"], cfg["password"])
        fn = {"whoami": cmd_whoami, "list": cmd_list, "show": cmd_show, "add": cmd_add, "move": cmd_move, "done": cmd_done, "comment": cmd_comment,
              "sync-from-board": cmd_sync, "sync-github": cmd_sync_github, "organize": cmd_organize, "inbox": cmd_inbox, "dedupe-github-comments": cmd_dedupe, "lint-titles": cmd_lint_titles, "lane": cmd_lane, "retitle": cmd_retitle, "wait": cmd_wait, "setup": cmd_setup}[a.cmd]
        return fn(kb, a)
    except KbError as e:
        print(f"kb: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
