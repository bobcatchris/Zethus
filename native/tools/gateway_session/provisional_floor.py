"""CPU-only: a session copy of the gateway's route table with the FLOOR lowered to one family's own state (Z-253).

The gateway routes a family to the core only when two states agree: the route table's entry for it, and the state the connected core advertises for it in the handshake
(`model.<family>`, the state of the family's claim file under native/qualification, or build_verified when it has none), and both must reach the table's
`minimum_qualification`. A family that has no qualification claim and whose entry reads build_verified ("below the minimum until its own e2e receipt") therefore cannot run its
first native gateway job on the committed table, and cannot run it on a copy that only PROMOTES the entry either: the entry would read e2e_verified and the core would still
say build_verified, which routes legacy with "the connected core reports build_verified, below the required e2e_verified" (route_for, measured CPU-only before the first
window). The provisional_routes.py copy that Z-251 uses is that promotion, and it is right for a family whose claim already reads e2e_verified or better; it is wrong here.

This tool writes the other copy, the one h3_gateway_check.py has always used for its rehearsals: the table is the repository's with ONE key changed, `minimum_qualification`
lowered to the state the family's entry already reads, and one line added to the table's comment saying so. Every entry, the family's included, is untouched, so the entry
does not claim a state the family has not earned; the core is handed no claim directory, so its receipts stamp what is true (build_verified); the gate's rule that a stamp above
build_verified needs a committed claim has nothing to refuse. Nothing is promoted: the floor is lowered for one session, through ZETHUS_NATIVE_ROUTES, and the session's record
names the file that did it (RouteDecision.manifest_path, health's native_routes.manifest).

    python provisional_floor.py --family F [--cell C] --table backend/app/engine/ipc/native_routes.json --out <session>/native_routes.provisional.json
    python provisional_floor.py --check --repo-table T --prov-table P --family F [--cell C]
    python provisional_floor.py --self-test

--check exits 0 only when the copy is exactly the repository's table with the floor lowered to the family's own state and one comment line added.

A family can have one entry per capability cell (h3_fasth3_omni_w4a8 has windows+gfx1100 at build_verified, and linux+gfx1201 and linux+sm120+single at e2e_verified). The floor is lowered to
THE ENTRY OF THE CELL THE SESSION RUNS ON, so that entry is chosen by family AND cell. --cell names it (the router's own labels, e.g. windows+gfx1100). Without --cell: a family with one
entry needs none (as before); a family with several uses the entry whose cell is this host's platform (windows or linux) when exactly one is, and otherwise the tool refuses and lists the
cells. The rules of floor_diff are the ones Z-253 wrote; only the choice of the entry changed."""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

LADDER = ("build_verified", "operator_verified", "graph_verified", "e2e_verified", "memory_verified", "performance_qualified", "production_enabled")
NOTE = "SESSION COPY (provisional_floor.py): minimum_qualification lowered from {old} to {new}, the state {family}'s entry already reads, for one session's first native gateway job; every entry is the repository's, unchanged"


def rank(state) -> int:
    return LADDER.index(state) if state in LADDER else -1


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def family_rows(table: dict, family: str) -> list[dict]:
    return [r for r in (table.get("routes") or []) if isinstance(r, dict) and r.get("family") == family]


def family_entry(table: dict, family: str, cell: str | None = None) -> dict | None:
    """The family's one entry, or None. With no ``cell``: the entry when the table names the family once (Z-253's rule, unchanged). With a ``cell``: the one entry that serves that
    cell, by the router's own rule (routing.route_for: an entry with no capability_cell serves every cell, one with a label serves that label); two that serve it are as ambiguous as none."""
    rows = family_rows(table, family)
    if cell is not None:
        rows = [r for r in rows if not r.get("capability_cell") or r.get("capability_cell") == cell]
    return rows[0] if len(rows) == 1 else None


def host_platform() -> str:
    """The platform half of the router's capability cell (routing.capability_cell): windows, linux, or what sys.platform says."""
    return "windows" if sys.platform == "win32" else ("linux" if sys.platform.startswith("linux") else sys.platform)


def cells_of(table: dict, family: str) -> list[str]:
    return [str(r.get("capability_cell") or "(any cell)") for r in family_rows(table, family)]


def resolve_cell(table: dict, family: str, cell: str | None = None, platform: str | None = None) -> str | None:
    """The cell whose entry the floor is lowered to: ``cell`` when named (it must pick exactly one entry), None when the family has a single entry (nothing to choose, Z-253's behaviour),
    else the one entry whose cell begins with this host's platform. Raises ValueError, naming the family's cells, when the choice is not unique."""
    rows = family_rows(table, family)
    if cell is not None:
        if family_entry(table, family, cell) is None:
            raise ValueError(f"the table has no single entry for {family!r} on cell {cell!r} (its cells: {cells_of(table, family) or 'none'})")
        return cell
    if len(rows) <= 1:
        return None
    host = platform or host_platform()
    mine = [str(r.get("capability_cell")) for r in rows if str(r.get("capability_cell") or "").startswith(host + "+")]
    if len(mine) == 1:
        return mine[0]
    raise ValueError(f"{family!r} has entries for {cells_of(table, family)}; {len(mine)} of them are on this host's platform ({host}): --cell says which one the session runs on")


def newly_admitted(repo: dict, prov: dict) -> list[tuple[str, str, str]]:
    """Information, not a rule: the entries (family, cell, state) the lowered floor newly lets the router consider - at or above the copy's floor and below the repository's."""
    old, new = repo.get("minimum_qualification"), prov.get("minimum_qualification")
    if rank(old) < 0 or rank(new) < 0:
        return []
    return [(str(r.get("family")), str(r.get("capability_cell") or "(any cell)"), str(r.get("qualification")))
            for r in (prov.get("routes") or []) if isinstance(r, dict) and rank(new) <= rank(r.get("qualification")) < rank(old)]


def note_for(old: str, new: str, family: str) -> str:
    return NOTE.format(old=old, new=new, family=family)


def floor_copy(repo: dict, family: str, cell: str | None = None) -> dict:
    """The repository's table with the floor lowered to the family's own state. Raises ValueError when there is nothing to lower: no unique entry, an entry that already
    meets the floor, or a table with no floor or comment to say so in. ``cell`` picks the entry of a family that has one per cell (see family_entry)."""
    entry = family_entry(repo, family, cell)
    if entry is None:
        raise ValueError(f"the table has no single entry for {family!r}" + ("" if cell is None else f" on cell {cell!r}"))
    floor, state = repo.get("minimum_qualification"), entry.get("qualification")
    if rank(floor) < 0 or rank(state) < 0:
        raise ValueError(f"the table's floor {floor!r} or the entry's state {state!r} is not on the ladder")
    if rank(state) >= rank(floor):
        raise ValueError(f"{family}'s entry already reads {state!r}, at or above the floor {floor!r}: there is nothing to lower (use the repository's own table)")
    if not isinstance(repo.get("comment"), list):
        raise ValueError("the table's comment is not a list of lines: the copy cannot say what it changed")
    out = copy.deepcopy(repo)
    out["minimum_qualification"] = state
    out["comment"] = list(repo["comment"]) + [note_for(floor, state, family)]
    return out


def floor_diff(repo: dict, prov: dict, family: str, cell: str | None = None) -> tuple[bool, str]:
    """The copy is the repository's table with the floor lowered to the family's own state, one comment line added, and nothing else changed.
    ``cell`` picks the entry of a family that has one per cell: its state is the one the copy's floor must read."""
    entry = family_entry(repo, family, cell)
    if entry is None:
        return False, f"the repository's table has no single entry for {family!r}" + ("" if cell is None else f" on cell {cell!r}")
    state, old, new = entry.get("qualification"), repo.get("minimum_qualification"), prov.get("minimum_qualification")
    skip = ("minimum_qualification", "comment", "routes")
    if {k: v for k, v in repo.items() if k not in skip} != {k: v for k, v in prov.items() if k not in skip}:
        return False, "the tables differ outside their entries, floor and comment (the version, the diagnostic routes or another key)"
    if repo.get("routes") != prov.get("routes"):
        return False, "an entry differs: a floor copy leaves every entry, the family's included, as the repository has it"
    if rank(new) < 0 or rank(old) < 0:
        return False, f"the floor reads {old!r} in the repository and {new!r} in the copy: not both on the ladder"
    if new != state:
        return False, f"the copy's floor reads {new!r}, not {state!r}, the state {family}'s entry reads (a floor lower than the entry's own would admit more than this family)"
    if not rank(new) < rank(old):
        return False, f"the floor was not lowered ({old!r} -> {new!r}): nothing was provisional"
    a, b = repo.get("comment"), prov.get("comment")
    if not (isinstance(a, list) and isinstance(b, list)) or b[:len(a)] != a or len(b) != len(a) + 1 or b[-1] != note_for(old, new, family):
        return False, "the copy's comment is not the repository's lines followed by the one line that says the floor was lowered"
    return True, f"{family}: minimum_qualification {old} -> {new}; the entry ({state}) and every other entry identical, one comment line added"


def write_copy(table_path: Path, out_path: Path, family: str, cell: str | None = None) -> str:
    repo = load_json(table_path)
    cell = resolve_cell(repo, family, cell)
    prov = floor_copy(repo, family, cell)
    ok, why = floor_diff(repo, prov, family, cell)
    if not ok:
        raise ValueError(f"the copy this tool made does not pass its own check: {why}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    admitted = newly_admitted(repo, prov)
    return (why if cell is None else f"{why} (cell {cell})") + f"; the lowered floor newly admits {len(admitted)} entr{'y' if len(admitted) == 1 else 'ies'}: {admitted}"


def made(table: dict, family: str, cell: str | None = None) -> dict | None:
    """The copy `floor_copy` makes for `family`, or None when it refuses: a vector that wants a copy and gets none is a failed row, not a self-test that dies."""
    try:
        return floor_copy(table, family, cell)
    except ValueError:
        return None


def self_test() -> int:
    repo = {"version": 1, "comment": ["policy", "line two"], "minimum_qualification": "e2e_verified",
            "diagnostic_routes": [{"route_id": "mock", "family": "*", "qualification": "build_verified"}],
            "routes": [{"family": "a", "capability_cell": "windows+gfx1100", "mode": "hybrid", "qualification": "e2e_verified", "reason": "a's proof"},
                       {"family": "f", "capability_cell": "windows+gfx1100", "mode": "hybrid", "hybrid_components": ["text_encoder"], "qualification": "build_verified",
                        "reason": "f's pre-registration"}]}
    good = made(repo, "f")
    if good is None:
        print("  [FAIL] the tool makes the copy for the family whose entry is below the floor")
        print("self-test: 1 did not behave")
        return 1
    failures = 0

    def expect(name: str, table: dict | None, want: bool, family: str = "f", base: dict | None = None, cell: str | None = None) -> None:
        nonlocal failures
        ok, why = (False, "no copy was made") if table is None else floor_diff(repo if base is None else base, table, family, cell)
        if ok != want:
            failures += 1
        print(f"  [{'PASS' if ok == want else 'FAIL'}] {name}: {'accepted' if ok else 'rejected'}  -- {why[:150]}")

    expect("the copy this tool writes is accepted", good, True)
    expect("an untouched copy (nothing lowered) is rejected", copy.deepcopy(repo), False)
    # an entry that reads above the bottom rung, so that a floor can be lowered BELOW it (the real entry reads build_verified, the bottom rung, where no lower floor exists)
    upper = copy.deepcopy(repo)
    upper["routes"][1]["qualification"] = "graph_verified"
    upper_good = made(upper, "f")
    expect("an entry above the bottom rung: its floor copy is accepted", upper_good, True, base=upper)
    too_low = copy.deepcopy(upper_good if upper_good is not None else good)
    too_low["minimum_qualification"] = "build_verified"
    too_low["comment"][-1] = note_for("e2e_verified", "build_verified", "f")
    expect("the floor lowered below the family's own state (it would admit more than this family)", too_low, False, base=upper)
    for name, edit in (
        ("the family's entry promoted as well", lambda t: t["routes"][1].__setitem__("qualification", "e2e_verified")),
        ("another entry changed", lambda t: t["routes"][0].__setitem__("reason", "other")),
        ("an entry dropped", lambda t: t["routes"].pop(0)),
        ("the entries reordered", lambda t: t["routes"].reverse()),
        ("the version changed", lambda t: t.__setitem__("version", 2)),
        ("the diagnostic routes changed", lambda t: t["diagnostic_routes"].clear()),
        ("a key added", lambda t: t.__setitem__("extra", 1)),
        ("the comment left as it was", lambda t: t.__setitem__("comment", list(repo["comment"]))),
        ("a second comment line", lambda t: t["comment"].append("another")),
        ("the original comment lines changed", lambda t: t["comment"].__setitem__(0, "other policy")),
        ("a comment line that does not say what happened", lambda t: t["comment"].__setitem__(-1, "nothing to see")),
        ("the floor raised", lambda t: t.__setitem__("minimum_qualification", "memory_verified")),
        ("the floor off the ladder", lambda t: t.__setitem__("minimum_qualification", "whatever")),
    ):
        broken = copy.deepcopy(good)
        edit(broken)
        expect(f"the copy with {name}", broken, False)
    expect("a family the table does not carry", good, False, family="missing")
    # the vectors only one rule can refuse: each is the copy a careless tool would write, with everything else exactly right
    twice = copy.deepcopy(good)
    twice["comment"].append(twice["comment"][-1])
    expect("the note written twice (only the line count refuses it)", twice, False)
    at_floor = copy.deepcopy(repo)
    at_floor["comment"] = list(repo["comment"]) + [note_for("e2e_verified", "e2e_verified", "a")]
    expect("a family already at the floor, copied with the note and nothing lowered", at_floor, False, family="a")
    raised = copy.deepcopy(repo)
    raised["minimum_qualification"] = "graph_verified"
    raised_copy = copy.deepcopy(raised)
    raised_copy["minimum_qualification"] = "e2e_verified"
    raised_copy["comment"] = list(raised["comment"]) + [note_for("graph_verified", "e2e_verified", "a")]
    expect("a floor RAISED to the family's own state is not a lowering", raised_copy, False, family="a", base=raised)
    offladder = copy.deepcopy(repo)
    offladder["routes"][1]["qualification"] = "whatever"
    offladder_copy = copy.deepcopy(offladder)
    offladder_copy["minimum_qualification"] = "whatever"
    offladder_copy["comment"] = list(offladder["comment"]) + [note_for("e2e_verified", "whatever", "f")]
    expect("a floor lowered to a state that is not on the ladder", offladder_copy, False, base=offladder)
    twin = copy.deepcopy(repo)
    twin["routes"].append(copy.deepcopy(twin["routes"][1]))
    expect("a repository table that names the family twice", copy.deepcopy(twin), False, base=twin)
    twin_floor = None
    try:
        twin_floor = floor_copy(twin, "f")
    except ValueError:
        pass
    failures += 0 if twin_floor is None else 1
    print(f"  [{'PASS' if twin_floor is None else 'FAIL'}] floor_copy refuses a table that names the family twice")
    off_floor = copy.deepcopy(repo)
    off_floor["minimum_qualification"] = "whatever"
    for name, table, family in (("a family that already meets the floor", repo, "a"), ("a family with no entry", repo, "missing"),
                                ("a family whose entry reads a state that is not on the ladder", offladder, "f"), ("a table whose floor is not on the ladder", off_floor, "f")):
        try:
            floor_copy(table, family)
            refused = False
        except ValueError:
            refused = True
        failures += 0 if refused else 1
        print(f"  [{'PASS' if refused else 'FAIL'}] floor_copy refuses {name}")
    no_comment = copy.deepcopy(repo)
    no_comment["comment"] = "a string, not lines"
    try:
        floor_copy(no_comment, "f")
        refused = False
    except ValueError:
        refused = True
    failures += 0 if refused else 1
    print(f"  [{'PASS' if refused else 'FAIL'}] floor_copy refuses a table whose comment is not a list of lines")
    # a family with one entry PER CELL (the shape of h3_fasth3_omni_w4a8: the Windows cell below the floor, the Linux cells at it): the entry is chosen by family AND cell
    WIN, LIN = "windows+gfx1100", "linux+gfx1201"
    multi = copy.deepcopy(repo)
    multi["routes"] += [
        {"family": "m", "capability_cell": WIN, "mode": "hybrid", "hybrid_components": ["text_encoder"], "qualification": "build_verified", "reason": "m on windows"},
        {"family": "m", "capability_cell": LIN, "mode": "hybrid", "hybrid_components": ["text_encoder"], "qualification": "e2e_verified", "reason": "m on linux"},
        {"family": "w", "capability_cell": WIN, "mode": "hybrid", "qualification": "build_verified", "reason": "w on windows"},
        {"family": "w", "capability_cell": LIN, "mode": "hybrid", "qualification": "build_verified", "reason": "w on linux"},
        {"family": "x", "capability_cell": WIN, "mode": "hybrid", "qualification": "build_verified", "reason": "x on one windows cell"},
        {"family": "x", "capability_cell": "windows+gfx1201", "mode": "hybrid", "qualification": "build_verified", "reason": "x on another windows cell"}]
    row = {(r["family"], r.get("capability_cell")): i for i, r in enumerate(multi["routes"])}

    def refuses(name: str, call) -> None:
        nonlocal failures
        try:
            call()
            refused = False
        except ValueError:
            refused = True
        failures += 0 if refused else 1
        print(f"  [{'PASS' if refused else 'FAIL'}] {name}")

    m_win = made(multi, "m", WIN)
    expect("a family with an entry per cell: the copy for the Windows cell is accepted", m_win, True, family="m", base=multi, cell=WIN)
    expect("the same copy checked with no cell (the family has two entries: no single one)", m_win, False, family="m", base=multi)
    expect("the wrong cell: the Windows copy checked as the Linux cell (that entry reads e2e_verified, the floor reads build_verified)", m_win, False, family="m", base=multi, cell=LIN)
    expect("a cell the family does not have", m_win, False, family="m", base=multi, cell="windows+gfx9999")
    refuses("floor_copy refuses the wrong cell: that entry is already at the floor, nothing to lower", lambda: floor_copy(multi, "m", LIN))
    refuses("floor_copy refuses a cell the table does not name for the family", lambda: floor_copy(multi, "m", "windows+gfx9999"))
    refuses("floor_copy refuses a family with two entries when no cell is named (as before)", lambda: floor_copy(multi, "m"))
    for name, want, call in (
        ("resolve_cell: no cell, one entry: nothing to choose", None, lambda: resolve_cell(multi, "f")),
        ("resolve_cell: no cell, this host is windows: the Windows entry", WIN, lambda: resolve_cell(multi, "m", platform="windows")),
        ("resolve_cell: no cell, this host is linux: the Linux entry", LIN, lambda: resolve_cell(multi, "m", platform="linux")),
        ("resolve_cell: a named cell is taken as named", LIN, lambda: resolve_cell(multi, "m", cell=LIN)),
    ):
        got = call()
        failures += 0 if got == want else 1
        print(f"  [{'PASS' if got == want else 'FAIL'}] {name}: {got!r}")
    refuses("resolve_cell refuses a host that is neither windows nor linux when the family has several cells", lambda: resolve_cell(multi, "m", platform="darwin"))
    refuses("resolve_cell refuses a family with two entries on this host's platform and no --cell", lambda: resolve_cell(multi, "x", platform="windows"))
    refuses("resolve_cell refuses a named cell the family does not have", lambda: resolve_cell(multi, "m", cell="nowhere"))
    # a second changed leaf: the copy for the Windows cell with exactly one more thing different from the repository's table
    if m_win is not None:
        for name, edit in (
            ("the Windows entry's own reason changed", lambda t: t["routes"][row[("m", WIN)]].__setitem__("reason", "other")),
            ("the Windows entry's split changed", lambda t: t["routes"][row[("m", WIN)]].__setitem__("hybrid_components", ["text_encoder", "video_vae"])),
            ("the SAME family's other cell changed", lambda t: t["routes"][row[("m", LIN)]].__setitem__("reason", "other")),
            ("the same family's other cell promoted or demoted", lambda t: t["routes"][row[("m", LIN)]].__setitem__("qualification", "build_verified")),
            ("another family's entry changed", lambda t: t["routes"][row[("w", WIN)]].__setitem__("reason", "other")),
            ("a key added to the entry", lambda t: t["routes"][row[("m", WIN)]].__setitem__("extra", 1)),
            ("a key added to the table", lambda t: t.__setitem__("extra", 1)),
        ):
            broken = copy.deepcopy(m_win)
            edit(broken)
            expect(f"a second changed leaf, {name}", broken, False, family="m", base=multi, cell=WIN)
        # a promoted entry
        promoted = copy.deepcopy(m_win)
        promoted["routes"][row[("m", WIN)]]["qualification"] = "e2e_verified"
        expect("a promoted entry: the Windows entry raised to e2e_verified inside the floor copy", promoted, False, family="m", base=multi, cell=WIN)
        promoted_only = copy.deepcopy(multi)
        promoted_only["routes"][row[("m", WIN)]]["qualification"] = "e2e_verified"
        promoted_only["comment"] = list(multi["comment"]) + [note_for("e2e_verified", "e2e_verified", "m")]
        expect("a promoted entry and the floor left where it was (the copy that routes legacy against a build_verified core)", promoted_only, False, family="m", base=multi, cell=WIN)
        promoted_other = copy.deepcopy(m_win)
        promoted_other["routes"][row[("w", LIN)]]["qualification"] = "e2e_verified"
        expect("a promoted entry of another family", promoted_other, False, family="m", base=multi, cell=WIN)
    # an entry that is not at the floor: a floor that does not read the entry's own state, or an entry that is at or above the floor already
    upper_multi = copy.deepcopy(multi)
    upper_multi["routes"][row[("m", WIN)]]["qualification"] = "graph_verified"
    m_upper = made(upper_multi, "m", WIN)
    expect("an entry above the bottom rung: its floor copy is accepted", m_upper, True, family="m", base=upper_multi, cell=WIN)
    if m_upper is not None:
        under = copy.deepcopy(m_upper)
        under["minimum_qualification"] = "build_verified"
        under["comment"][-1] = note_for("e2e_verified", "build_verified", "m")
        expect("a floor lowered below the entry's own state (graph_verified): it would admit more than this entry", under, False, family="m", base=upper_multi, cell=WIN)
    other_cells_state = copy.deepcopy(multi)
    other_cells_state["comment"] = list(multi["comment"]) + [note_for("e2e_verified", "e2e_verified", "m")]
    expect("a floor left at the state of the family's OTHER cell (e2e_verified): nothing was lowered", other_cells_state, False, family="m", base=multi, cell=WIN)
    if m_win is not None:
        wrong_floor = copy.deepcopy(m_win)
        wrong_floor["minimum_qualification"] = "graph_verified"
        wrong_floor["comment"][-1] = note_for("e2e_verified", "graph_verified", "m")
        expect("a floor lowered to a state the entry does not read (graph_verified, the entry reads build_verified)", wrong_floor, False, family="m", base=multi, cell=WIN)
    refuses("floor_copy refuses an entry that is at the floor (the Linux cell of m)", lambda: floor_copy(multi, "m", LIN))
    admitted = newly_admitted(multi, m_win) if m_win is not None else []
    ok_admitted = ("m", WIN, "build_verified") in admitted and ("m", LIN, "e2e_verified") not in admitted and ("a", WIN, "e2e_verified") not in admitted
    failures += 0 if ok_admitted else 1
    print(f"  [{'PASS' if ok_admitted else 'FAIL'}] newly_admitted names the lowered entry, the other build_verified entries, and none that were at the floor already: {admitted}")
    single = newly_admitted(repo, good)
    failures += 0 if single == [("f", WIN, "build_verified")] else 1
    print(f"  [{'PASS' if single == [('f', WIN, 'build_verified')] else 'FAIL'}] newly_admitted on the single-entry table is that entry alone: {single}")
    # the command line, as the session runs it: write the copy, check it, refuse what cannot be lowered, refuse a copy that was edited
    scratch = Path(__file__).resolve().parents[3] / "Temp"                    # scratch never goes to the system drive (AGENTS.md rule 2)
    scratch.mkdir(exist_ok=True)

    def verdict(name: str, good_: bool, detail: str = "") -> None:
        nonlocal failures
        failures += 0 if good_ else 1
        print(f"  [{'PASS' if good_ else 'FAIL'}] {name}" + ("" if good_ or not detail else f"  -- {detail}"))

    with tempfile.TemporaryDirectory(dir=str(scratch)) as tmp:
        folder = Path(tmp)
        table_path, out_path, me = folder / "t.json", folder / "sub" / "o.json", str(Path(__file__).resolve())
        table_path.write_text(json.dumps(repo), encoding="utf-8")

        def cli(*a: str) -> subprocess.CompletedProcess:
            return subprocess.run([sys.executable, me, *a], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)

        proc = cli("--family", "f", "--table", str(table_path), "--out", str(out_path))
        text = out_path.read_text(encoding="utf-8") if out_path.is_file() else ""
        verdict("the command line writes the copy (creating the folder), exits 0 and says what it changed",
                proc.returncode == 0 and text.endswith("\n") and json.loads(text or "null") == good and "minimum_qualification" in proc.stdout and str(out_path) in proc.stdout, f"exit {proc.returncode}: {proc.stderr[-200:]!r}")
        proc = cli("--check", "--repo-table", str(table_path), "--prov-table", str(out_path), "--family", "f")
        verdict("--check passes the copy it wrote", proc.returncode == 0 and "[PASS]" in proc.stdout, f"exit {proc.returncode}: {proc.stdout[-200:]!r}")
        edited = json.loads(text or "null")
        edited["routes"][0]["reason"] = "other"
        edited_path = folder / "edited.json"
        edited_path.write_text(json.dumps(edited), encoding="utf-8")
        proc = cli("--check", "--repo-table", str(table_path), "--prov-table", str(edited_path), "--family", "f")
        verdict("--check fails a copy that was edited: exit 1 and a [FAIL] line", proc.returncode == 1 and "[FAIL]" in proc.stdout, f"exit {proc.returncode}: {proc.stdout[-200:]!r}")
        proc = cli("--family", "a", "--table", str(table_path), "--out", str(folder / "never.json"))
        verdict("the command line refuses a family that meets the floor: exit 1, the reason on stderr, no file", proc.returncode == 1 and "nothing to lower" in proc.stderr and not (folder / "never.json").exists(),
                f"exit {proc.returncode}: {proc.stderr[-200:]!r}")
        proc = cli("--family", "f")
        verdict("the command line asks for what it needs: --table and --out", proc.returncode == 2 and "--table" in proc.stderr, f"exit {proc.returncode}")
        proc = cli("--check", "--family", "f")
        verdict("--check asks for both tables", proc.returncode == 2 and "--repo-table" in proc.stderr, f"exit {proc.returncode}")
        # --cell, on a table with an entry per cell
        multi_path, cell_out = folder / "multi.json", folder / "cell" / "o.json"
        multi_path.write_text(json.dumps(multi), encoding="utf-8")
        proc = cli("--family", "m", "--cell", WIN, "--table", str(multi_path), "--out", str(cell_out))
        text = cell_out.read_text(encoding="utf-8") if cell_out.is_file() else ""
        verdict("--cell writes the copy for that cell's entry, exits 0 and names the cell and what the lowered floor admits",
                proc.returncode == 0 and json.loads(text or "null") == m_win and f"cell {WIN}" in proc.stdout and "newly admits" in proc.stdout, f"exit {proc.returncode}: {proc.stderr[-200:]!r} {proc.stdout[-200:]!r}")
        proc = cli("--check", "--repo-table", str(multi_path), "--prov-table", str(cell_out), "--family", "m", "--cell", WIN)
        verdict("--check --cell passes the copy it wrote", proc.returncode == 0 and "[PASS]" in proc.stdout and f"cell {WIN}" in proc.stdout, f"exit {proc.returncode}: {proc.stdout[-200:]!r}")
        proc = cli("--check", "--repo-table", str(multi_path), "--prov-table", str(cell_out), "--family", "m", "--cell", LIN)
        verdict("--check --cell fails the Windows copy as the Linux cell: exit 1 and a [FAIL] line", proc.returncode == 1 and "[FAIL]" in proc.stdout, f"exit {proc.returncode}: {proc.stdout[-200:]!r}")
        proc = cli("--check", "--repo-table", str(multi_path), "--prov-table", str(cell_out), "--family", "m")
        verdict("--check with no --cell takes this host's entry: the Windows copy passes on windows and fails elsewhere",
                (proc.returncode == 0) == (host_platform() == "windows") and ("[PASS]" in proc.stdout or "[FAIL]" in proc.stdout), f"host {host_platform()}: exit {proc.returncode}: {proc.stdout[-200:]!r}")
        never = folder / "never_cell.json"
        proc = cli("--family", "m", "--cell", LIN, "--table", str(multi_path), "--out", str(never))
        verdict("--cell on an entry that is at the floor: exit 1, 'nothing to lower', no file", proc.returncode == 1 and "nothing to lower" in proc.stderr and not never.exists(), f"exit {proc.returncode}: {proc.stderr[-200:]!r}")
        proc = cli("--family", "m", "--cell", "nowhere", "--table", str(multi_path), "--out", str(never))
        verdict("--cell on a cell the family does not have: exit 1, the family's cells named, no file",
                proc.returncode == 1 and "no single entry" in proc.stderr and WIN in proc.stderr and not never.exists(), f"exit {proc.returncode}: {proc.stderr[-200:]!r}")
        proc = cli("--family", "x", "--table", str(multi_path), "--out", str(never))
        verdict("no --cell on a family with two entries on this host's platform (or none): exit 1, --cell asked for, no file",
                proc.returncode == 1 and "--cell" in proc.stderr and not never.exists(), f"exit {proc.returncode}: {proc.stderr[-200:]!r}")
        host_out = folder / "host" / "o.json"
        proc = cli("--family", "w", "--table", str(multi_path), "--out", str(host_out))
        host_cell = {"windows": WIN, "linux": LIN}.get(host_platform())
        want_host = made(multi, "w", host_cell) if host_cell else None
        got_host = json.loads(host_out.read_text(encoding="utf-8")) if host_out.is_file() else None
        verdict("no --cell: this host's entry is taken (windows, linux), and any other host is asked for --cell",
                (proc.returncode == 0 and got_host == want_host and want_host is not None) if host_cell else (proc.returncode == 1 and "--cell" in proc.stderr),
                f"host {host_platform()}: exit {proc.returncode}: {proc.stderr[-200:]!r}")
    print(f"self-test: {'all behave' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--family")
    ap.add_argument("--cell", help="the capability cell whose entry the floor is lowered to (the router's label, e.g. windows+gfx1100); default: the family's only entry, else the one on this host's platform")
    ap.add_argument("--table", type=Path, help="the repository's route table to copy")
    ap.add_argument("--out", type=Path, help="where the session copy goes")
    ap.add_argument("--check", action="store_true", help="compare --prov-table with --repo-table for --family and exit 0 only when it is the floor copy")
    ap.add_argument("--repo-table", type=Path)
    ap.add_argument("--prov-table", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.check:
        if not (args.repo_table and args.prov_table and args.family):
            ap.error("--check needs --repo-table, --prov-table and --family")
        repo_table = load_json(args.repo_table)
        try:
            cell = resolve_cell(repo_table, args.family, args.cell)
        except ValueError as exc:
            print(f"  [FAIL] the provisional copy is the repository's table with the floor lowered to {args.family}'s own state and nothing else  -- {exc}")
            return 1
        ok, why = floor_diff(repo_table, load_json(args.prov_table), args.family, cell)
        print(f"  [{'PASS' if ok else 'FAIL'}] the provisional copy is the repository's table with the floor lowered to {args.family}'s own state and nothing else  -- {why}"
              + ("" if cell is None else f" (cell {cell})"))
        return 0 if ok else 1
    if not (args.family and args.table and args.out):
        ap.error("--family, --table and --out are needed (or --check, or --self-test)")
    try:
        why = write_copy(args.table, args.out, args.family, args.cell)
    except ValueError as exc:
        print(f"provisional_floor: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {args.out}: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
