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

    python provisional_floor.py --family F --table backend/app/engine/ipc/native_routes.json --out <session>/native_routes.provisional.json
    python provisional_floor.py --check --repo-table T --prov-table P --family F
    python provisional_floor.py --self-test

--check exits 0 only when the copy is exactly the repository's table with the floor lowered to the family's own state and one comment line added."""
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


def family_entry(table: dict, family: str) -> dict | None:
    rows = [r for r in (table.get("routes") or []) if isinstance(r, dict) and r.get("family") == family]
    return rows[0] if len(rows) == 1 else None


def note_for(old: str, new: str, family: str) -> str:
    return NOTE.format(old=old, new=new, family=family)


def floor_copy(repo: dict, family: str) -> dict:
    """The repository's table with the floor lowered to the family's own state. Raises ValueError when there is nothing to lower: no unique entry, an entry that already
    meets the floor, or a table with no floor or comment to say so in."""
    entry = family_entry(repo, family)
    if entry is None:
        raise ValueError(f"the table has no single entry for {family!r}")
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


def floor_diff(repo: dict, prov: dict, family: str) -> tuple[bool, str]:
    """The copy is the repository's table with the floor lowered to the family's own state, one comment line added, and nothing else changed."""
    entry = family_entry(repo, family)
    if entry is None:
        return False, f"the repository's table has no single entry for {family!r}"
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


def write_copy(table_path: Path, out_path: Path, family: str) -> str:
    repo = load_json(table_path)
    prov = floor_copy(repo, family)
    ok, why = floor_diff(repo, prov, family)
    if not ok:
        raise ValueError(f"the copy this tool made does not pass its own check: {why}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return why


def made(table: dict, family: str) -> dict | None:
    """The copy `floor_copy` makes for `family`, or None when it refuses: a vector that wants a copy and gets none is a failed row, not a self-test that dies."""
    try:
        return floor_copy(table, family)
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

    def expect(name: str, table: dict | None, want: bool, family: str = "f", base: dict | None = None) -> None:
        nonlocal failures
        ok, why = (False, "no copy was made") if table is None else floor_diff(repo if base is None else base, table, family)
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
    print(f"self-test: {'all behave' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--family")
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
        ok, why = floor_diff(load_json(args.repo_table), load_json(args.prov_table), args.family)
        print(f"  [{'PASS' if ok else 'FAIL'}] the provisional copy is the repository's table with the floor lowered to {args.family}'s own state and nothing else  -- {why}")
        return 0 if ok else 1
    if not (args.family and args.table and args.out):
        ap.error("--family, --table and --out are needed (or --check, or --self-test)")
    try:
        why = write_copy(args.table, args.out, args.family)
    except ValueError as exc:
        print(f"provisional_floor: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {args.out}: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
