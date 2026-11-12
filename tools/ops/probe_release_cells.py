"""Phase 5 release cells: what the release claims, and every cell it does not (Z-255).

The release claims **one** capability cell - `windows+gfx1100`, hybrid routes - and four
family x quant x attention combinations inside it (Z-250 to Z-253). Everything else is *not
claimed*, and this probe exists so that "not claimed" is a stated list rather than an
inference a reader has to draw from what happens to be on disk.

Two jobs, in this order:

1. **Pin the claim.** No production route entry and no qualification file may name a cell
   outside `CLAIMED_CELL`. If someone promotes a family on another cell, this goes red and a
   row has to be written - the promotion cannot arrive as a quiet JSON edit.
2. **Name the rest.** `UNCLAIMED_CELLS` and `UNCLAIMED_ROUTES` list every cell and every
   route/quant the release does not claim, each with a status and a reason, and the probe
   refuses an entry with an empty reason. The matrix is printed so it can be read as the
   record Argon ratifies (the wording is his; the list is this file's).

The one exemption is the diagnostic route (`mock-differential-v1`), and it is exempt **by id
and by section**, not by its `*` wildcard: a wildcard would have waved through anything that
declared itself a diagnostic. It stays pinned here so a second diagnostic route cannot appear
without this file changing.

    python tools/ops/probe_release_cells.py
    python tools/ops/probe_release_cells.py --self-test   # proves the pin rejects a promotion

CPU only: reads two JSON sources, acquires nothing, touches no process.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUTES = ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
QUALIFICATION = ROOT / "native" / "qualification"

# The ladder itself is the router's, imported rather than copied: a state this probe orders
# differently from the router would let a route out-claim its file and still read green.
# If the backend package is not importable the probe says so and stops - a ladder that quietly
# became a local copy would pass every check it was written to fail.
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    from app.engine.ipc.routing import QUALIFICATION_ORDER as LADDER   # noqa: E402
except Exception as exc:                                              # noqa: BLE001
    print(f"FAIL  probe_release_cells: the router's qualification ladder is not importable "
          f"from {BACKEND} ({type(exc).__name__}: {exc}) - refusing to judge against a local copy",
          flush=True)
    raise SystemExit(2)

# The single cell this release claims (Z-250 to Z-253 all sit inside it).
CLAIMED_CELL = "windows+gfx1100"

# The routes the release claims, with what each is claimed to run. A family missing from here is
# unclaimed by definition; a family present here but in the route table with another quant or
# attention is a mismatch the probe reports rather than assumes.
CLAIMED_ROUTES = {
    "ltx25_distilled": "int8_convrot transformer, dense attention (Z-250)",
    "ltx25_uncensored": "q6_k_gguf transformer, dense attention (Z-251)",
    "h3_fl2va": "int8_convrot transformer, dense flash attention (Z-252)",
    "h3_fasth3_omni": "int8_convrot transformer, VSA attention (Z-253)",
    "h3_fasth3_omni_w4a8": "w4a8 transformer, VSA attention (Z-687)",
}

# The one diagnostic route, exempt by id. Never consulted for production (Z-072).
DIAGNOSTIC_ROUTE_IDS = {"mock-differential-v1"}

# Every capability cell the release does not claim. status is "not claimed" or "deferred".
UNCLAIMED_CELLS: list[tuple[str, str, str]] = [
    ("linux+gfx1100", "not claimed", "no receipts on this release: every card run behind Z-250 to Z-253 is Windows"),
    ("windows+gfx1201", "not claimed", "no such card in the release's evidence, and no receipt names it"),
    ("linux+gfx1201", "not claimed", "no such card in the release's evidence, and no receipt names it"),
    ("windows+sm120+single", "not claimed", "no receipts: nothing in the release ran on an sm120 part"),
    ("linux+sm120+single", "not claimed", "no receipts: nothing in the release ran on an sm120 part"),
    ("linux+sm120+tp2", "deferred", "Z-192: two-card tensor parallel, last in the order, honest debt until a second GPU arrives"),
]

# Routes, quants and attentions the release does not claim.
UNCLAIMED_ROUTES: list[tuple[str, str, str]] = [
    (
        "h3_fl2va x int8_convrot x Veda sparse attention",
        "not claimed",
        "Z-254: the core runs dense flash on this family (validate_h3_job's attention choice), so the release "
        "claims FL2VA as dense flash (Z-252) and this cell's receipts do not exist",
    ),
    (
        "any transformer quant other than int8_convrot, q6_k_gguf and w4a8",
        "not claimed",
        "no receipts: bf16, fp8, nvfp4_hq, q8_0, q4_k_m and int8_quanto have not been run on a claimed cell (w4a8 is claimed by Z-687 on the W4A8-1 workload: 832x480, 22 frames, 8 steps)",
    ),
    (
        "any family with no entry in native_routes.json",
        "not claimed",
        "no native route exists for it, so no cell of this release can serve it (the legacy worker is a "
        "different route and a different claim)",
    ),
    (
        "native-only or legacy routes (every claimed route is hybrid)",
        "not claimed",
        "the release's receipts are hybrid runs; a pure-native or worker route on a claimed cell is unproven",
    ),
]

# Pre-registrations: a route entry and a claim file BELOW the table's minimum qualification, for a (cell, family) the release does not claim.
# The router skips an entry below the minimum (routing.py, `_rank(entry) < _rank(minimum)`), so such an entry routes nothing and promotes nothing;
# the row here is what keeps it from arriving as a quiet JSON edit. A row is held to: a route entry for that pair below the minimum, a claim file
# naming that pair at build_verified (the state a core claims where no file says more, so the file changes nothing a core advertises), and a pair
# no row of CLAIMED_ROUTES also claims. Promotion = delete the row, write the claim row with the receipts that earn it,
# and raise the entry and the file together; the probe's other rules then hold the promotion like any other. Withdrawal = delete the row, the entry
# and the file.
REGISTERED_BELOW_FLOOR: dict[tuple[str, str], str] = {
    # Empty since Z-687 promoted the one row this table ever held: h3_fasth3_omni_w4a8 on windows+gfx1100 rose to
    # e2e_verified on three native card receipts, became a CLAIMED_ROUTES row, and the row here was deleted as the
    # rule above requires. The mechanism and its self-test stay, because the next pre-registration arrives the same way.
}

# A reason shorter than this is treated as no reason: "n/a" and "-" are how a list stops saying anything.
MIN_REASON = 24


def load_routes(path: Path = ROUTES) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_qualifications(directory: Path = QUALIFICATION) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    for path in sorted(directory.glob("*.json")):
        with open(path, "r", encoding="utf-8") as fh:
            out.append((path.name, json.load(fh)))
    return out


def manifest_text_encoder(family: str, directory: Path | None = None) -> str | None:
    """The text encoder file the family's manifest (native/manifests/<family>.json) names, or None when the manifest or the component is not there."""
    path = (directory or ROOT / "native" / "manifests") / f"{family}.json"
    if not path.is_file():
        return None

    def find(node):
        if isinstance(node, dict):
            if node.get("id") == "text_encoder" and isinstance(node.get("path"), str):
                return node["path"]
            node = list(node.values())
        if isinstance(node, list):
            for item in node:
                hit = find(item)
                if hit:
                    return hit
        return None

    return find(json.loads(path.read_text(encoding="utf-8")))


def check(routes_doc: dict, qualifications: list[tuple[str, dict]], text_files: dict[str, str] | None = None) -> list[str]:
    """Every problem with the claim, as sentences. Pure: the self-test feeds it mutated inputs."""
    problems: list[str] = []

    production = routes_doc.get("routes") or []
    diagnostics = routes_doc.get("diagnostic_routes") or []

    # 1. No production route may name another cell.
    for route in production:
        family = route.get("family", "<no family>")
        cell = route.get("capability_cell")
        if (cell, family) in REGISTERED_BELOW_FLOOR:
            continue
        if cell is None:
            problems.append(f"route {family} names no capability_cell (the claim cannot be checked)")
        elif cell != CLAIMED_CELL:
            problems.append(
                f"route {family} is promoted on {cell!r}, outside the claimed {CLAIMED_CELL!r}: "
                "this release claims one cell, so a promotion needs a row and a receipts file first"
            )

    # 2. No qualification file may name another cell.
    for name, doc in qualifications:
        cell = doc.get("cell")
        family = doc.get("family")
        if (cell, family) in REGISTERED_BELOW_FLOOR:
            continue
        if cell is None:
            problems.append(f"qualification {name} names no cell")
        elif cell != CLAIMED_CELL:
            problems.append(
                f"qualification {name} qualifies {cell!r}, outside the claimed {CLAIMED_CELL!r}"
            )
        if family is None:
            problems.append(f"qualification {name} names no family")

    # 3. The diagnostic exemption is by id and by section - never by a '*' wildcard.
    for route in diagnostics:
        route_id = route.get("route_id")
        if route_id not in DIAGNOSTIC_ROUTE_IDS:
            problems.append(
                f"diagnostic route {route_id!r} is not the pinned one ({sorted(DIAGNOSTIC_ROUTE_IDS)}): "
                "a new diagnostic route is a decision, not an exemption"
            )
        if route.get("capability_cell") == "*" and route_id in DIAGNOSTIC_ROUTE_IDS:
            continue  # the pinned route's wildcard is what "never consulted for production" means
    for route in production:
        if route.get("capability_cell") == "*":
            problems.append(f"route {route.get('family')!r} claims every cell ('*') - no release claims all cells")

    # 4. The route table's families are exactly the claimed ones: a new family forces a row.
    registered_families = {fam for (c, fam) in REGISTERED_BELOW_FLOOR if c == CLAIMED_CELL}
    families = {route.get("family") for route in production}
    expected_families = set(CLAIMED_ROUTES) | registered_families
    missing = sorted(set(CLAIMED_ROUTES) - families)
    extra = sorted(families - expected_families)
    if missing:
        problems.append(f"claimed families with no route entry: {missing}")
    if extra:
        problems.append(f"route entries the release does not claim: {extra} (write the row, then the claim)")

    # 4b. Pre-registrations below the floor: the entry is below the minimum (so it routes nothing),
    # the claim file is build_verified, and the pair is not also in the claimed lists.
    for (cell, family), what in REGISTERED_BELOW_FLOOR.items():
        if cell == CLAIMED_CELL and family in CLAIMED_ROUTES:
            problems.append(f"pair ({cell}, {family}) is both claimed and registered below floor")
        entries = [r for r in production if r.get("family") == family and r.get("capability_cell") == cell]
        if not entries:
            problems.append(f"{family} on {cell} is registered below the minimum but has no route entry")
        for route in entries:
            qual = route.get("qualification")
            if qual is None or qual not in LADDER:
                problems.append(f"route {family} on {cell} has unknown qualification {qual!r}")
            elif LADDER.index(qual) >= LADDER.index("operator_verified"):
                problems.append(f"route {family} on {cell} is registered below the minimum but has qualification {qual!r} (must be below operator_verified)")
        files = [doc for _, doc in qualifications if doc.get("family") == family and doc.get("cell") == cell]
        if not files:
            problems.append(f"{family} on {cell} is registered below the minimum but has no claim file naming that cell")
        for doc in files:
            if doc.get("state") != "build_verified":
                problems.append(f"{family} is registered below the minimum on {cell} but its claim file reads {doc.get('state')!r}, not build_verified")
        text_file = (text_files or {}).get(family) if text_files is not None else manifest_text_encoder(family)
        if text_file:
            for route in entries:
                if text_file not in str(route.get("reason", "")):
                    problems.append(f"the route entry of {family} on {cell} does not name its text encoder file {text_file!r} (the file its manifest names)")
            for doc in files:
                if text_file not in str(doc.get("note", "")):
                    problems.append(f"the claim file of {family} on {cell} does not name its text encoder file {text_file!r} (the file its manifest names)")

    # 5. The unclaimed lists say something: a status and a reason of real length, and no overlap with the claim.
    for cell, status, reason in UNCLAIMED_CELLS:
        if cell == CLAIMED_CELL:
            problems.append(f"unclaimed list repeats the claimed cell {cell!r}")
        if status not in ("not claimed", "deferred"):
            problems.append(f"unclaimed cell {cell!r} has status {status!r} (expected 'not claimed' or 'deferred')")
        if len(reason.strip()) < MIN_REASON:
            problems.append(f"unclaimed cell {cell!r} has no usable reason ({reason!r})")
    for what, status, reason in UNCLAIMED_ROUTES:
        if status not in ("not claimed", "deferred"):
            problems.append(f"unclaimed route {what!r} has status {status!r}")
        if len(reason.strip()) < MIN_REASON:
            problems.append(f"unclaimed route {what!r} has no usable reason ({reason!r})")

    # 6. The two the row names by hand: TP2 is Z-192, and Z-254's cell is on the list with its reason.
    tp2 = next((entry for entry in UNCLAIMED_CELLS if entry[0] == "linux+sm120+tp2"), None)
    if tp2 is None:
        problems.append("linux+sm120+tp2 is missing from the unclaimed cells (it is Z-192, deferred)")
    elif "Z-192" not in tp2[2] or tp2[1] != "deferred":
        problems.append("linux+sm120+tp2 must stay deferred and name Z-192")
    if not any("Z-254" in reason for _, _, reason in UNCLAIMED_ROUTES):
        problems.append("the unclaimed routes do not name Z-254 (h3_fl2va x Veda sparse, not claimed)")

    # 7. A route may not claim a state its own evidence file does not carry.
    evidence = {doc.get("family"): doc.get("state") for _, doc in qualifications if doc.get("cell") == CLAIMED_CELL}
    for route in production:
        family = route.get("family")
        state = route.get("qualification")
        if state not in LADDER:
            problems.append(f"route {family} claims {state!r}, which is not on the qualification ladder")
            continue
        file_state = evidence.get(family)
        if file_state is None:
            continue
        if file_state not in LADDER:
            problems.append(f"qualification for {family} reads {file_state!r}, which is not on the ladder")
            continue
        if LADDER.index(state) > LADDER.index(file_state):
            problems.append(
                f"route {family} claims {state!r} above its own evidence file ({file_state!r}): "
                "the state is read off the file, so the route cannot be ahead of it"
            )

    return problems


def report(routes_doc: dict, qualifications: list[tuple[str, dict]]) -> None:
    print("== claimed ==")
    print(f"cell: {CLAIMED_CELL} (hybrid routes)")
    for family, what in CLAIMED_ROUTES.items():
        print(f"  {family:22s} {what}")
    print(f"qualification files: {', '.join(name for name, _ in qualifications) or '(none)'}")

    print("\n== registered below the minimum (routes nothing, claims nothing) ==")
    for (cell, family), what in REGISTERED_BELOW_FLOOR.items():
        print(f"  {family:22s} {cell}: {what}")

    print("\n== not claimed: capability cells ==")
    for cell, status, reason in UNCLAIMED_CELLS:
        print(f"  {cell:22s} [{status}] {reason}")

    print("\n== not claimed: routes, quants, attentions ==")
    for what, status, reason in UNCLAIMED_ROUTES:
        print(f"  {what}\n      [{status}] {reason}")


def self_test() -> int:
    """Prove the pin bites: a promotion on another cell, a foreign qualification, a stray diagnostic."""
    base = load_routes()
    quals = load_qualifications()
    failures = 0

    def expect(name: str, problems: list[str], needle: str) -> None:
        nonlocal failures
        hit = any(needle in problem for problem in problems)
        if not hit:
            failures += 1
        print(f"{'PASS' if hit else 'FAIL'}  {name}" + ("" if hit else f"   (no problem mentioned {needle!r})"))

    clean = check(base, quals)
    print(f"{'PASS' if not clean else 'FAIL'}  the tree on disk is inside the claim")
    if clean:
        failures += 1
        for problem in clean:
            print(f"        {problem}")

    promoted = json.loads(json.dumps(base))
    promoted["routes"][0]["capability_cell"] = "linux+gfx1100"
    expect("a promotion on linux+gfx1100 goes red", check(promoted, quals), "outside the claimed")

    star = json.loads(json.dumps(base))
    star["routes"][0]["capability_cell"] = "*"
    expect("a production route claiming '*' goes red", check(star, quals), "claims every cell")

    stray_diag = json.loads(json.dumps(base))
    stray_diag["diagnostic_routes"].append({"route_id": "another-diag", "capability_cell": "*"})
    expect("an unpinned diagnostic route goes red", check(stray_diag, quals), "is not the pinned one")

    foreign_qual = list(quals) + [("foreign.json", {"family": "x", "cell": "windows+gfx1201"})]
    expect("a qualification file for another cell goes red", check(base, foreign_qual), "qualifies")

    new_family = json.loads(json.dumps(base))
    new_family["routes"].append({"family": "wan22", "capability_cell": CLAIMED_CELL})
    expect("a route entry the release does not claim goes red", check(new_family, quals), "does not claim")

    dropped = json.loads(json.dumps(base))
    dropped["routes"] = [r for r in dropped["routes"] if r.get("family") != "h3_fl2va"]
    expect("a claimed family with no route entry goes red", check(dropped, quals), "no route entry")

    # The state half: the route may not be ahead of the file that carries its evidence.
    over = json.loads(json.dumps(base))
    for route in over["routes"]:
        if route.get("family") == "ltx25_uncensored":
            route["qualification"] = "production_enabled"
    expect("a route claiming above its evidence file goes red", check(over, quals), "above its own evidence")

    # The pre-registrations: the pair of a row stays whole and below the claim, and a promotion cannot hide inside the row.
    # Z-687 promoted the only real row this table held, so the rule is proven here on a fixture pair the test inserts and
    # removes itself: a rule whose last subject was promoted has to keep holding when the next row arrives.
    pre_cell, pre_family = CLAIMED_CELL, "pre_registration_fixture"
    fixture_encoder = "Fixture-Encoder/fixture_text_encoder.safetensors"
    fixture_route = {"family": pre_family, "capability_cell": pre_cell, "mode": "hybrid",
                     "hybrid_components": ["text_encoder"], "accepts": {"kind": "h3_staged"},
                     "qualification": "build_verified",
                     "reason": f"a fixture registered below the minimum; its text encoder is {fixture_encoder}"}
    fixture_doc = {"schema": "zethus.qualification/1", "family": pre_family, "state": "build_verified",
                   "backend": "hip", "cell": pre_cell, "receipts": [],
                   "note": f"a fixture registered below the minimum; its text encoder is {fixture_encoder}"}
    pre_base = json.loads(json.dumps(base))
    pre_base["routes"].append(fixture_route)
    pre_quals = list(quals) + [("fixture_claim.json", fixture_doc)]
    pre_text = {pre_family: fixture_encoder}
    REGISTERED_BELOW_FLOOR[(pre_cell, pre_family)] = "self-test fixture: a row and nothing else"
    try:
        def is_pre(route: dict) -> bool:
            return route.get("family") == pre_family and route.get("capability_cell") == pre_cell

        expect("a whole registered pair reads green",
               [p for p in check(pre_base, pre_quals, pre_text) if pre_family in p] or ["no problem"], "no problem")

        no_pre_route = json.loads(json.dumps(pre_base))
        no_pre_route["routes"] = [r for r in no_pre_route["routes"] if not is_pre(r)]
        expect("a registered pair with no route entry goes red", check(no_pre_route, pre_quals, pre_text), "registered below the minimum")

        no_pre_file = [(n, d) for n, d in pre_quals if not (d.get("family") == pre_family and d.get("cell") == pre_cell)]
        expect("a registered pair with no claim file goes red", check(pre_base, no_pre_file, pre_text), "no claim file naming that cell")

        promoted_pre = json.loads(json.dumps(pre_base))
        for route in promoted_pre["routes"]:
            if is_pre(route):
                route["qualification"] = "e2e_verified"
        expect("a registered entry raised without a claim row goes red", check(promoted_pre, pre_quals, pre_text), "must be below operator_verified")

        raised_file = [(n, {**d, "state": "e2e_verified"}) if (d.get("family") == pre_family and d.get("cell") == pre_cell) else (n, d) for n, d in pre_quals]
        expect("a registered claim file above build_verified goes red", check(pre_base, raised_file, pre_text), "not build_verified")


        no_text_in_reason = json.loads(json.dumps(pre_base))
        for route in no_text_in_reason["routes"]:
            if is_pre(route):
                route["reason"] = route["reason"].replace(fixture_encoder, "some encoder file")
        expect("a registered entry whose reason does not name the manifest's text encoder goes red", check(no_text_in_reason, pre_quals, pre_text), "route entry of")
        no_text_in_note = [(n, {**d, "note": d["note"].replace(fixture_encoder, "some encoder file")}) if (d.get("family") == pre_family and d.get("cell") == pre_cell)
                           else (n, d) for n, d in pre_quals]
        expect("a registered claim whose note does not name the manifest's text encoder goes red", check(pre_base, no_text_in_note, pre_text), "claim file of")
        expect("a manifest that names another text encoder than the entry and the claim goes red",
               check(pre_base, pre_quals, text_files={pre_family: "Other-Encoder/other_text_encoder.safetensors"}), "does not name its text encoder file")
        expect("a family whose manifest names no text encoder is not asked for one",
               [p for p in check(pre_base, pre_quals, text_files={}) if "text encoder" in p] or ["no problem"], "no problem")

        CLAIMED_ROUTES[pre_family] = "a claim row for a registered pair"
        try:
            expect("a pair both claimed and registered goes red", check(pre_base, pre_quals, pre_text), "both claimed and registered")
        finally:
            del CLAIMED_ROUTES[pre_family]
    finally:
        REGISTERED_BELOW_FLOOR.pop((pre_cell, pre_family), None)

    unregistered = json.loads(json.dumps(base))
    unregistered["routes"].append({"family": "wan22", "capability_cell": CLAIMED_CELL, "qualification": "build_verified"})
    expect("a below-minimum entry no row names goes red", check(unregistered, quals), "does not claim")
    for (cell, family), what in list(REGISTERED_BELOW_FLOOR.items()):
        print(f"PASS  pre-registration row intact: {family} on {cell} ({what})")

    return failures


def main() -> int:
    routes_doc = load_routes()
    qualifications = load_qualifications()

    if "--self-test" in sys.argv:
        failures = self_test()
        print(f"\n{'PASS' if failures == 0 else 'FAIL'}  self-test: {failures} failure(s)")
        return 0 if failures == 0 else 1

    report(routes_doc, qualifications)
    problems = check(routes_doc, qualifications)
    print()
    for problem in problems:
        print(f"FAIL  {problem}")
    if problems:
        print(f"\nFAIL  probe_release_cells: {len(problems)} problem(s)")
        return 1
    print("PASS  probe_release_cells: every route and qualification sits inside windows+gfx1100, "
          f"and {len(UNCLAIMED_CELLS)} cells + {len(UNCLAIMED_ROUTES)} route families are named as unclaimed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
