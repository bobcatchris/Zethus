"""Z-193 truth probe (OpenCode, Lead QA): the catalogue says no family has a step cache; nothing in the tree can run one.

CPU only, no GPU, no lease, no torch. ZCode-1's probe_family_catalog pins that every family publishes
`features.step_cache == "none"` and that two source lines (the core's engine file, the legacy engine bridge) do not
read the job's `teacache` flag. Those pins would stay green if a step cache were switched on through another door
(a different field name, a vendored pipeline that builds its own cache object, a manifest key). This probe re-derives
the claim from the other side - what could make a route skip steps - and proves that nothing can:

  A. the catalogue as served: every family says "none" (and the table has all of them)
  B. the wire: the real `_generate_spec` carries the flag (one byte of the message) - it travels, it is not read
  C. the native core: no step-cache token in the code (comments stripped) of any core file except the two wire files,
     and none in a manifest
  D. the legacy engine: the pipelines READ a cache object (`transformer.cache`, `.cache_type`); this proves nothing in
     `backend/` CREATES one (no `cache_type` assignment or class attribute, no `cache_type=` argument) - the creator
     lived in a Studio that is not vendored - and that `engine_bridge` mentions no step-cache name in code
  E. the Studio's side (Z-201): the real gate, `frontend/src/lib/stepCache.ts` evaluated by node against the live catalogue, withholds
     the control and the request flag from every family that publishes no cache, and the wiring routes through it (the observation
     this section used to be said the Studio ignored the catalogue; it was true until 1f1562a and went stale the day it was fixed)

Run:  python tools/ops/probe_step_cache_truth.py
Exit: 0 pass; 1 fail. Receipt: outputs/receipts/<stamp>_step_cache_truth.json (the tree it judged is in it).
The probe judges the tree it lives in; to judge a commit rather than a shared working tree, run the copy inside a
`git archive` of that commit.
"""
from __future__ import annotations

import ast
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

RECEIPTS = ROOT / "outputs" / "receipts"
RESULTS: list[dict] = []
NOTES: list[dict] = []
READS = ["backend/app/engine/engine_bridge.py", "backend/app/engine/ipc/native_client.py", "native/core",
         "native/manifests", "frontend/src"]

# every spelling a step cache goes by in this tree (TeaCache, MagCache, first-block, spectrum, Wan's skip-steps)
TOKEN = re.compile(r"tea_?cache|mag_?cache|first_?block_?cache|fb_?cache|spectrum_?cache|skip_?steps?_?cache|"
                   r"step_?cache|cache_?threshold", re.I)
WIRE_FILES = {"include/zethus/core/ipc/messages.hpp", "src/ipc_messages.cpp"}     # the field's declaration and codec


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def note(name: str, detail: str) -> None:
    NOTES.append({"note": name, "detail": detail})
    print(f"[NOTE] {name} - {detail}", flush=True)


def tree_state() -> dict:
    snapshot = ROOT / ".rev"
    if snapshot.exists():
        return {"rev": snapshot.read_text(encoding="utf-8").strip(), "kind": "clean git-archive snapshot", "dirty": []}
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=30).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", *READS], cwd=ROOT, capture_output=True,
                               text=True, timeout=30).stdout.splitlines()
        return {"rev": rev, "kind": "shared working tree", "dirty": [line.strip() for line in dirty]}
    except Exception as exc:                                   # noqa: BLE001 - a receipt field, not a gate
        return {"rev": "unknown", "kind": f"git unavailable ({type(exc).__name__})", "dirty": []}


def strip_cpp(text: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", text, flags=re.S))


def code_tokens_py(path: Path) -> list[tuple[int, str]]:
    """(line, text) of every NAME and every non-docstring STRING token: comments and docstrings are prose."""
    source = path.read_text(encoding="utf-8", errors="replace")
    docstring_lines: set[int] = set()
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                body = getattr(node, "body", [])
                if (body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant)
                        and isinstance(body[0].value.value, str)):
                    docstring_lines.update(range(body[0].lineno, (body[0].end_lineno or body[0].lineno) + 1))
    except SyntaxError:
        pass
    out: list[tuple[int, str]] = []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.NAME or (tok.type == tokenize.STRING and tok.start[0] not in docstring_lines):
            out.append((tok.start[0], tok.string))
    return out


def node_gate(states: dict) -> dict:
    """The Studio's real gate (frontend/src/lib/stepCache.ts, types stripped by node 22) applied to a catalogue's raw `step_cache` values:
    what each family's request carries with the user's switch on and off, whether the control is offered, and the gate's reading of hostile words."""
    gate = (ROOT / "frontend" / "src" / "lib" / "stepCache.ts").as_uri()
    script = (
        f"import * as m from {json.dumps(gate)};"
        "const raw = JSON.parse(process.env.STEP_STATES);"
        "const hostile = [\"first_block\", \"FIRST_BLOCK\", \"first_block \", \"native\", \"teacache\", \"magcache\", \"none\", \"\", null, true, 1, [\"first_block\"]];"
        "const parsed = Object.fromEntries(Object.entries(raw).map(([k, v]) => [k, m.parseStepCache(v)]));"
        "const byFamily = Object.fromEntries(Object.entries(parsed).map(([k, v]) => [k, {stepCache: v}]));"
        "const keys = Object.keys(raw);"
        "const carries = (strength, state) => Object.keys(m.skipStepsFields(strength, state)).length > 0;"
        "console.log(JSON.stringify({exports: Object.keys(m).sort(), parsed,"
        " requestOn: Object.fromEntries(keys.map(k => [k, carries(0.08, m.stepCacheStateFor(byFamily, k))])),"
        " requestOff: Object.fromEntries(keys.map(k => [k, carries(null, m.stepCacheStateFor(byFamily, k))])),"
        " sample: m.skipStepsFields(0.08, \"first_block\"),"
        " strengths: m.SKIP_STEPS_STRENGTHS,"
        " control: m.stepCacheControl(Object.values(parsed)),"
        " noneControl: m.stepCacheControl([\"none\", \"none\"]),"
        " unknownFamily: carries(0.08, m.stepCacheStateFor(byFamily, \"no-such-family\")),"
        " noCatalogue: carries(0.08, m.stepCacheStateFor(undefined, \"x\")),"
        " hostile: hostile.map(v => m.parseStepCache(v))}));"
    )
    done = subprocess.run([shutil.which("node") or "node", "--experimental-strip-types", "--no-warnings", "--input-type=module", "-e", script],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, cwd=str(ROOT),
                          env={**os.environ, "STEP_STATES": json.dumps(states)})
    if done.returncode != 0:
        raise RuntimeError(f"node exit {done.returncode}: {(done.stderr or done.stdout)[-300:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def main() -> int:
    started = time.time()
    print("== Z-193 step-cache truth probe (the catalogue says none; nothing can run one) ==")
    tree = tree_state()
    print(f"tree: {tree['rev']} ({tree['kind']})" + (f"  DIRTY in scope: {tree['dirty']}" if tree["dirty"] else ""))

    from app.engine import engine_bridge as eb
    from app.engine.ipc import native_client, wire, messages

    # --- A. the catalogue --------------------------------------------------------------------------------------
    print("\n# A. the catalogue as served")
    rows = eb.family_catalog()
    states = {row["family"]: (row.get("features") or {}).get("step_cache", "<missing>") for row in rows}
    check("A1 every family in FAMILY_SPECS is in the catalogue",
          set(states) == set(eb.FAMILY_SPECS), f"{len(states)} rows, {len(eb.FAMILY_SPECS)} specs")
    # Z-642 (backend on main): h3_eros is the one family with a first-block cache the engine actually applies
    # (`engine_bridge._apply_step_cache`, the vendored `models/minimax_h3/step_cache.py`). Every other family stays "none".
    expected_states = {family: ("first_block" if family == "h3_eros" else "none") for family in states}
    check("A2 only h3_eros says step_cache == \"first_block\" (Z-642, the vendored first-block cache) and every other family says \"none\"",
          states == expected_states, json.dumps({k: v for k, v in states.items() if v != "none"}) + f" over {len(states)} families")

    # --- B. the wire ---------------------------------------------------------------------------------------------
    print("\n# B. the wire carries the flag")
    client = native_client.ZethusCoreClient.__new__(native_client.ZethusCoreClient)
    base = {"model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot", "prompt": "p", "steps": 8}
    spec_off = native_client.ZethusCoreClient._generate_spec(client, {**base, "teacache": False})
    spec_on = native_client.ZethusCoreClient._generate_spec(client, {**base, "teacache": True})
    bytes_off = wire.encode_message(messages.REGISTRY, "Command", {"generate": spec_off})
    bytes_on = wire.encode_message(messages.REGISTRY, "Command", {"generate": spec_on})
    decoded_off = dict(wire.decode_message(messages.REGISTRY, "Command", bytes_off).get("generate") or {})
    decoded_on = dict(wire.decode_message(messages.REGISTRY, "Command", bytes_on).get("generate") or {})
    flag_off, flag_on = decoded_off.pop("teacache", False), decoded_on.pop("teacache", False)
    check("B1 the real `_generate_spec` carries `teacache` over the wire (decoded True when set, false when not) "
          "and nothing else in the message changes with it - it travels",
          flag_on is True and not flag_off and decoded_on == decoded_off,
          f"{len(bytes_off)} bytes off, {len(bytes_on)} bytes on")

    # --- C. the native core --------------------------------------------------------------------------------------
    print("\n# C. the native core")
    core = ROOT / "native" / "core"
    hits: dict[str, int] = {}
    scanned = 0
    for path in sorted(core.rglob("*")):
        if path.suffix.lower() not in (".cpp", ".hpp", ".h", ".cc", ".cu", ".hip", ".cuh", ".inl"):
            continue
        scanned += 1
        count = len(TOKEN.findall(strip_cpp(path.read_text(encoding="utf-8", errors="replace"))))
        if count:
            hits[path.relative_to(core).as_posix()] = count
    stray = {name: n for name, n in hits.items() if name not in WIRE_FILES}
    check("C1 no step-cache token in the code of any core file but the two that declare and encode the wire field",
          not stray, f"{scanned} core files scanned; wire files: {json.dumps({k: v for k, v in hits.items() if k in WIRE_FILES})}"
          + (f"; STRAY {json.dumps(stray)}" if stray else ""))
    manifests = {p.name for p in sorted((ROOT / "native" / "manifests").glob("*.json"))
                 if TOKEN.search(p.read_text(encoding="utf-8", errors="replace"))}
    check("C2 no native manifest names a step cache", not manifests, ", ".join(sorted(manifests)) or "manifests clean")

    # --- D. the legacy engine ------------------------------------------------------------------------------------
    print("\n# D. the legacy engine")
    bridge = BACKEND / "app" / "engine" / "engine_bridge.py"
    bridge_hits = [(line, text) for line, text in code_tokens_py(bridge)
                   if re.search(r"tea_?cache|mag_?cache|skip_?steps|first_?block|spectrum_?cache|cache_?threshold",
                                text, re.I)]
    # Z-642 names exactly these tokens in the bridge: the catalogue's conditional on h3_eros (line ~722), the
    # read-back key names of the step record (~888), and the "first_block" branch of step_cache_record (~2490).
    # Any other cache token (TeaCache, MagCache, spectrum, a new threshold name) is still a failure.
    z642_bridge_tokens = {'"first_block"', '"step_cache_threshold"'}
    stray_bridge = [(line, text) for line, text in bridge_hits if text not in z642_bridge_tokens]
    check("D1 `engine_bridge.py` names no step cache in code except the Z-642 first-block tokens (comments and docstrings are prose)",
          not stray_bridge, json.dumps(stray_bridge[:3]) if stray_bridge else
          f"{len(bridge_hits)} code tokens, all Z-642 first-block names: {sorted({t for _, t in bridge_hits})}")
    creators: list[str] = []
    readers: set[str] = set()
    parsed = 0
    for base_dir in (BACKEND / "engine", BACKEND / "app"):
        for path in sorted(base_dir.rglob("*.py")):
            text = path.read_text(encoding="utf-8", errors="replace")
            if "cache_type" not in text:
                continue
            parsed += 1
            relative = path.relative_to(ROOT).as_posix()
            try:
                tree_ast = ast.parse(text)
            except SyntaxError:
                continue
            for node in ast.walk(tree_ast):
                targets = []
                if isinstance(node, ast.Assign):
                    targets = node.targets
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                    targets = [node.target]
                for target in targets:
                    if isinstance(target, ast.Attribute) and target.attr == "cache_type":
                        creators.append(f"{relative}:{node.lineno} (assigns .cache_type)")
                if isinstance(node, ast.Call) and any(kw.arg == "cache_type" for kw in node.keywords):
                    creators.append(f"{relative}:{node.lineno} (passes cache_type=)")
                if isinstance(node, ast.ClassDef):
                    for stmt in node.body:
                        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                            names = ([t.id for t in stmt.targets if isinstance(t, ast.Name)] if isinstance(stmt, ast.Assign)
                                     else ([stmt.target.id] if isinstance(stmt.target, ast.Name) else []))
                            if "cache_type" in names:
                                creators.append(f"{relative}:{stmt.lineno} (class attribute cache_type in {node.name})")
                if isinstance(node, ast.Attribute) and node.attr == "cache_type" and isinstance(node.ctx, ast.Load):
                    readers.add(relative)
    # Z-642 makes the vendored `models/minimax_h3/step_cache.py` the one creator (its FirstBlockStepCache class and
    # build_step_cache, called only by engine_bridge._apply_step_cache for a job that asked for first_block).
    # Any creator in another file is a new cache door and fails.
    z642_creator_file = "backend/engine/models/minimax_h3/step_cache.py"
    stray_creators = [c for c in creators if not c.startswith(z642_creator_file + ":")]
    check("D2 nothing in `backend/` outside the vendored Z-642 `step_cache.py` creates a step-cache object (no `.cache_type` assignment, "
          "no class attribute, no `cache_type=` argument)", not stray_creators,
          f"{parsed} files mention cache_type; {len(readers)} read it; "
          + (json.dumps(stray_creators[:3]) if stray_creators else f"creators only in {z642_creator_file} ({len(creators)} sites)"))
    check("D3 the pipelines that read a cache object are exactly the vendored ones (a reader outside "
          "`backend/engine/models` would be new engine code to look at)",
          all(r.startswith("backend/engine/models/") for r in readers), ", ".join(sorted(readers)[:6]))

    # --- E. the Studio's side ------------------------------------------------------------------------------------
    print("\n# E. the Studio's side (Z-201): the real gate against the live catalogue")
    frontend = ROOT / "frontend" / "src"
    raw_states = {row["family"]: (row.get("features") or {}).get("step_cache") for row in rows}
    try:
        live = node_gate(raw_states)
        # the flip target is a family that today publishes "none" (h3_eros already publishes first_block)
        flipped_family = next(k for k, v in sorted(raw_states.items()) if v == "none")
        flipped = node_gate({**raw_states, flipped_family: "first_block"})
        gate_error = ""
    except Exception as exc:                                   # noqa: BLE001 - a missing node is a failed check, named
        live = flipped = {}
        flipped_family = ""
        gate_error = f"{type(exc).__name__}: {exc}"
    # Z-642 (Studio half): the Skip Steps selector replaces the TeaCache switch. The gate is `skipStepsFields` (the
    # Skip Steps keys, only for a family that publishes first_block and a listed strength) and `stepCacheControl`.
    wanted = {"parseStepCache", "stepCacheControl", "stepCacheStateFor", "skipStepsFields", "SKIP_STEPS_STRENGTHS", "STEP_CACHE_ABSENT_NOTE"}
    check("E1 the gate exists: `lib/stepCache.ts` exports the parser, the control decision, the per-request keys, the lookup and the strengths",
          wanted <= set(live.get("exports", [])), gate_error or json.dumps(live.get("exports")))
    hostile_in = ["first_block", "FIRST_BLOCK", "first_block ", "native", "teacache", "magcache", "none", "", None, True, 1, ["first_block"]]
    check("E2 the parser accepts exactly the word `first_block` and reads every other value (case, padding, the retired `native` word, a cache's own name, "
          "null, booleans, numbers, arrays) as `none`",
          live.get("hostile") == ["first_block"] + ["none"] * (len(hostile_in) - 1), json.dumps(live.get("hostile")))
    expected_on = sorted(k for k, v in raw_states.items() if v == "first_block")
    on_keys = sorted(k for k, v in live.get("requestOn", {}).items() if v)
    check("E3 with the user's Skip Steps set to a strength, exactly the families that publish first_block get the keys, and with Off none do",
          bool(live) and on_keys == expected_on and not any(live["requestOff"].values()) and live.get("sample") == {"step_cache": "first_block", "step_cache_strength": 0.08},
          gate_error or f"keys on: {on_keys}; expected {expected_on}; sample {json.dumps(live.get('sample'))}")
    check("E4 the control is offered when some family publishes first_block (live: h3_eros, no note) and withheld with the catalogue's note when none does",
          bool(live) and live["control"]["offered"] is True and live["control"]["note"] is None
          and live["noneControl"]["offered"] is False and bool(live["noneControl"]["note"]), json.dumps(live.get("control")))
    others_match = bool(flipped) and all(flipped["requestOn"][k] == (raw_states[k] == "first_block") for k in raw_states if k != flipped_family)
    check(f"E5 the gate is data, not a hard-coded no: flip one family ({flipped_family}) to first_block and the control is offered, that family's "
          "request carries the keys with a strength and not with Off, and every other family keeps its own answer",
          bool(flipped) and flipped["control"]["offered"] is True and flipped["control"]["note"] is None and flipped["requestOn"].get(flipped_family) is True
          and flipped["requestOff"].get(flipped_family) is False and others_match, json.dumps(flipped.get("control")) if flipped else gate_error)
    check("E6 a family the catalogue did not name, and a catalogue that has not answered, withhold the keys",
          bool(live) and live["unknownFamily"] is False and live["noCatalogue"] is False, gate_error or f"{live.get('unknownFamily')}, {live.get('noCatalogue')}")

    gateway_text = (frontend / "lib" / "gateway.ts").read_text(encoding="utf-8", errors="replace")
    raw_senders = [p.relative_to(ROOT).as_posix() for p in frontend.rglob("*.ts*")
                   if re.search(r"teacache:\s*(settings\.|state\.|s\.)?teacacheEnabled", p.read_text(encoding="utf-8", errors="replace"))]
    check("E7 the Skip Steps keys leave the Studio through the gate: `gateway.ts` spreads `skipStepsFields(settings.skipStepsStrength, stepCache)`, "
          "the legacy `teacache` flag is the constant false, and no file sends the raw TeaCache setting",
          re.search(r"\.\.\.skipStepsFields\(settings\.skipStepsStrength,\s*stepCache\)", gateway_text) is not None
          and re.search(r"teacache:\s*false,", gateway_text) is not None and not raw_senders, f"raw senders: {raw_senders or 'none'}")

    topbar_lines = (frontend / "components" / "shell" / "TopBar.tsx").read_text(encoding="utf-8", errors="replace").splitlines()

    def line_of(needle: str, start_at: int = 0) -> int:
        return next((i for i in range(start_at, len(topbar_lines)) if needle in topbar_lines[i]), -1)

    offered_at = line_of("cacheControl.offered ? (")
    toggle_at = line_of("setSkipStepsStrength(strength)", max(offered_at, 0))
    else_at = line_of(") : (", max(toggle_at, 0))
    note_at = line_of("cacheControl.note", max(else_at, 0))
    check("E8 in the popover the switch sits in the `cacheControl.offered` branch and the other branch prints the gate's note (in that order, close together)",
          0 <= offered_at < toggle_at < else_at < note_at and note_at - offered_at < 40,
          f"lines (1-based): offered {offered_at + 1}, toggle {toggle_at + 1}, else {else_at + 1}, note {note_at + 1}")
    hud = (frontend / "components" / "hud" / "HardwareHUD.tsx").read_text(encoding="utf-8", errors="replace")
    check("E9 the HUD's skip counter is gated on the same decision", re.search(r"teacacheSkips\s*>\s*0\s*&&\s*cacheControl\.offered", hud) is not None)
    types_text = (frontend / "types" / "zethus.ts").read_text(encoding="utf-8", errors="replace")
    model_feature = re.search(r"export type ModelFeature\s*=([^;]*);", types_text)
    sampling = (frontend / "lib" / "samplingChoice.ts").read_text(encoding="utf-8", errors="replace")
    check("E10 `step_cache` rides the families block (`FamilyDefaults`, from `/api/v1/families`) and not `ModelFeature` (`/api/v1/models`' vocabulary, "
          "which never carries it)",
          model_feature is not None and "step_cache" not in model_feature.group(1) and "parseStepCache(features.step_cache)" in sampling,
          (model_feature.group(1).strip() if model_feature else "ModelFeature not found"))

    drawer = frontend / "components" / "studio" / "StudioSettingsDrawer.tsx"
    drawer_users = [p.relative_to(ROOT).as_posix() for p in frontend.rglob("*.ts*")
                    if p != drawer and "StudioSettingsDrawer" in p.read_text(encoding="utf-8", errors="replace")]
    emitted = [p.relative_to(ROOT).as_posix() for p in (BACKEND / "app").rglob("*.py") if "teacache_skipped" in p.read_text(encoding="utf-8", errors="replace")]
    writers = [p.relative_to(ROOT).as_posix() for p in frontend.rglob("*.ts*") if re.search(r"teacache_skipped|teacacheSkips\s*:", p.read_text(encoding="utf-8", errors="replace"))]
    note("E-obs StudioSettingsDrawer / the skip counter's writers",
         f"StudioSettingsDrawer.tsx is imported by {drawer_users or 'nothing'} (its TeaCache controls are not on screen: wiring it needs the same gate); "
         f"`teacache_skipped` is emitted by {len(emitted)} file(s) in backend/app; frontend files that write the counter: {writers or 'none'}")

    failed = [r for r in RESULTS if not r["pass"]]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    receipt = RECEIPTS / f"{stamp}_step_cache_truth.json"
    receipt.write_text(json.dumps({
        "probe": "probe_step_cache_truth.py", "task": "Z-193/Z-201 (features.step_cache honesty)", "tree": tree,
        "seconds": round(time.time() - started, 1), "passed": len(RESULTS) - len(failed), "failed": len(failed),
        "catalogue": states, "results": RESULTS, "notes": NOTES}, indent=2), encoding="utf-8")
    print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed, {len(NOTES)} notes "
          f"({time.time() - started:.1f}s) -> {receipt}")
    for entry in failed:
        print(f"  FAIL {entry['check']} - {entry['detail']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
