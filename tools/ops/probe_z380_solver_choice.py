"""Z-380, the sampler-choice door on a build whose only executor is the core (CPU-only, no torch).

Z-380 made the sampler choosable on the legacy Python route. That route is deleted (handoff 2026-12-20): every job now runs on the
core with its family's own sampler, the Studio offers the control on a legacy route only (samplingChoice.ts gives a core route an
empty list), and a job that names a sampler is refused at the dispatch, before anything is staged. What stays here is the door, the
refusal and the record. The legacy halves of this probe are deleted with the route: the handlers' rows the lists were read against,
the four pipeline calls that took the sampler, the ``_solver_for`` helper, and the legacy route letting the choice through.

  A  the catalogue still publishes defaults.solvers: exactly these families; the family's own sampler leads each list; every row is
     {value, label} and the catalogue still carries defaults.solver. RECORDED, unqualified: no route honours a choice
  B  the gate (torch-free import): an absent solver is accepted for every family; every listed name is accepted for its family; an unlisted
     name, another letter case, an empty word and any name for a family with no list are a 422 that names the list; the type bounds the length
  C  the job: a request without the key makes the job dict it always made; one with the key adds only solver; the gate runs before the worker
  D  the dispatch: a job that names a sampler on a core route is refused by name (the sampler, the route's mode, "leave solver out") once
     the route is selected and before anything is staged; a legacy decision ends the job there too, whatever it names
  E  the receipt (ruling 779, Q3): stamp_solver_record puts the sampler the job named on its result as solver (None when it named none, an
     empty word counting as none), leaves a result that is not a dict as it was and does not raise on a job that is not a dict; the worker
     calls it once, at the seam every result passes, between the preset stamp and the attention stamp
  F  mutants of the patched text (nothing is written): each must turn its named check red

    python tools/ops/probe_z380_solver_choice.py

Exit 0 when every check passes and every mutant is caught, 1 otherwise. CPU only: no torch, no GPU, no worker, no network.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from pydantic import ValidationError                         # noqa: E402
from app import main as gateway                              # noqa: E402
from app.engine import engine_bridge                         # noqa: E402
from app.engine.ipc.protocol import NativeCoreUnavailable    # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

# the staging entry points the dispatch calls once a job is past its guards; each is replaced by a tripwire in the dispatch check
STAGING_ENTRY_POINTS = ("_native_wan22_prestage", "native_dit2d_prestage", "core_text_prestage", "hybrid_prestage",
                        "first_frame_pixels_prestage", "last_frame_pixels_prestage")

MAIN_SRC = (ROOT / "backend" / "app" / "main.py").read_text(encoding="utf-8")
BRIDGE_SRC = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
WORKER_SRC = (ROOT / "backend" / "app" / "engine" / "worker.py").read_text(encoding="utf-8")
# Z-380: the families that publish a sampler list (engine_bridge.FAMILY_SOLVERS). `h3_fl2va_w4a8` is not a key of
# `engine_bridge.FAMILY_SPECS` here (the w4a8 checkpoint is served by its own family row only where the tree defines one), so it
# publishes no list.
EXPECTED = ("wan22", "h3_fl2va", "h3_eros", "qwen21_base", "qwen21_noctq")
FAMILIES = list(engine_bridge.FAMILY_SPECS)


class Stop(Exception):
    """Raised by a stand-in the moment a dispatch goes past the line under test."""


def tripwire(name: str):
    """A stand-in for a staging entry point: reached, it stops the dispatch and names itself."""
    def stop(*args, **kw):
        raise Stop(f"the dispatch reached the staging entry point {name}")
    return stop



class Hybrid:
    mode = "hybrid"
    reason = "z380 probe"
    camera_motion = False

    def as_dict(self):
        return {"mode": self.mode, "reason": "z380 probe"}

    @property
    def hybrid_components(self):
        raise Stop("the dispatch went past the sampler guard into the core route's staging")


class Legacy:
    mode = "legacy"
    reason = "z380 probe"
    camera_motion = False
    hybrid_components = ()

    def as_dict(self):
        return {"mode": self.mode, "reason": "z380 probe"}


def top_level(src: str, names: tuple) -> str:
    """The source text of the top-level definitions and assignments called `names`, in file order ("" for names the text lacks)."""
    lines, out = src.splitlines(), []
    for node in ast.parse(src).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        if name in names:
            out.append("\n".join(lines[node.lineno - 1:node.end_lineno]))
    return "\n\n".join(out)


def function_node(src: str, name: str):
    return next(n for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)


def gate(fn, family: str, **kw):
    """None when the gate accepts the request, the 422's detail when it refuses; any other outcome raises."""
    try:
        fn(gateway.GenerateRequest(model_id=family, prompt="p", **kw), {"engine_family": family})
        return None
    except gateway.HTTPException as exc:
        assert exc.status_code == 422, exc.status_code
        return str(exc.detail)


def evaluate(main_src: str, bridge_src: str, worker_src: str | None = None) -> dict:
    """Every check, against the given texts of main.py, engine_bridge.py and worker.py (the worker's text is only read, never run), run inside
    the live modules' globals. {name: (ok, detail)}"""
    worker_src = WORKER_SRC if worker_src is None else worker_src
    out = {}

    def record(name, fn):
        try:
            ok, detail = fn()
        except Exception as exc:                 # a missing feature fails its check; it does not stop the probe
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        out[name] = (bool(ok), detail)

    bridge = dict(engine_bridge.__dict__)
    exec(compile(top_level(bridge_src, ("_H3_SOLVERS", "FAMILY_SOLVERS", "solver_choices", "stamp_solver_record", "family_catalog",
                                   "_dispatch_generate")),
                 "engine_bridge(z380)", "exec"), bridge)
    gate_ns = dict(gateway.__dict__)
    exec(compile(top_level(main_src, ("check_solver",)), "main(z380)", "exec"), gate_ns)
    table, chk = bridge.get("FAMILY_SOLVERS"), gate_ns.get("check_solver")

    def catalogue():
        return {row["family"]: row for row in bridge["family_catalog"]()}

    def a_recorded():
        # RECORDED, unqualified (handoff 2026-12-20): a list names what the legacy Python route could run. No route honours a choice
        # now (D) and the Studio hides the list on a core route (samplingChoice.ts). Published still; not a feature.
        listed = sorted(family for family, row in catalogue().items() if row["defaults"].get("solvers"))
        return True, f"defaults.solvers still published for {listed}; no route runs a sampler choice"

    def a_own_first():
        bad = []
        for family in EXPECTED:
            own = (engine_bridge.FAMILY_SPECS[family].get("gen_defaults") or {}).get("solver")
            first = table[family][0][0] if table.get(family) else None
            if first != own:
                bad.append(f"{family}: own {own!r}, first {first!r}")
        return not bad, ("the family's own sampler leads every list" if not bad else "; ".join(bad))

    def a_exact():
        got = sorted(family for family, row in catalogue().items() if row["defaults"].get("solvers"))
        return got == sorted(EXPECTED), f"publishing: {got}"

    def a_shape():
        bad, seen = [], 0
        for family, row in catalogue().items():
            own = (engine_bridge.FAMILY_SPECS[family].get("gen_defaults") or {}).get("solver")
            if own and row["defaults"].get("solver") != own:
                bad.append(f"{family}: defaults.solver is {row['defaults'].get('solver')!r}, not {own!r}")
            listed = row["defaults"].get("solvers")
            if listed is None:
                continue
            seen += 1
            values = [item.get("value") for item in listed]
            labels = [item.get("label") for item in listed]
            if (any(set(item) != {"value", "label"} for item in listed) or len(values) < 2 or len(set(values)) != len(values)
                    or any(not isinstance(v, str) or not v for v in values + labels)):
                bad.append(f"{family}: malformed rows {listed}")
        return seen > 0 and not bad, (f"{seen} lists, each of {{value, label}} rows; defaults.solver unchanged" if not bad else "; ".join(bad))

    def b_absent():
        refused = [family for family in FAMILIES if gate(chk, family) is not None]
        return not refused, f"{len(FAMILIES)} families, none refused" if not refused else f"refused: {refused}"

    def b_listed():
        refused = [(family, value) for family in EXPECTED for value, _label in table[family] if gate(chk, family, solver=value) is not None]
        return not refused, "every listed name is accepted" if not refused else f"refused: {refused}"

    def b_unlisted():
        bad = []
        for family in EXPECTED:
            detail = gate(chk, family, solver="er_sde")
            if detail is None or any(value not in detail for value, _label in table[family]) or "leave solver out" not in detail:
                bad.append(f"{family}: {detail!r}")
        return not bad, "an unlisted name is a 422 naming the list" if not bad else "; ".join(bad)

    def b_exact_words():
        cases = [("h3_eros", "Euler"), ("h3_eros", ""), ("h3_eros", " euler"), ("wan22", "UNIPC")]
        accepted = [case for case in cases if gate(chk, case[0], solver=case[1]) is None]
        return not accepted, "another case, a padded word and an empty word are refused" if not accepted else f"accepted: {accepted}"

    def b_no_list():
        others = [family for family in FAMILIES if family not in EXPECTED]
        bad = []
        for family in others:
            detail = gate(chk, family, solver="euler")
            if detail is None or "offers no sampler choice" not in detail:
                bad.append(f"{family}: {detail!r}")
        return bool(others) and not bad, (f"{len(others)} families with no list refuse any name" if not bad else "; ".join(bad))

    def b_length():
        try:
            gateway.GenerateRequest(model_id="h3_eros", prompt="p", solver="x" * 65)
        except ValidationError:
            return True, "65 characters are refused by the request type"
        return False, "a 65 character solver was accepted by the request type"

    def job_dict(req):
        node = next(n for n in ast.walk(function_node(main_src, "generate")) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict)
                    and any(isinstance(t, ast.Name) and t.id == "job" for t in n.targets))
        return eval(ast.get_source_segment(main_src, node.value), {"req": req, "job_id": "j380", "continue_source": None, "continue_path": None})

    def c_job():
        plain = job_dict(gateway.GenerateRequest(model_id="h3_eros", prompt="p"))
        chosen = job_dict(gateway.GenerateRequest(model_id="h3_eros", prompt="p", solver="res_multistep"))
        rest = {key: value for key, value in chosen.items() if key != "solver"}
        ok = "solver" not in plain and chosen.get("solver") == "res_multistep" and rest == plain
        return ok, f"no key: {len(plain)} fields, solver absent {'solver' not in plain}; with the key: solver {chosen.get('solver')!r}, the rest equal {rest == plain}"

    def c_gate_first():
        text = ast.get_source_segment(main_src, function_node(main_src, "generate"))
        at, worker = text.find("check_solver(req, entry)"), text.find("state.ensure_worker()")
        return at != -1 and worker != -1 and at < worker, f"check_solver at {at}, ensure_worker at {worker} in generate()"

    def dispatch(decision, **job_kw):
        events = []
        bridge["route_for"] = lambda *args, **kw: decision
        bridge["_job_shape"] = lambda job, family: {}
        bridge["_job_inputs"] = lambda job: {}
        for name in STAGING_ENTRY_POINTS:
            bridge[name] = tripwire(name)
        job = {"job_id": "j380", "model_id": "10eros_max_h3_fl2va-nvfp4-hq", "resolution": "640x384", **job_kw}
        try:
            return "returned", bridge["_dispatch_generate"](job, emit=events.append, core_capabilities={}), events
        except Stop as exc:
            return "went past the guard", str(exc), events
        except ValueError as exc:
            return "refused", str(exc), events
        except NativeCoreUnavailable as exc:      # a legacy decision ends the job here with the route's own reason
            return "ended", f"{type(exc).__name__}: {exc}", events

    def d_guard():
        how, text, events = dispatch(Hybrid(), solver="res_multistep")
        core = (how == "refused" and "'res_multistep'" in text and "hybrid" in text and "leave solver out" in text
                and [e["event"] for e in events] == ["route_selected"])
        detail = f"core route + a named sampler: {how}; {text!r}"
        legacy = []
        for named in ({}, {"solver": "res_multistep"}):
            how, text, events = dispatch(Legacy(), **named)
            legacy.append(how == "ended" and text == "NativeCoreUnavailable: z380 probe"
                          and [e["event"] for e in events] == ["route_selected"])
        return core and all(legacy), detail + f"; a legacy decision ends the job, none named / a name: {legacy}"

    def e_stamp_values():
        stamp = bridge["stamp_solver_record"]
        named, plain, empty, no_job = {"a": 1}, {"a": 1}, {"a": 1}, {"a": 1}
        got = [stamp(named, {"solver": "euler"}) is named and named == {"a": 1, "solver": "euler"},
               stamp(plain, {}) is plain and plain == {"a": 1, "solver": None},
               stamp(empty, {"solver": ""}) is empty and empty == {"a": 1, "solver": None},
               stamp(no_job, None) is no_job and no_job == {"a": 1, "solver": None}]
        return all(got), f"a named sampler rides the result; none named, an empty word and a job that is no dict give None: {got}"

    def e_stamp_not_a_dict():
        stamp = bridge["stamp_solver_record"]
        listed = []
        got = [stamp(None, {"solver": "euler"}) is None, stamp(listed, {"solver": "euler"}) is listed and listed == []]
        return all(got), f"a result that is not a dict comes back as it was: {got}"

    def e_seam():
        calls = sorted((c.lineno, c.col_offset, c.func.attr, [getattr(a, "id", None) for a in c.args]) for c in ast.walk(ast.parse(worker_src))
                       if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr.startswith("stamp_"))
        names = [call[2] for call in calls]
        ours = [call for call in calls if call[2] == "stamp_solver_record"]
        ok = (len(ours) == 1 and ours[0][3] == ["result", "job"] and "stamp_preset_record" in names and "stamp_attention_record" in names
              and names.index("stamp_preset_record") < names.index("stamp_solver_record") < names.index("stamp_attention_record"))
        return ok, f"the worker's stamp calls in file order: {names}"

    record("a_recorded_unqualified", a_recorded)
    record("a_own_sampler_first", a_own_first)
    record("a_exactly_these_families", a_exact)
    record("a_row_shape", a_shape)
    record("b_absent_is_accepted", b_absent)
    record("b_listed_is_accepted", b_listed)
    record("b_unlisted_is_a_422", b_unlisted)
    record("b_exact_words", b_exact_words)
    record("b_no_list_refuses_any_name", b_no_list)
    record("b_length_is_bounded", b_length)
    record("c_job_dict", c_job)
    record("c_gate_before_the_worker", c_gate_first)
    record("d_refused_before_staging", d_guard)
    record("e_stamp_values", e_stamp_values)
    record("e_stamp_leaves_what_is_not_a_dict", e_stamp_not_a_dict)
    record("e_worker_stamps_at_the_seam", e_seam)
    return out


MUTANTS = [
    # name, text, anchor (must occur once), replacement, the check that must turn red
    ("gate_not_called", "main", "check_solver(req, entry)", "(req, entry)", "c_gate_before_the_worker"),
    ("job_always_carries_solver", "main", '**({"solver": req.solver} if req.solver else {}),', '"solver": req.solver,', "c_job_dict"),
    ("case_insensitive_gate", "main", "if req.solver not in offered:", "if req.solver.lower() not in offered:", "b_exact_words"),
    ("guard_removed", "bridge", 'if job.get("solver"):', "if False:", "d_refused_before_staging"),
    ("extra_family_lists", "bridge", '"h3_fl2va": _H3_SOLVERS,', '"ltx25_distilled": _H3_SOLVERS, "h3_fl2va": _H3_SOLVERS,', "a_exactly_these_families"),
    ("own_sampler_not_first", "bridge", '"wan22": (("unipc", "unipc"), ("euler", "euler"),', '"wan22": (("euler", "euler"), ("unipc", "unipc"),',
     "a_own_sampler_first"),
    ("stamp_ignores_the_job", "bridge", 'result["solver"] = (job.get("solver") if isinstance(job, dict) else None) or None',
     'result["solver"] = None', "e_stamp_values"),
    ("stamp_dropped_at_the_seam", "worker", "engine_bridge.stamp_solver_record(result, job)", "pass", "e_worker_stamps_at_the_seam"),
]


def main() -> int:
    passed = failed = 0
    for name, (ok, detail) in evaluate(MAIN_SRC, BRIDGE_SRC).items():
        passed, failed = passed + ok, failed + (not ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  -- {detail}")
    print(f"[{passed} PASS / {failed} FAIL]")
    survived = 0
    for name, which, anchor, replacement, trips in MUTANTS:
        src = {"main": MAIN_SRC, "bridge": BRIDGE_SRC, "worker": WORKER_SRC}[which]
        if src.count(anchor) != 1:
            print(f"[MUTANT NOT BUILT] {name}: the anchor occurs {src.count(anchor)} times in {which}, not once")
            survived += 1
            continue
        mutated = src.replace(anchor, replacement)
        result = (evaluate(mutated, BRIDGE_SRC, WORKER_SRC) if which == "main" else evaluate(MAIN_SRC, mutated, WORKER_SRC) if which == "bridge"
                  else evaluate(MAIN_SRC, BRIDGE_SRC, mutated))
        if result.get(trips, (True, ""))[0]:
            print(f"[MUTANT SURVIVED] {name}: {trips} stayed green")
            survived += 1
        else:
            print(f"[MUTANT caught] {name} -> {trips}")
    print(f"[{len(MUTANTS) - survived} of {len(MUTANTS)} mutants caught]")
    return 1 if failed or survived else 0


if __name__ == "__main__":
    sys.exit(main())
