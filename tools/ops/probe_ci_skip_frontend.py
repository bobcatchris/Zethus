#!/usr/bin/env python
"""Z-660: ``ci_check.py --skip-frontend`` skips stage 1 (the frontend build and typecheck) and nothing else.

Stage 6 (the node behaviour probes) reads backend sources as well as ``frontend/`` (``probe_attention_telemetry_ui.mjs`` pins the
catalogue literal in ``backend/app/engine/engine_bridge.py``). ``land.py`` passes ``--skip-frontend`` for a slice that touches nothing
under ``frontend/``, and until Z-660 the flag also skipped stage 6, so a backend-only slice could turn a node probe red without the gate
saying so (the Z-642 landings, receipt ``20261106-113652_land_Z-641_c08f687.json``).

What this runs (CPU only, no process, no network, nothing under ``frontend/``):
  The real ``ci_check.main()`` with every one of its fifteen stage functions replaced by a recorder, so the question asked is which
  stages main() calls and how it turns their answers into an exit code, not whether the stages themselves pass.
  S1  with the flag: stage 1 is not called, stage 6 is, and every other stage is, exit 0.
  S2  without the flag: all fifteen are called, exit 0.
  S3  with the flag and stage 6 answering False: exit 1 and the verdict says RED (a red node probe is not lost under the flag).
  S4  with the flag and stage 1 answering False: stage 1 is never called, so the exit stays 0 (the flag is the only way stage 1 is skipped).
  S5  without the flag and stage 1 answering False: exit 1.
  S6  the green verdict names what the flag skipped: "stage 1 skipped", not "stages 1 and 6".
  S7  an unknown argument exits 2 and the usage text says stage 6 always runs.
  S8  the stage list: main() calls exactly the fifteen functions this probe names (a sixteenth stage added without this probe knowing it
      is a failure, so the probe cannot go stale silently).
Then six mutants of ci_check.py, each built by one counted text edit of the file under test, each of which must turn at least one
check above red:
  M1  stage 6 skipped again under the flag (the pre-Z-660 branch restored)
  M2  the flag skips nothing (stage 1 runs under it)
  M3  stage 6's answer dropped from the verdict (a red node probe cannot fail the gate)
  M4  the flag also skips stage 5, the desktop isolation (a different stage lost under the flag)
  M5  the green verdict text says "stages 1 and 6 skipped" again
  M6  stage 6 runs only without the flag, by a conditional on a different spelling (``not skip_frontend``)

  python tools/ops/probe_ci_skip_frontend.py                 the checks on the real file, then the six mutants
  python tools/ops/probe_ci_skip_frontend.py --file PATH     the same on another copy of ci_check.py
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

STAGES = [
    ("check_frontend", 1), ("check_backend", 2), ("check_brand_purity", 3), ("check_memory_profile", 4),
    ("check_desktop_isolation", 5), ("check_node_probes", 6), ("check_undefined_names", 7), ("check_runner_live_drive", 8),
    ("check_powershell_automatic_vars", 9), ("check_launcher_machine_paths", 10), ("check_thread_internal_names", 11),
    ("check_cmdq_reader_exit", 12), ("check_hybrid_prestage", 13), ("check_native_suite", 14), ("check_gateway_pins", 15),
]
STAGE1, STAGE6 = "check_frontend", "check_node_probes"

RESULTS: list[tuple[str, bool, str]] = []


def holds(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    return bool(ok)


def load_module(path: Path, tag: str):
    spec = importlib.util.spec_from_file_location(f"ci_check_under_test_{tag}", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_main(mod, argv: list[str], answers: dict[str, bool] | None = None) -> dict:
    """Run mod.main() with every stage replaced by a recorder; return what was called, the exit code and the output."""
    answers = answers or {}
    called: list[str] = []
    saved_attrs, saved_argv = {}, sys.argv
    for fn, _n in STAGES:
        saved_attrs[fn] = getattr(mod, fn, None)

        def make(name):
            def stage(*_a, **_k):
                called.append(name)
                return answers.get(name, True)
            return stage
        setattr(mod, fn, make(fn))
    sys.argv = ["ci_check.py"] + argv
    out = io.StringIO()
    code = None
    try:
        with contextlib.redirect_stdout(out):
            try:
                mod.main()
                code = 0
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        sys.argv = saved_argv
        for fn, orig in saved_attrs.items():
            if orig is not None:
                setattr(mod, fn, orig)
    return {"called": called, "code": code, "out": out.getvalue()}


def run_checks(mod, label: str) -> None:
    every = [fn for fn, _n in STAGES]
    r = run_main(mod, ["--skip-frontend"])
    holds(f"{label}S1 with the flag: stage 1 not called, stage 6 called, the other thirteen called, exit 0",
          STAGE1 not in r["called"] and STAGE6 in r["called"] and sorted(r["called"]) == sorted(set(every) - {STAGE1}) and r["code"] == 0,
          f"called={len(r['called'])} stage1={STAGE1 in r['called']} stage6={STAGE6 in r['called']} code={r['code']}")
    r = run_main(mod, [])
    holds(f"{label}S2 without the flag: all fifteen called, exit 0",
          sorted(r["called"]) == sorted(every) and r["code"] == 0, f"called={len(r['called'])} code={r['code']}")
    r = run_main(mod, ["--skip-frontend"], {STAGE6: False})
    holds(f"{label}S3 with the flag and stage 6 red: exit 1 and RED",
          r["code"] == 1 and "[VERDICT: RED]" in r["out"], f"code={r['code']} red={'[VERDICT: RED]' in r['out']}")
    r = run_main(mod, ["--skip-frontend"], {STAGE1: False})
    holds(f"{label}S4 with the flag, stage 1 would answer False: it is not called, exit 0",
          STAGE1 not in r["called"] and r["code"] == 0, f"stage1_called={STAGE1 in r['called']} code={r['code']}")
    r = run_main(mod, [], {STAGE1: False})
    holds(f"{label}S5 without the flag and stage 1 red: exit 1", r["code"] == 1, f"code={r['code']}")
    r = run_main(mod, ["--skip-frontend"])
    holds(f"{label}S6 the green verdict names stage 1 only",
          "[VERDICT: GREEN]" in r["out"] and "stage 1 skipped" in r["out"] and "stages 1 and 6" not in r["out"],
          f"verdict line: {[l for l in r['out'].splitlines() if 'VERDICT' in l]}")
    r = run_main(mod, ["--bogus"])
    holds(f"{label}S7 an unknown argument exits 2 and the usage says stage 6 always runs",
          r["code"] == 2 and "stage 6" in r["out"] and "always runs" in r["out"], f"code={r['code']}")
    src = Path(mod.__file__).read_text(encoding="utf-8")
    body = src[src.index("def main():"):]
    named = set(re.findall(r"\b(check_[a-z_0-9]+)\(\)", body))
    holds(f"{label}S8 main() calls exactly the fifteen stage functions this probe names",
          named == set(every), f"unnamed in probe: {sorted(named - set(every))}; missing from main: {sorted(set(every) - named)}")


def mutate(src: str, old: str, new: str) -> str:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"[probe error] mutant anchor found {n} times, not once: {old[:70]!r}")
    return src.replace(old, new)


def mutants(src: str) -> list[tuple[str, str]]:
    return [
        ("M1 stage 6 skipped again under the flag",
         mutate(src, "    n_ok = check_node_probes()\n",
                "    if skip_frontend:\n        n_ok = True\n    else:\n        n_ok = check_node_probes()\n")),
        ("M2 the flag skips nothing",
         mutate(src, "    if skip_frontend:\n        print(\"\\n--- [1/15]", "    if False:\n        print(\"\\n--- [1/15]")),
        ("M3 stage 6's answer dropped from the verdict",
         mutate(src, "and d_ok and n_ok and u_ok", "and d_ok and u_ok")),
        ("M4 the flag also skips stage 5",
         mutate(src, "    d_ok = check_desktop_isolation()\n",
                "    d_ok = True if skip_frontend else check_desktop_isolation()\n")),
        ("M5 the green verdict says stages 1 and 6 skipped",
         mutate(src, "(\" (stage 1 skipped by --skip-frontend)\" if skip_frontend else \"\")",
                "(\" (stages 1 and 6 skipped by --skip-frontend)\" if skip_frontend else \"\")")),
        ("M6 stage 6 only without the flag, spelled differently",
         mutate(src, "    n_ok = check_node_probes()\n",
                "    n_ok = check_node_probes() if not skip_frontend else True\n")),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "tools" / "ops" / "ci_check.py"))
    args = ap.parse_args()
    path = Path(args.file).resolve()
    src = path.read_text(encoding="utf-8")

    run_checks(load_module(path, "real"), "")
    killed: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory(prefix="probe_ci_skip_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None) as tmp:
        for i, (name, text) in enumerate(mutants(src)):
            p = Path(tmp) / f"ci_check_m{i + 1}.py"
            p.write_text(text, encoding="utf-8")
            before = len(RESULTS)
            try:
                run_checks(load_module(p, f"m{i + 1}"), f"[{name.split()[0]}] ")
            except SystemExit:
                raise
            except Exception as exc:                      # a mutant that cannot even run is a kill, stated as such
                holds(f"[{name.split()[0]}] the mutant ran", False, f"{type(exc).__name__}: {exc}")
            red = [r for r in RESULTS[before:] if not r[1]]
            killed.append((name, bool(red)))
            # the mutant's own checks are expected to fail somewhere; they are not failures of the probe, so take them out of the tally
            del RESULTS[before:]
            holds(f"mutant {name}: at least one check goes red", bool(red), f"{len(red)} check(s) red" if red else "SURVIVED")
    fails = [r for r in RESULTS if not r[1]]
    for name, ok, detail in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail and not ok else ""))
    print(f"\n{len(RESULTS) - len(fails)} PASS / {len(fails)} FAIL; {sum(1 for _n, k in killed if k)} of {len(killed)} mutants killed")
    print("[VERDICT: GREEN]" if not fails else "[VERDICT: RED]")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
