#!/usr/bin/env python
"""Z-834 scope: what of "h3_eros NVFP4 + Veda closure" is already in the tree, and what is not.

The card says the NVFP4-HQ transformer and the Veda predictor kernels "exist in the core
(h3_transformer.cpp, h3_veda.cpp)" and that only a manifest, a qualification claim and a route
entry are missing. Half of that is true. This probe separates the two halves at the current
head, so the row can say which one is closed and which one is not:

  PINS  (must hold; a drift here is a regression in the Veda path this card leans on)
    P1  native/core/src/h3_veda.cpp exists and is a predictor-selected sparse module
    P2  h3_pipeline.cpp maps the word "veda" onto AttentionChoice::Veda
    P3  ipc_engine.cpp declares the "veda" capability only when the build carries the module
    P4  ipc_engine.cpp refuses an unbuildable "veda" instead of falling back silently
    P5  the receipt words veda_predictor as "native" when it ran and "not_used" when it did not
    P6  backend config maps h3_eros's automatic attention to veda
    P7  a family is mapped to veda only when it ships its own veda_predictor file: FAMILY_SPECS names the file for every
        such family, and h3_eros's native manifest hands it to the core (the Python loader's gate went with the loader)
    P8  the Veda reference-budget gate (Z-623) this card's qualification would extend is in ci_check

  MEASURED (printed, never asserted: these are the card's remaining work, not a pass/fail)
    M1  does native/manifests/h3_eros.json exist
    M2  does native_routes.json carry an h3_eros entry
    M3  how many FP4 symbols the native core carries (NVFP4-HQ dequant is the card's other half)

P8 is the pin that keeps this file honest over time: if the Veda budget gate leaves the gate set, the
"already closed" half stops being watched and this probe says so instead of printing a stale PASS.

Mutants (`--mutants`) each break one pin in an in-memory copy of the text and require that pin to
read red, so a pin that cannot fail is caught here rather than in a receipt nobody re-reads.

CPU only: reads source and tracked config, writes nothing, starts no worker, needs no card.
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CHECKS: list[tuple[str, bool, str]] = []


def pin(name: str, ok: bool, why: str) -> None:
    CHECKS.append((name, ok, why))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {why}")


def _spec_entry(bridge: str, family: str, table: int) -> str:
    """FAMILY_SPECS[family] as source text: from the family's own key to the next family's key (same indentation)."""
    start = bridge.find(f'"{family}": {{', table)
    if start < 0:
        return ""
    nxt = re.compile(r'\n    "[\w.]+": \{').search(bridge, start + 1)
    return bridge[start:] if nxt is None else bridge[start:nxt.start()]


def read(rel: str) -> str:
    path = ROOT / rel
    if not path.is_file():
        return ""
    return io.open(path, encoding="utf-8", errors="replace").read()


def check_pins(sources: dict[str, str] | None = None) -> None:
    """Evaluate the eight pins against the tree (or against mutant text supplied by --mutants)."""
    CHECKS.clear()
    src = sources if sources is not None else {
        "veda": read("native/core/src/h3_veda.cpp"),
        "pipeline": read("native/core/src/h3_pipeline.cpp"),
        "ipc": read("native/core/src/ipc_engine.cpp"),
        "config": read("backend/app/config.py"),
        "bridge": read("backend/app/engine/engine_bridge.py"),
        "manifest": read("native/manifests/h3_eros.json"),
        "ci": read("tools/ops/ci_check.py"),
    }

    veda = src["veda"]
    pin("P1 h3_veda.cpp is the predictor-selected sparse module",
        bool(veda) and "advise" in veda and "Veda" in veda,
        "the file exists and offers advise(), the call the pipeline makes to score key tiles"
        if veda else "native/core/src/h3_veda.cpp is missing: the Veda kernel this card relies on is gone")

    pipeline = src["pipeline"]
    pin("P2 h3_pipeline maps the word veda onto AttentionChoice::Veda",
        'if (text == "veda") return AttentionChoice::Veda;' in pipeline,
        "the pipeline's own parser still names the mode"
        if 'if (text == "veda") return AttentionChoice::Veda;' in pipeline
        else "the pipeline no longer turns the request's 'veda' into the Veda choice")

    ipc = src["ipc"]
    pin("P3 ipc declares veda only when the build carries the sparse module",
        'if (declares("veda")) return h3::AttentionChoice::Veda;' in ipc
        and "h3_sparse_attention" in ipc,
        "the capability row is derived from the build, not from a constant"
        if 'if (declares("veda")) return h3::AttentionChoice::Veda;' in ipc
        else "ipc_engine.cpp no longer derives the veda capability from the build")

    pin("P4 ipc refuses an unbuildable veda instead of falling back",
        "asked for and this core has no sparse attention module" in ipc
        and "there is no silent fallback" in ipc,
        "the refusal names the missing module and forbids the silent fallback"
        if "there is no silent fallback" in ipc
        else "the 'no silent fallback' refusal is gone: a request could be downgraded without a word")

    pin("P5 the receipt words veda_predictor native/not_used",
        'w.key("veda_predictor").value(veda ? "native" : "not_used");' in ipc,
        "the receipt says which attention actually ran"
        if 'w.key("veda_predictor").value(veda ? "native" : "not_used");' in ipc
        else "the receipt stopped distinguishing the learned sparse module from the dense one")

    config = src["config"]
    pin("P6 config maps h3_eros automatic attention to veda",
        re.search(r'ATTENTION_FAMILY_AUTO\s*=\s*\{[^}]*"h3_eros":\s*"veda"', config, re.S) is not None,
        "the family's own default is the learned sparse path"
        if re.search(r'ATTENTION_FAMILY_AUTO\s*=\s*\{[^}]*"h3_eros":\s*"veda"', config, re.S)
        else "h3_eros no longer defaults to veda: the card's premise about its attention is stale")

    # the Python loader that gated veda on spec["files"] by hand is deleted (handoff 2026-12-20); the rule itself stands:
    # a family config maps to veda names its predictor file in FAMILY_SPECS (the prewarm reads it, the catalogue names it),
    # and the native manifest hands the file to the core, which refuses a veda it cannot run (P4)
    bridge = src["bridge"]
    auto = re.search(r"ATTENTION_FAMILY_AUTO\s*=\s*\{([^}]*)\}", config, re.S)
    veda_families = re.findall(r'"([\w.]+)"\s*:\s*"veda"', auto.group(1)) if auto else []
    table = bridge.find("FAMILY_SPECS")
    missing = [family for family in veda_families if not re.search(
        r'"veda_predictor"\s*:\s*"[^"]+\.safetensors"', _spec_entry(bridge, family, table))]
    manifest_predictor = re.search(r'"id"\s*:\s*"veda_predictor"\s*,\s*"path"\s*:\s*"[^"]+\.safetensors"', src["manifest"]) is not None
    pin("P7 a family is mapped to veda only when it ships its predictor file",
        bool(veda_families) and not missing and manifest_predictor,
        f"{', '.join(veda_families)}: each names its predictor file in FAMILY_SPECS; h3_eros's manifest hands it to the core"
        if veda_families and not missing and manifest_predictor
        else f"no predictor file for {missing or 'any veda family'}."
             f"{'' if manifest_predictor else ' h3_eros\'s manifest no longer names its veda_predictor file.'}")

    ci = src["ci"]
    gated = [name for name in ("probe_z623_veda_budget.py", "probe_sparse_gate.py") if name in ci]
    pin("P8 the Veda reference-budget gate is registered in ci_check",
        "probe_z623_veda_budget.py" in ci,
        f"Z-623's reference-budget probe is in the gate set{f' (with {gated[1]})' if len(gated) > 1 else ''}"
        if "probe_z623_veda_budget.py" in ci
        else "probe_z623_veda_budget.py left ci_check: the Veda budget this card qualifies is unwatched again")


def measure_gaps() -> None:
    """Print the card's remaining work. These are not assertions: the card is open while they hold."""
    manifest = ROOT / "native" / "manifests" / "h3_eros.json"
    routes = read("backend/app/engine/ipc/native_routes.json")
    print(f"[GAP] M1 native/manifests/h3_eros.json: {'present' if manifest.is_file() else 'MISSING'} "
          f"(the family has no manifest, so zethus-core cannot be handed its files)")
    print(f"[GAP] M2 native_routes.json h3_eros entries: {routes.count('h3_eros')} "
          f"({'routed' if 'h3_eros' in routes else 'not routed: every Eros job still runs on the legacy worker'})")
    fp4 = 0
    where: list[str] = []
    for path in (ROOT / "native").rglob("*"):
        if path.is_file() and path.suffix in {".cpp", ".hpp", ".h", ".cu", ".hip"}:
            text = io.open(path, encoding="utf-8", errors="replace").read()
            hits = len(re.findall(r"\bfp4|nvfp4|FP4|NVFP4", text))
            if hits:
                fp4 += hits
                where.append(f"{path.relative_to(ROOT).as_posix()} ({hits})")
    decode = (ROOT / "native" / "formats" / "src" / "nvfp4.cpp").is_file()
    print(f"[GAP] M3 FP4 references under native/: {fp4} in {len(where)} file(s)"
          + (f" - {', '.join(where[:4])}" if where else ""))
    print(f"[GAP] M3b the host NVFP4 decode (native/formats/src/nvfp4.cpp): {'present' if decode else 'MISSING'} "
          + ("- so the card's transformer half is decode + plumbing, not new kernels" if decode
             else "- the decode the card calls a kernel to reuse is not in the tree"))


MUTANTS = (
    ("P2", "pipeline", 'if (text == "veda") return AttentionChoice::Veda;',
     'if (text == "veda") return AttentionChoice::Sdpa;'),
    ("P4", "ipc", "there is no silent fallback", "it falls back quietly"),
    ("P5", "ipc", 'w.key("veda_predictor").value(veda ? "native" : "not_used");',
     'w.key("veda_predictor").value("native");'),
    ("P6", "config", '"h3_eros": "veda"', '"h3_eros": "vsa"'),
    ("P7", "bridge", '"veda_predictor": "minimax_h3/minimax_h3_t2va_veda_predictor_int8_convrot.safetensors"',
     '"veda_predictor_file": "minimax_h3/minimax_h3_t2va_veda_predictor_int8_convrot.safetensors"'),
    ("P8", "ci", "probe_z623_veda_budget.py", "probe_z623_budget_retired.py"),
)


def run_mutants() -> int:
    """Each mutant must turn its own pin red and leave the others alone."""
    base = {
        "veda": read("native/core/src/h3_veda.cpp"),
        "pipeline": read("native/core/src/h3_pipeline.cpp"),
        "ipc": read("native/core/src/ipc_engine.cpp"),
        "config": read("backend/app/config.py"),
        "bridge": read("backend/app/engine/engine_bridge.py"),
        "manifest": read("native/manifests/h3_eros.json"),
        "ci": read("tools/ops/ci_check.py"),
    }
    check_pins(base)
    if not all(ok for _, ok, _ in CHECKS):
        print("[FAIL] the clean tree is already red: fix the pins before judging the mutants")
        return 1

    failures = 0
    for name, key, old, new in MUTANTS:
        mutant = dict(base)
        if old not in mutant[key]:
            print(f"[FAIL] mutant {name}: the pinned text is not in {key} any more, so the mutant is vacuous")
            failures += 1
            continue
        # every occurrence: a pin is often satisfied by one of several mentions (P4's refusal line and its
        # callers, P8's list entry), and replacing only the first leaves the pin green for the wrong reason
        mutant[key] = mutant[key].replace(old, new)
        buf = io.StringIO()
        stdout, sys.stdout = sys.stdout, buf
        try:
            check_pins(mutant)
        finally:
            sys.stdout = stdout
        verdict = dict((n.split(" ", 1)[1] if " " in n else n, ok) for n, ok, _ in CHECKS)
        hit = [ok for n, ok, _ in CHECKS if n.startswith(name + " ")]
        others = [ok for n, ok, _ in CHECKS if not n.startswith(name + " ")]
        killed = hit and not hit[0]
        if killed and all(others):
            print(f"[PASS] mutant {name}: the pin reads red and the other {len(others)} stay green")
        else:
            print(f"[FAIL] mutant {name}: the pin read {'green' if hit and hit[0] else 'no-pin'} "
                  f"({'other pins drifted too' if not all(others) else 'no drift'})")
            failures += 1
    if failures:
        print(f"{failures} of {len(MUTANTS)} mutants were not killed")
        return 1
    print(f"{len(MUTANTS)}/{len(MUTANTS)} mutants killed")
    return 0


def main(argv: list[str]) -> int:
    if "--mutants" in argv:
        return run_mutants()
    check_pins()
    measure_gaps()
    bad = [name for name, ok, _ in CHECKS if not ok]
    print()
    if bad:
        print(f"{len(bad)} of {len(CHECKS)} pins failed: {', '.join(bad)}")
        return 1
    print(f"{len(CHECKS)}/{len(CHECKS)} pins hold: the Veda half of Z-834 is closed in the tree; the manifest, "
          "the route entry and the NVFP4 path are the open half (see the GAP lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
