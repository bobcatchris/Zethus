"""Z-587 mutants for the G11 amendment (the MIOpen noise class and the window list): each guard of tools/ops/proof_gates/g11_log_hygiene.py is
switched off in turn and the fixture or self-test line that guards it MUST turn red. A real Traceback must still read RED with the class on.
Usage: python -B tools/ops/probe_g11_amend_mutants.py   (CPU only; exit 0 when the clean file passes and every mutant is caught)."""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from tools.ops.probe_proof_gates import run_fixtures_for_module  # noqa: E402

SRC = ROOT / "tools" / "ops" / "proof_gates" / "g11_log_hygiene.py"
NAME = "tools.ops.proof_gates.g11_log_hygiene"


def load(text: str, tag: str):
    """Compile `text` as the g11 module (a fresh module object each time; nothing is written to disk)."""
    spec = importlib.util.spec_from_file_location(f"{NAME}_{tag}", SRC)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "tools.ops.proof_gates"
    sys.modules[f"{NAME}_{tag}"] = mod
    exec(compile(text, str(SRC), "exec"), mod.__dict__)
    return mod


def fixture_ctx(console_path_lines):
    """The window-list self-test's context: the four console logs sit under the fixture directory, which is this
    run's shared root. Built here, not in the gate, so the Z-563 hermetic pin (probe_proof_gates.hermetic_pin_failures,
    which scans proof_gates/*.py for shared_root text) sees gate code with no root of its own."""
    import tools.ops.proof_gates.bridge_fixtures as bf
    from tools.ops.proof_gates.context import make_context

    return make_context(receipt_items=[], since=0.0, shared_root=bf.FIX_DIR, console_path_lines=console_path_lines)


def reds(mod) -> set[str]:
    """Names of the fixtures that fail, plus 'self_test:<label>' for each self-test line that fails."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_fixtures_for_module(mod, verbose=True)
    out = set(re.findall(r"\[FAIL\] (\S+?):", buf.getvalue()))
    for f in mod.self_test(fixture_ctx):
        out.add("self_test:" + f.split(":", 1)[0])
    return out


MUTANTS = [
    ("every MIOpen error counts as noise", "        if noise_name is not None:\n",
     "        if noise_name is not None or FORBIDDEN_PATTERNS[3][1].search(line):\n",
     ["red_miopen_error", "red_noise_class_is_pinned_to_its_solver", "red_noise_class_is_pinned_to_its_exception"]),
    ("a noise line ends the scan of its log (a Traceback after it is never read)", "            miopen_noise[noise_name] += 1\n            continue\n",
     "            miopen_noise[noise_name] += 1\n            break\n",
     ["red_a_real_traceback_beside_miopen_noise", "red_the_launcher_error_beside_miopen_noise"]),
    ("the Traceback row can no longer read RED", '            verdict="GREEN" if total_tracebacks == 0 else "RED",\n',
     '            verdict="GREEN",\n',
     ["red_traceback_found", "red_a_real_traceback_beside_miopen_noise"]),
    ("the noise is dropped silently (not counted, not printed)", "            total_noise[noise_name] += n\n",
     "            pass\n",
     ["green_miopen_heuristic_noise_is_a_named_counted_class"]),
    ("the file name of the pin is any arch", '_MIOPEN_HEUR_FILE = r"gfx1100_',
     '_MIOPEN_HEUR_FILE = r"gfx\\d+_',
     ["red_noise_class_is_pinned_to_its_arch"]),
    ("the source line of the first pattern is any line", 'r"63\\] Could not open metadata file: "',
     'r"\\d+\\] Could not open metadata file: "',
     ["red_noise_class_is_pinned_to_its_source_line"]),
    ("a named log the listing lacks is skipped silently", "    return picked, [w for w, lw in zip(wanted, low) if lw not in have]\n",
     "    return picked, []\n",
     ["self_test:an unlisted name reads NO RECEIPT and is named", "self_test:a window of only unlisted names reads NO RECEIPT"]),
    ("the window list is ignored", "    low = [w.lower() for w in wanted]\n",
     "    return list(entries), []\n",
     ["self_test:a window of the clean and the noisy log reads GREEN", "self_test:the environment window reads GREEN",
      "self_test:full path and name match, listing order kept"]),
]


def main() -> int:
    text = SRC.read_text(encoding="utf-8").replace("\r\n", "\n")
    clean = reds(load(text, "clean"))
    ok = not clean
    print(f"[{'PASS' if not clean else 'FAIL'}] the clean file: fixtures and self-test red = {sorted(clean)}")
    for label, old, new, guards in MUTANTS:
        n = text.count(old)
        if n != 1:
            print(f"[FAIL] MUTANT [{label}] anchor occurs {n} times, not once")
            ok = False
            continue
        bad = reds(load(text.replace(old, new), "m"))
        missed = [g for g in guards if g not in bad]
        caught = not missed
        ok &= caught
        print(f"[{'PASS' if caught else 'FAIL'}] MUTANT [{label}] turns red: {sorted(bad)}" + (f"   NOT red: {missed}" if missed else ""))
    print("ALL MUTANTS CAUGHT" if ok else "A MUTANT SURVIVED OR THE CLEAN FILE IS RED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
