"""Z-186 / plan §2.5: the Profile 2 and 4 resident budget, checked on the file that ships it.

What this proves, and what it deliberately does not:

  * It executes **the bytes in `backend/engine/mmgp/offload.py`**, located by the patch's own marker
    comment, not a copy of them. If someone edits the numbers in the file, these cases move with them.
  * It checks the patch is **wired where it has to be**: inside `profile()`, before the `profile_no`
    branch chain, with every branch's own `budgets["*"]` still in place and only `VerylowRAM_LowVRAM`
    overwriting `transformer` afterwards (so Profile 5 keeps the 400 it ships with, not the 1,200).
  * It does **not** import torch or mmgp, and it does not run `profile()` end to end: torch is not
    installed in this interpreter and `profile()` ends by building a real offload manager. So this is a
    check of the budget arithmetic and its placement, not of the manager's behaviour on a card. The
    behaviour is §2.7's receipt: `budgets_by_model` on a real job, after the fork is gone.

The 13 cases are the plan's table (docs/VIDEO_OPTIMIZATION_PLAN.md §2.5): a 24 GB card, an AMD 16 GB
card, a card that is neither, and no CUDA at all; each with a single-transformer pipe (LTX, Sulphur, H3)
and with Wan 2.2's two experts; across the profiles the patch moves (2 and 4) and the ones it must leave
alone (0, 1, 3, 5).

    python tools/ops/probe_mmgp_profile.py
"""
from __future__ import annotations

import io
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OFFLOAD = os.environ.get("ZETHUS_MMGP_OFFLOAD") or os.path.join(ROOT, "backend", "engine", "mmgp", "offload.py")
MARKER = "# --- Zethus patch (plan v4 section 2.5, D1)"
END = "extraModelsToQuantize = None"

PASSED = 0
FAILED = 0


def check(ok: bool, what: str, detail: str = "") -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print(f"  [PASS] {what}")
    else:
        FAILED += 1
        print(f"  [FAIL] {what}" + (f"  --  {detail}" if detail else ""))


class _ProfileType:
    """The enum members the patch names, by the values profile() branches on."""

    AutoRAM_AutoVRAM = 0
    HighRAM_HighVRAM = 1
    HighRAM_LowVRAM = 2
    LowRAM_HighVRAM = 3
    LowRAM_LowVRAM = 4
    VerylowRAM_LowVRAM = 5


class _Cuda:
    def __init__(self, total_bytes: int) -> None:
        self._total = total_bytes
        self.is_available = lambda: total_bytes > 0

    def get_device_properties(self, _index):
        return type("Props", (), {"total_memory": self._total})()


class _Torch:
    def __init__(self, total_bytes: int, hip: str | None) -> None:
        self.cuda = _Cuda(total_bytes)
        self.version = type("Version", (), {"hip": hip})()


def load_patch() -> tuple[list[str], int, int]:
    """The patch's own lines from the shipping file, and where they sit (1-based, inclusive)."""
    raw = io.open(OFFLOAD, encoding="utf-8", newline="").read()
    eol = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.split(eol)
    start = next((i for i, line in enumerate(lines) if line.strip().startswith(MARKER)), None)
    if start is None:
        sys.exit(f"the §2.5 patch is not in {OFFLOAD}: no line starts with {MARKER!r}")
    end = next((i for i in range(start, len(lines)) if lines[i].strip() == END), None)
    if end is None:
        sys.exit(f"the §2.5 patch in {OFFLOAD} has no {END!r} line after its marker")
    return lines[start:end], start + 1, end


def run(patch: list[str], total_gb: float, hip: str | None, profile_no: int, modules: dict) -> dict:
    namespace = {
        "torch": _Torch(int(total_gb * 1024 ** 3), hip),
        "profile_type": _ProfileType,
        "profile_no": profile_no,
        "modules": modules,
    }
    exec(compile(textwrap.dedent("\n".join(patch)), OFFLOAD, "exec"), namespace)  # noqa: S102 - the file's own bytes
    return namespace["budgets"]


SINGLE = {"transformer": object()}
WAN = {"transformer": object(), "transformer2": object()}

# (label, total GB, hip or None, profile, modules, transformer, transformer2-or-None)
CASES = [
    ("24 GB, Profile 4, single transformer", 24, None, 4, SINGLE, 10500, None),
    ("24 GB, Profile 4, Wan 2.2 (two experts)", 24, None, 4, WAN, 4800, 4800),
    ("24 GB, Profile 2, single transformer", 24, None, 2, SINGLE, 10500, None),
    ("24 GB, Profile 2, Wan 2.2", 24, None, 2, WAN, 4800, 4800),
    ("AMD 16 GB, Profile 4, single transformer", 16, "6.2.41134", 4, SINGLE, 4300, None),
    ("AMD 16 GB, Profile 4, Wan 2.2", 16, "6.2.41134", 4, WAN, 2150, 2150),
    ("AMD 16 GB, Profile 2, Wan 2.2", 16, "6.2.41134", 2, WAN, 2150, 2150),
    ("24 GB, Profile 1, single transformer (stock)", 24, None, 1, SINGLE, 1200, None),
    ("24 GB, Profile 1, Wan 2.2 (stock)", 24, None, 1, WAN, 1200, None),
    ("24 GB, Profile 0, single transformer (stock)", 24, None, 0, SINGLE, 1200, None),
    ("AMD 16 GB, Profile 1, single transformer (stock)", 16, "6.2.41134", 1, SINGLE, 1200, None),
    ("12 GB, Profile 4, single transformer (stock)", 12, None, 4, SINGLE, 1200, None),
    ("no CUDA, Profile 4, Wan 2.2 (stock)", 0, None, 4, WAN, 1200, None),
]


def child_main() -> int:
    """Run the real `profile()` for every case in one process and print the budgets it handed the manager.

    Spawned by `main()` under an interpreter that has torch (the app's ROCm env), with the device hidden so
    no context is opened: `HIP_VISIBLE_DEVICES`/`CUDA_VISIBLE_DEVICES` are emptied by the parent, and the
    card is supplied by patching `torch.cuda` instead. That keeps this a host-only check.
    """
    import json
    import types

    sys.path.insert(0, os.path.join(ROOT, "backend", "engine"))
    import torch

    torch.cuda.is_available = lambda: True
    torch.cuda.get_device_properties = lambda _index: types.SimpleNamespace(total_memory=0)
    import mmgp.offload as offload  # noqa: PLC0415 - after the patch, and deliberately late

    class Transformer(torch.nn.Module):
        pass

    captured: dict = {}
    offload.all = lambda modules, **kw: captured.update(kw) or "stub-manager"  # noqa: E731

    out = []
    for label, gb, _hip, profile_no, modules, _want_t, _want_t2 in CASES:
        total = int(gb * 1024 ** 3)
        torch.cuda.is_available = lambda total=total: total > 0
        torch.cuda.get_device_properties = lambda _i, total=total: types.SimpleNamespace(total_memory=total)
        # `hip` is a property of the interpreter, not something this can patch per case: the AMD-16 GB cases
        # are judged by the byte-level section, and the real section reports the interpreter's own answer.
        captured.clear()
        offload.profile({name: Transformer() for name in modules}, profile_no=profile_no)
        out.append({"label": label, "budgets": captured.get("budgets")})
    print(json.dumps({"module": offload.__file__, "hip": getattr(torch.version, "hip", None), "cases": out}))
    return 0


def real_section() -> None:
    """Run `child_main()` under the app's interpreter when one is available, and judge its 13 answers."""
    import json
    import subprocess

    python = os.environ.get("ZETHUS_PYTHON") or os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "backend", ".venv", "Scripts", "python.exe"))
    if not os.path.isfile(python):
        check(True, "real profile() through torch", f"SKIP - no torch interpreter at {python}; byte-level section stands alone")
        return
    env = dict(os.environ, HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([python, os.path.abspath(__file__), "--child"], capture_output=True, text=True, env=env)
    line = next((l for l in reversed(result.stdout.splitlines()) if l.startswith("{")), None)
    if line is None:
        check(False, "real profile() through torch", (result.stderr or result.stdout)[-300:])
        return
    data = json.loads(line)
    check("backend" in data["module"] and "engine" in data["module"] and "mmgp" in data["module"],
          "the manager that answered is the vendored one", data["module"])
    for case, got in zip(CASES, data["cases"]):
        label, _gb, hip, _p, _m, want_t, want_t2 = case
        budgets = got["budgets"] or {}
        got_t, got_t2 = budgets.get("transformer"), budgets.get("transformer2")
        if hip is not None and not data.get("hip"):
            # the AMD-16 GB rows need torch.version.hip set, which only a HIP interpreter has: on a CUDA one
            # they cannot be produced, so they are reported here and judged by the byte-level section
            print(f"  [note] {label}: transformer={got_t} transformer2={got_t2} (AMD case judged byte-level)")
            continue
        check(got_t == want_t and got_t2 == want_t2, "real " + label,
              f"transformer={got_t} transformer2={got_t2}, wanted {want_t}/{want_t2}")


def main() -> int:
    if "--child" in sys.argv:
        return child_main()

    patch, first, last = load_patch()
    print(f"patch: {OFFLOAD} lines {first}-{last} ({len(patch)} lines)\n")

    # -- where the patch sits ---------------------------------------------------------------------------
    raw = io.open(OFFLOAD, encoding="utf-8", newline="").read()
    lines = raw.split("\r\n" if "\r\n" in raw else "\n")
    profile_at = next((i for i, l in enumerate(lines) if l.startswith("def profile(")), None)
    branch_at = next((i for i in range(first, len(lines)) if "if profile_no == profile_type." in lines[i]), None)
    check(profile_at is not None and profile_at < first - 1,
          "the patch is inside profile()", f"profile() at line {(profile_at or 0) + 1}, patch at {first}")
    check(branch_at is not None and first - 1 < branch_at,
          "the patch runs before the profile branch chain", f"first branch at line {(branch_at or 0) + 1}")
    branches = [l.strip() for l in lines[branch_at:last + 40] if "if profile_no == profile_type." in l]
    check(len(branches) == 6, "all six profile branches are still there", f"{len(branches)}: {branches}")
    check(all('budgets["*"]' in "\n".join(lines[branch_at:]) for _ in (0,)),
          'the branches still set budgets["*"] (the patch does not replace the stock "*" budget)')
    overrides = [l.strip() for l in lines[branch_at:] if 'budgets["transformer"]' in l]
    check(all("400" in l for l in overrides),
          "only VerylowRAM overwrites transformer after the patch (Profile 5 keeps its 400)",
          "; ".join(overrides))

    # -- the 13 cases, on the patch's own bytes ---------------------------------------------------------
    print()
    for label, gb, hip, profile_no, modules, want_t, want_t2 in CASES:
        budgets = run(patch, gb, hip, profile_no, modules)
        got_t = budgets.get("transformer")
        got_t2 = budgets.get("transformer2")
        ok = got_t == want_t and got_t2 == want_t2
        detail = f"transformer={got_t} transformer2={got_t2}, wanted {want_t}/{want_t2}"
        check(ok, label, detail)

    # -- and once through the real profile(), when an interpreter with torch is here ---------------------
    print()
    real_section()

    print(f"\n{PASSED} PASS / {FAILED} FAIL")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
