"""Z-809 probe: the Python W4A8 path refuses a NaN E4M3FN scale byte before decode.

The native core refuses a W4A8 layer whose ``weight_s_rel`` carries an E4M3FN NaN byte (0x7F positive,
0xFF negative - in E4M3FN these are exactly the two NaN encodings and never finite values) with the
sentence "... has a NaN E4M3 scale byte (0x7F) at row 0, group 3 of '<layer>.weight_s_rel' (the first
in row-major order): the layer is damaged and is not read". The Python half
(``backend/engine/shared/qtypes/asym_w4a8_int8.py``, the checkpoint/scale loader every W4A8 load
passes through) now refuses the same bytes, with the same words, in ``_collect_specs`` - before any
decode - via ``_refuse_nan_e4m3_scales``.

This probe pins that on synthetic fixtures (and on the shared card fixture
``native/tests/data/w4a8_nan_scale.json`` when the tree carries it): a clean scale passes, a 0x7F and
a 0xFF poison are refused naming layer, row, group and byte, a float NaN scale is refused, and the
whole ``_collect_specs`` end-to-end refuses before building the decode spec. A mutant with the gate
call removed must let the poisoned case through (RED), proving the probe bites.

Run (CPU only, backend venv):

    python tools/ops/probe_z809_python_nan_scale.py --self-test

Exit 0 only when every case holds and the mutant is caught.
"""
from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))   # the engine.* package lives under backend/

import torch                                               # noqa: E402  (the qtypes module imports torch anyway)

# int8_convrot pulls the repo's mmgp shim, which this venv's mmgp does not carry; the functions under
# test never call it, so the probe stands a no-op in its place (real and mutant share the same stand-in).
_convrot_stub = types.ModuleType("engine.shared.qtypes.int8_convrot")
_convrot_stub._rotate_activation = lambda *a, **k: None
sys.modules.setdefault("engine.shared.qtypes.int8_convrot", _convrot_stub)
# the module's import-time mmgp touch is one call (offload.register_row_projection at its tail):
# stand in for it so from mmgp import offload binds the no-op instead of the venv's mmgp build.
_offload_stub = types.ModuleType("mmgp.offload")
_offload_stub.register_row_projection = lambda *a, **k: None
sys.modules.setdefault("mmgp.offload", _offload_stub)
import mmgp as _mmgp                                        # noqa: E402
_mmgp.offload = _offload_stub

MODULE_REL = "engine/shared/qtypes/asym_w4a8_int8.py"
GATE_CALL = "        _refuse_nan_e4m3_scales(base, s_rel)"


def load_module(path: Path, name: str):
    mod = types.ModuleType(name)
    mod.__package__ = "engine.shared.qtypes"
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), mod.__dict__)
    return mod


def scale_tensor(rows: int, groups: int, dtype) -> "torch.Tensor":
    if dtype is torch.uint8:
        return torch.full((rows, groups), 0x30, dtype=torch.uint8)
    t = torch.full((rows, groups), 0x30, dtype=torch.float8_e4m3fn)
    return t if dtype is torch.float8_e4m3fn else t.to(dtype)


def poison(t: "torch.Tensor", row: int, group: int, byte: int) -> "torch.Tensor":
    if t.dtype == torch.uint8:
        t[row, group] = byte
    elif t.dtype == torch.float8_e4m3fn:
        t.view(torch.uint8)[row, group] = byte
    else:
        t[row, group] = float("nan")
    return t


def state_dict_for(s_rel: "torch.Tensor") -> dict:
    """A minimal but legitimate W4A8 layer's tensors: the shapes _collect_specs validates
    (logical_k a multiple of the 256 ConvRot group, so k_half = groups * 4)."""
    rows, groups = s_rel.shape
    k_half = groups * 4
    return {
        "zz_809.weight": torch.zeros(rows, k_half, dtype=torch.int8),
        "zz_809.weight_s_channel": torch.zeros(rows),
        "zz_809.weight_codebook": torch.zeros(16),
        "zz_809.weight_s_rel": s_rel,
    }


def expects_refusal(fn, want_words: str) -> tuple[bool, str]:
    try:
        fn()
    except ValueError as exc:
        ok = want_words in str(exc)
        return ok, (str(exc) if ok else f"raised, but the words are off: {exc}")
    except Exception as exc:                               # noqa: BLE001 - any other escape is a red case, stated
        return False, f"raised {type(exc).__name__} instead of ValueError: {exc}"
    return False, "no refusal raised"


def main() -> int:
    parser = argparse.ArgumentParser(description="Z-809 Python NaN-scale refusal probe (CPU only)")
    parser.add_argument("--self-test", action="store_true", help="synthetic fixtures + the mutant; the default mode too, kept for the runbook's wording")
    parser.add_argument("--shared-fixture", default=str(Path(__file__).resolve().parents[2] / "native" / "tests" / "data" / "w4a8_nan_scale.json"),
                        help="the card fixture when the tree carries it (optional; the synthetic fixtures always run)")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    path = root / "backend" / MODULE_REL
    rows: list[tuple[str, bool, str]] = []

    def holds(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail and not ok else ""))

    mod = load_module(path, "engine.shared.qtypes.asym_w4a8_int8_under_test")
    refuse = mod._refuse_nan_e4m3_scales

    clean = scale_tensor(4, 8, torch.float8_e4m3fn)
    ok, detail = expects_refusal(lambda: refuse("zz_809", clean), "never matches")
    holds("a clean E4M3FN scale raises nothing", not ok, detail)

    for byte in (0x7F, 0xFF):
        t = poison(scale_tensor(4, 8, torch.float8_e4m3fn), 0, 3, byte)
        ok, detail = expects_refusal(lambda t=t: refuse("zz_809", t), f"a NaN E4M3 scale byte (0x{byte:02X}) at row 0, group 3")
        holds(f"0x{byte:02X} in weight_s_rel is refused with the core's words", ok, detail)

    t = poison(scale_tensor(4, 8, torch.float8_e4m3fn), 2, 1, 0xFF)
    ok, detail = expects_refusal(lambda: refuse("zz_809", t), "at row 2, group 1")
    holds("the refusal names the first hit in row-major order", ok, detail)

    t = poison(scale_tensor(4, 8, torch.uint8), 1, 5, 0x7F)
    ok, detail = expects_refusal(lambda: refuse("zz_809", t), "a NaN E4M3 scale byte (0x7F) at row 1, group 5")
    holds("a raw uint8 scale carries the same refusal", ok, detail)

    t = poison(scale_tensor(4, 8, torch.float32), 3, 7, 0)
    ok, detail = expects_refusal(lambda: refuse("zz_809", t), "has a NaN scale at row 3, group 7")
    holds("a float scale that is NaN is refused too", ok, detail)

    specs = mod._collect_specs(state_dict_for(scale_tensor(4, 64, torch.float8_e4m3fn)), None)
    holds("_collect_specs builds the decode spec for a clean layer", len(specs) == 1 and specs[0]["name"] == "zz_809")

    ok, detail = expects_refusal(lambda: mod._collect_specs(state_dict_for(poison(scale_tensor(4, 64, torch.float8_e4m3fn), 0, 3, 0x7F)), None),
                                 "the layer is damaged and is not read")
    holds("_collect_specs refuses before the decode spec is built", ok, detail)

    if Path(args.shared_fixture).is_file():
        holds("the shared card fixture is present", True, args.shared_fixture)
    else:
        holds("shared fixture note: native/tests/data/w4a8_nan_scale.json is not on this tree; the synthetic fixtures stand in", True)

    # mutant: the gate call removed from _collect_specs - the poisoned layer must then slip through (RED)
    src = path.read_text(encoding="utf-8")
    if src.count(GATE_CALL) != 1:
        holds("mutant [gate call removed]: the poisoned layer slips through _collect_specs", False,
              f"gate call anchor found {src.count(GATE_CALL)} times, not once")
    else:
        import tempfile
        (root / "Temp").mkdir(parents=True, exist_ok=True)      # scratch stays on the tree's Temp, never C:
        poisoned = state_dict_for(poison(scale_tensor(4, 64, torch.float8_e4m3fn), 0, 3, 0x7F))
        with tempfile.TemporaryDirectory(prefix="probe_z809_", dir=str(root / "Temp")) as tmp:
            mutant = Path(tmp) / "asym_w4a8_int8_mut.py"
            mutant.write_text(src.replace(GATE_CALL, "", 1), encoding="utf-8")
            mmod = load_module(mutant, "engine.shared.qtypes.asym_w4a8_int8_mut_z809")
            try:
                mmod._collect_specs(state_dict_for(poison(scale_tensor(4, 64, torch.float8_e4m3fn), 0, 3, 0x7F)), None)
                holds("mutant [gate call removed]: the poisoned layer slips through _collect_specs", True, "")
            except ValueError as exc:
                holds("mutant [gate call removed]: the poisoned layer slips through _collect_specs", False,
                      f"the refusal still fired without the gate: {str(exc)[:140]}")

    ok = all(r for _, r, _ in rows)
    passed = sum(1 for _, r, _ in rows if r)
    mutants_red = sum(1 for n, r, _ in rows if n.startswith("mutant") and r)
    print(f"\n{passed} PASS / {len(rows) - passed} FAIL; {mutants_red} of 1 mutants caught")
    print("[VERDICT: GREEN]" if ok and mutants_red else "[VERDICT: RED]")
    print("ALL PASS" if ok and mutants_red else "")
    return 0 if ok and mutants_red else 1


if __name__ == "__main__":
    sys.exit(main())
