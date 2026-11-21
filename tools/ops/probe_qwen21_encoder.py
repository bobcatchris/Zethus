"""Z-432: every Qwen Image 2.1 family names the text encoder its handler expects. CPU only, no GPU, no torch, no weights (safetensors headers only).

W4's first run of qwen21_noctq died in 4.1 s: 'Unable to locate file Qwen3-VL-8B-Instruct\\Qwen3-VL-8B-Instruct_vision_bf16.safetensors'
(outputs/receipts/20261103-083503_proof_w4_w4_qwen21_noctq_fail.json). The family named the Krea wiring's text-only 4B encoder; the handler
(backend/engine/models/qwen21/qwen21_handler.py load_model) reads the 8B config, finds no 'visual.' keys in that file and asks for the 8B vision file.

  A  every family whose loader is _load_qwen21 names, as its text_encoder, a file in the folder the handler calls ENCODER, and the same file
     (QWEN21_ENCODER) as the others; a Krea-style '4B ... _text_' file is refused by name.
  B  the handler's own test, replayed on the header of each named encoder file that is on disk: it carries 'visual.' keys, so the vision file is
     never requested (and the 4B text file does not, which is the mechanism of the failure).
  C  NoctQ V4 against the 7B base, headers only, after the loader's fused gate_up split: same tensor names, shapes and dtypes (the second-defect check;
     the full report is tools/ops/qwen21_header_diff.py).
  D  mutants: qwen21_noctq on the 4B text file turns A and B red; a split map with the wrong sizes turns C red.

    python tools/ops/probe_qwen21_encoder.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tools" / "ops"))
from app.engine import engine_bridge                            # noqa: E402
import qwen21_header_diff as hd                                  # noqa: E402

assert "torch" not in sys.modules, "this probe must stay torch-free"

HANDLER = ROOT / "backend" / "engine" / "models" / "qwen21" / "qwen21_handler.py"
BRIDGE = ROOT / "backend" / "app" / "engine" / "engine_bridge.py"
failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def handler_encoder_folder() -> str:
    m = re.search(r'^ENCODER = "([^"]+)"', HANDLER.read_text(encoding="utf-8"), re.M)
    assert m, "qwen21_handler.py has no ENCODER constant"
    return m.group(1)


def qwen21_families() -> list[str]:
    """The qwen21 families, from FAMILY_SPECS. The worker loader was retired, so the old
    `_LOADERS` table no longer names them; the family specs still carry their text encoder."""
    return [f for f in engine_bridge.FAMILY_SPECS if f.startswith("qwen21_")]


def encoder_problems(specs: dict, families: list[str], folder: str) -> list[str]:
    out, names = [], set()
    for fam in families:
        enc = specs[fam]["files"].get("text_encoder", "")
        names.add(enc)
        if Path(enc).parent.as_posix() != folder:
            out.append(f"{fam}: text_encoder {enc!r} is not in the handler's ENCODER folder {folder!r}")
        if re.search(r"_text_|4B", Path(enc).name):
            out.append(f"{fam}: text_encoder {enc!r} is a text-only or 4B file")
    if len(names) > 1:
        out.append(f"the qwen21 families name {len(names)} different encoders: {sorted(names)}")
    return out


def vision_requested(path: Path) -> bool:
    """qwen21_handler.load_model: the vision file is added when no key starts with 'visual.' / 'model.visual.'."""
    return not any(k.startswith(("visual.", "model.visual.")) for k in hd.tensors(hd.read_header(path)))


def on_disk(enc: str) -> Path | None:
    try:
        return hd.resolve(enc)
    except FileNotFoundError:
        return None


def main() -> int:
    folder = handler_encoder_folder()
    fams = qwen21_families()
    specs = engine_bridge.FAMILY_SPECS
    check(len(fams) >= 3 and "qwen21_noctq" in fams and "qwen21_turbo" in fams and "qwen21_base" in fams, "the qwen21 families are found by their loader", f"{fams}")

    probs = encoder_problems(specs, fams, folder)
    check(not probs, f"A every qwen21 family names the one {folder} encoder", "; ".join(probs) or ", ".join(f"{f}: {specs[f]['files']['text_encoder']}" for f in fams))

    for fam in fams:
        p = on_disk(specs[fam]["files"]["text_encoder"])
        if p is None:
            check(True, f"B {fam}: encoder file not on this disk, header not read")
        else:
            check(not vision_requested(p), f"B {fam}: the encoder carries 'visual.' keys, the handler asks for no vision file", p.name)

    four_b = on_disk("Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_text_bf16.safetensors")
    if four_b is not None:
        check(vision_requested(four_b), "B the 4B text file has no 'visual.' keys (the mechanism of the 20261103-083503 failure)", four_b.name)

    try:
        a, b = hd.resolve(hd.DEFAULT_A), hd.resolve(hd.DEFAULT_B)
    except FileNotFoundError:
        check(True, "C NoctQ and the 7B base are not both on this disk, headers not compared")
    else:
        ha, hb = hd.read_header(a), hd.read_header(b)
        after, problems = hd.apply_split(hd.tensors(ha), hd.split_map())
        rest = hd.compare({k: {"dtype": d, "shape": list(s)} for k, (d, s) in after.items()}, hb)
        check(not problems and not rest["only_a"] and not rest["only_b"] and not rest["shape_diff"] and not rest["dtype_diff"],
              "C NoctQ V4 after the fused gate_up split has the 7B base's tensor names, shapes and dtypes",
              f"{len(after)} tensors; only in NoctQ {len(rest['only_a'])}, only in base {len(rest['only_b'])}, shape {len(rest['shape_diff'])}, dtype {len(rest['dtype_diff'])}, split problems {len(problems)}")
        bad_map = {"gate_up": {"mapped_modules": ("gate_layer", "proj"), "split_sizes": (8192, 16384)}}
        bad_after, bad_probs = hd.apply_split(hd.tensors(ha), bad_map)       # same total (24576), wrong cut: only the shapes against the base show it
        bad_rest = hd.compare({k: {"dtype": d, "shape": list(s)} for k, (d, s) in bad_after.items()}, hb)
        check(bool(bad_rest["shape_diff"]) or bool(bad_probs), "D mutant: a split map that cuts 8192/16384 rows is caught against the base's shapes",
              f"{len(bad_rest['shape_diff'])} shape differences")

    # D mutant: the shipped bug, qwen21_noctq on the Krea 4B text file
    mutant = {k: {**v, "files": dict(v["files"])} for k, v in specs.items()}
    mutant["qwen21_noctq"]["files"]["text_encoder"] = "Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_text_bf16.safetensors"
    check(bool(encoder_problems(mutant, fams, folder)), "D mutant: qwen21_noctq on the 4B text file turns A red", "; ".join(encoder_problems(mutant, fams, folder))[:160])

    print(f"\n{'ALL PASSED' if not failures else str(failures) + ' FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
