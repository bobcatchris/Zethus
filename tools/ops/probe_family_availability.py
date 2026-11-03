"""Z-404: the census names what a family is missing, and the picker and the census read one scan. CPU only, no GPU, no torch.

  A  `GET /api/v1/families` rows carry `available` and, for a family with no checkpoint in the catalogue, `missing` (the
     file it needs). On an empty weight store every family is unavailable and names its file; adding one family's file
     flips that row alone.
  B  the census and the picker agree: the families the census calls available are exactly the engine families that have a
     runnable checkpoint in the catalogue (`_discover_models`).
  C  the same file reached through a junction is one model, not a duplicate: no `[catalogue] refusing` line, one row.
     A real second copy of a file still prints its one line (the owner's data, not hidden).
  D  mutant: a catalogue that did not skip the same-file pair would print the line (the check C reads would go red).

    python tools/ops/probe_family_availability.py
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app import config, main                                   # noqa: E402
from app.engine import engine_bridge                            # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def touch(path: Path, size: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)


def census() -> dict:
    return {row["family"]: row for row in asyncio.run(main.list_families())["families"]}


tmp_parent = ROOT / "Temp" if (ROOT / "Temp").is_dir() else None
work = Path(tempfile.mkdtemp(prefix="family_availability_", dir=str(tmp_parent) if tmp_parent else None))
saved = config.CKPTS_DIR
try:
    store = work / "ckpts"
    store.mkdir()
    config.CKPTS_DIR = store
    main._ANNOUNCED_SHADOWS.clear()

    # -- A ---------------------------------------------------------------------------------------------
    rows = census()
    check(len(rows) == len(engine_bridge.FAMILY_SPECS), "A: every registered family has a row", str(len(rows)))
    check(all(r["available"] is False and r.get("missing") for r in rows.values()),
          "A: on an empty store every family is unavailable and names its file")
    check(rows["krea2_turbo"]["missing"] == "Krea2Turbo_quanto_bf16_int8.safetensors"
          and rows["qwen21_noctq"]["missing"] == "NoctQ_V4_int8_convrot.safetensors"
          and rows["wan22"]["missing"].startswith("wan2.2_image2video_14B_high"),
          "A: the missing file is the family's transformer (Wan 2.2: its high-noise expert)",
          f"{rows['krea2_turbo'].get('missing')} | {rows['qwen21_noctq'].get('missing')} | {rows['wan22'].get('missing')}")
    touch(store / "qwen_2_1" / "NoctQ_V4_int8_convrot.safetensors")
    after = census()
    flipped = sorted(k for k in after if after[k]["available"])
    check(flipped == ["qwen21_noctq"] and "missing" not in after["qwen21_noctq"],
          "A: adding one family's file flips that row alone and drops its `missing`", str(flipped))
    check(after["krea2_raw"]["available"] is False and after["krea2_raw"]["missing"] == "Krea2Raw_quanto_bf16_int8.safetensors",
          "A: a family still absent keeps naming its file", str(after["krea2_raw"].get("missing")))

    # -- B ---------------------------------------------------------------------------------------------
    touch(store / "krea" / "KreaNoct_V4_int8_convrot.safetensors")
    rows = census()
    in_picker = {m["engine_family"] for m in main._discover_models() if m["role"] == "checkpoint" and m["runnable"]}
    in_census = {k for k, r in rows.items() if r["available"]}
    check(in_census == in_picker and in_census == {"qwen21_noctq", "krea_noct"},
          "B: the census and the picker list the same families", f"census {sorted(in_census)} picker {sorted(in_picker)}")

    # -- C ---------------------------------------------------------------------------------------------
    link_store = work / "links"
    real = link_store / "encoders" / "text_encoder"
    touch(real / "shared_weights_bf16.safetensors")
    junction = link_store / "text_encoder"
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(real)], capture_output=True, text=True)
    if made.returncode != 0:
        print(f"[SKIP] C: no junction could be made here ({made.stdout.strip() or made.stderr.strip()})")
    else:
        config.CKPTS_DIR = link_store
        main._ANNOUNCED_SHADOWS.clear()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            models = main._discover_models()
        ids = [m["model_id"] for m in models if m["model_id"] == "shared_weights_bf16"]
        check(ids == ["shared_weights_bf16"] and "[catalogue]" not in out.getvalue(),
              "C: one file reached through a junction is one row and prints nothing", out.getvalue().strip()[:120])

        # a real second copy stays announced, once
        touch(link_store / "copies" / "a" / "twin_bf16.safetensors")
        touch(link_store / "copies" / "b" / "twin_bf16.safetensors")
        main._ANNOUNCED_SHADOWS.clear()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main._discover_models()
            main._discover_models()
        lines = [ln for ln in out.getvalue().splitlines() if "twin_bf16" in ln]
        check(len(lines) == 1, "C: a real second copy prints its one line, and only one across two scans", str(lines))

        # -- D (mutant) --------------------------------------------------------------------------------
        original = main._same_file
        main._same_file = lambda a, b: False
        main._ANNOUNCED_SHADOWS.clear()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main._discover_models()
        main._same_file = original
        check("shared_weights_bf16" in out.getvalue(),
              "D: MUTANT: without the same-file test the junction pair is announced (C's check would go red)", out.getvalue().strip()[:120])
finally:
    config.CKPTS_DIR = saved
    main._ANNOUNCED_SHADOWS.clear()
    subprocess.run(["cmd", "/c", "rmdir", str(work / "links" / "text_encoder")], capture_output=True)
    shutil.rmtree(work, ignore_errors=True)

print(f"\n{'ALL PASS' if not failures else str(failures) + ' FAILED'}  (hygiene only)")
sys.exit(1 if failures else 0)
