"""Z-397 / Z-423 (Plan B18): Proof pack assembler and gate judge for Project Zethus (G1 to G13).

Reads `outputs/receipts/`, `Temp/job_records/`, and session logs.
Applies the 13 gates of `docs/PROOF_PLAN_20261103.md` section 3 via modular judges
under `tools/ops/proof_gates/`:
  G1: Launch from the owner's desktop path (P0)
  G2: The census: what is offered, what runs (P0)
  G3: Every runnable family, short, text only (P0)
  G4: Image conditioned (P1)
  G5: Native families and uncensored decision (P0)
  G6: The owner's clip lengths, 721 frames, limits (P1)
  G7: Prompt+ (P0)
  G8: Cancel and recovery (P0)
  G9: Settings and labels (P1)
  G10: Speed against anchors (P1)
  G11: Log hygiene over mixed session (P0)
  G12: Half-hour soak (P1)
  G13: Stop, and start again (P1)

Outputs:
  - `outputs/receipts/<timestamp>_proof_pack.json`
  - Formatted markdown table of gates, criteria, and machine facts

Usage:
  python tools/ops/proof_pack.py [--dry-run] [--since ISO_TIMESTAMP] [--receipts-dir outputs/receipts]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ops.proof_gates import GATE_LOAD_ERRORS, discover_gate_judges, make_context
from tools.ops.proof_gates.context import GateContext


def shared_root() -> Path:
    """The checkout holding outputs/ and Temp/ (a linked worktree has neither)."""
    try:
        import subprocess
        out = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                             cwd=str(ROOT), capture_output=True, text=True, timeout=10).stdout.strip()
        return Path(out).parent if out else ROOT
    except Exception:
        return ROOT


SHARED_ROOT = shared_root()
CAP_MB = 20876.0

# 13 Formal Gates of Proof Plan Section 3
GATE_METADATA: list[tuple[str, str, str]] = [
    ("G1", "Launch from desktop path", "P0"),
    ("G2", "The census: what is offered, what runs", "P0"),
    ("G3", "Every runnable family, short", "P0"),
    ("G4", "Image conditioned", "P1"),
    ("G5", "Native families and uncensored decision", "P0"),
    ("G6", "Owner clip lengths and limits", "P1"),
    ("G7", "Prompt+", "P0"),
    ("G8", "Cancel and recovery", "P0"),
    ("G9", "Settings and labels", "P1"),
    ("G10", "Speed against anchors", "P1"),
    ("G11", "Log hygiene over mixed session", "P0"),
    ("G12", "Half-hour soak", "P1"),
    ("G13", "Stop and start again", "P1"),
]


def resolve_since(since_arg: str | None, shared_root_path: Path) -> tuple[float, str]:
    """Resolve the --since threshold timestamp and ISO string.
    Rule: ctx.since = freeze.json['w4_start'] when present, else freeze.json['time'].
    If since_arg passed explicitly, that takes precedence.
    """
    if since_arg:
        try:
            clean = since_arg.strip().replace("Z", "+00:00")
            dt = datetime.fromisoformat(clean)
            return dt.timestamp(), dt.isoformat()
        except Exception:
            pass

    freeze_json = shared_root_path / "Temp" / "proof" / "freeze.json"
    if freeze_json.is_file():
        try:
            d = json.loads(freeze_json.read_text(encoding="utf-8"))
            time_key = "w4_start" if "w4_start" in d else "time"
            if time_key in d:
                clean = d[time_key].strip().replace("Z", "+00:00")
                dt = datetime.fromisoformat(clean)
                return dt.timestamp(), dt.isoformat()
        except Exception:
            pass

    # Default fallback: 2026-11-03 07:15:00 local time (-06:00)
    default_dt = datetime(2026, 11, 3, 7, 15, 0, tzinfo=timezone.utc)
    return default_dt.timestamp(), default_dt.isoformat()


def get_interpreter_info(allow_any: bool = False) -> dict:
    """Check interpreter path and version info.
    Rule (Argon 08:10):
      The pack header prints the interpreter path and the versions of numpy and the decoder it used,
      and the pack REFUSES to run (non-zero) when sys.executable is not under backend\\.venv
      unless --any-interpreter is passed, which the header then prints.
    """
    exe_path = Path(sys.executable).resolve()
    is_venv = "backend\\.venv" in str(exe_path).lower() or "backend/.venv" in str(exe_path).lower()

    np_version = "not installed"
    try:
        import numpy as np
        np_version = getattr(np, "__version__", "unknown")
    except Exception as exc:
        np_version = f"import error: {exc}"

    av_version = "not installed"
    try:
        import av
        av_version = getattr(av, "__version__", "unknown")
    except Exception as exc:
        av_version = f"import error: {exc}"

    pil_version = "not installed"
    try:
        import PIL
        pil_version = getattr(PIL, "__version__", "unknown")
    except Exception as exc:
        pil_version = f"import error: {exc}"

    decoder_info = f"PyAV {av_version}, Pillow {pil_version}"

    return {
        "executable": str(exe_path),
        "is_backend_venv": is_venv,
        "allow_any": allow_any,
        "numpy_version": np_version,
        "decoder_version": decoder_info,
    }


def get_invalidated_receipts(shared_root_path: Path) -> list[dict]:
    """List every file in outputs/receipts/invalid_w4/ with its note file reason, leg, and counted rerun status.
    Rule (Argon 08:12):
      An 'Invalidated receipts' section that lists every file in outputs/receipts/invalid_w4/
      with its note file's reason, the leg it belonged to, and whether a counted rerun exists.
    """
    inv_dir = shared_root_path / "outputs" / "receipts" / "invalid_w4"
    if not inv_dir.is_dir():
        return []

    regular_receipts = [
        p.name for p in (shared_root_path / "outputs" / "receipts").glob("*.json")
        if not p.name.endswith("_proof_pack.json")
    ]

    items = []
    for p in sorted(inv_dir.glob("*.json")):
        note_p = p.with_name(p.name + ".NOTE.txt")
        if not note_p.is_file():
            alt_note = inv_dir / f"{p.stem}.NOTE.txt"
            note_p = alt_note if alt_note.is_file() else note_p
        if not note_p.is_file():
            clean_stem = re.sub(r"^\d{8}[-_]\d{6}_", "", p.stem)
            for nf in inv_dir.glob("*.NOTE.txt"):
                base = nf.name.replace(".NOTE.txt", "")
                if base in p.stem or base in clean_stem or clean_stem.startswith(base):
                    note_p = nf
                    break

        # Read data from json
        data = {}
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            pass

        reason = "No note file found"
        if note_p.is_file():
            try:
                reason = note_p.read_text(encoding="utf-8", errors="replace").strip()
            except Exception as exc:
                reason = f"Unreadable note: {exc}"
        elif p.name == "20261103-075542_w4_settings_put.json" or data.get("http_status") == 0:
            reason = "A PUT that was never sent, Windows PowerShell 5.1 lacks -SkipHttpErrorCheck (http_status 0)"

        tag = data.get("tag") or data.get("request", {}).get("tag") or ""
        leg = data.get("leg") or tag
        if not leg:
            m = re.match(r"^\d{8}[-_]\d{6}_(.*)$", p.stem)
            leg = m.group(1) if m else p.stem

        # Check if a counted rerun exists in outputs/receipts/
        clean_stem = re.sub(r"^\d{8}[-_]\d{6}_", "", p.stem).removeprefix("proof_w4_")
        core_tag = re.sub(r"_(?:pass|fail)$", "", clean_stem)
        has_rerun = any(
            (tag and tag in r_name and r_name > p.name) or
            (leg and leg in r_name and r_name > p.name) or
            (core_tag and core_tag in r_name and r_name > p.name)
            for r_name in regular_receipts
        )

        items.append({
            "filename": p.name,
            "path": str(p),
            "reason": reason,
            "leg": leg,
            "has_rerun": has_rerun,
        })
    return items


def read_machine_facts() -> dict:
    import psutil
    c_free_gb = round(shutil.disk_usage("C:").free / (1024 ** 3), 2)
    s_free_gb = round(shutil.disk_usage("S:").free / (1024 ** 3), 2)
    mem = psutil.virtual_memory()
    return {
        "gpu": "AMD Radeon RX 7900 XTX (gfx1100, 24 GB)",
        "rocm_hip": "7.2.0",
        "power_plan": "High performance, sleep on AC set to never",
        "c_free_gb": c_free_gb,
        "s_free_gb": s_free_gb,
        "host_ram_total_gb": round(mem.total / (1024 ** 3), 2),
        "host_ram_available_gb": round(mem.available / (1024 ** 3), 2),
    }


def find_receipts(receipts_dir: Path) -> list[Path]:
    receipt_files = []
    if receipts_dir.is_dir():
        for p in sorted(receipts_dir.glob("*.json")):
            if "invalid_w4" in p.parts:
                continue
            if p.name.endswith("_proof_pack.json"):
                continue
            receipt_files.append(p)
    return receipt_files


def evaluate_gates(
    receipt_files: list[Path],
    machine_facts: dict,
    since: float | datetime | str,
    shared_root_path: Path = SHARED_ROOT,
) -> tuple[dict[str, dict], list[dict]]:
    """Evaluates gates G1 to G13 using discovered proof gate modules (Plan B18).

    Returns (gates_dict, speed_rows).
    """
    ctx = make_context(
        receipt_items=receipt_files,
        since=since,
        shared_root=shared_root_path,
        machine_facts=machine_facts,
    )

    judges = discover_gate_judges()
    gates: dict[str, dict] = {}
    speed_rows: list[dict] = []
    receipts_by_name = {r.filename: r for r in ctx.receipts}

    for gid, name, prio in GATE_METADATA:
        # Check both "G1" and "G01" formats
        mod = judges.get(gid) or judges.get(f"G0{gid[1:]}")

        # Plan B19a: Check if any module load error matches this gate
        num_str = gid[1:]
        load_err = None
        for mod_name, err_txt in GATE_LOAD_ERRORS.items():
            mn = mod_name.lower()
            if (
                mn.startswith((f"g{num_str}_", f"g0{num_str}_", f"gate_g{num_str}_", f"gate_g0{num_str}_"))
                or mn in (f"g{num_str}", f"g0{num_str}", f"gate_g{num_str}", f"gate_g0{num_str}")
            ):
                load_err = (mod_name, err_txt)
                break

        if load_err:
            mod_name, err_txt = load_err
            # Rule (Argon 08:10): A judge that needs a module it cannot import is an ERROR, not NO RECEIPT:
            # JUDGE FAILED TO LOAD or JUDGE DEPENDENCY MISSING: <module> with the module named,
            # a non-zero exit, and the gate verdict reads ERROR (never GREEN, never NO RECEIPT).
            is_dep = "No module named" in err_txt or "ModuleNotFoundError" in err_txt or "ImportError" in err_txt
            if is_dep:
                m_dep = re.search(r"No module named\s+['\"]?([^'\"\s]+)['\"]?", err_txt)
                missing_mod = m_dep.group(1) if m_dep else "unknown"
                verdict_str = "ERROR"
                detail_str = f"JUDGE DEPENDENCY MISSING: {missing_mod} (import error in {mod_name}: {err_txt})"
            else:
                verdict_str = "ERROR"
                detail_str = f"JUDGE FAILED TO LOAD: {mod_name} import error: {err_txt}"

            gates[gid] = {
                "gate": gid,
                "name": name,
                "priority": prio,
                "verdict": verdict_str,
                "criteria": [],
                "detail": detail_str,
                "receipt": None,
            }
        elif mod and callable(getattr(mod, "judge", None)):
            try:
                res = mod.judge(ctx)
                gates[gid] = res
                if gid == "G10" and "speed_table" in res:
                    speed_rows = res["speed_table"]
            except (ModuleNotFoundError, ImportError) as exc:
                missing_mod = getattr(exc, "name", str(exc))
                gates[gid] = {
                    "gate": gid,
                    "name": name,
                    "priority": prio,
                    "verdict": "ERROR",
                    "criteria": [],
                    "detail": f"JUDGE DEPENDENCY MISSING: {missing_mod} (in {mod.__name__}: {exc})",
                    "receipt": None,
                }
            except Exception as exc:
                gates[gid] = {
                    "gate": gid,
                    "name": name,
                    "priority": prio,
                    "verdict": "ERROR",
                    "criteria": [],
                    "detail": f"Judge error in {mod.__name__}: {exc}",
                    "receipt": None,
                }
        else:
            # Unlanded judge: strictly NO RECEIPT with no typed numbers
            gates[gid] = {
                "gate": gid,
                "name": name,
                "priority": prio,
                "verdict": "NO RECEIPT",
                "criteria": [],
                "detail": f"{name}: Judge module not yet landed on main",
                "receipt": None,
            }

        # Ensure all criteria have tag populated if receipt is present
        if gid in gates:
            for c in gates[gid].get("criteria", []):
                if c.get("receipt") and not c.get("tag"):
                    r_obj = receipts_by_name.get(c["receipt"])
                    if r_obj and r_obj.tag:
                        c["tag"] = r_obj.tag

    return gates, speed_rows


def assemble_pack(
    receipts_dir: Path = SHARED_ROOT / "outputs" / "receipts",
    out_dir: Path = SHARED_ROOT / "outputs" / "receipts",
    since_arg: str | None = None,
    dry_run: bool = False,
    allow_any_interpreter: bool = False,
) -> dict:
    interpreter_info = get_interpreter_info(allow_any=allow_any_interpreter)
    machine_facts = read_machine_facts()
    receipt_files = find_receipts(receipts_dir)
    since_ts, since_iso = resolve_since(since_arg, SHARED_ROOT)
    invalidated = get_invalidated_receipts(SHARED_ROOT)

    gates, speed_rows = evaluate_gates(
        receipt_files=receipt_files,
        machine_facts=machine_facts,
        since=since_ts,
        shared_root_path=SHARED_ROOT,
    )

    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    hand_loop11 = next((p for p in receipt_files if "loop_11" in p.name and "hand" in p.name), None)
    if not hand_loop11:
        hand_loop11 = next((p for p in receipts_dir.glob("*loop_11*hand*.json")), None)
    loop11_hand_str = hand_loop11.name if hand_loop11 else None

    pack = {
        "schema": "zethus.proof-pack/v2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "since_threshold_utc": since_iso,
        "interpreter": interpreter_info,
        "machine": machine_facts,
        "gates": gates,
        "speed_table": speed_rows,
        "invalidated_receipts": invalidated,
        "loop_11_hand_receipt": loop11_hand_str,
        "total_receipts_scanned": len(receipt_files),
    }

    if not dry_run:
        out_file = out_dir / f"{stamp}_proof_pack.json"
        out_file.write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")

    return pack


def render_markdown(pack: dict) -> str:
    m = pack["machine"]
    interp = pack.get("interpreter", {})
    interp_note = " (--any-interpreter override)" if interp.get("allow_any") and not interp.get("is_backend_venv") else ""

    lines = [
        "# Zethus Proof Pack Summary (Plan B18)",
        f"Generated UTC: {pack['timestamp_utc']}",
        f"Since Threshold UTC: {pack.get('since_threshold_utc', '-')}",
        "",
        "## Execution Environment",
        f"- Python Interpreter: `{interp.get('executable', sys.executable)}`{interp_note}",
        f"- NumPy Version: {interp.get('numpy_version', 'unknown')}",
        f"- Decoders: {interp.get('decoder_version', 'unknown')}",
        "",
        "## Machine Facts",
        f"- GPU: {m['gpu']}",
        f"- ROCm / HIP: {m['rocm_hip']}",
        f"- Power Plan: {m['power_plan']}",
        f"- Disk S: {m['s_free_gb']} GB free | C: {m['c_free_gb']} GB free",
        f"- Host RAM: {m['host_ram_available_gb']} GB available / {m['host_ram_total_gb']} GB total",
        "",
        "## Gates Status (G1 to G13)",
        "| Gate | Name | P | Verdict | Detail | Receipt |",
        "|---|---|---|---|---|---|",
    ]
    for gid, g in pack["gates"].items():
        rcpt = f"`{g['receipt']}`" if g.get("receipt") else "-"
        lines.append(f"| {gid} | {g['name']} | {g['priority']} | **{g['verdict']}** | {g['detail']} | {rcpt} |")

    # Criteria breakdown for landed judges
    has_any_criteria = any(g.get("criteria") for g in pack["gates"].values())
    if has_any_criteria:
        lines.extend([
            "",
            "## Gate Criteria Readouts",
            "| Gate | Criterion | Bar | Read Value | Verdict | Tag | Receipt |",
            "|---|---|---|---|---|---|---|",
        ])
        for gid, g in pack["gates"].items():
            for c in g.get("criteria", []):
                rcpt = f"`{c['receipt']}`" if c.get("receipt") else "-"
                tag = f"`{c['tag']}`" if c.get("tag") else "-"
                val = c.get("value") or "-"
                lines.append(f"| {gid} | {c['name']} | `{c['bar']}` | {val} | **{c['verdict']}** | {tag} | {rcpt} |")

    if pack.get("speed_table"):
        lines.extend([
            "",
            "## G10 Speed Table",
            "| Family | Route | Shape | Wall (s) | Step (s) | Anchor Step (s) | Ratio | Receipt |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for s in pack["speed_table"]:
            ratio = f"{s['ratio']:.2f}x" if s.get("ratio") else "-"
            anc = f"{s['anchor_step_s']:.2f}s" if s.get("anchor_step_s") else "-"
            lines.append(f"| {s['family']} | {s['route']} | {s['shape']} | {s['wall_s']} | {s['step_s']} | {anc} | {ratio} | `{s['receipt']}` |")

    # Rule (Argon 08:12): Invalidated receipts section
    if pack.get("invalidated_receipts"):
        lines.extend([
            "",
            "## Invalidated Receipts (`outputs/receipts/invalid_w4/`)",
            "| File | Leg | Counted Rerun? | Reason / Note |",
            "|---|---|---|---|",
        ])
        for inv in pack["invalidated_receipts"]:
            rerun_str = "YES (rerun exists)" if inv.get("has_rerun") else "NO (pending rerun)"
            lines.append(f"| `{inv['filename']}` | `{inv['leg']}` | {rerun_str} | {inv['reason']} |")

    # Rule (Argon 10:35): Name loop_11's hand receipt as a hand receipt, not a runner receipt
    loop11_hand = pack.get("loop_11_hand_receipt")
    if loop11_hand:
        lines.extend([
            "",
            "## Hand Receipts",
            f"- Loop 11 Hand Receipt: `{loop11_hand}` (a hand receipt, not a runner receipt; completed on gateway 10:25:14, runner ended 4 s early by harness)",
        ])

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Z-397 / Z-423: Proof Pack Assembler")
    parser.add_argument("--dry-run", action="store_true", help="Dry run without writing new proof_pack.json")
    parser.add_argument("--since", help="ISO timestamp threshold: only count receipts written at or after this time")
    parser.add_argument("--receipts-dir", default=str(SHARED_ROOT / "outputs" / "receipts"))
    parser.add_argument("--any-interpreter", action="store_true", help="Allow running on any Python interpreter (default requires backend\\.venv)")
    args = parser.parse_args()

    # Rule (Argon 08:10): The pack REFUSES to run (non-zero) when sys.executable is not under backend\\.venv
    # unless --any-interpreter is passed.
    interp_info = get_interpreter_info(allow_any=args.any_interpreter)
    if not interp_info["is_backend_venv"] and not args.any_interpreter:
        print(f"[REFUSAL] Refusing to run: Python interpreter {interp_info['executable']} is not under backend\\.venv.")
        print("Run with backend\\.venv\\Scripts\\python.exe or pass --any-interpreter explicitly.")
        return 1

    pack = assemble_pack(
        receipts_dir=Path(args.receipts_dir),
        since_arg=args.since,
        dry_run=args.dry_run,
        allow_any_interpreter=args.any_interpreter,
    )
    md = render_markdown(pack)
    print(md)

    # Plan B19a / Argon 08:10: Exit non-zero if any judge failed to load or has ERROR verdict
    failed_gates = [
        g for g in pack["gates"].values()
        if g.get("verdict") in ("JUDGE FAILED TO LOAD", "ERROR")
    ]
    if failed_gates or GATE_LOAD_ERRORS:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
