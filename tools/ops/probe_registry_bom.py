"""Z-649 registry BOM pin: read_registry takes the record the launcher writes.

tools/ops/start_native_core.ps1 writes Temp\\native_core\\<PipeBase>.pid.json with `Set-Content -Encoding utf8`, which puts a
UTF-8 byte-order mark (EF BB BF) at the front of the file. Before this fix read_registry read the file as plain utf-8, json.loads
raised on the BOM, read_registry returned None, and _precheck_release refused a live core as "no live registry record" (the
cycle-1 click of GE on 2026-11-06, pin2 b2efe458). The probes wrote their records with Python json.dumps (no BOM), so no probe saw it.

Hygiene only: the reader and the precheck's own branch against stand-in records in a scratch directory. No core, no GPU, no lease.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine.ipc import core_process as cp  # noqa: E402
from app.engine.ipc import protocol as P  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def record_body(pid=8184):
    return json.dumps({"pid": pid, "exe": str(ROOT / "nope" / "zethus-core.exe"), "pipe_base": P.PIPE_BASE,
                       "backend": "hip", "started_utc": "2026-11-06T14:00:00Z"}, indent=2) + "\n"


def launcher_bytes(pid=8184):
    # Set-Content -Encoding utf8 (Windows PowerShell): the BOM, then the JSON, CRLF line ends
    return b"\xef\xbb\xbf" + record_body(pid).replace("\n", "\r\n").encode("utf-8")


def plain_bytes(pid=8184):
    return record_body(pid).encode("utf-8")


def mutant_read_registry(pipe_base=None):
    """The pre-fix reader, verbatim in shape: plain utf-8, None on any error (the mutant the pin must catch)."""
    try:
        rec = json.loads(cp.registry_path(pipe_base).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) and rec.get("pid") else None


def main():
    scratch = Path(tempfile.mkdtemp(prefix="z649_bom_"))
    real_scratch = cp.SCRATCH
    real_read = cp.read_registry
    real_pids = cp.core_process_pids
    real_is_core = cp._is_core_pid
    real_proc_exe = cp._proc_exe
    try:
        cp.SCRATCH = scratch
        pipe = P.PIPE_BASE
        reg = scratch / f"{pipe}.pid.json"

        # A. the launcher's record (BOM) reads back as the record
        reg.write_bytes(launcher_bytes(8184))
        rec = cp.read_registry()
        check("A. launcher record with a UTF-8 BOM reads as the registry record",
              isinstance(rec, dict) and rec.get("pid") == 8184, f"read_registry -> {rec if rec is None else rec.get('pid')}")

        # B. a plain record (no BOM) still reads
        reg.write_bytes(plain_bytes(8184))
        rec = cp.read_registry()
        check("B. a record without a BOM still reads (the Python writer's form)",
              isinstance(rec, dict) and rec.get("pid") == 8184)

        # C. a torn record is still None (the fix does not make garbage readable)
        reg.write_bytes(b"\xef\xbb\xbf{\"pid\": 81")
        check("C. a torn record with a BOM is still None", cp.read_registry() is None)

        # D. the precheck's branch: a live core with a record that reads must not be refused as "no live registry record"
        reg.write_bytes(launcher_bytes(8184))
        cp.core_process_pids = lambda: [8184]
        cp._is_core_pid = lambda pid: int(pid) == 8184
        cp._proc_exe = lambda pid: None   # stop the precheck before the lease and the files: the branch under test is above it
        out = cp._precheck_release(pipe)
        reason = str(out.get("reason", ""))
        check("D. precheck with the launcher's record does not refuse as 'no live registry record'",
              "no live registry record" not in reason, f"state {out.get('state')}: {reason[:110]}")

        # E. the mutant: the pre-fix reader, the same record, the same precheck must show the refusal (the pin's teeth)
        cp.read_registry = mutant_read_registry
        reg.write_bytes(launcher_bytes(8184))
        out_m = cp._precheck_release(pipe)
        mutant_red = "no live registry record" in str(out_m.get("reason", ""))
        check("E. MUTANT (plain utf-8 reader) is caught: the precheck refuses 'no live registry record'", mutant_red,
              f"state {out_m.get('state')}")
        reg.write_bytes(launcher_bytes(8184))
        check("E2. MUTANT (plain utf-8 reader) makes A go red: the same BOM record reads None",
              mutant_read_registry() is None)
        cp.read_registry = real_read

        # F. the source carries the BOM-tolerant encoding (the line the mutant reverts)
        import inspect
        src = inspect.getsource(cp.read_registry)
        check("F. read_registry reads with utf-8-sig", 'encoding="utf-8-sig"' in src)
    finally:
        cp.SCRATCH = real_scratch
        cp.read_registry = real_read
        cp.core_process_pids = real_pids
        cp._is_core_pid = real_is_core
        cp._proc_exe = real_proc_exe
        shutil.rmtree(scratch, ignore_errors=True)

    failed = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} hold, {len(failed)} failing")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
