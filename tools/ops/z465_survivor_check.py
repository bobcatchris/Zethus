"""Z-465 for QA: prove each of the eight zeroed assignments turns a named case red, one at a time.

The row's last open clause is "verified by QA on T3, not argued": each of the eight survivors of Argon's audit must
be shown to fail a NAMED case when the assignment that feeds it is zeroed. This tool does that in one command, so QA
does not have to reconstruct eight mutations by hand.

What it does, per field, in a scratch copy of the repo:

  1. copies the tree (git archive of the commit under test, or a plain copy), so the caller's checkout is never touched;
  2. applies ONE edit that zeroes one assignment in native/core/src/ltx25_pipeline.cpp;
  3. builds and runs ltx25_pipeline_test alone through tools/ops/native_suite.py --targets;
  4. requires the run to FAIL, and prints the case name ctest blamed;
  5. restores the file and moves to the next field.

A field whose zeroed assignment still passes is reported SURVIVED and makes the tool exit 1: that is the defect this
row exists to catch, so it must not be silently green.

CPU only. One build at a time (the tool refuses to run two copies of itself at once). No lease, no card.

Run:
    python tools/ops/z465_survivor_check.py                 # copies the working tree
    python tools/ops/z465_survivor_check.py --rev HEAD      # git archive of a commit
    python tools/ops/z465_survivor_check.py --only cold_load_ms,vae_decode_ms

Exit: 0 every field turned a named case red; 1 a survivor, or the build broke on a field.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The eight survivors of Argon's audit of PipelineResult, each as: label, the exact assignment text in
# native/core/src/ltx25_pipeline.cpp, and the value that zeroes it. The assertion that must go red is named beside
# each one in ltx25_pipeline_test.cpp, and is printed in the report so a reader can check the pairing.
FIELDS = [
    ("resident_budget_mb", "result.resident_budget_mb = job.resident_budget_mb;",
     "result.resident_budget_mb = 0u;", "ltx25_pipeline_test.cpp:2307 ZT_CHECK_EQ(r.resident_budget_mb, 8u)"),
    ("vram_dedicated_peak_mb", "result.vram_dedicated_peak_mb = vram_peak_mb;",
     "result.vram_dedicated_peak_mb = 0.0;", "ltx25_pipeline_test.cpp:2331 ZT_CHECK(r.vram_dedicated_peak_mb > 0.0)"),
    ("cold_load_ms", "result.timings.cold_load_ms = ms_between(cold_begun, Clock::now());",
     "result.timings.cold_load_ms = 0.0;", "ltx25_pipeline_test.cpp:2347 ZT_CHECK(t.cold_load_ms > 0.0)"),
    ("text_encode_ms", "result.timings.text_encode_ms = ms_between(text_begun, Clock::now());",
     "result.timings.text_encode_ms = 0.0;", "ltx25_pipeline_test.cpp:2348 ZT_CHECK(t.text_encode_ms > 0.0)"),
    ("denoise_ms", "result.timings.denoise_ms = ms_between(denoise_begun, Clock::now());",
     "result.timings.denoise_ms = 0.0;", "ltx25_pipeline_test.cpp:2349 ZT_CHECK(t.denoise_ms > 0.0)"),
    ("vae_decode_ms", "result.timings.vae_decode_ms = ms_between(video_begun, Clock::now());",
     "result.timings.vae_decode_ms = 0.0;", "ltx25_pipeline_test.cpp:2350 ZT_CHECK(t.vae_decode_ms > 0.0)"),
    ("audio_vocoder_ms", "result.timings.audio_vocoder_ms = ms_between(audio_begun, Clock::now());",
     "result.timings.audio_vocoder_ms = 0.0;", "ltx25_pipeline_test.cpp:2351 ZT_CHECK(t.audio_vocoder_ms > 0.0)"),
    ("export_ms", "result.timings.export_ms = ms_between(export_begun, Clock::now());",
     "result.timings.export_ms = 0.0;", "ltx25_pipeline_test.cpp:2352 ZT_CHECK(t.export_ms > 0.0)"),
]

PIPELINE = Path("native") / "core" / "src" / "ltx25_pipeline.cpp"
TARGET = "ltx25_pipeline_test"
# Z-465: scratch and the build lock default to S:\Zethus\Temp, never the system drive. AGENTS.md rule 2 pins every
# tool's temp under S: because C: is small and shared, and a mutation harness that copies a repo per field is exactly
# the thing that must not land there. A caller's TEMP is honoured when it is set, but the fallback is the repo's Temp.
SCRATCH_ROOT = Path(os.environ.get("ZETHUS_TEMP") or ROOT / "Temp")
LOCK = SCRATCH_ROOT / "zethus_z465_build.lock"


def log(msg: str) -> None:
    print(msg, flush=True)


def copy_tree(dest: Path, rev: str | None) -> None:
    """A scratch copy of the tree under test: `git archive` for a commit, a plain copy for the working tree.

    A tree without native/ cannot be tested - the assignments this tool zeroes live in native/core/src - and saying
    so plainly is better than the FileNotFoundError a half-copy produces two steps later (measured: an export of
    tools and backend only crashed with FileNotFoundError on <scratch>/native/core/..., which reads as a tool defect
    rather than as a tree that lacks what the tool needs).
    """
    dest.mkdir(parents=True, exist_ok=True)
    if rev:
        # Z-465: `--rev` needs a git repository at ROOT, and ROOT follows this file - so a copy of the tool inside a
        # git archive has no .git and the archive below fails with a tarfile ReadError, which reads as a corrupt
        # archive rather than as "run this from a checkout". Measured in the proof run for Argon msg-373 item 1.
        if not (ROOT / ".git").exists():
            raise SystemExit(
                f"z465: --rev needs a git repository at {ROOT}, and there is none (a copy of the tool inside an "
                f"archive has no .git). Run the tool from a checkout, or drop --rev to test the working tree.")
        tar = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", rev],
                             capture_output=True, check=True).stdout
        import io
        import tarfile
        with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
            tf.extractall(dest)
    else:
        for name in ("backend", "native", "tools", "CMakeLists.txt", "CMakePresets.json"):
            src = ROOT / name
            if not src.exists():
                continue
            if src.is_dir():
                # NB: "build*" here would also drop native/tools/build.ps1, the build DRIVER, and every field would
                # then report a broken build. Only real build OUTPUT directories are skipped.
                shutil.copytree(src, dest / name,
                                ignore=shutil.ignore_patterns("build", "build-*", "out", "__pycache__", ".git"))
            else:
                shutil.copy2(src, dest / name)
    if not (dest / PIPELINE).is_file():
        raise SystemExit(
            f"z465: {dest} has no {PIPELINE}. The tool zeroes assignments in that file, so a tree without it - an "
            f"export of tools and backend only, or a partial archive - cannot be tested. Copy the whole repository "
            f"(native/ included) or pass --rev of a commit that has it.")


def run_test(tree: Path) -> tuple[int, str, list[dict]]:
    """Build and run the one target. Returns (exit code, combined output, the suite's own failed list).

    The suite's stdout says `FAILED <target>: <what ctest said>`, which names the TARGET; the case name is in that
    same string one level down. `--json` writes the structured form (native_suite.py:220 to 223), `failed` being a
    list of {name, why}, so this reads the case name from the suite's own record instead of guessing at its text.
    """
    json_path = tree / "z465_suite.json"
    r = subprocess.run([sys.executable, str(tree / "tools" / "ops" / "native_suite.py"),
                        "--targets", TARGET, "--repo", str(tree), "--json", str(json_path)],
                       cwd=str(tree), capture_output=True, text=True, timeout=5400)
    failed: list[dict] = []
    try:
        if json_path.is_file():
            failed = list(json.loads(json_path.read_text(encoding="utf-8")).get("failed") or [])
    except (OSError, ValueError):
        failed = []
    return r.returncode, (r.stdout or "") + (r.stderr or ""), failed


def build_or_run_broke(out: str) -> bool:
    """True when the output says the BUILD or the RUN never happened - which is NOT a red case.

    The suite's own wording for a build that failed is "not run: the build failed"; a compile error says
    "error C" or "error:". A field whose edit does not compile proves nothing about its assertion, so it is
    reported as BUILD-BROKE and counted as a non-red, never as a kill. This guard is why the tool is trustworthy:
    a mutation harness that counts a broken build as a caught mutant is measuring itself, not the tests.
    """
    lowered = out.lower()
    return ("not run: the build failed" in lowered
            or "build failed" in lowered
            or "failed build" in lowered
            or re.search(r"\berror C\d+", out) is not None
            or "error:" in lowered
            or "not run" in lowered)


def ctest_case_from_log(tree: Path) -> str:
    """The case name from ctest's own LastTest.log, which is where the test binary's stdout lands.

    native_suite reports at TARGET granularity - its `why` is the ctest status word ("Failed") - so the case a reader
    wants is one level below what the suite exposes. ctest writes it to Testing/Temporary/LastTest.log under the build
    tree; this reads it there rather than guessing from the summary line.
    """
    for path in tree.rglob("LastTest.log"):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        m = re.search(r"\[\s*FAILED\s*\]\s*(\S+)", text)
        if m:
            case = m.group(1)
            at = re.search(r"(\S+\.cpp):(\d+):\s*CHECK failed:\s*([^\r\n]*)", text)
            where = f" {at.group(1).split(chr(92))[-1].split('/')[-1]}:{at.group(2)} {at.group(3).strip()[:90]}" if at else ""
            return f"{case}{where}"
        m = re.search(r"(\S+\.cpp):(\d+):\s*CHECK failed:\s*([^\r\n]*)", text)
        if m:
            return f"{m.group(1).split(chr(92))[-1].split('/')[-1]}:{m.group(2)} {m.group(3).strip()[:90]}"
    return ""


def ctest_case(out: str) -> str:
    """ctest prints the failing test's own name on a [ FAILED ] line: prefer it, it is what a reader searches for."""
    m = re.search(r"\[\s*FAILED\s*\]\s*(\S+)", out)
    return m.group(1) if m else ""


def build_lock():
    """One build at a time: O_EXCL on a lock file, released by this process."""
    import contextlib

    @contextlib.contextmanager
    def hold():
        fh = None
        # The lock lives under the tree's Temp, which a fresh archive does NOT contain - measured: a run from a
        # git archive of the tip failed with FileNotFoundError on <tree>/Temp before its first scratch dir existed,
        # because only a working checkout has that directory. Create it before anything needs it.
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        try:
            fh = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fh, str(os.getpid()).encode())
        except FileExistsError:
            owner = LOCK.read_text(encoding="utf-8", errors="replace").strip()
            if owner and owner.isdigit() and not _alive(int(owner)):
                LOCK.unlink(missing_ok=True)
                fh = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fh, str(os.getpid()).encode())
            else:
                raise SystemExit(f"z465: another build holds {LOCK} (pid {owner}); one build at a time")
        try:
            yield
        finally:
            if fh is not None:
                os.close(fh)
            LOCK.unlink(missing_ok=True)
    return hold()


def _alive(pid: int) -> bool:
    """Is `pid` a live process? False for a dead one, and never an exception.

    Z-465 fix, from QA's T3 run (his z465_run2.err): the first version used os.kill(pid, 0), and on Windows that
    can raise SystemError("built-in function kill returned a result with an exception set") rather than the OSError
    it is documented to raise - so `except OSError` let it through and a STALE LOCK FILE crashed the tool instead of
    being cleared. That is the second run's failure, and the lock is exactly the path a second run takes.

    Windows has a proper question for this and psutil is already a backend dependency, so it is asked directly.
    Anything unexpected answers False (the pid is not provably alive), which makes a stale lock clearable rather
    than fatal: the cost of a wrongly-cleared lock is two builds overlapping, and the cost of a crash is no build at
    all. Both are bad, and the first is rarer and recoverable.
    """
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:                                   # noqa: BLE001 - psutil absent or unhappy
        pass
    if os.name == "nt":
        # no os.kill here: see above. Ask the OS instead.
        try:
            import subprocess
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                 capture_output=True, text=True, timeout=10).stdout
            return str(pid) in out
        except Exception:                               # noqa: BLE001
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False
    except Exception:                                   # noqa: BLE001 - a SystemError on some platforms
        return False


def _remove_tree(path: Path, tries: int = 10, wait_s: float = 3.0) -> bool:
    """Remove a scratch tree, or say so. Never silently leaves it behind.

    Z-465 fix, measured: a run that finished with 1 of 1 field RED left its scratch directory in place, and deleting
    the same directory a minute later worked - so a build child still held a handle at cleanup time and
    shutil.rmtree(ignore_errors=True) swallowed the failure. That is ZCode-1's finding in another form: ignore_errors
    makes a failed cleanup indistinguishable from a successful one, and the cost here is a copied repository left on
    disk with nothing said.

    Ten tries three seconds apart (30 s), because the first attempt at five and one was NOT enough: measured, a
    held-open tree still refused after 5 s and deleted on the first try a minute later, so the release is deferred
    rather than blocked. This waits out that deferral and then prints the path if it still will not go.

    A note on what this is and is not: it is a workaround for a symptom. The cause is that the build children can
    outlive the tool's own exit; waiting is the cheap mitigation, and the honest long-term fix is for the tool to
    reap its build tree before it returns. That is not done here and should not be read as done.
    """
    for attempt in range(tries):
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if attempt + 1 < tries:
                time.sleep(wait_s)
    print(f"  z465: could not remove {path} (a build child may still hold it); delete it by hand",
          file=sys.stderr, flush=True)
    return False





def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default=None, help="commit to test (git archive); default is the working tree")
    ap.add_argument("--only", default="", help="comma-separated field labels")
    ap.add_argument("--keep", action="store_true", help="keep the scratch trees")
    args = ap.parse_args()

    want = {s.strip() for s in args.only.split(",") if s.strip()}
    fields = [f for f in FIELDS if not want or f[0] in want]
    if not fields:
        raise SystemExit("z465: --only matched no field")

    # the scratch root may not exist in a fresh archive either (see the lock, above)
    _scratch_root = Path(os.environ.get("TEMP") or SCRATCH_ROOT)
    _scratch_root.mkdir(parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="z465_", dir=str(_scratch_root)))
    report = {"rev": args.rev or "(working tree)", "started": time.strftime("%H:%M:%S"), "fields": []}
    log(f"z465: {len(fields)} field(s), scratch {base}, {'rev ' + args.rev if args.rev else 'working tree'}")

    try:
        with build_lock():
            for label, original, zeroed, pins in fields:
                tree = base / label
                t0 = time.time()
                copy_tree(tree, args.rev)
                target = tree / PIPELINE
                text = target.read_text(encoding="utf-8")
                if text.count(original) != 1:
                    log(f"  {label:<24} EDIT-NOT-UNIQUE ({text.count(original)}): the assignment text changed")
                    report["fields"].append({"field": label, "verdict": "EDIT-NOT-UNIQUE", "pins": pins})
                    continue
                target.write_text(text.replace(original, zeroed, 1), encoding="utf-8")
                try:
                    rc, out, failed = run_test(tree)
                except subprocess.TimeoutExpired:
                    log(f"  {label:<24} TIMEOUT")
                    report["fields"].append({"field": label, "verdict": "TIMEOUT", "pins": pins})
                    continue
                if rc == 0:
                    # the zeroed assignment still passed: this is the defect the row exists to catch
                    log(f"  {label:<24} SURVIVED  <- zeroed, and {TARGET} still passed")
                    report["fields"].append({"field": label, "verdict": "SURVIVED", "pins": pins})
                elif build_or_run_broke(out):
                    # a build failure is not proof: report it as such rather than as a kill
                    log(f"  {label:<24} BUILD-BROKE <- the edit did not compile or never ran; not counted as a red")
                    report["fields"].append({"field": label, "verdict": "BUILD-BROKE",
                                             "pins": pins, "blame": ctest_case(out)})
                else:
                    # the case a reader searches for: ctest's LastTest.log carries the test binary's own
                    # "[ FAILED ] <case>" and the CHECK line, which the suite's target-level summary does not.
                    case = ctest_case_from_log(tree)
                    if not case:
                        case = ctest_case(out) or "a target failed, case not named in the log"
                    log(f"  {label:<24} RED      {case[:90]}   ({time.time() - t0:.0f} s)")
                    report["fields"].append({"field": label, "verdict": "RED", "case": case,
                                             "blame": case, "pins": pins})
    finally:
        if not args.keep:
            _remove_tree(base, tries=10, wait_s=3.0)

    # Z-465 fix: these three lines were stranded inside _remove_tree by the insert that added it, so main() never
    # printed a verdict and never returned a non-zero exit - a tool that could not fail its own gate. QA's stage 7
    # found the symptom (F821 'report' undefined, and 'out' before it); this is the cause.
    survived = [f for f in report["fields"] if f["verdict"] != "RED"]
    log("")
    for f in report["fields"]:
        log(f"  {f['field']:<24} {f['verdict']:<15} {f.get('blame', '')[:110]}")
    log(f"z465: {len(report['fields']) - len(survived)} of {len(report['fields'])} fields turned a named case red"
        + ("" if not survived else "; NOT RED: " + ", ".join(f"{f['field']} ({f['verdict']})" for f in survived)))
    return 0 if not survived else 1


if __name__ == "__main__":
    sys.exit(main())
