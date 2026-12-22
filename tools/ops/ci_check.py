"""Local CI Gate for Project Zethus.

Verifies:
1. Frontend build (TypeScript typecheck + Vite production bundle), zero errors and zero warnings.
2. Backend compilation (py_compile on all backend/app files).
3. Brand purity scan (checks for banned vendor/external tool strings in production files).
4. Memory profile policy (owner msg-010 opened the choice msg-004 had locked, msg-011 set the split
   defaults): only Profiles 1, 2 and 4 may be selected, still images default to Profile 1 and video to
   Profile 4, a user override is honoured, and the worker sets the per-kind profile before every job.
   Nothing applies it any more (the Python memory manager is deleted, handoff 2026-12-20): no code may
   call a memory manager's profile, and its tuning knobs and ``pinnedMemory`` stay forbidden. Static
   scan, no GPU, no torch.
5. Desktop wrapper isolation (Z-015): the optional window in src-tauri/ must not touch the browser
   workflow. The studio sources and the dev scripts do not know it exists, the gateway serves the studio
   only when asked, the wrapper never restarts a running engine (Rule 1) and its build stays on S:.
   Static scan, no cargo needed. Passes trivially when src-tauri/ is absent.
6. Frontend behaviour probes (Z-300): the node probes that pin the Studio's failure behaviour
   (probe_catalogue_degraded, probe_block_bytes_option, probe_h3_rack, probe_attention_telemetry_ui)
   run as a gate, so a probe cannot rot ungated the way probe_attention_telemetry_ui once did.
   Each probe is judged on its exit code under a timeout; node is required (stage 1 needs it too).
7. Undefined-name gate (Z-306): probe_undefined_names.py runs ruff's E9,F63,F7,F82 class over the
   first-party tree and is judged on its exit code, and its --self-test proves the gate bites; the
   sixteen undefined names msg-133 found statically are a permanent catch, not a one-night fix.
8. Runner live drive (Z-339): probe_runner_live_drive.py starts the generation runner in a fresh
   interpreter from the repo root and drives run() against a stub gateway (a job that completes,
   one that fails named, one that is cancelled), requiring the receipt each time; mutants with
   the bare import and without the sys.path insert go red. The 13:36 window death was a bare
   import inside run() that a source pin could not see; this runs the path instead.
9. PowerShell automatic variables (Z-338): probe_powershell_automatic_vars.py scans every .ps1
   and the PowerShell embedded in Python for an assignment to an automatic variable ($pid and
   friends), which fails silently at runtime and read as zeros - the guard saw nothing for six
   days for exactly that reason.
10. Launcher machine paths (Z-264): no launcher or session script may carry an absolute
    machine path (a drive-letter path to another tree or env); fallbacks derive the project
    venv from their own tree instead. Static scan of the launcher/session scope; Python files
    are judged on their string values, so escapes are not paths and raw pins are.
12. Command-queue reader exit (Z-425): probe_cmdq_reader_exit.py ends stand-in workers by terminate, kill, a fast exit and a
    clean one, and requires that the next worker the real GatewayState.ensure_worker spawns reads a command, is re-sent
    unapplied settings, and that a claim held by the dead worker is failed (CPU only, no engine, no GPU). The stage also runs
    the mailbox poster's guards (Z-557): probe_post_letter_isolation.py and `post_letter.py --self-test`.
13. Hybrid pre-stage (Z-458): probe_hybrid_prestage.py checks hybrid pre-staging, memory eviction, and gateway routing.
14. Native suite (Z-454): native_suite.py runs when native/ diff is non-empty.
15. Gateway failure and visibility pins (Z-463): probe_failure_modes.py and probe_enhance_stage_visibility.py pin gateway failure modes and stage visibility without mutants; self-test mutant turns red; probe_shared_accounting.py (Z-508) runs first, probe_core_freshness.py (Z-531) second, probe_venv_hard_deps.py (Z-540) third, probe_bank_plan_provenance.py (Z-547) fourth.

Brand purity scope: Python, TypeScript, HTML, CSS and JSON under backend/app and frontend/src.
Two kinds of line are deliberately not violations:
* identifiers that exist only to talk to the reference engine, which live in lines that carry the
  ``REFERENCE_ENGINE`` / ``ZETHUS_REFERENCE`` marker (see backend/app/config.py);
* legal notices (``Copyright ...`` / ``SPDX-License-Identifier ...`` comment lines) on vendored
  third-party files. Their licenses require the notice to stay in the source file, so the scan
  reports them as notes instead of failing, and prints every one so a reviewer can audit them.
"""
import ast
import json
import os
import re
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FRONTEND = ROOT / "frontend"
BACKEND = ROOT / "backend"

BANNED_BRAND_TERMS = [
    "zethus",
    "zethus",
    "kokon",
    "comfyui",
    "automatic1111",
    "sd-webui",
]

SCANNED_SUFFIXES = (".py", ".ts", ".tsx", ".html", ".css", ".json")

# Z-265: the shipped native kernels are built by PowerShell scripts and declared in C++/HIP
# sources, and the loaded artefacts are .pyd/.dll files whose names nothing else reads. The
# brand lived there - "zethus_wmma.pyd" was built, linked and imported for months without the
# scan ever seeing it. These suffixes are read for build sources and listing lines only; the
# vendored engine under backend/engine stays out of scope by design.
KERNEL_BUILD_SUFFIXES = (".ps1", ".cpp", ".hpp", ".h", ".hip")
BINARY_NAME_SUFFIXES = (".pyd", ".dll")

# Excluded paths from brand purity checks (benchmarks, references, git; `memory` was the old Python memory manager's home under
# backend/app, gone since Z-186 - no tracked path carries the name any more)
EXCLUDED_PARTS = {
    ".git", "node_modules", "dist", ".vite", "__pycache__",
    "kokon_ref", "kokon_bench", ".github", "results", "memory"
}

REFERENCE_MARKERS = ("reference_engine", "zethus_reference")
LEGAL_NOTICE = re.compile(r"^\s*(#|//|/\*|\*)\s*(copyright\b|spdx-license-identifier\b)", re.IGNORECASE)


def log(msg, ok=True):
    prefix = "[OK]" if ok else "[FAIL]"
    print(f"{prefix} {msg}")


def check_frontend():
    print("\n--- [1/16] Frontend Build & Typecheck ---")
    try:
        res = subprocess.run(
            ["npm.cmd", "run", "build"],
            cwd=str(FRONTEND),
            capture_output=True,
            text=True,
            check=True
        )
    except subprocess.CalledProcessError as e:
        log(f"Frontend build failed:\n{e.stderr or e.stdout}", ok=False)
        return False
    output = (res.stdout or "") + (res.stderr or "")
    warnings = [line.strip() for line in output.splitlines()
                if re.search(r"\bwarn(ing)?\b|\(!\)", line, re.IGNORECASE) and "npm warn" not in line.lower()]
    if warnings:
        log("Frontend build emitted warnings (the gate is zero errors AND zero warnings):", ok=False)
        for line in warnings[:20]:
            print(f"       {line}")
        return False
    log("Frontend TypeScript and Vite build passed cleanly (zero errors, zero warnings).")
    return True


def check_backend():
    print("\n--- [2/16] Backend Syntax & Compilation ---")
    failed = False
    py_files = list((BACKEND / "app").rglob("*.py"))
    for py in py_files:
        try:
            py_compile.compile(str(py), doraise=True)
        except py_compile.PyCompileError as e:
            log(f"Compile failed for {py.relative_to(ROOT)}: {e.msg}", ok=False)
            failed = True
    if not failed:
        log(f"Backend syntax check passed across {len(py_files)} Python modules.")
        return True
    return False


def check_brand_purity():
    print("\n--- [3/16] Brand Purity Scan ---")
    violations = []
    notices = []
    scan_roots = [BACKEND / "app", FRONTEND / "src"]
    for scan_root in scan_roots:
        for root, dirs, files in os.walk(scan_root):
            if any(part in Path(root).parts for part in EXCLUDED_PARTS):
                continue
            for f in files:
                if not f.endswith(SCANNED_SUFFIXES):
                    continue
                path = Path(root) / f
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                for lno, line in enumerate(text.splitlines(), 1):
                    low = line.lower()
                    hits = [term for term in BANNED_BRAND_TERMS if term in low]
                    if not hits or any(marker in low for marker in REFERENCE_MARKERS):
                        continue
                    if LEGAL_NOTICE.match(line):
                        notices.append((path.relative_to(ROOT), lno, line.strip()))
                        continue
                    for term in hits:
                        violations.append((path.relative_to(ROOT), lno, term, line.strip()))
    # Z-265: the kernel build chain - scripts that emit the artefact name, C++/HIP sources
    # that declare the PyInit_* symbol, and any listing line that names a loaded binary. A
    # name that ships in a build script or a PyInit symbol is brand in the same sense a
    # Python import line is, and stage 3 could not see any of it before this block.
    for scan_root in scan_roots:
        for root, dirs, files in os.walk(scan_root):
            if any(part in Path(root).parts for part in EXCLUDED_PARTS):
                continue
            for f in files:
                is_build = f.endswith(KERNEL_BUILD_SUFFIXES)
                is_binary = f.endswith(BINARY_NAME_SUFFIXES)
                if not (is_build or is_binary):
                    continue
                path = Path(root) / f
                if is_binary:
                    # a binary's own file name is the shipped identity: judge the name only
                    lines = [(1, f)]
                else:
                    try:
                        text = path.read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        continue
                    lines = list(enumerate(text.splitlines(), 1))
                for lno, line in lines:
                    low = line.lower()
                    hits = [term for term in BANNED_BRAND_TERMS if term in low]
                    if not hits or any(marker in low for marker in REFERENCE_MARKERS):
                        continue
                    if LEGAL_NOTICE.match(line):
                        notices.append((path.relative_to(ROOT), lno, line.strip()))
                        continue
                    for term in hits:
                        violations.append((path.relative_to(ROOT), lno, term, line.strip()))

    for path, lno, ltext in notices:
        print(f"[NOTE] legal notice kept in place (license requires it) {path}:{lno}: {ltext}")
    if violations:
        for path, lno, term, ltext in violations:
            log(f"Brand violation in {path}:{lno} (term: '{term}'): {ltext}", ok=False)
        return False
    log(f"Brand purity scan passed (zero unauthorized vendor terms; {len(notices)} legal notice(s) retained).")
    return True


# The profile's own tuning knobs. None may appear as a keyword argument or a dict key anywhere in
# backend/app (the vendored memory manager itself is not scanned): the offload layout, the weight
# budgets and the layer streaming are whatever Profile 4 defines.
PROFILE_TUNING_KNOBS = (
    "budgets", "asyncTransfers", "smartPinning", "readAhead", "perc_reserved_mem_max", "partialPinning",
    "prefetchWindow", "autoPreload", "workingVRAM", "vram_safety_coefficient", "pinnedPEFTLora",
    "cudaGraphs", "coTenantsMap",
)


def _git_tracked_or_unignored(root):
    """(listed, reason): the paths git lists for the work tree at root (tracked, plus untracked and not ignored),
    relative to root; or None and the reason when that list is not used (no .git of its own: a synthetic tree, a
    copy without git; git missing, not run, timed out or failing).

    Limits of the list (Z-799). --exclude-standard also reads the user's global excludes (core.excludesFile) and
    .git/info/exclude, not only the .gitignore files: an UNTRACKED offender that one of those hides is not scanned.
    A TRACKED offender is always scanned, and a clean CI checkout has no untracked ones. An untracked nested
    repository or a submodule is listed as one directory entry ending in a slash, with no files under it;
    _scan_candidates walks those.
    One git call only: a second one would cost the stage its time budget on this machine."""
    if not (root / ".git").exists():
        return None, "no .git at the scan root"
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                             capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None, "git timed out after 60 s"
    except FileNotFoundError:
        return None, "git is not installed"
    except OSError as error:
        return None, f"git did not run ({error})"
    if out.returncode != 0:
        return None, f"git exited {out.returncode}"
    return [p for p in out.stdout.decode("utf-8", errors="replace").split("\0") if p], None


def _scan_candidates(root, excludes, say=None):
    """Files for the stage-4 last scan, as paths under root, never inside an excluded name (Z-799).

    In a git work tree this is git's own list (tracked, plus untracked and not ignored), so Temp, node_modules
    and the other ignored trees are never walked. Anywhere else (probe_profile_lock's synthetic tree under Temp,
    a copy without git, a git that fails) it is a walk that prunes the excluded directory names before it
    descends. say(line), when given, is called once with the reason git was not used, and once more when git's
    list names paths the disk lacks (the stage prints both as notes)."""
    listed, reason = _git_tracked_or_unignored(root)
    if listed is None:
        if say is not None:
            say(f"last scan walked the tree, not git's list: {reason}")
        listed = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in excludes]
            listed.extend(os.path.relpath(os.path.join(dirpath, name), root) for name in filenames)
    found = []
    missing = []
    for rel in listed:
        if any(part in excludes for part in Path(rel).parts):
            continue
        path = root / rel
        if path.is_file():
            found.append(path)
        elif path.is_dir():
            # Z-799 hole: git lists an untracked nested repository or a submodule as one entry "sub/" with no files
            # under it, and the old rglob read it. Walk it with the same prune as the fallback walk.
            for dirpath, dirnames, filenames in os.walk(path):
                dirnames[:] = [d for d in dirnames if d not in excludes]
                found.extend(Path(dirpath) / name for name in filenames if name not in excludes)
        else:
            # git lists a path the disk no longer has (a deleted tracked file, a sparse tree): skipped, not a crash
            missing.append(rel)
    if missing and say is not None:
        say(f"{len(missing)} path(s) git lists are missing on disk and were skipped (first: {missing[0]})")
    return found


def check_memory_profile():
    print("\n--- [4/16] Memory Profile Policy (1/2/4; image=1, video=4) ---")
    app = BACKEND / "app"
    knobs = "|".join(PROFILE_TUNING_KNOBS)
    knob_use = re.compile(rf"(?:\b(?:{knobs})\s*=(?!=)|[\"'](?:{knobs})[\"']\s*:)")
    problems = []
    profile_calls = []
    for py in sorted(app.rglob("*.py")):
        if "memory" in py.relative_to(app).parts:
            continue
        rel = py.relative_to(ROOT)
        for lno, line in enumerate(py.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            code = line.split("#", 1)[0]
            if knob_use.search(code):
                problems.append(f"{rel}:{lno}: tunes the profile ({line.strip()})")
            if re.search(r"\boffload\.all\(", code):
                problems.append(f"{rel}:{lno}: bypasses the profile with offload.all ({line.strip()})")
            if re.search(r"\bpinnedMemory\s*=\s*(?!False\b)", code):
                problems.append(f"{rel}:{lno}: pinnedMemory may only be False ({line.strip()})")
            if re.search(r"\.profile\(", code):
                profile_calls.append((rel, lno, code.strip()))
            if re.search(r"\bprofile_no\s*=\s*(?!config\.MEMORY_PROFILE\b)", code):
                problems.append(f"{rel}:{lno}: profile_no must be config.MEMORY_PROFILE ({line.strip()})")
    # handoff 2026-12-20: the Python memory manager that applied a profile is deleted; a call to one is the return of the
    # legacy generator, not a second place that applies the policy
    if profile_calls:
        problems.append(f"no Python code may call a memory manager's profile (nothing applies a profile any more); found: "
                        f"{[f'{rel}:{lno}' for rel, lno, _ in profile_calls]}")
    # owner msg-010 opens the choice: Profiles 1, 2 and 4 may run, 4 stays the default, and nothing else
    cfg = (app / "config.py").read_text(encoding="utf-8")
    if not re.search(r"^MEMORY_PROFILES\s*=\s*\(1,\s*2,\s*4\)\s*(?:#.*)?$", cfg, re.M):
        problems.append("backend/app/config.py: MEMORY_PROFILES must be (1, 2, 4) (owner msg-010)")
    if not re.search(r"^MEMORY_PROFILE_DEFAULT\s*=\s*4\s*(?:#.*)?$", cfg, re.M):
        problems.append("backend/app/config.py: MEMORY_PROFILE_DEFAULT must be 4 (the safe default)")
    if not re.search(r"^MEMORY_PROFILE\s*=\s*MEMORY_PROFILE_DEFAULT\s*(?:#.*)?$", cfg, re.M):
        problems.append("backend/app/config.py: MEMORY_PROFILE must start at MEMORY_PROFILE_DEFAULT")
    # owner msg-011: split defaults - still image pipelines run Profile 1, video pipelines Profile 4
    if not re.search(r"^MEMORY_PROFILE_IMAGE_DEFAULT\s*=\s*1\s*(?:#.*)?$", cfg, re.M):
        problems.append("backend/app/config.py: MEMORY_PROFILE_IMAGE_DEFAULT must be 1 (owner msg-011)")
    if not re.search(r"^MEMORY_PROFILE_VIDEO_DEFAULT\s*=\s*4\s*(?:#.*)?$", cfg, re.M):
        problems.append("backend/app/config.py: MEMORY_PROFILE_VIDEO_DEFAULT must be 4 (owner msg-011)")
    if not re.search(r"def set_profile_for_kind\(kind", cfg):
        problems.append("backend/app/config.py: set_profile_for_kind(kind) is missing")
    # Z-355: the one call before every job is the worker's (the loader that also made it is deleted)
    worker = (app / "engine" / "worker.py").read_text(encoding="utf-8")
    if not re.search(r"config\.set_profile_for_kind\(", worker):
        problems.append("backend/app/engine/worker.py: the worker must set the per-kind default "
                        "(config.set_profile_for_kind) before every job")

    # Z-101: the split policy is enforced by BEHAVIOUR, not only by the presence of the constants.
    def _fn_body(src: str, header: str) -> str:
        start = src.find(header)
        if start < 0:
            return ""
        nxt = src.find("\ndef ", start + len(header))
        return src[start:] if nxt < 0 else src[start:nxt]

    selector = _fn_body(cfg, "def set_profile_for_kind(")
    if selector:
        if "_USER_MEMORY_PROFILE is not None" not in selector:
            problems.append("backend/app/config.py: set_profile_for_kind must honour the operator override first")
        if "MEMORY_PROFILE_IMAGE_DEFAULT" not in selector or "MEMORY_PROFILE_VIDEO_DEFAULT" not in selector:
            problems.append("backend/app/config.py: set_profile_for_kind must set the image default for 'image' "
                            "and the video default otherwise (the split, owner msg-011)")
    cap_fn = _fn_body(cfg, "def set_vram_cap_from_total(")
    if "MEMORY_PROFILE_VIDEO_DEFAULT" in cap_fn:
        problems.append("backend/app/config.py: set_vram_cap_from_total must never move the VIDEO default - "
                        "video pipelines stay on Profile 4; only the image default scales down on small cards")
    for py in sorted(app.rglob("*.py")):
        if py.name == "config.py":
            continue
        for lno, line in enumerate(py.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if re.search(r"\bconfig\.MEMORY_PROFILE\s*=(?!=)", line.split("#", 1)[0]):
                problems.append(f"{py.relative_to(ROOT)}:{lno}: nothing outside config.py may assign "
                                f"config.MEMORY_PROFILE (use set_memory_profile / set_profile_for_kind)")
    # Z-052: the cap is derived from the installed card; the launcher must not pin it back to a constant.
    # (A synthetic tree from probe_profile_lock has no tools/ops, so the check only runs where it exists.)
    # Z-335: BOTH launchers, because the owner's Studio runs through the .bat. backend/run-backend.bat
    # line 59 pinned ZETHUS_VRAM_CAP_MB=21280 from the initial commit (39f10a64), 404 MB above the
    # 20,876 the card derives, so the Studio judged and planned against a cap no swarm window uses.
    for _rel in (("tools", "ops", "start_backend.ps1"), ("backend", "run-backend.bat")):
        launcher = ROOT.joinpath(*_rel)
        if launcher.exists() and re.search(r"ZETHUS_VRAM_CAP_MB\s*=", launcher.read_text(encoding="utf-8")):
            problems.append(f"{'/'.join(_rel)}: must not pin ZETHUS_VRAM_CAP_MB (the cap is derived from "
                            "the installed card; the env var is a manual override, not a default)")
    # Z-302 (Argon msg-128 section 2): ZETHUS_SHARED_ALLOWANCE_MB is a diagnostic an operator sets
    # for one run (AGENTS.md rule 4); no tracked launcher or wrapper source may set it, because its
    # mere presence makes config.VRAM_SHARED_ALLOWANCE_OVERRIDDEN true and the guard then judges
    # spill against a fixed allowance instead of the pinned accounting (Z-026). The one shipped
    # offender was backend/run-backend.bat:61 (`set ZETHUS_SHARED_ALLOWANCE_MB=1536`, 4ceef3c2).
    # Probe/receipt diagnostic uses are .py/.json and out of scope here; a deliberate diagnostic
    # setter in a scanned file must carry the marker ZETHUS_ALLOWANCE_DIAGNOSTIC on the same line.
    allowance_set = re.compile(
        r"(?:set\s+\"?ZETHUS_SHARED_ALLOWANCE_MB\s*=|\$env:ZETHUS_SHARED_ALLOWANCE_MB\s*="
        r"|SetEnvironmentVariable\(\s*\"ZETHUS_SHARED_ALLOWANCE_MB\""
        r"|export\s+ZETHUS_SHARED_ALLOWANCE_MB\s*=|^\s*ZETHUS_SHARED_ALLOWANCE_MB\s*="
        r"|set_var\(\s*\"ZETHUS_SHARED_ALLOWANCE_MB\")",
        re.IGNORECASE)
    scan_excludes = {".git", "node_modules", "Temp", "outputs", "graphify-out", "dist",
                     "__pycache__", "graph-vault"}
    for path in sorted(_scan_candidates(ROOT, scan_excludes, say=lambda line: print(f"[NOTE] {line}"))):
        is_script = path.suffix.lower() in (".bat", ".cmd", ".ps1", ".sh")
        is_wrapper_rs = path.suffix.lower() == ".rs" and "src-tauri" in path.parts and "src" in path.parts
        if not (is_script or is_wrapper_rs):
            continue
        for lno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if allowance_set.search(line) and "ZETHUS_ALLOWANCE_DIAGNOSTIC" not in line:
                problems.append(f"{path.relative_to(ROOT)}:{lno}: sets ZETHUS_SHARED_ALLOWANCE_MB "
                                f"(rule 4: a diagnostic override for one run, never a shipped default; Z-302)")
    # Z-340: the owner's launcher sets CC/CXX to clang-cl, so a Studio started from it compiles
    # Triton kernels and writes temp files. Without these pins they land in the user's profile on C:
    # (AGENTS.md rule 2); start_backend.ps1 has pinned them since Z-052 and this file checks only
    # build_desktop.ps1 for the same class, so the launcher the owner runs went unchecked.
    launcher_bat = ROOT / "backend" / "run-backend.bat"
    if launcher_bat.is_file():
        bat = launcher_bat.read_text(encoding="utf-8")
        for var in ("TEMP", "TMP", "TMPDIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
                    "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR", "ZETHUS_FP8_TRITON_CACHE"):
            if not re.search(rf'set\s+"?{var}=', bat):
                problems.append(f"backend/run-backend.bat: {var} must be pinned under Temp "
                                "(AGENTS.md rule 2: nothing on the system drive)")
        if re.search(r'set\s+"?TEMP=(?!%ZETHUS_TEMP%)', bat):
            problems.append("backend/run-backend.bat: TEMP must be set to %ZETHUS_TEMP%, which is "
                            "derived from the launcher's own tree, not an absolute or inherited path")

    if problems:
        for item in problems:
            log(item, ok=False)
        return False
    log("Memory profile policy passed (Profiles 1/2/4; image=1, video=4; the worker sets the per-kind profile before every job; "
             "no code calls a memory manager, and its tuning knobs and pinnedMemory stay forbidden).")
    return True


def check_desktop_isolation():
    """Z-015: the optional desktop window (src-tauri/) must stay optional: nothing in the browser workflow
    may depend on it or know about it."""
    print("\n--- [5/16] Desktop Wrapper Isolation (src-tauri/ is optional) ---")
    tauri = ROOT / "src-tauri"
    if not tauri.is_dir():
        log("No desktop wrapper present (src-tauri/ is optional); nothing to isolate.")
        return True
    problems = []

    # 1. the studio and its dev scripts do not know the wrapper exists
    pkg = json.loads((FRONTEND / "package.json").read_text(encoding="utf-8"))
    for section in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies", "scripts"):
        if "tauri" in json.dumps(pkg.get(section, {})).lower():
            problems.append(f"frontend/package.json: {section} mentions the desktop wrapper (npm run dev must not depend on it)")
    for path in [FRONTEND / "vite.config.ts", FRONTEND / "lan.ts", FRONTEND / "index.html", *sorted((FRONTEND / "src").rglob("*"))]:
        if path.is_file() and path.suffix in (".ts", ".tsx", ".css", ".html") and "tauri" in path.read_text(encoding="utf-8", errors="ignore").lower():
            problems.append(f"{path.relative_to(ROOT)}: the studio must not reference the desktop wrapper")

    # 2. the gateway serves the studio only when asked, and the mount comes after every route
    config_text = (BACKEND / "app" / "config.py").read_text(encoding="utf-8")
    main_text = (BACKEND / "app" / "main.py").read_text(encoding="utf-8")
    if not re.search(r'^SERVE_STUDIO\s*=\s*os\.environ\.get\("ZETHUS_SERVE_STUDIO",\s*""\)\s*==\s*"1"', config_text, re.M):
        problems.append('backend/app/config.py: SERVE_STUDIO must be off unless ZETHUS_SERVE_STUDIO == "1"')
    mount = re.search(r'^if config\.SERVE_STUDIO\b.*\n\s+app\.mount\("/",', main_text, re.M)
    if not mount:
        problems.append("backend/app/main.py: the studio mount must sit behind `if config.SERVE_STUDIO`")
    elif any(token in main_text[mount.end():] for token in ("@app.get(", "@app.post(", "@app.websocket(", "@app.api_route(")):
        problems.append("backend/app/main.py: the studio mount must be registered after every route (it matches everything)")

    # 3. the wrapper never restarts a running engine (Rule 1) and no page gets a native capability
    for rs in sorted((tauri / "src").glob("*.rs")):
        if re.search(r'"\s*-Restart\b', rs.read_text(encoding="utf-8")):  # a literal that starts with the flag
            problems.append(f"{rs.relative_to(ROOT)}: the wrapper must never pass -Restart (it may only start an engine when none is running)")
    conf = json.loads((tauri / "tauri.conf.json").read_text(encoding="utf-8"))
    if conf.get("app", {}).get("windows"):
        problems.append("src-tauri/tauri.conf.json: app.windows must stay empty (the window is created in main.rs with its profile on S:)")
    if conf.get("bundle", {}).get("active"):
        problems.append("src-tauri/tauri.conf.json: bundle.active must stay false (installer tools would download to the system drive)")
    capabilities = tauri / "capabilities"
    if capabilities.is_dir():
        for cap in sorted(capabilities.glob("*.json")):
            if "remote" in cap.read_text(encoding="utf-8").lower():
                problems.append(f"{cap.relative_to(ROOT)}: no capability may be granted to a remote page (the studio)")

    # 4. the build keeps every artifact on S: (AGENTS.md section 2)
    build = (ROOT / "tools" / "ops" / "build_desktop.ps1").read_text(encoding="utf-8")
    for pin in ("CARGO_HOME", "CARGO_TARGET_DIR", "NPM_CONFIG_CACHE", "TEMP"):
        if not re.search(rf"\$env:{pin}\s*=\s*", build):
            problems.append(f"tools/ops/build_desktop.ps1: {pin} must be pinned under Temp (nothing on the system drive)")

    if problems:
        for item in problems:
            log(item, ok=False)
        return False
    log("Desktop wrapper isolation passed (the studio, dev scripts and engine defaults do not depend on src-tauri/).")
    return True


# Z-300: the node probes that pin the Studio's failure behaviour. They gate because an ungated
# probe rots: probe_attention_telemetry_ui drifted unrun until it was found broken, and
# probe_block_bytes_option's merge check crashed unexecuted at 14:08 on 2026-11-01. Each probe is
# judged on its exit code; the timeout turns the no-deadline mutant's hang into a named failure
# instead of a hung gate.
NODE_PROBES = (
    "probe_catalogue_degraded.mjs",
    "probe_block_bytes_option.mjs",
    "probe_h3_rack.mjs",
    "probe_attention_telemetry_ui.mjs",
    "probe_failure_face.mjs",
    "probe_refusal_text.mjs",
    # Z-341: a long job's bar, counter, ETA and the stall sentence on a silent wire
    "probe_long_job.mjs",
    # Z-346: the job clock (a submit stamps it, a re-attach watches, the terminal freezes it)
    "probe_job_clock.mjs",
    # Z-345: the core's phase line (what the stage says while the native core runs)
    "probe_core_phase_status.mjs",
    # Z-344: the guard's stop sentence against the G2 tap's own packets (embedded, so the
    # gate does not depend on a Temp file surviving)
    "probe_guard_cancel.mjs",
    # Z-353: the four 30 s clips - can the Studio ask for 721 frames at each size, what a refused
    # request says, and does a finished clip play and download. Written for Z-348 and ungated until
    # Z-353, which is the difference between a probe and a comment.
    "probe_clip_controls.mjs",
    # Z-381 (Agent 2): a batch is a manifest walked through the single-job door. The probe bundles the real
    # lib/batchManifest.ts and lib/batchRunner.ts - order, the 24-shot cap, and the stop / guard / failure sentence
    # that ends the queue - and reads the store, the deck and the strip for the wiring.
    "probe_z381_batch_queue.mjs",
    # Z-844: the 2026-11-22 browser QA fixes - the seed row's clamp sentence (NW-5), the empty prompt's
    # written refusal (NW-4/S-5), and a preset Save that can no longer fail silently (NW-3/S-4)
    "probe_studio_qa_fixes.mjs",
    # Handoff Section 5: Prompt+'s reasoning allowance is a choice of three, and an explicit 0 survives every hop of
    # the Studio side (the generate call, the standalone rewrite call, the composer store and its merge)
    "probe_prompt_plus_thinking.mjs",
)
NODE_PROBE_TIMEOUT_S = 240


def find_node():
    """Resolve a runnable node executable (Z-369).

    `shutil.which("node")` can return the npm shim directory's extensionless
    `node` shell script when that directory leads PATH; CreateProcess refuses
    it (WinError 193) and this stage then judges the shell, not the tree. Ask
    for the .exe explicitly first, then prove the candidate runs `--version`
    before trusting it.
    """
    for cand in (shutil.which("node.exe"), shutil.which("node")):
        if not cand:
            continue
        try:
            res = subprocess.run([cand, "--version"], capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if res.returncode == 0 and (res.stdout or "").strip().startswith("v"):
            return cand
    return None


def check_node_probes():
    print("\n--- [6/16] Frontend Behaviour Probes (node, Z-300) ---")
    node = find_node()
    if not node:
        log("no runnable node executable found (PATH was searched for node.exe, then node, and "
            "each candidate had to answer --version): the frontend probes cannot run (stage 1 "
            "needs node too; a gate that cannot run its probes is red, not silent)", ok=False)
        return False
    failed = False
    for name in NODE_PROBES:
        probe = ROOT / "tools" / "ops" / name
        if not probe.is_file():
            log(f"{name}: probe file missing (the gate names its probes; a renamed probe is a failure, not a skip)", ok=False)
            failed = True
            continue
        try:
            res = subprocess.run([node, str(probe)], cwd=str(ROOT), capture_output=True,
                                 text=True, timeout=NODE_PROBE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            log(f"{name}: exceeded {NODE_PROBE_TIMEOUT_S} s and was killed (a probe that hangs is the "
                f"defect this stage exists to catch)", ok=False)
            failed = True
            continue
        tail = [line for line in ((res.stdout or "") + (res.stderr or "")).splitlines() if line.strip()]
        if res.returncode != 0:
            log(f"{name}: exit {res.returncode}", ok=False)
            for line in tail[-8:]:
                print(f"       {line}")
            failed = True
        else:
            log(f"{name}: {tail[-1] if tail else 'exit 0'}")
    if failed:
        return False
    log(f"All {len(NODE_PROBES)} node probes passed.")
    return True


# Z-306: the undefined-name class Argon's one ruff parse found in eight files (msg-133) becomes a
# permanent catch instead of a one-night fix. The probe is judged on its exit code over the real
# tree (0 clean, 1 findings named one per line, 2 the linter missing - a gate that cannot judge
# says so and is red, never silent), and its --self-test proves the gate bites in both directions.
UNDEFINED_NAMES_TIMEOUT_S = 240


def check_undefined_names():
    print("\n--- [7/16] Undefined-Name Gate (ruff, Z-306) ---")
    probe = ROOT / "tools" / "ops" / "probe_undefined_names.py"
    if not probe.is_file():
        log("probe_undefined_names.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    failed = False
    for extra in ([], ["--self-test"]):
        label = "probe_undefined_names.py" + (" --self-test" if extra else "")
        try:
            res = subprocess.run([sys.executable, str(probe), *extra], cwd=str(ROOT),
                                 capture_output=True, text=True, timeout=UNDEFINED_NAMES_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            log(f"{label}: exceeded {UNDEFINED_NAMES_TIMEOUT_S} s and was killed", ok=False)
            failed = True
            continue
        tail = [line for line in ((res.stdout or "") + (res.stderr or "")).splitlines() if line.strip()]
        if res.returncode != 0:
            log(f"{label}: exit {res.returncode}", ok=False)
            for line in tail[-12:]:
                print(f"       {line}")
            failed = True
        else:
            log(f"{label}: {tail[-1] if tail else 'exit 0'}")
    return not failed


# Z-339: the generation runner's run() is driven end to end from the repo root against a stub
# gateway (a job that completes, one that fails named, one that is cancelled), because the 13:36
# window death was a bare import inside run() that a source pin could not see. Judged on its
# exit code like the other probes; a gate that cannot run it is red, not silent.
RUNNER_LIVE_DRIVE_TIMEOUT_S = 900


def check_runner_live_drive():
    print("\n--- [8/16] Runner Live Drive (Z-339) ---")
    probe = ROOT / "tools" / "ops" / "probe_runner_live_drive.py"
    if not probe.is_file():
        log("probe_runner_live_drive.py: probe file missing (the gate names its probes; a renamed probe is a failure, not a skip)", ok=False)
        return False
    try:
        try:
            from tools.ops.gpu_yield import run_command_excluding_yield
        except ImportError:
            try:
                from gpu_yield import run_command_excluding_yield
            except ImportError:
                if str(ROOT) not in sys.path:
                    sys.path.insert(0, str(ROOT))
                from tools.ops.gpu_yield import run_command_excluding_yield
        res = run_command_excluding_yield([sys.executable, str(probe)], cwd=ROOT,
                                          timeout_s=RUNNER_LIVE_DRIVE_TIMEOUT_S,
                                          capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        log(f"probe_runner_live_drive.py: exceeded {RUNNER_LIVE_DRIVE_TIMEOUT_S} s and was killed", ok=False)
        return False
    tail = [line for line in ((res.stdout or "") + (res.stderr or "")).splitlines() if line.strip()]
    if res.returncode != 0:
        log(f"probe_runner_live_drive.py: exit {res.returncode}", ok=False)
        for line in tail[-12:]:
            print(f"       {line}")
        return False
    log(f"probe_runner_live_drive.py: {tail[-1] if tail else 'exit 0'}")
    return True


PS_AUTOMATIC_TIMEOUT_S = 120


def check_powershell_automatic_vars():
    """Z-338: no script may assign to a PowerShell automatic variable.

    The live guard read zero for every process for six days because an embedded script assigned to
    `$pid`, which PowerShell keeps read-only: the assignment failed, the filter threw, the sums
    coerced to 0, and nothing in CI refused it. The probe scans the .ps1 files and the PowerShell
    text embedded in .py files and names file and line; it carries one self-retiring exemption while
    Z-333's fix is off main.
    """
    print("\n--- [9/16] PowerShell Automatic Variables (Z-338) ---")
    probe = ROOT / "tools" / "ops" / "probe_powershell_automatic_vars.py"
    if not probe.is_file():
        log("probe_powershell_automatic_vars.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    failed = False
    for extra in ([], ["--self-test"]):
        label = "probe_powershell_automatic_vars.py" + (" --self-test" if extra else "")
        try:
            res = subprocess.run([sys.executable, str(probe), *extra], cwd=str(ROOT),
                                 capture_output=True, text=True, timeout=PS_AUTOMATIC_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            log(f"{label}: exceeded {PS_AUTOMATIC_TIMEOUT_S} s and was killed", ok=False)
            failed = True
            continue
        tail = [line for line in ((res.stdout or "") + (res.stderr or "")).splitlines() if line.strip()]
        if res.returncode != 0:
            log(f"{label}: exit {res.returncode}", ok=False)
            for line in tail[-12:]:
                print(f"       {line}")
            failed = True
        else:
            log(f"{label}: {tail[-1] if tail else 'exit 0'}")
    return not failed


def check_thread_internal_names():
    """Z-360: no threading.Thread subclass may assign a name Thread uses itself.

    `Thread._stop()` is called by the interpreter on join() and at thread exit, so a subclass that binds
    `self._stop = threading.Event()` replaces a method the interpreter will call with an object it cannot call:
    the first 30 s clip died 22 s in on exactly that (Z-343's `_SpillSampler`). The probe is an AST read of
    backend/, tools/ and native/tools/ with the venv excluded, and its --self-test proves the gate bites.
    """
    print("\n--- [11/16] Thread Internal Names (Z-360) ---")
    probe = ROOT / "tools" / "ops" / "probe_thread_internal_names.py"
    if not probe.is_file():
        log("probe_thread_internal_names.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    failed = False
    for extra in ([], ["--self-test"]):
        label = "probe_thread_internal_names.py" + (" --self-test" if extra else "")
        try:
            res = subprocess.run([sys.executable, str(probe), *extra], cwd=str(ROOT),
                                 capture_output=True, text=True, timeout=PS_AUTOMATIC_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            log(f"{label}: exceeded {PS_AUTOMATIC_TIMEOUT_S} s and was killed", ok=False)
            failed = True
            continue
        tail = [line for line in ((res.stdout or "") + (res.stderr or "")).splitlines() if line.strip()]
        if res.returncode != 0:
            log(f"{label}: exit {res.returncode}", ok=False)
            for line in tail[-12:]:
                print(f"       {line}")
            failed = True
        else:
            log(f"{label}: {tail[0] if tail else 'exit 0'}")
    return not failed


CMDQ_TIMEOUT_S = 300
POSTER_TIMEOUT_S = 120  # Z-557: probe_post_letter_isolation.py takes about 30 s alone and 47 s with three copies at once on a busy host (measured 2026-11-04, after the Z-564 lock and P5), post_letter.py --self-test about 3 s (git on scratch repos); 120 s is a hang


def _check_poster_probes(root=None, timeout_s=None):
    """Z-557: the mailbox poster's guards, judged on exit codes: probe_post_letter_isolation.py (own letter only, foreign tail kept byte for
    byte, a clean `git status` after a post: Z-493, Z-545) and `post_letter.py --self-test` (control bytes: Z-539). A missing file, a non-zero exit
    and a hang past `timeout_s` each fail the stage; `root` and `timeout_s` are for probe_post_letter_isolation.py, which runs this function on stand-in trees."""
    root = ROOT if root is None else Path(root)
    timeout_s = POSTER_TIMEOUT_S if timeout_s is None else timeout_s
    for name, extra in (("probe_post_letter_isolation.py", []), ("post_letter.py", ["--self-test"])):
        label = " ".join([name] + extra)
        path = root / "tools" / "ops" / name
        if not path.is_file():
            log(f"{name}: file missing (a renamed probe is a failure, not a skip)", ok=False)
            return False
        try:
            res = subprocess.run([sys.executable, str(path)] + extra, cwd=str(root), capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            log(f"{label}: exceeded {timeout_s} s and was killed", ok=False)
            return False
        tail = [line for line in ((res.stdout or "") + (res.stderr or "")).splitlines() if line.strip()]
        if res.returncode != 0:
            log(f"{label}: exit {res.returncode}", ok=False)
            for line in tail[-12:]:
                print(f"       {line}")
            return False
        log(f"{label}: {tail[-1] if tail else 'exit 0'}")
    return True


def check_cmdq_reader_exit():
    """Z-425: a worker that ends inside a command-queue read must not deafen its replacement (fresh queues per spawn,
    serve() joins its listener, cancel fails an unstarted claim locally). Real processes, stand-in workers, no engine."""
    print("\n--- [12/16] Command Queue Reader Exit (Z-425) ---")
    probe = ROOT / "tools" / "ops" / "probe_cmdq_reader_exit.py"
    if not probe.is_file():
        log("probe_cmdq_reader_exit.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    try:
        res = subprocess.run([sys.executable, str(probe)], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=CMDQ_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log(f"probe_cmdq_reader_exit.py: exceeded {CMDQ_TIMEOUT_S} s and was killed", ok=False)
        return False
    tail = [line for line in ((res.stdout or "") + (res.stderr or "")).splitlines() if line.strip()]
    if res.returncode != 0:
        log(f"probe_cmdq_reader_exit.py: exit {res.returncode}", ok=False)
        for line in tail[-14:]:
            print(f"       {line}")
        return False
    log(f"probe_cmdq_reader_exit.py: {tail[-1] if tail else 'exit 0'}")
    # Z-557: the mailbox poster's probe and self-test ride in this stage (stage 15 is check_gateway_pins, which Z-555 edits)
    if not _check_poster_probes():
        return False
    return True

def check_qwen21_loras():
    """Qwen 2.1 native LoRAs: verified files, adapter-accepting routes, DiT reachable layers."""
    print("\n--- Qwen 2.1 native LoRAs ---")
    probe = ROOT / "tools" / "ops" / "probe_qwen21_loras.py"
    if not probe.is_file():
        log("probe_qwen21_loras.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    try:
        res = subprocess.run([sys.executable, str(probe)], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        log("probe_qwen21_loras.py: exceeded 120 s and was killed", ok=False)
        return False
    ok = res.returncode == 0 and "ALL PASSED" in res.stdout
    log(f"probe_qwen21_loras.py: exit {res.returncode}", ok=ok)
    if not ok:
        print((res.stdout + res.stderr)[-2000:])
    return ok


def check_prompt_enhancer_native():
    """Prompt+ must not be routed to the non-functional native qwen9b stub."""
    print("\n--- Prompt+ native routing guard ---")
    probe = ROOT / "tools" / "ops" / "probe_prompt_enhancer_native.py"
    if not probe.is_file():
        log("probe_prompt_enhancer_native.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    try:
        res = subprocess.run([sys.executable, str(probe)], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        log("probe_prompt_enhancer_native.py: exceeded 120 s and was killed", ok=False)
        return False
    ok = res.returncode == 0 and "ALL PASSED" in res.stdout
    log(f"probe_prompt_enhancer_native.py: exit {res.returncode}", ok=ok)
    if not ok:
        print((res.stdout + res.stderr)[-2000:])
    return ok


def check_native_dit_worker_retired():
    """The six DiT families' Python worker loaders are retired; native routes still serve them."""
    print("\n--- Native DiT worker retirement ---")
    probe = ROOT / "tools" / "ops" / "probe_dit2d_worker_retired.py"
    if not probe.is_file():
        log("probe_dit2d_worker_retired.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    try:
        res = subprocess.run([sys.executable, str(probe)], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        log("probe_dit2d_worker_retired.py: exceeded 120 s and was killed", ok=False)
        return False
    ok = res.returncode == 0 and "ALL PASSED" in res.stdout
    log(f"probe_dit2d_worker_retired.py: exit {res.returncode}", ok=ok)
    if not ok:
        print((res.stdout + res.stderr)[-2000:])
    return ok


def check_native_dit_vae():
    """A native DiT job must resolve the shared Qwen-Image VAE even with no vae manifest component."""
    print("\n--- Native DiT VAE fallback ---")
    probe = ROOT / "tools" / "ops" / "probe_dit2d_vae.py"
    if not probe.is_file():
        log("probe_dit2d_vae.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    try:
        res = subprocess.run([sys.executable, str(probe)], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        log("probe_dit2d_vae.py: exceeded 120 s and was killed", ok=False)
        return False
    ok = res.returncode == 0 and "ALL PASSED" in res.stdout
    log(f"probe_dit2d_vae.py: exit {res.returncode}", ok=ok)
    if not ok:
        print((res.stdout + res.stderr)[-2000:])
    return ok


def check_native_dit_prestage():
    """A native-mode DiT job must get Qwen3-VL token ids so the core can run its text encoder."""
    print("\n--- Native DiT text prestage ---")
    probe = ROOT / "tools" / "ops" / "probe_dit2d_prestage.py"
    if not probe.is_file():
        log("probe_dit2d_prestage.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    try:
        res = subprocess.run([sys.executable, str(probe)], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        log("probe_dit2d_prestage.py: exceeded 120 s and was killed", ok=False)
        return False
    ok = res.returncode == 0 and "ALL PASSED" in res.stdout
    log(f"probe_dit2d_prestage.py: exit {res.returncode}", ok=ok)
    if not ok:
        print((res.stdout + res.stderr)[-2000:])
    return ok


def check_nw2_roster():
    """The catalogue must not lie about what a model is (Z-844, NW-2): the Wan low expert is a
    checkpoint of its family, and a fetcher's failure placeholder is not a selectable model."""
    print("\n--- Catalogue roster honesty (Z-844) ---")
    probe = ROOT / "tools" / "ops" / "probe_nw2_roster.py"
    if not probe.is_file():
        log("probe_nw2_roster.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    try:
        res = subprocess.run([sys.executable, str(probe)], cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        log("probe_nw2_roster.py: exceeded 180 s and was killed", ok=False)
        return False
    ok = res.returncode == 0 and "ALL PASSED" in res.stdout
    log(f"probe_nw2_roster.py: exit {res.returncode}", ok=ok)
    if not ok:
        print((res.stdout + res.stderr)[-2000:])
    return ok


def check_hybrid_prestage():
    """Z-458: probe_hybrid_prestage.py checks hybrid pre-staging, memory eviction, and gateway routing."""
    print("\n--- [13/16] Hybrid Pre-stage (Z-458) ---")
    probe = ROOT / "tools" / "ops" / "probe_hybrid_prestage.py"
    if not probe.is_file():
        log("probe_hybrid_prestage.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    # The budget was 60 s and the probe measures 22-24 s alone (three runs at f88a4e7, 141/141), so a land that shared the
    # machine with another lane's CI killed it instead of judging it: two of Z-833's five rounds went red on this stage for
    # no reason in the slice (one at 140/141, one killed at 60 s), and every re-run of the same head was green. A budget with
    # no headroom for a neighbour's build is not a gate, it is a coin flip.
    budget_s = 240
    try:
        res = subprocess.run([sys.executable, str(probe)], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=budget_s)
    except subprocess.TimeoutExpired:
        log(f"probe_hybrid_prestage.py: exceeded {budget_s} s and was killed", ok=False)
        return False
    tail = [line for line in ((res.stdout or "") + (res.stderr or "")).splitlines() if line.strip()]
    if res.returncode != 0:
        # Z-655: the probe refuses to run beside a live core or a held lease (exit 2, a "[refused]" line). That is a statement about the
        # host, not the code: the stage is UNJUDGED, and the run is still not green (a gate never lands on a stage that did not run).
        refused = res.returncode == 2 and any(line.startswith("[refused]") for line in tail)
        if refused:
            log("probe_hybrid_prestage.py: NOT RUN - refused beside a live card (exit 2); this says nothing about the slice, the stage "
                "is unjudged and the run is not green; run it again when no zethus-core is running (land.py waits for that itself, Z-658)", ok=False)
        else:
            log(f"probe_hybrid_prestage.py: exit {res.returncode}", ok=False)
        for line in tail[-12:]:
            print(f"       {line}")
        return False
    log(f"probe_hybrid_prestage.py: {tail[-1] if tail else 'exit 0'}")
    return True



# Z-264 (msg-155 section 6): a launcher or session script must not carry a machine path. The
# reference engine's env on G: was the fallback in sixteen session scripts, the owner's
# launcher and three interpreter pins; every fallback now derives the project venv from its
# own tree, and this stage is that rule made checkable. Scope is launchers and session
# scripts: the .bat and .ps1 that start the product, the gateway session scripts, the two
# Python tools beside them, the backend scripts that spawn the gateway, and the three
# tools/ops probes that pin an interpreter. Docs, BOARD and MAILBOX are prose and excluded;
# data scripts (tools/ops/export_brother_pack.ps1 is a table of source files) are not
# launchers and are deliberately out.
LAUNCHER_PATH_FILES = [
    "backend/run-backend.bat",
    "tools/ops/start_backend.ps1",
    "tools/ops/start_native_core.ps1",
    "tools/ops/probe_studio_mount.py",
    "tools/ops/probe_shared_accounting.py",
]
LAUNCHER_PATH_GLOBS = [
    "backend/**/*.bat",
    "native/tools/gateway_session/*.ps1",
    "native/tools/*.py",
    "backend/scripts/*.py",
]

# A drive-absolute path starts at a letter that is not part of a longer word (so the regex
# inside bank_session.ps1's Select-String pattern does not read as one) and continues past
# the backslash into a path character.
DRIVE_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:\\")


def _machine_paths_in(path: Path) -> list[str]:
    hits = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        return [f"unreadable ({error})"]
    if path.suffix == ".py":
        # Judged on what the code would actually use: string values with escapes resolved,
        # so a ":\n" print is not a path and an r"G:\..." pin is.
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return ["does not parse (stage 2 owns the detail)"]
        lines = text.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                lineno = getattr(node, "lineno", 0)
                # The reference-engine convention of stage 3: a path that exists only to
                # talk to the reference engine lives on a line carrying its marker.
                if 0 < lineno <= len(lines) and "REFERENCE_ENGINE" in lines[lineno - 1]:
                    continue
                for m in DRIVE_PATH.finditer(node.value):
                    hits.append(f"line {lineno}: {(lines[lineno - 1].strip() if 0 < lineno <= len(lines) else m.group(0))[:110]}")
        return hits
    for i, line in enumerate(text.splitlines(), 1):
        if "REFERENCE_ENGINE" in line:
            continue
        if DRIVE_PATH.search(line):
            hits.append(f"line {i}: {line.strip()[:110]}")
    return hits


LAUNCHER_GLOB_PRUNED_DIRS = {".venv", "node_modules", "__pycache__"}


def _launcher_glob(root, pattern):
    """Path.glob for the launcher scope, except that a 'dir/**/name' pattern is a walk of dir that prunes the
    generated trees before it descends (Z-799b): .venv (the glob walked backend/.venv, tens of thousands of files,
    and the venv filter dropped its matches only afterwards), node_modules and __pycache__. Same matches as the glob
    gives, minus those trees; patterns without '**' are the plain glob."""
    base_rel, sep, name_pat = pattern.partition("/**/")
    if not sep:
        return list(root.glob(pattern))
    if "/" in name_pat or "\\" in name_pat or "**" in name_pat:
        # Z-799d: the walk matches one file name, so a tail with a separator or '**' would match nothing and the
        # stage would pass without looking at a file. Refuse it loudly instead.
        raise ValueError(f"launcher glob {pattern!r}: the tail after '/**/' must be one file-name pattern, "
                         f"not {name_pat!r}")
    base = root / base_rel
    if not base.is_dir():
        return []
    found = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in LAUNCHER_GLOB_PRUNED_DIRS]
        found.extend(Path(dirpath) / name for name in filenames if Path(name).match(name_pat))
    return found


def check_launcher_machine_paths():
    print("\n--- [10/16] Launcher Machine Paths (Z-264) ---")
    files: set[Path] = set()
    for rel in LAUNCHER_PATH_FILES:
        f = ROOT / rel
        if f.is_file():
            files.add(f)
    for pat in LAUNCHER_PATH_GLOBS:
        files.update(f for f in _launcher_glob(ROOT, pat) if f.is_file())
    # A virtualenv is generated, gitignored, and its activate.bat carries an absolute path by design
    # (python -m venv writes it). It is not repo content, and Z-264's gate is about what the repo pins:
    # backend/.venv/Scripts/activate.bat red this stage on 2026-11-02 once the repo's own venv existed.
    files = {f for f in files if ".venv" not in f.relative_to(ROOT).parts}
    if not files:
        log("launcher machine paths: no launcher or session script found (the scope moved; that is a failure, not a skip)", ok=False)
        return False
    bad = 0
    for f in sorted(files):
        for hit in _machine_paths_in(f):
            log(f"{f.relative_to(ROOT)}: {hit}", ok=False)
            bad += 1
    if bad:
        log(f"launcher machine paths: {bad} machine path(s) in {len(files)} scanned files", ok=False)
        return False
    log(f"launcher machine paths: 0 absolute drive paths in {len(files)} launcher/session files")

    # Z-264 (the row this stage is named for): the launchers' interpreter isolation, measured and not assumed.
    # probe_venv_isolation.py asks the real start_backend.ps1 -ResolveOnly which interpreter it picks (with
    # ZETHUS_PYTHON unset, then with a hostile VIRTUAL_ENV/PYTHONPATH/CONDA_PREFIX inherited, then with one named),
    # checks the venv's own sys.prefix, torch and site-packages from inside it, reproduces the PYTHONPATH leak and
    # removes it with the launchers' scrub, and turns four one-line launcher edits red. CPU only, no server.
    p_iso = ROOT / "tools" / "ops" / "probe_venv_isolation.py"
    if not p_iso.is_file():
        log("probe_venv_isolation.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    try:
        res_iso = subprocess.run([sys.executable, str(p_iso)], cwd=str(ROOT),
                                 capture_output=True, text=True, timeout=VENV_ISOLATION_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log(f"probe_venv_isolation.py: exceeded {VENV_ISOLATION_TIMEOUT_S} s and was killed", ok=False)
        return False
    tail_iso = [line for line in ((res_iso.stdout or "") + (res_iso.stderr or "")).splitlines() if line.strip()]
    if res_iso.returncode != 0:
        log(f"probe_venv_isolation.py: exit {res_iso.returncode}", ok=False)
        for line in tail_iso[-14:]:
            print(f"       {line}")
        return False
    log(f"probe_venv_isolation.py: {tail_iso[-1] if tail_iso else 'exit 0'}")
    return True


# The suite's own budget is passed as its --timeout (its limit kills the whole test tree at the limit,
# Cursor 5651d7ae); this gate's kill sits above it so the suite's TIMED OUT verdict prints first.
NATIVE_SUITE_TIMEOUT_S = 3000
NATIVE_STAGE_TIMEOUT_S = 3300


def _changed_paths_vs_main() -> list[str] | None:
    try:
        res_committed = subprocess.run(["git", "diff", "--name-only", "main...HEAD"],
                                       cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        res_working = subprocess.run(["git", "diff", "--name-only", "HEAD"],
                                     cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        res_untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"],
                                       cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res_committed.returncode != 0 or res_working.returncode != 0 or res_untracked.returncode != 0:
        return None
    paths = set()
    for res in (res_committed, res_working, res_untracked):
        for line in (res.stdout or "").splitlines():
            line = line.strip()
            if line:
                paths.add(line)
    return sorted(paths)


def check_native_suite():
    """Z-454: the native suite joins the gate only when the diff against main moves native/.

    A diff that touches nothing under native/ prints a skip line and passes without building: the
    native build is minutes of MSVC work that a docs or backend slice should not pay for, and a
    silent skip would hide the scope decision. A diff that does touch native/ hands the tree to
    Cursor's tools/ops/native_suite.py (--require bare: ipc_engine_test, ltx25_pipeline_test and
    ltx25_joint_test must exist and pass; --strict replaces it once the Z-350/Z-351 slice and the
    Z-403 targets have landed) and its exit count is the verdict. The stage owns no build logic of
    its own. Known standing red this stage will report until Z-454's 1007768c lands: ipc_engine_test
    on main (stale since Z-319's tiled decode; Z-455 measured it red on the slice 24b9e6c4 and green
    with 1007768c in tree T, 95/95). The suite lives on Cursor's branch until it lands; a checkout
    without it fails here by name, not silently."""
    print("\n--- [14/16] Native Suite (Z-454) ---")
    changed = _changed_paths_vs_main()
    if changed is None:
        log("native suite: git diff main...HEAD failed, so whether native/ moved is unknown "
            "(that is a failure, not a skip)", ok=False)
        return False
    native = [p for p in changed if p.startswith("native/")]
    if not native:
        log(f"native suite: SKIPPED - changes vs main ({len(changed)} path(s) read from main...HEAD, working tree, untracked) "
            "touch nothing under native/, so the native build and its tests do not run")
        return True
    suite = ROOT / "tools" / "ops" / "native_suite.py"
    if not suite.is_file():
        log("native suite: tools/ops/native_suite.py not found in this tree (it lands with Cursor's "
            "native-suite branch; that is a failure, not a skip)", ok=False)
        return False
    log(f"native suite: changes touch {len(native)} path(s) under native/ (first: {native[0]}; "
        f"sources: main...HEAD, working tree, untracked); "
        f"running tools/ops/native_suite.py --require (suite budget {NATIVE_SUITE_TIMEOUT_S} s)")
    try:
        res = subprocess.run([sys.executable, str(suite), "--repo", str(ROOT), "--require",
                              "--timeout", str(NATIVE_SUITE_TIMEOUT_S)],
                             cwd=str(ROOT), capture_output=True, text=True,
                             timeout=NATIVE_STAGE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log(f"native suite: exceeded {NATIVE_STAGE_TIMEOUT_S} s and was killed (the suite's own "
            f"{NATIVE_SUITE_TIMEOUT_S} s tree-kill should have spoken first; that it did not is "
            "itself the finding)", ok=False)
        return False
    except OSError as error:
        log(f"native suite: could not start ({error})", ok=False)
        return False
    tail = [line for line in ((res.stdout or "") + (res.stderr or "")).splitlines() if line.strip()]
    for line in tail[-12:]:
        print(f"    {line}")
    if res.returncode != 0:
        log(f"native suite: {res.returncode} native failure(s) (the FAILED lines above name them)",
            ok=False)
        return False
    log("native suite: the native build and the required tests passed")
    return True


GATEWAY_PINS_BUDGET_S = 650  # probe_failure_modes.py with 16 mutants takes ~555 s on this host; 650 s budget
SHARED_ACCOUNTING_TIMEOUT_S = 120  # Z-508: probe_shared_accounting.py is CPU only and takes about a second; 120 s is a hang
CORE_FRESHNESS_TIMEOUT_S = 120  # Z-531: probe_core_freshness.py is CPU only and takes about 13 s (fast mocks, no real git hang); 120 s is a hang
VENV_HARD_DEPS_TIMEOUT_S = 60  # Z-540: probe_venv_hard_deps.py imports nothing and takes about a second; 60 s is a hang
ENHANCE_PAYLOAD_TIMEOUT_S = 60  # Z-845: probe_enhance_payload_integrity.py drives two seams with no server; 60 s is a hang
PROMPT_PLUS_CONTROL_TIMEOUT_S = 120  # probe_prompt_plus_control.py is CPU only: its pins take a second, its 14 mutants about 20 s; 120 s is a hang
VENV_ISOLATION_TIMEOUT_S = 240  # Z-264: probe_venv_isolation.py drives -ResolveOnly three times and imports the gateway; 240 s is a hang
# Z-821: probe_venv_hard_deps.py asks the interpreter that runs it for the engine's and the gateway's hard
# dependencies. Run under a foreign interpreter (miniconda on PATH, a bare system Python) it read RED on
# every land and blamed the tree, because numpy, uvicorn, gguf, triton-windows, flash_attn, amd-aiter and
# einops are not in that interpreter. The dependency table describes THIS project's stack, so the probe is
# asked under the project's own venv; when that venv is absent the stage fails BY NAME (the venv is the
# subject, not the tree). backend/.venv/Scripts/python.exe is a launcher stub to the base interpreter on
# Windows, so an explicit, absolute path is passed rather than the running one.
# The venv is ONE per machine, not one per checkout: a lane's scratch worktree (Temp/worktrees/<name>) has no
# backend/.venv of its own, and resolving it from this tree would report a missing venv on a healthy host. So the
# project's venv is taken from the first of: the env override (a deliberate red, for a test), this tree when it
# has one, then the shared main checkout the worktree belongs to (git's common dir names it).
def _project_venv_python() -> Path:
    override = os.environ.get("ZETHUS_CI_VENV_PYTHON")
    if override:
        return Path(override)
    own = BACKEND / ".venv" / "Scripts" / "python.exe"
    if own.is_file():
        return own
    # a linked worktree's git common dir lives in the main checkout's .git, i.e. <main>/backend/../.git
    try:
        common = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=str(ROOT),
                                capture_output=True, text=True, timeout=10).stdout.strip()
        if common:
            main_root = Path(common).resolve().parent
            candidate = main_root / "backend" / ".venv" / "Scripts" / "python.exe"
            if candidate.is_file():
                return candidate
    except (OSError, subprocess.SubprocessError):
        pass
    return own                                       # absent everywhere: the stage's by-name refusal names this path


PROJECT_VENV_PYTHON = _project_venv_python()


BANK_PLAN_PROVENANCE_TIMEOUT_S = 180  # Z-547 H5/H7: probe_bank_plan_provenance.py takes 23 to 27 s on this host (a live counter read is 2.4 s, section D drives a real dispatch over the mock core, and H7 starts it on a per-process pipe); 180 s is a HANG threshold, not a budget


def _check_bank_plan_provenance_probe(root=None, timeout_s=None, host_is_windows=None):
    """Z-547: the bank plan's provenance fields (worker stamp, first-job flag, the stashed desktop reading and the
    child's unmerged peak), judged on the probe's exit code. Every check carries a mutant that must turn it red, so a
    probe that passes for the wrong reason fails too. A missing probe, a red one and a hung one all fail the stage;
    `root` and `timeout_s` are the probe's own (probe_bank_plan_provenance.py runs this function on stand-in trees).
    `host_is_windows` defaults to this host and exists so the SKIP branch can be exercised off its own platform."""
    root = ROOT if root is None else Path(root)
    timeout_s = BANK_PLAN_PROVENANCE_TIMEOUT_S if timeout_s is None else timeout_s
    windows = (os.name == "nt") if host_is_windows is None else bool(host_is_windows)
    probe = root / "tools" / "ops" / "probe_bank_plan_provenance.py"
    if not probe.is_file():
        log("probe_bank_plan_provenance.py: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
        return False
    try:
        res = subprocess.run([sys.executable, str(probe)], cwd=str(root), capture_output=True, text=True, timeout=timeout_s,
                             env={**os.environ, "PYTHONPATH": str(root / "backend")})
    except subprocess.TimeoutExpired:
        log(f"probe_bank_plan_provenance.py: exceeded {timeout_s} s and was killed", ok=False)
        return False
    tail = [line for line in ((res.stdout or "") + (res.stderr or "")).splitlines() if line.strip()]
    if res.returncode != 0:
        log(f"probe_bank_plan_provenance.py: exit {res.returncode}", ok=False)
        for line in tail[-12:]:
            print(f"       {line}")
        return False
    # A probe that runs no check exits 0 and proves nothing, so the summary line must be there and must say GREEN.
    # A SKIP is the one other honest exit 0: the reading does not exist on a non-Windows host, so there is nothing
    # to judge there and the probe says so. It must NOT be able to pass while skipping on Windows, where a skip
    # would be a lie - hence the host test, not a bare "SKIP" in the output.
    summary = next((line for line in reversed(tail) if "probe_bank_plan_provenance:" in line), None)
    skipped = next((line for line in tail if line.startswith("[SKIP]")), None)
    if not windows and skipped is not None:
        log(f"probe_bank_plan_provenance.py: {skipped}")
        return True
    if summary is None or "GREEN" not in summary:
        log(f"probe_bank_plan_provenance.py: no GREEN summary (a probe that checks nothing must not pass) - {summary!r}", ok=False)
        return False
    log(f"probe_bank_plan_provenance.py: {summary}")
    return True


def check_cheap_cpu_probes():
    """Stage 16 (tranche 2, Argon 23:06 item 2): the OpenCode-admitted cheap CPU probes (the original
    five; the set has grown since - every entry here stays under a few seconds, no card, no gateway).

    probe_gate_judge_unique, probe_z465_tool_gate
    and probe_poster_recheck: together under ten seconds, no card, no gateway, writes only under
    Temp. Judged on exit code AND on the word SKIP: a probe that skipped anything reads as a
    failure of this stage (a skip is a hole in the gate, not a pass).
    """
    print("\n--- [16/16] Cheap CPU probes (tranche 2) ---")
    probes = (
        "probe_gate_judge_unique.py",
        "probe_z465_tool_gate.py",
        "probe_poster_recheck.py",
        # Z-407 (Agent-6 11-11): the runner's --image-end contract joins the gate - the plain probe
        # (payload fields, both sha256, refusal as the answer) and its mutant self-test (a lost
        # image_end_b64 field, a truncated hash and a masked refusal each go red). Both are stub-only,
        # writes under Temp, together well under the stage's budget.
        "probe_runner_image_end.py",
        "probe_runner_image_end.py --self-test",
        # tranche-2 second commit (Argon 23:06): the three receipt writers join WITH their
        # no-receipt mode (a CI stage writes nothing into outputs/) - preset_record_qa
        # already had the flag; result_profile and dispatch_profile gained it this commit.
        "probe_result_profile.py --no-receipt",
        "probe_dispatch_profile.py --no-receipt",
        "probe_preset_record_qa.py --no-receipt",
        # Z-437 (Agent 5): the G4 first-frame finding settlement. CPU-only: it
        # cites the live file:line call path, pins the legacy W4 evidence in the
        # tracked plan and pack, and reproduces Veda's pooled reference-budget
        # starvation on invented CPU scores with a source mutant. No card, no
        # gateway, no hybrid or legacy re-run.
        # Z-479 (Agent 2 11-11): the HUD's two unwritten readouts stay hidden. Reads the guard out of
        # HardwareHUD.tsx, evaluates it against 0 / absent / a real reading, and requires the label, the value
        # and the colour inside it, so a shipped zero cannot come back as a measurement. Four source mutants.
        "probe_z479_hud_readouts.py",
        "probe_z479_hud_readouts.py --mutants",
        # Z-810 (Agent 5): the gateway's words for a dead core. The plain probe pins
        # the exit-words table (3, 0xC0000409 signed and unsigned, the declared
        # kExitTerminate 70), _with_exit_code's three branches and the cli.hpp header
        # line, and its eight mutants (corrupted words, a lost key, a dropped mask, a
        # drifted constant, a wording-less formatter and two header mismatches) each
        # read red. CPU only, no card, no gateway, writes nothing.
        "probe_core_exit_words.py",
        # Agent 2 11-12: the two hand-written ledgers carry text, not shell escapes. 116 control characters had been
        # left in BOARD.md and MAILBOX.md by a writer piping its text through a shell that expands \a, \b, \v, \f and
        # \e, every one of them inside evidence (a SHA on a DONE row, a path, a receipt name); the letters are restored
        # and this probe is what keeps them restored. Six mutants plant each escape in memory; a clean line must stay clean.
        "probe_board_text_integrity.py",
        "probe_board_text_integrity.py --mutants",
        # Agent 2 11-12: a ledger a worker picks work from has to cite things that open. The Z-790 register named
        # tools/ops/proof_gates/g06_single_leg.py as the judge behind GAP-01 and GAP-02, and no ref ever had that file, so
        # both gaps were unworkable as written. The probe resolves every non-scratch path and every cited commit.
        "probe_register_provenance.py",
        "probe_register_provenance.py --mutants",
        # Agent 2 11-12: the red-diagnostics rule of land.py itself, driven through its own run_check. A Z-381 red kept
        # only stage 15/16 and could not name the failing stage; this probe fails if a red check stops keeping its whole
        # output or stops lifting its failure lines into the tail, and requires a green check to stay quiet.
        "probe_land_red_diagnostics.py",
        "probe_land_red_diagnostics.py --mutants",
        # Z-834 (Agent 2 11-12): the card's two halves measured, not assumed. Eight pins hold the Veda path the
        # card leans on (h3_veda.cpp's advise(), h3_pipeline's word map, ipc's build-derived capability and its
        # no-silent-fallback refusal, the receipt's veda_predictor, config's h3_eros default, engine_bridge's
        # predictor-file gate) and print the open manifest / route-entry / FP4 gaps; six mutants each have to
        # turn their own pin red. Then Z-623's Veda reference-budget finding (1.9 s, CPU, no card).
        "probe_z834_eros_native_scope.py",
        "probe_z834_eros_native_scope.py --mutants",
        "probe_z623_veda_budget.py",
        # handoff 2026-12-20, commit 1A: the generation fallback edge is gone. A REAL gateway request on a loopback server,
        # the real dispatch seam over an in-process mock core, and a tripwire on every Python model, loader and child: a
        # valid native job, no core, a core that goes away, a wrong cell, a manifest without the family, a forced legacy
        # route, an input the route does not take, 409, 503, a cancel and the recovery after it. CPU only, no checkpoint;
        # writes only under Temp in the stage's mode (a core whose pipes cannot open is a SKIP, and reads as one here).
        "probe_native_only_generate.py --no-receipt",
        # handoff 2026-12-20, commit 1B (LTX): a requested, admitted first/last picture needs the core's own picture stage
        # (ltx.picture_encode); ltx.first_frame / ltx.last_frame alone take nothing, because nothing on the gateway encodes a picture.
        # The route on the Linux row that declares both pictures (first, last, both; a core with only the latent stages; a short claim;
        # the owner's words; a LoRA; partial strength, cfg, mask, guide frames, a camera move, stored pictures, the flags the page is
        # given) and on the Windows AMD row, the dispatch over a mock core (pixels, never a staged latent; a picture job on a core
        # without the stage ends by name), tripwires on the worker's picture encoder, and source pins. CPU only, no checkpoint.
        "probe_ltx_picture_stage.py --no-receipt",
        # handoff 2026-12-20, Section 2: the Python memory manager (mmgp) is off every job path. No module under backend/app imports it
        # in any form; under an import blocker that refuses mmgp, engine, shared and models and logs every attempt, the gateway package,
        # the worker, the bridge and the ipc package import, a job runs through the real dispatch to the mock core, and the real
        # worker runs its standalone jobs and its teardown - each with an empty attempt log. The blocker and the source check are
        # proven against a planted module. CPU only, no card.
        "probe_mmgp_free.py",
        # handoff 2026-12-20, release and measurement gates: the two judges of a native receipt. The runner's: a label is not provenance (the
        # core's own route words, kernel ids that name a device backend, a still's stage record carried and read) and a phase announcement is
        # not a step (denoise steps counted by number, with a time, and held to the result's step count). The native receipt judge's: the
        # same rules on a receipt and its picture, a still judged from its stage record with no --allow-staged-text. CPU only; the judge's
        # self test writes its small clips and pictures under Temp.
        "probe_generation_runner.py",
        "native_receipt_judge.py --selftest",
        # handoff 2026-12-20, Section 2.4: a fresh venv (the system's site-packages visible, nothing downloaded) carries the gateway
        # with the memory manager refused under both of its names - imports, health, the catalogue, the launcher's interpreter choice.
        # About ten seconds on this host; its --full mode (the mock-core job and the standalone jobs in the venv) is the fresh-checkout
        # smoke, since probe_mmgp_free B2/B3 already run those two under the same kind of blocker in this stage.
        "probe_venv_smoke.py",
    )
    failed = False
    for probe in probes:
        name, *extra = probe.split()
        path = ROOT / "tools" / "ops" / name
        if not path.is_file():
            log(f"{name}: absent from tools/ops (the stage's set is fixed)", ok=False)
            failed = True
            continue
        try:
            proc = subprocess.run([sys.executable, str(path), *extra], capture_output=True, text=True, timeout=120,
                                   env=dict(os.environ, TEMP=str(ROOT / "Temp"), TMP=str(ROOT / "Temp"),
                                            ZETHUS_CKPTS_DIR=str(ROOT / "ckpts"), PYTHONIOENCODING="utf-8"))
            out = (proc.stdout or "") + (proc.stderr or "")
            # a skip VERDICT (a line that starts with [SKIP / SKIP: / NOT RUN), not the word
            # 'skip' inside a feature name or a PASS label (a PASS label that quotes the word
            # is a pass, not a skip)
            skipped = any(re.match(r"\s*\[?\s*(SKIP\b|NOT RUN\b)", line, re.I)
                          for line in out.splitlines())
            if proc.returncode == 0 and not skipped:
                log(f"{probe}: exit 0, no SKIP")
            elif proc.returncode == 0:
                log(f"{probe}: exit 0 but the output carries SKIP/NOT RUN - a skip reads as a failure here", ok=False)
                failed = True
            else:
                log(f"{probe}: exit {proc.returncode} - {(out.strip().splitlines() or [''])[0][:120]}", ok=False)
                failed = True
        except subprocess.TimeoutExpired:
            log(f"{probe}: TIMED OUT after 120 s (the set is under ten seconds together - this is a hang)", ok=False)
            failed = True
    if not failed:
        log("All the cheap CPU probes ran green with no SKIP.")
        return True
    return False


def check_gateway_pins():

    """Z-463: gateway failure modes and enhance stage visibility pins.

    Runs probe_failure_modes.py and probe_enhance_stage_visibility.py with their pins and mutants
    (the strict probe takes ~555 s with its 16 mutants on this host; states its 650 s budget), and
    probe_enhance_payload_integrity.py (Z-845) before them: an enhance job whose answer never arrived
    must fail with a named cause, never complete with the caller's prompt echoed back.
    """
    print(f"\n--- [15/16] Gateway Failure and Stage Visibility Pins (Z-463) (budget {GATEWAY_PINS_BUDGET_S} s) ---")
    p1 = ROOT / "tools" / "ops" / "probe_failure_modes.py"
    p2 = ROOT / "tools" / "ops" / "probe_enhance_stage_visibility.py"
    p0 = ROOT / "tools" / "ops" / "probe_shared_accounting.py"
    p3 = ROOT / "tools" / "ops" / "probe_core_freshness.py"
    p4 = ROOT / "tools" / "ops" / "probe_venv_hard_deps.py"
    p5 = ROOT / "tools" / "ops" / "probe_ci_venv_interpreter.py"     # Z-821: the stage's own venv rule, so it cannot rot ungated
    p6 = ROOT / "tools" / "ops" / "probe_device_counters.py"        # Z-497: the Z-444 hold instrumentation and its six mutants
    p7 = ROOT / "tools" / "ops" / "probe_enhance_payload_integrity.py"  # Z-845: a Prompt+ answer that never arrived is a failed job, not an echo
    p8 = ROOT / "tools" / "ops" / "probe_prompt_plus_control.py"  # handoff Section 5: seed 0, the thinking allowance's presence, and what a rewrite says
    for p in (p0, p1, p2, p3, p4, p5, p6, p7, p8):
        if not p.is_file():
            log(f"{p.name}: probe file missing (a renamed probe is a failure, not a skip)", ok=False)
            return False

    # 0. probe_shared_accounting.py (Z-508): AGENTS rule 4's check of the shared-memory arithmetic and of the guard's text in worker.py; CPU only.
    # CI never ran it, so a stale pin (Z-363 changed the guard's expression) read FAILED for a day with nobody looking.
    try:
        res0 = subprocess.run([sys.executable, str(p0)], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=SHARED_ACCOUNTING_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log(f"probe_shared_accounting.py: exceeded {SHARED_ACCOUNTING_TIMEOUT_S} s and was killed", ok=False)
        return False
    tail0 = [line for line in ((res0.stdout or "") + (res0.stderr or "")).splitlines() if line.strip()]
    if res0.returncode != 0:
        log(f"probe_shared_accounting.py: exit {res0.returncode}", ok=False)
        for line in tail0[-12:]:
            print(f"       {line}")
        return False
    log(f"probe_shared_accounting.py: {tail0[-1] if tail0 else 'exit 0'}")

    # 0b. probe_core_freshness.py (Z-500, Z-531): the freshness check's own groups, including the git-timeout and git-failure mocks;
    # CPU only, no real git hang. CI never named it, so group E (a git that fails reads unknown, a timeout reads 'git did not answer')
    # would have been ungated.
    try:
        res3 = subprocess.run([sys.executable, str(p3)], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=CORE_FRESHNESS_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log(f"probe_core_freshness.py: exceeded {CORE_FRESHNESS_TIMEOUT_S} s and was killed", ok=False)
        return False
    tail3 = [line for line in ((res3.stdout or "") + (res3.stderr or "")).splitlines() if line.strip()]
    if res3.returncode != 0:
        log(f"probe_core_freshness.py: exit {res3.returncode}", ok=False)
        for line in tail3[-12:]:
            print(f"       {line}")
        return False
    log(f"probe_core_freshness.py: {tail3[-1] if tail3 else 'exit 0'}")

    # 0c. probe_venv_hard_deps.py (Z-540): its self-test (a name that does not exist reads red), then the interpreter that runs CI asked for every
    # hard dependency of the engine and the gateway by find_spec and importlib.metadata; imports nothing, CPU only. A leaf package with no
    # dist-info (flash_attn, aiter) is invisible to pip check and to RECORD, so nothing else says it is gone (Z-536).
    # Z-821: the probe is asked under the PROJECT's venv, not the interpreter that happens to run CI. The table describes this
    # project's stack, so a foreign interpreter (miniconda on PATH) has no numpy/uvicorn/gguf/triton/flash_attn/aiter/einops and
    # read RED on every land, blaming the tree. When the venv is absent, the stage fails BY NAME: the venv is the subject.
    if not PROJECT_VENV_PYTHON.is_file():
        log(f"probe_venv_hard_deps.py: the project venv's interpreter is missing at "
            f"{PROJECT_VENV_PYTHON.relative_to(ROOT)}; the dependency table describes that venv, so the check cannot run "
            f"(restore backend/.venv; sources: docs/VENV_SOURCES.md)", ok=False)
        return False
    try:
        res4 = subprocess.run([str(PROJECT_VENV_PYTHON), str(p4), "--ci"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=VENV_HARD_DEPS_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log(f"probe_venv_hard_deps.py: exceeded {VENV_HARD_DEPS_TIMEOUT_S} s and was killed", ok=False)
        return False
    tail4 = [line for line in ((res4.stdout or "") + (res4.stderr or "")).splitlines() if line.strip()]
    if res4.returncode != 0:
        log(f"probe_venv_hard_deps.py: exit {res4.returncode} under {PROJECT_VENV_PYTHON.relative_to(ROOT)}", ok=False)
        for line in tail4[-12:]:
            print(f"       {line}")
        return False
    # Z-540b: a degrading dependency that is gone is a NOTE, and a NOTE nobody sees is not a NOTE: every one goes into the CI log
    for note in (ln for ln in tail4 if ln.lstrip().startswith("NOTE ")): print(f"       {note.strip()}")
    log(f"probe_venv_hard_deps.py: {tail4[-1] if tail4 else 'exit 0'}")

    # 0c2. probe_ci_venv_interpreter.py (Z-821): the rule above, judged on source terms and by running the real probe under
    # both kinds of interpreter (the project venv: GREEN; a foreign one: the false red Z-821 removes), plus a drive of the
    # missing-venv refusal on a copy whose venv path points nowhere. Its own three mutants must each turn a check red.
    try:
        res5 = subprocess.run([sys.executable, str(p5)], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=VENV_HARD_DEPS_TIMEOUT_S * 4)
    except subprocess.TimeoutExpired:
        log(f"probe_ci_venv_interpreter.py: exceeded {VENV_HARD_DEPS_TIMEOUT_S * 4} s and was killed", ok=False)
        return False
    tail5 = [line for line in ((res5.stdout or "") + (res5.stderr or "")).splitlines() if line.strip()]
    if res5.returncode != 0:
        log(f"probe_ci_venv_interpreter.py: exit {res5.returncode}", ok=False)
        for line in tail5[-12:]:
            print(f"       {line}")
        return False
    log(f"probe_ci_venv_interpreter.py: {tail5[-1] if tail5 else 'exit 0'}")

    # 0c3. probe_enhance_payload_integrity.py (Z-845): a Prompt+ completion whose payload never arrived
    # fails the job with a named cause instead of returning the caller's own prompt as the enhancement.
    try:
        res6 = subprocess.run([sys.executable, str(p7)], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=ENHANCE_PAYLOAD_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log(f"probe_enhance_payload_integrity.py: exceeded {ENHANCE_PAYLOAD_TIMEOUT_S} s and was killed", ok=False)
        return False
    tail6 = [line for line in ((res6.stdout or "") + (res6.stderr or "")).splitlines() if line.strip()]
    if res6.returncode != 0:
        log(f"probe_enhance_payload_integrity.py: exit {res6.returncode}", ok=False)
        for line in tail6[-12:]:
            print(f"       {line}")
        return False
    log(f"probe_enhance_payload_integrity.py: {tail6[-1] if tail6 else 'exit 0'}")

    # 0c4. probe_prompt_plus_control.py (handoff Section 5): a seed of 0 is a seed on all three Prompt+ hops; the thinking allowance a
    # request names reaches the core's spec and an explicit 0 survives the wire codec; a core too old to take one is refused by name; a
    # rewrite the core says changed nothing is not reported as applied. Drives named functions and the codec under the project's venv
    # (it imports the gateway); no core, no card. Its 14 mutants run with it, each having to turn its case red.
    if not PROJECT_VENV_PYTHON.is_file():
        log(f"probe_prompt_plus_control.py: the project venv's interpreter is missing at "
            f"{PROJECT_VENV_PYTHON.relative_to(ROOT)}; the probe imports the gateway, so it cannot run (restore backend/.venv)",
            ok=False)
        return False
    for extra8 in ([], ["--mutants"]):
        try:
            res8 = subprocess.run([str(PROJECT_VENV_PYTHON), str(p8), *extra8], cwd=str(ROOT), capture_output=True, text=True,
                                  timeout=PROMPT_PLUS_CONTROL_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            log(f"probe_prompt_plus_control.py {' '.join(extra8)}: exceeded {PROMPT_PLUS_CONTROL_TIMEOUT_S} s and was killed", ok=False)
            return False
        tail8 = [line for line in ((res8.stdout or "") + (res8.stderr or "")).splitlines() if line.strip()]
        if res8.returncode != 0:
            log(f"probe_prompt_plus_control.py {' '.join(extra8)}: exit {res8.returncode}", ok=False)
            for line in tail8[-12:]:
                print(f"       {line}")
            return False
        log(f"probe_prompt_plus_control.py {' '.join(extra8) or 'pins'}: {tail8[-1] if tail8 else 'exit 0'}")

    # 0d. probe_bank_plan_provenance.py (Z-547): the plan's provenance fields, the aliasing case and the stale stash, each with a mutant; CPU only (fake counter).
    if not _check_bank_plan_provenance_probe():
        return False

    # 1. probe_enhance_stage_visibility.py (runs pins and mutants)
    try:
        res2 = subprocess.run([sys.executable, str(p2)], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=GATEWAY_PINS_BUDGET_S)
    except subprocess.TimeoutExpired:
        log(f"probe_enhance_stage_visibility.py: exceeded {GATEWAY_PINS_BUDGET_S} s and was killed", ok=False)
        return False
    tail2 = [line for line in ((res2.stdout or "") + (res2.stderr or "")).splitlines() if line.strip()]
    if res2.returncode != 0:
        log(f"probe_enhance_stage_visibility.py: exit {res2.returncode}", ok=False)
        for line in tail2[-12:]:
            print(f"       {line}")
        return False
    log(f"probe_enhance_stage_visibility.py: {tail2[-1] if tail2 else 'exit 0'}")

    # 2. probe_failure_modes.py (runs pins and all 16 mutants under stated budget)
    try:
        res1 = subprocess.run([sys.executable, str(p1)], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=GATEWAY_PINS_BUDGET_S)
    except subprocess.TimeoutExpired:
        log(f"probe_failure_modes.py: exceeded {GATEWAY_PINS_BUDGET_S} s and was killed", ok=False)
        return False
    tail1 = [line for line in ((res1.stdout or "") + (res1.stderr or "")).splitlines() if line.strip()]
    if res1.returncode != 0:
        log(f"probe_failure_modes.py: exit {res1.returncode}", ok=False)
        for line in tail1[-12:]:
            print(f"       {line}")
        return False
    log(f"probe_failure_modes.py: {tail1[-1] if tail1 else 'exit 0'}")

    # 2b. probe_device_counters.py (Z-497): the Z-444 hold instrumentation - what the runtime itself says is held on
    # `job_released` and after the pre-stage flush (allocated, reserved, inactive split, and whether the memory manager's
    # global still names a manager), each figure read when it runs and ABSENT rather than 0 when it cannot be. Runs its six
    # mutants, one child each, so a counter that is dropped, stamped or miscalculated reads red. CPU only (a fake runtime);
    # no card, no lease.
    try:
        res6 = subprocess.run([sys.executable, str(p6), "--mutants"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=CORE_FRESHNESS_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log(f"probe_device_counters.py --mutants: exceeded {CORE_FRESHNESS_TIMEOUT_S} s and was killed", ok=False)
        return False
    tail6 = [line for line in ((res6.stdout or "") + (res6.stderr or "")).splitlines() if line.strip()]
    if res6.returncode != 0:
        log(f"probe_device_counters.py --mutants: exit {res6.returncode}", ok=False)
        for line in tail6[-12:]:
            print(f"       {line}")
        return False
    log(f"probe_device_counters.py --mutants: {tail6[-1] if tail6 else 'exit 0'}")

    return True


def main():
    args = sys.argv[1:]
    skip_frontend = "--skip-frontend" in args
    if [a for a in args if a != "--skip-frontend"]:
        print("usage: ci_check.py [--skip-frontend]   (the flag is the merge hand's, for a slice that touches nothing "
              "under frontend/ - tools/ops/land.py passes it; it skips stage 1 only (the build and typecheck), stage 6 "
              "(the node probes) always runs because it reads backend sources too (Z-660); main's own gate and every "
              "other run use all sixteen stages)")
        sys.exit(2)
    print(f"=== Project Zethus Local CI Gate: {ROOT} ===")
    if skip_frontend:
        print("\n--- [1/16] Frontend Build & Typecheck ---")
        log("SKIPPED by --skip-frontend: the slice under test touches nothing under frontend/ (the other fourteen stages run, "
            "stage 6 among them: Z-660)")
        f_ok = True
    else:
        f_ok = check_frontend()
    b_ok = check_backend()
    p_ok = check_brand_purity()
    m_ok = check_memory_profile()
    d_ok = check_desktop_isolation()
    # Z-660: stage 6 runs under --skip-frontend too. The node probes read backend sources as well as frontend/ (for example
    # probe_attention_telemetry_ui.mjs pins the catalogue literal in backend/app/engine/engine_bridge.py), so a backend-only slice
    # can turn one red; skipping the stage with the build hid exactly that on the Z-642 landings.
    n_ok = check_node_probes()
    u_ok = check_undefined_names()
    r_ok = check_runner_live_drive()
    ps_ok = check_powershell_automatic_vars()
    lp_ok = check_launcher_machine_paths()
    ti_ok = check_thread_internal_names()
    cq_ok = check_cmdq_reader_exit()
    hp_ok = check_hybrid_prestage()
    dp_ok = check_native_dit_prestage()
    nw2_ok = check_nw2_roster()
    vae_ok = check_native_dit_vae()
    retired_ok = check_native_dit_worker_retired()
    pe_ok = check_prompt_enhancer_native()
    lora_ok = check_qwen21_loras()
    nv_ok = check_native_suite()
    gw_ok = check_gateway_pins()
    cp_ok = check_cheap_cpu_probes()
    print("\n==========================================")
    if f_ok and b_ok and p_ok and m_ok and d_ok and n_ok and u_ok and r_ok and ps_ok and ti_ok and lp_ok and cq_ok and hp_ok and dp_ok and nw2_ok and vae_ok and retired_ok and pe_ok and lora_ok and nv_ok and gw_ok and cp_ok:
        print("[VERDICT: GREEN] All local CI checks passed." + (" (stage 1 skipped by --skip-frontend)" if skip_frontend else ""))
        sys.exit(0)
    else:
        print("[VERDICT: RED] CI checks failed. Resolve issues before landing.")
        sys.exit(1)


if __name__ == "__main__":
    main()
