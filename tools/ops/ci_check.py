"""Local CI Gate for Project Zethus.

Verifies:
1. Frontend build (TypeScript typecheck + Vite production bundle), zero errors and zero warnings.
2. Backend compilation (py_compile on all backend/app files).
3. Brand purity scan (checks for banned vendor/external tool strings in production files).
4. Memory profile lock (owner rule, MAILBOX msg-004): the engine runs on memory Profile 4 as shipped,
   with ``pinnedMemory=False`` as the only override. Static scan, no GPU, no torch.

Brand purity scope: Python, TypeScript, HTML, CSS and JSON under backend/app and frontend/src.
Two kinds of line are deliberately not violations:
* identifiers that exist only to talk to the reference engine, which live in lines that carry the
  ``REFERENCE_ENGINE`` / ``ZETHUS_REFERENCE`` marker (see backend/app/config.py);
* legal notices (``Copyright ...`` / ``SPDX-License-Identifier ...`` comment lines) on vendored
  third-party files. Their licenses require the notice to stay in the source file, so the scan
  reports them as notes instead of failing, and prints every one so a reviewer can audit them.
"""
import os
import py_compile
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FRONTEND = ROOT / "frontend"
BACKEND = ROOT / "backend"

BANNED_BRAND_TERMS = [
    "wan2gp",
    "wangp",
    "kokon",
    "comfyui",
    "automatic1111",
    "sd-webui",
]

SCANNED_SUFFIXES = (".py", ".ts", ".tsx", ".html", ".css", ".json")

# Excluded paths from brand purity checks (vendored mmgp, benchmarks, references, git)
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
    print("\n--- [1/4] Frontend Build & Typecheck ---")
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
    print("\n--- [2/4] Backend Syntax & Compilation ---")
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
    print("\n--- [3/4] Brand Purity Scan ---")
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


def check_memory_profile():
    print("\n--- [4/4] Memory Profile Lock (Profile 4 only) ---")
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
    if len(profile_calls) != 1 or profile_calls[0][0].name != "engine_bridge.py":
        problems.append(f"exactly one profile call, in engine_bridge._profile_pipe, is allowed; found: "
                        f"{[f'{rel}:{lno}' for rel, lno, _ in profile_calls]}")
    elif "profile_no=config.MEMORY_PROFILE" not in profile_calls[0][2]:
        problems.append(f"{profile_calls[0][0]}:{profile_calls[0][1]}: the profile call must pass "
                        f"profile_no=config.MEMORY_PROFILE on its first line")
    if not re.search(r"^MEMORY_PROFILE\s*=\s*4\s*(?:#.*)?$", (app / "config.py").read_text(encoding="utf-8"), re.M):
        problems.append("backend/app/config.py: MEMORY_PROFILE must be 4 (owner rule msg-004)")
    if problems:
        for item in problems:
            log(item, ok=False)
        return False
    log("Memory profile lock passed (Profile 4 as shipped; pinnedMemory=False is the only override).")
    return True


def main():
    print(f"=== Project Zethus Local CI Gate: {ROOT} ===")
    f_ok = check_frontend()
    b_ok = check_backend()
    p_ok = check_brand_purity()
    m_ok = check_memory_profile()
    print("\n==========================================")
    if f_ok and b_ok and p_ok and m_ok:
        print("[VERDICT: GREEN] All local CI checks passed.")
        sys.exit(0)
    else:
        print("[VERDICT: RED] CI checks failed. Resolve issues before landing.")
        sys.exit(1)


if __name__ == "__main__":
    main()
