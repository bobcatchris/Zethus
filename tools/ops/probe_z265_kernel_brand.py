"""Z-265 probe: brand purity sees the kernel build chain.

Checks, all CPU-only and offline:
 1. the scan's own constants include .ps1/.cpp/.hpp/.h/.hip and a binary-name rule (a source
    check, so a later edit that narrows the scope is caught);
 2. on THIS tree (the fixed one) the extended scan is green, and the kernel artefacts carry
    no banned term;
 3. a mutant tree - one .ps1 line and one .pyd file name set back to the vendor prefix, in a
    scratch copy - turns the same scan RED by name, so the extension is proven to bite.

Run in a worktree: python tools/ops/probe_z265_kernel_brand.py [--tree PATH]
"""

import shutil
import sys
import tempfile
from pathlib import Path

BANNED = ("zethus", "zethus", "kokon", "comfyui", "automatic1111", "sd-webui")


def load_scan_module(tree: Path):
    """Import ci_check from the tree under test without running its stages."""
    import importlib.util

    path = tree / "tools" / "ops" / "ci_check.py"
    spec = importlib.util.spec_from_file_location("ci_check_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scan(module) -> list:
    """Run only the extended kernel/build sweep and return the violation tuples."""
    violations = []
    notices = []
    for scan_root in [module.BACKEND / "app", module.FRONTEND / "src"]:
        if not scan_root.exists():
            continue
        for root, dirs, files in module.os.walk(scan_root):
            if any(part in Path(root).parts for part in module.EXCLUDED_PARTS):
                continue
            for f in files:
                is_build = f.endswith(module.KERNEL_BUILD_SUFFIXES)
                is_binary = f.endswith(module.BINARY_NAME_SUFFIXES)
                if not (is_build or is_binary):
                    continue
                path = Path(root) / f
                if is_binary:
                    lines = [(1, f)]
                else:
                    try:
                        text = path.read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        continue
                    lines = list(enumerate(text.splitlines(), 1))
                for lno, line in lines:
                    low = line.lower()
                    hits = [t for t in module.BANNED_BRAND_TERMS if t in low]
                    if not hits or any(m in low for m in module.REFERENCE_MARKERS):
                        continue
                    if module.LEGAL_NOTICE.match(line):
                        notices.append((path, lno, line.strip()))
                        continue
                    for t in hits:
                        violations.append((str(path.relative_to(module.ROOT)), lno, t, line.strip()))
    return violations


def main(argv):
    tree = Path(argv[argv.index("--tree") + 1]) if "--tree" in argv else Path(__file__).resolve().parents[2]
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, ok, detail))

    mod = load_scan_module(tree)
    check("the scan constants exist", hasattr(mod, "KERNEL_BUILD_SUFFIXES") and hasattr(mod, "BINARY_NAME_SUFFIXES"))
    for suffix in (".ps1", ".cpp", ".hpp", ".h", ".hip"):
        check(f"the build scan reads {suffix}", suffix in getattr(mod, "KERNEL_BUILD_SUFFIXES", ()))
    for suffix in (".pyd", ".dll"):
        check(f"the binary-name scan reads {suffix}", suffix in getattr(mod, "BINARY_NAME_SUFFIXES", ()))

    real = scan(mod)
    check("the fixed tree is green on the extended scan", not real, f"{len(real)} violation(s)")

    artefacts = list((tree / "backend" / "app" / "kernels").glob("*.pyd"))
    check(
        "no built kernel artefact carries a banned term in its name",
        all(not any(t in p.name.lower() for t in BANNED) for p in artefacts),
        ", ".join(p.name for p in artefacts) or "none present",
    )

    scratch = Path(tempfile.mkdtemp(prefix="z265_mutant_", dir=str(tree / "Temp") if (tree / "Temp").exists() else None))
    try:
        fake_app = scratch / "backend" / "app" / "kernels" / "src"
        fake_app.mkdir(parents=True)
        (fake_app / "build.ps1").write_text('$x = "out\\' + "zethus" + '_wmma.pyd"\n', encoding="utf-8")
        (scratch / "backend" / "app" / "kernels" / "zethus_wmma.pyd").write_bytes(b"MZ")
        (scratch / "frontend" / "src").mkdir(parents=True)
        mut = load_scan_module(tree)
        mut.ROOT = scratch
        mut.BACKEND = scratch / "backend"
        mut.FRONTEND = scratch / "frontend"
        caught = scan(mut)
        names = {n for _, _, _, n in caught}
        check("the mutant .ps1 line is caught by name", any("zethus_wmma.pyd" in l for _, _, _, l in caught))
        check("the mutant binary file name is caught", any("zethus_wmma.pyd" == l for _, _, _, l in caught))
        check("the mutant produces at least two violations", len(caught) >= 2, f"{len(caught)}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    failures = 0
    for name, ok, detail in checks:
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}" + (f" ({detail})" if detail and not ok else ""))
        failures += 0 if ok else 1
    print(f"probe_z265_kernel_brand: {len(checks) - failures} PASS / {failures} FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))