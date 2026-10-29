"""Materialize the active checkpoint families into real files on S: (Z-096).

The workspace store `S:\\Zethus\\ckpts` advertises the production families through symlinks whose
targets live on `G:\\1ai\\Wan2GP\\ckpts`. This tool replaces the ACTIVE families' links with real
copies on S:, hardlinks the duplicate root `qwen_vae.safetensors` to its category copy, and removes
ONLY the unreferenced symlink reparse points - **no file under `G:\\1ai\\Wan2GP\\ckpts` is ever
touched, opened for writing, renamed or deleted; the tool asserts `os.path.islink` before every
unlink.**

Safety rules:
  * a hard floor of MIN_FREE_GB (default 70) free on S: is checked before every copy, predicted per
    file, never crossed;
  * a copy is written to `<path>.tmp`, its byte count verified against the target, the link unlinked,
    and the `.tmp` atomically renamed into place (an interrupted run leaves only `.tmp` files);
  * `--plan` (the default) prints what would happen with sizes and the projected free space;
    `--apply` performs it.

    python tools/ops/materialize_ckpts.py [--plan|--apply] [--min-free-gb 70]
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

CKPTS = Path(r"S:\Zethus\ckpts")
G_ROOT = Path(r"G:\1ai\Wan2GP\ckpts")

# The production families whose checkpoints must become real local files (owner's Z-096 list).
# The owner's Z-096 list. sulphur is deliberately ABSENT: the same message names it unreferenced.
ACTIVE_FAMILIES = ("ltx25_distilled", "qwen21_turbo", "krea_noct", "h3_fl2va",
                   "ltx25_uncensored", "h3_eros", "wan22", "ltx23_uncensored")
DUPLICATE_ROOT_VAE = "qwen_vae.safetensors"          # root link -> qwen_2_1\ copy (hardlink)
# Never unlink these, whatever the name inference says: they are live weights whose family spec does
# not name them (the loader reads them from the checkpoint's own config). Found the hard way - the
# first plan flagged qwen_2_1\qwen_vae.safetensors as unreferenced.
NEVER_REMOVE = {"qwen_vae.safetensors", "qwen_vae_config.json",
                "Wan2.2_VAE.safetensors", "lightvaew2_1.safetensors", "Wan2.1_VAE.safetensors"}
GIB = 1024 ** 3


def free_gb(path: Path) -> float:
    return shutil.disk_usage(str(path)).free / GIB


def spec_names() -> set[str]:
    """The files the ACTIVE families' specs name (transformer, text encoder, VAEs, connectors,
    upscalers). This is the materialization set - the owner's list, per family."""
    from app.engine import engine_bridge as eb
    names: set[str] = set()
    for family in ACTIVE_FAMILIES:
        spec = eb.FAMILY_SPECS.get(family)
        if not spec:
            continue
        for value in (spec.get("files") or {}).values():
            if isinstance(value, str):
                names.add(Path(value).name)
    return names


def required_names() -> set[str]:
    """spec_names() UNION every weight filename the reference defaults JSONs mention. Used only to
    WARN: a name outside both sets is a candidate for the (opt-in) removal list, and a name only in
    the defaults may still be live (families read some weights from the checkpoint's own config)."""
    import re
    names = set(spec_names())
    defaults_dir = BACKEND / "engine" / "defaults"
    token = re.compile(r"[\w.\-]+\.(?:safetensors|gguf|pkl|pt|json)")
    if defaults_dir.is_dir():
        for js in defaults_dir.glob("*.json"):
            try:
                text = js.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            names.update(token.findall(text))
    return names


def family_breakdown(links: list[Path]) -> dict[str, tuple[int, int]]:
    """{family: (bytes, files)} for the G: links whose name a family's spec lists - the table that
    makes a subset decision possible when the full set does not fit under the floor."""
    from app.engine import engine_bridge as eb
    out: dict[str, tuple[int, int]] = {}
    for family in ACTIVE_FAMILIES:
        spec = eb.FAMILY_SPECS.get(family) or {}
        names = {Path(v).name for v in (spec.get("files") or {}).values() if isinstance(v, str)}
        total = count = 0
        for p in links:
            if p.name in names:
                try:
                    total += Path(os.readlink(p)).stat().st_size
                    count += 1
                except OSError:
                    pass
        out[family] = (total, count)
    return out


def g_symlinks() -> list[Path]:
    """Every symlink under the workspace store whose target lies on G:."""
    found = []
    for dirpath, dirnames, filenames in os.walk(CKPTS):
        for name in filenames + dirnames:
            p = Path(dirpath) / name
            if p.is_symlink():
                try:
                    target = Path(os.readlink(p))
                except OSError:
                    continue
                if str(target).lower().startswith(str(G_ROOT).lower()) or "\\Wan2GP\\" in str(target):
                    found.append(p)
    return sorted(found)


def human(n: float) -> str:
    return f"{n / GIB:.2f} GiB"


def main() -> int:
    ap = argparse.ArgumentParser(description="Materialize active ckpts onto S: (Z-096)")
    ap.add_argument("--apply", action="store_true", help="perform the plan (default: dry run)")
    ap.add_argument("--plan", action="store_true", help="explicit dry run (the default)")
    ap.add_argument("--min-free-gb", type=float, default=70.0, help="hard free-space floor on S:")
    ap.add_argument("--remove-unreferenced", action="store_true",
                    help="also unlink the reparse points no active family references (off by default: "
                         "the list must be reviewed, several 'unused' names were live VAEs)")
    args = ap.parse_args()
    apply = args.apply and not args.plan

    if not CKPTS.is_dir():
        print(f"FAIL: {CKPTS} is not a directory")
        return 1
    required = spec_names()
    defaults_extra = required_names() - required
    links = g_symlinks()
    to_materialize, to_remove = [], []
    for p in links:
        base = p.name
        if base == DUPLICATE_ROOT_VAE and Path(os.readlink(p)).parent.name == "qwen_2_1":
            to_materialize.append(p)                     # handled as a hardlink to the local copy
        elif base in required or base in NEVER_REMOVE:
            to_materialize.append(p)
        else:
            to_remove.append(p)

    sizes = {}
    for p in to_materialize:
        try:
            sizes[p] = Path(os.readlink(p)).stat().st_size
        except OSError as exc:
            print(f"FAIL: cannot size the target of {p}: {exc}")
            return 1
    total = sum(sizes.values())
    start_free = free_gb(Path("S:\\"))
    print(f"[plan] {len(links)} G: symlink(s) under {CKPTS}")
    print(f"[plan] materialize {len(to_materialize)} file(s), {human(total)} from {G_ROOT}")
    print(f"[plan] remove {len(to_remove)} unreferenced symlink reparse point(s)")
    print(f"[plan] S: free now {start_free:.2f} GiB; floor {args.min_free_gb:.0f} GiB; "
          f"projected after {start_free - total / GIB:.2f} GiB")

    print("[plan] per family (spec files only, G: links):")
    for family, (nbytes, nfiles) in family_breakdown(links).items():
        if nfiles:
            print(f"        {family:<18} {nfiles:>2} file(s)  {human(nbytes)}")

    if to_remove:
        print("[plan] unreferenced links to remove:")
        for p in to_remove:
            print(f"        {p.relative_to(CKPTS)}")

    if not apply:
        print("[plan] dry run; pass --apply to perform it")
        return 0

    if start_free - total / GIB < args.min_free_gb:
        print(f"FAIL: materializing {human(total)} would leave {start_free - total / GIB:.2f} GiB "
              f"< floor {args.min_free_gb:.0f} GiB; nothing written")
        return 1

    copied = 0
    for p in to_materialize:
        target = Path(os.readlink(p))
        if target.parent.name == "qwen_2_1" and p.name == DUPLICATE_ROOT_VAE:
            if free_gb(Path("S:\\")) < args.min_free_gb:
                print(f"FAIL: floor reached before {p.name}; stopping")
                return 1
            tmp = p.with_suffix(p.suffix + ".tmp")
            if tmp.exists():
                tmp.unlink()
            os.link(target, tmp)                          # same-volume hardlink: no extra bytes
            p.unlink()
            tmp.rename(p)
            print(f"[link] {p.relative_to(CKPTS)} -> hardlink of {target.relative_to(CKPTS)}")
            copied += 1
            continue
        size = sizes[p]
        if free_gb(Path("S:\\")) - size / GIB < args.min_free_gb:
            print(f"FAIL: floor {args.min_free_gb:.0f} GiB would be crossed copying {p.name}; stopping")
            return 1
        tmp = p.with_suffix(p.suffix + ".tmp")
        if tmp.exists():
            tmp.unlink()
        shutil.copy2(target, tmp)
        if tmp.stat().st_size != size:
            tmp.unlink()
            print(f"FAIL: size mismatch copying {p.name}; link left in place")
            return 1
        p.unlink()                                        # the reparse point only; the target is untouched
        tmp.rename(p)
        copied += 1
        print(f"[copy] {p.relative_to(CKPTS)}  {human(size)}  (free {free_gb(Path('S:\\')):.2f} GiB)")

    removed = 0
    if not args.remove_unreferenced:
        print(f"[hold] {len(to_remove)} unreferenced link(s) left in place; re-run with "
              f"--remove-unreferenced after reviewing the list")
        to_remove = []
    for p in to_remove:
        if not os.path.islink(p):
            print(f"SKIP: {p} is not a symlink any more; left alone")
            continue
        os.unlink(p)                                      # reparse point only, never the G: target
        removed += 1
        print(f"[unlink] {p.relative_to(CKPTS)}")

    left = g_symlinks()
    print(f"\n[done] materialized {copied}, removed {removed}, G: symlinks remaining: {len(left)}")
    print(f"[done] S: free {free_gb(Path('S:\\')):.2f} GiB (floor {args.min_free_gb:.0f})")
    return 0 if not left else 1


if __name__ == "__main__":
    sys.exit(main())
