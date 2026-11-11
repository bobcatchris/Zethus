#!/usr/bin/env python
"""CPU-only probe for tools/ops/worktree_rm.py (Z-285): the helper that removes a git worktree without letting git follow a junction.

Every case runs against a throwaway git repository under Temp/qa_scratch/worktree_rm_probe/ (the helper is given it with --repo), with
real registered worktrees laid out the way the fleet's are (`<main>/Temp/worktrees/<name>`), real junctions and directory symlinks made
with `mklink`, and fixture targets that stand in for the shared `Temp\\build` and `frontend\\node_modules`. Nothing here touches the real
repository, its worktrees or a live build folder; cleanup of the scratch unlinks every link before it deletes anything.

Groups
  A  the hazard on this machine's git (the control the rest is measured against): plain `git worktree remove` empties a junction's target
  B  removal through the real CLI: the incident's shape (`Temp\\build`, `frontend\\node_modules`), a link three levels down, a directory
     symlink, a dangling junction (git alone stops half way), a junction to a sibling worktree, a link that points at its own worktree, one
     target reached by several links, a tree with no link: the worktree is gone and unregistered, every target holds byte for byte what it
     held, the repository's own checkout is untouched
  C  refusals change nothing (the link is still there): a modified file, an untracked file (and --force removes it), the main worktree, a
     directory git does not know, a locked worktree, a shell standing in the tree, a root that is itself a link; a batch goes on past a
     refusal; a bare name, a relative path, another letter case and the same worktree twice
  D  --dry-run changes nothing and says the same as the real run; --audit reads only and lists every link with its target; exit codes
  E  the guarantees, with git and the file system made to misbehave (the module is imported and its seams replaced): git stopping half way is
     finished by a walk that never enters a link (and a link that shows up in what git left stops that clean-up), any other git refusal is
     respected, a link that cannot be unlinked or comes back stops the run before git is called, a target that changed or vanished under a
     removal is reported and the exit code is 1, an unknown reparse kind, an unreadable directory, a failed `git status`, a root that is a
     link and a worktree that holds the main one are refused, unlink_link never removes a real directory, git is told --force only when it
     was asked for, no scan enters a link, the fingerprint sees an emptied, shrunk, grown or renamed target

    python tools/ops/probe_worktree_rm.py [--tool PATH] [--scratch DIR] [--only A,B,...] [--keep]

`--tool` runs the probe against another copy of the helper (the mutation harness, tools/ops/mutate_worktree_rm.py). Exit 0 when every check
passes, 1 otherwise. Windows only (junctions); elsewhere it says so and exits 0.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TOOL = ROOT / "tools" / "ops" / "worktree_rm.py"
SCRATCH = ROOT / "Temp" / "qa_scratch" / "worktree_rm_probe"
REPO = SCRATCH / "repo"
RUN_TIMEOUT_S = 45
results: list[tuple[str, bool, str]] = []
tool = None            # the helper, imported (group E)


# ------------------------------------------------------------------------------------------------- fixtures
def git(*args: str, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(["git", "-C", str(cwd or REPO), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip()[:300]}")
    return proc


def is_reparse_dir(path) -> bool:
    try:
        attrs = os.stat(path, follow_symlinks=False).st_file_attributes
    except (OSError, AttributeError):
        return False
    return bool(attrs & 0x400) and bool(attrs & 0x10)


def junction(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


def dir_symlink(link: Path, target: Path) -> bool:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except OSError:
        return False


def safe_rmtree(path: Path) -> None:
    """The probe's own cleanup (independent of the tool under test): every link is unlinked, never entered; read-only files are made writable."""
    path = Path(path)
    if is_reparse_dir(path):
        with contextlib.suppress(OSError):
            os.rmdir(path)
        return
    if not os.path.lexists(path):
        return
    if path.is_file() or path.is_symlink():
        with contextlib.suppress(OSError):
            os.chmod(path, stat.S_IWRITE)
            os.unlink(path)
        return
    with os.scandir(path) as scan:
        children = list(scan)
    for child in children:
        safe_rmtree(Path(child.path))
    with contextlib.suppress(OSError):
        os.rmdir(path)


def digest(path: Path) -> dict[str, str]:
    """Every file and directory under `path` by relative name (files by sha256), never entering a link."""
    out: dict[str, str] = {}
    if not path.is_dir():
        return {"<missing>": "1"}
    stack = [path]
    while stack:
        here = stack.pop()
        with os.scandir(here) as scan:
            for entry in scan:
                rel = os.path.relpath(entry.path, path).replace("\\", "/")
                if is_reparse_dir(entry.path):
                    out[rel + "@"] = "link"
                elif entry.is_dir(follow_symlinks=False):
                    out[rel + "/"] = "dir"
                    stack.append(Path(entry.path))
                else:
                    out[rel] = hashlib.sha256(Path(entry.path).read_bytes()).hexdigest()
    return out


def make_data(label: str) -> Path:
    """A target that stands in for the shared build folder: two named sub-folders (the live names), nested objects, a stamp."""
    root = SCRATCH / "data" / label
    for sub, files in {
        "windows-msvc-hip-release/bin": {"zethus-core.exe": 4096, "zethus-core.pdb": 2048},
        "windows-msvc-hip-release/lib": {"core.lib": 1024},
        "windows-msvc-release/bin": {"zethus-core.exe": 3072},
        "obj/a/b": {f"o{i}.obj": 64 + i for i in range(12)},
    }.items():
        (root / sub).mkdir(parents=True, exist_ok=True)
        for name, size in files.items():
            (root / sub / name).write_bytes(hashlib.sha256((label + sub + name).encode()).digest() * (size // 32 + 1))
    (root / "stamp.json").write_text(json.dumps({"label": label}), encoding="utf-8")
    return root


_counter = [0]


def new_wt(label: str) -> Path:
    _counter[0] += 1
    wt = REPO / "Temp" / "worktrees" / f"{label}-{_counter[0]}"
    git("worktree", "add", "--detach", str(wt), "HEAD")
    return wt


def registered_paths() -> set[str]:
    out = git("worktree", "list", "--porcelain").stdout
    return {os.path.normcase(os.path.abspath(line.split(" ", 1)[1])) for line in out.splitlines() if line.startswith("worktree ")}


def is_registered(path: Path) -> bool:
    return os.path.normcase(os.path.abspath(str(path))) in registered_paths()


def main_untouched() -> bool:
    return (REPO / "a.txt").read_text(encoding="utf-8") == "a\n" and git("status", "--porcelain=v1", "--untracked-files=no").stdout.strip() == ""


@dataclass
class Run:
    rc: int
    out: str
    err: str
    doc: dict | None
    timed_out: bool = False

    def result(self, index: int = 0) -> dict:
        return (self.doc or {}).get("results", [{}])[index] if (self.doc or {}).get("results") else {}


def run_tool(*args: str, cwd: Path | None = None, human: bool = False, repo: Path | None = None, timeout: int = RUN_TIMEOUT_S, env: dict | None = None) -> Run:
    cmd = [sys.executable, str(TOOL), "--repo", str(repo or REPO), *([] if human else ["--json"]), *args]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(cwd or SCRATCH), timeout=timeout,
                              env=dict(os.environ, **(env or {})))
    except subprocess.TimeoutExpired as exc:
        return Run(-999, (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""), "timed out", None, True)
    doc = None
    if not human:
        with contextlib.suppress(ValueError):
            doc = json.loads(proc.stdout)
    return Run(proc.returncode, proc.stdout, proc.stderr, doc)


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(("[PASS] " if ok else "[FAIL] ") + name + (f"  | {detail}" if detail and not ok else ""), flush=True)


def case(name: str):
    """Decorator: a check that raises is a FAIL, never an aborted probe (a mutant may make any step blow up)."""
    def wrap(fn):
        def runner():
            try:
                ok, detail = fn()
            except Exception as exc:  # noqa: BLE001 - the verdict is data
                ok, detail = False, "raised " + "".join(traceback.format_exception_only(type(exc), exc)).strip()[:300]
            check(name, ok, detail)
        runner.group = name.split()[0][0]
        return runner
    return wrap


CASES: list = []


def register(name: str):
    def wrap(fn):
        CASES.append(case(name)(fn))
        return fn
    return wrap


# ------------------------------------------------------------------------------------------------- A: the hazard
@register("A1 control: plain `git worktree remove --force` empties a junction's target on this git (the incident)")
def a1():
    wt = new_wt("a1")
    data = make_data("a1")
    before = digest(data)
    (wt / "Temp").mkdir()
    junction(wt / "Temp" / "build", data)
    proc = git("worktree", "remove", "--force", str(wt), check=False)
    after = digest(data)
    if after == before:                      # a git that does not follow junctions: the target checks below are vacuous here
        print("NOTE   this git does not follow a junction on removal; the target checks of B and C cannot fail on it", flush=True)
        return True, ""
    return len(after) < len(before), f"rc {proc.returncode}, {len(before)} entries before, {len(after)} after"


# ------------------------------------------------------------------------------------------------- B: removal
def removal(name: str, build, *, expect_links: int | None = None, force: bool = False, args_for=None):
    """Plant links with `build(wt, datas)`, remove through the CLI, and judge: exit 0, removed, the directory gone and unregistered, every
    target equal to what it was, the repository's own checkout untouched, and the links the run reports are the links planted."""
    wt = new_wt(name)
    datas = {"a": make_data(name + "-a"), "b": make_data(name + "-b")}
    planted = build(wt, datas)
    before = {key: digest(path) for key, path in datas.items()}
    run = run_tool(*(["--force"] if force else []), *(args_for(wt) if args_for else [str(wt)]))
    res = run.result()
    problems = []
    if run.timed_out:
        problems.append("timed out")
    if run.doc is None:
        problems.append("no JSON document: " + (run.err or run.out)[-200:].replace("\n", " "))
    if run.rc != 0:
        problems.append(f"exit {run.rc} ({res.get('outcome')}: {res.get('reason')})")
    if res.get("outcome") != "removed":
        problems.append(f"outcome {res.get('outcome')}")
    if wt.exists():
        problems.append("the directory is still there")
    if is_registered(wt):
        problems.append("still registered")
    for key, path in datas.items():
        if digest(path) != before[key]:
            problems.append(f"target {key} changed")
    if not main_untouched():
        problems.append("the main checkout changed")
    reported = sorted(str(l["rel"]).replace("/", "\\").lower() for l in res.get("links", []) if l.get("unlinked"))
    want = sorted(str(p).replace("/", "\\").lower() for p in (planted or []))
    if expect_links is not None and len(reported) != expect_links:
        problems.append(f"{len(reported)} links reported unlinked, {expect_links} planted")
    elif planted is not None and expect_links is None and reported != want:
        problems.append(f"links reported {reported}, planted {want}")
    return not problems, "; ".join(problems)


@register("B1 the incident's shape: Temp/build and frontend/node_modules junctions are unlinked, both targets keep every byte, the worktree goes")
def b1():
    def build(wt, d):
        (wt / "Temp").mkdir()
        (wt / "frontend").mkdir()
        junction(wt / "Temp" / "build", d["a"])
        junction(wt / "frontend" / "node_modules", d["b"])
        return ["Temp/build", "frontend/node_modules"]
    return removal("b1", build)


@register("B2 a junction three levels down (a tracked folder, an ignored link) is found and unlinked")
def b2():
    def build(wt, d):
        junction(wt / "pkg" / "vendor" / "cache", d["a"])
        return ["pkg/vendor/cache"]
    return removal("b2", build)


@register("B3 several links to ONE target and one to another: all unlinked, both targets whole")
def b3():
    def build(wt, d):
        (wt / "Temp").mkdir()
        for name in ("one", "two", "three"):
            junction(wt / "Temp" / name, d["a"])
        junction(wt / "x.lnk", d["b"])
        return ["Temp/one", "Temp/two", "Temp/three", "x.lnk"]
    return removal("b3", build)


@register("B4 a directory symlink is unlinked too and its target kept (skipped when this account cannot make one)")
def b4():
    probe = SCRATCH / "symlink_probe.lnk"
    if not dir_symlink(probe, SCRATCH):
        print("NOTE   no privilege for a directory symlink here; B4 not run", flush=True)
        return True, ""
    os.rmdir(probe)

    def build(wt, d):
        (wt / "Temp").mkdir()
        dir_symlink(wt / "Temp" / "sym", d["a"])
        junction(wt / "Temp" / "junc", d["b"])
        return ["Temp/sym", "Temp/junc"]
    return removal("b4", build)


@register("B5 a dangling junction (its target gone: plain git stops half way and leaves the tree) is removed cleanly")
def b5():
    def build(wt, d):
        (wt / "Temp").mkdir()
        gone = SCRATCH / "data" / "gone-b5"
        gone.mkdir(parents=True)
        junction(wt / "Temp" / "gone", gone)
        os.rmdir(gone)
        junction(wt / "Temp" / "build", d["a"])
        return ["Temp/gone", "Temp/build"]
    return removal("b5", build)


@register("B6 a junction to a SIBLING worktree leaves the sibling registered and whole")
def b6():
    sibling = new_wt("b6-sibling")
    (sibling / "marker.txt").write_text("sibling work\n")
    sibling_before = digest(sibling)

    def build(wt, d):
        (wt / "Temp").mkdir()
        junction(wt / "Temp" / "other", sibling)
        return ["Temp/other"]
    ok, detail = removal("b6", build)
    sibling_ok = sibling.is_dir() and is_registered(sibling) and digest(sibling) == sibling_before
    return ok and sibling_ok, detail + ("" if sibling_ok else "; the sibling worktree was damaged")


@register("B7 a link that points at its own worktree (a cycle) does not hang the scan and the tree is removed")
def b7():
    def build(wt, d):
        (wt / "Temp").mkdir()
        junction(wt / "Temp" / "loop", wt)
        junction(wt / "Temp" / "build", d["a"])
        return ["Temp/loop", "Temp/build"]
    return removal("b7", build)


@register("B8 a worktree with no link and a read-only ignored file is removed (the common case)")
def b8():
    def build(wt, d):
        (wt / "Temp" / "obj").mkdir(parents=True)
        for i in range(40):
            (wt / "Temp" / "obj" / f"f{i}.o").write_bytes(b"x" * 100)
        ro = wt / "Temp" / "obj" / "ro.o"
        ro.write_bytes(b"ro")
        ro.chmod(stat.S_IREAD)
        return []
    return removal("b8", build, expect_links=0)


# ------------------------------------------------------------------------------------------------- C: refusals
def untouched_after_refusal(wt: Path, links: list[Path], datas: dict, before: dict, run: Run, reason: str):
    res = run.result()
    problems = []
    if run.rc != 1:
        problems.append(f"exit {run.rc}, wanted 1")
    if res.get("outcome") != "refused":
        problems.append(f"outcome {res.get('outcome')}")
    if reason.lower() not in str(res.get("reason", "")).lower():
        problems.append(f"reason {res.get('reason')!r} lacks {reason!r}")
    if not wt.is_dir() or not is_registered(wt):
        problems.append("the worktree was touched")
    for link in links:
        if not is_reparse_dir(link):
            problems.append(f"{link.name} was unlinked by a refused run")
    for key, path in datas.items():
        if digest(path) != before[key]:
            problems.append(f"target {key} changed")
    return not problems, "; ".join(problems)


def refusal(name: str, reason: str, prepare, *, args=None, cwd=None):
    wt = new_wt(name)
    datas = {"a": make_data(name + "-a")}
    (wt / "Temp").mkdir(exist_ok=True)
    link = wt / "Temp" / "build"
    junction(link, datas["a"])
    extra = prepare(wt)
    extra = extra if isinstance(extra, dict) else {}
    before = {key: digest(path) for key, path in datas.items()}
    run = run_tool(*(args or []), *extra.get("args", [str(wt)]), cwd=extra.get("cwd", cwd))
    return untouched_after_refusal(wt, [link], datas, before, run, reason)


@register("C1 a modified tracked file refuses the removal and unlinks nothing")
def c1():
    return refusal("c1", "uncommitted", lambda wt: (wt / "a.txt").write_text("changed\n"))


@register("C2 an untracked file refuses the removal and unlinks nothing")
def c2():
    return refusal("c2", "untracked", lambda wt: (wt / "scratch.txt").write_text("mine\n"))


@register("C3 --force removes a dirty tree, and the target is still whole")
def c3():
    def build(wt, d):
        (wt / "Temp").mkdir()
        junction(wt / "Temp" / "build", d["a"])
        (wt / "a.txt").write_text("changed\n")
        (wt / "mine.txt").write_text("mine\n")
        return ["Temp/build"]
    return removal("c3", build, force=True)


@register("C4 the main worktree is refused and the repository is untouched")
def c4():
    run = run_tool(str(REPO))
    res = run.result()
    ok = run.rc == 1 and res.get("outcome") == "refused" and "is the main worktree" in str(res.get("reason")) and REPO.is_dir() and main_untouched() and (REPO / ".git").exists()
    return ok, f"exit {run.rc}, {res.get('outcome')}: {res.get('reason')}"


@register("C5 a directory git does not know is never deleted, links and all")
def c5():
    stray = SCRATCH / "stray"
    stray.mkdir(parents=True, exist_ok=True)
    (stray / "keep.txt").write_text("not a worktree\n")
    data = make_data("c5")
    junction(stray / "build.lnk", data)
    before = digest(data)
    run = run_tool(str(stray))
    ok = (run.rc == 1 and run.result().get("outcome") == "refused" and "not a worktree registered" in str(run.result().get("reason"))
          and (stray / "keep.txt").exists() and is_reparse_dir(stray / "build.lnk") and digest(data) == before)
    return ok, f"exit {run.rc}, {run.result()}"


@register("C6 a locked worktree is refused and nothing in it changes")
def c6():
    def prepare(wt):
        git("worktree", "lock", "--reason", "probe lock", str(wt))
    ok, detail = refusal("c6", "locked", prepare)
    return ok, detail


@register("C7 a shell standing inside the tree is refused")
def c7():
    wt_holder = {}

    def prepare(wt):
        wt_holder["wt"] = wt
        return {"cwd": wt, "args": [str(wt)]}
    return refusal("c7", "working directory", prepare)


@register("C8 a path that is itself a link to a worktree is refused: nothing is removed through a link")
def c8():
    wt = new_wt("c8")
    data = make_data("c8")
    junction(wt / "build.lnk", data)
    link_root = SCRATCH / "linkroot.lnk"
    junction(link_root, wt)
    before = digest(data)
    run = run_tool(str(link_root))
    ok = run.rc == 1 and run.result().get("outcome") == "refused" and wt.is_dir() and is_registered(wt) and digest(data) == before and is_reparse_dir(wt / "build.lnk")
    os.rmdir(link_root)
    return ok, f"exit {run.rc}, {run.result()}"


@register("C9 a batch goes on past a refusal: the clean ones are removed, the dirty one stays whole, the exit code is 1")
def c9():
    clean_a, dirty, clean_b = new_wt("c9a"), new_wt("c9d"), new_wt("c9b")
    data = make_data("c9")
    for wt in (clean_a, dirty, clean_b):
        (wt / "Temp").mkdir(exist_ok=True)
        junction(wt / "Temp" / "build", data)
    (dirty / "a.txt").write_text("changed\n")
    before = digest(data)
    run = run_tool(str(clean_a), str(dirty), str(clean_b))
    outcomes = [r.get("outcome") for r in (run.doc or {}).get("results", [])]
    ok = (run.rc == 1 and outcomes == ["removed", "refused", "removed"] and not clean_a.exists() and not clean_b.exists()
          and dirty.is_dir() and is_registered(dirty) and is_reparse_dir(dirty / "Temp" / "build") and digest(data) == before)
    return ok, f"exit {run.rc}, outcomes {outcomes}"


@register("C10 a bare name finds Temp/worktrees/<name>, a relative path and another letter case find the same worktree, and naming it twice removes it once")
def c10():
    problems = []
    for how in ("name", "relative", "case", "twice"):
        wt = new_wt("c10" + how)
        data = make_data("c10" + how)
        (wt / "Temp").mkdir(exist_ok=True)
        junction(wt / "Temp" / "build", data)
        before = digest(data)
        if how == "name":
            run = run_tool(wt.name)
        elif how == "relative":
            run = run_tool(os.path.relpath(wt, SCRATCH))
        elif how == "case":
            run = run_tool(str(wt).upper().replace("\\", "/"))
        else:
            run = run_tool(str(wt), str(wt).replace("\\", "/"))
        results_n = len((run.doc or {}).get("results", []))
        if run.rc != 0 or wt.exists() or is_registered(wt) or digest(data) != before or (how == "twice" and results_n != 1):
            problems.append(f"{how}: exit {run.rc}, exists {wt.exists()}, {results_n} results, {run.result()}")
    return not problems, "; ".join(problems)


# ------------------------------------------------------------------------------------------------- D: dry run, audit, exit codes
@register("D1 --dry-run lists the links and the plan, changes nothing, and the real run then does what it said")
def d1():
    wt = new_wt("d1")
    data = make_data("d1")
    (wt / "Temp").mkdir()
    junction(wt / "Temp" / "build", data)
    junction(wt / "x.lnk", data)
    before = digest(data)
    dry = run_tool("--dry-run", str(wt))
    res = dry.result()
    listed = sorted(str(l["rel"]).replace("/", "\\") for l in res.get("links", []))
    unchanged = wt.is_dir() and is_registered(wt) and is_reparse_dir(wt / "Temp" / "build") and is_reparse_dir(wt / "x.lnk") and digest(data) == before
    real = run_tool(str(wt))
    ok = (dry.rc == 0 and res.get("outcome") == "would_remove" and listed == ["Temp\\build", "x.lnk"] and unchanged
          and real.rc == 0 and real.result().get("outcome") == "removed" and not wt.exists() and digest(data) == before)
    return ok, f"dry exit {dry.rc} {res.get('outcome')} {listed} unchanged={unchanged}; real exit {real.rc}"


@register("D2 --dry-run of a dirty tree is refused the way the real run is (exit 1), still changing nothing")
def d2():
    wt = new_wt("d2")
    data = make_data("d2")
    (wt / "Temp").mkdir()
    junction(wt / "Temp" / "build", data)
    (wt / "a.txt").write_text("changed\n")
    before = digest(data)
    dry = run_tool("--dry-run", str(wt))
    return (dry.rc == 1 and dry.result().get("outcome") == "refused" and is_reparse_dir(wt / "Temp" / "build") and is_registered(wt) and digest(data) == before,
            f"exit {dry.rc} {dry.result()}")


@register("D3 --audit reads only: every worktree listed, each link with its target, the locked and the dirty ones flagged, the main one not scanned")
def d3():
    wt = new_wt("d3")
    locked = new_wt("d3-locked")
    dirty = new_wt("d3-dirty")
    data = make_data("d3")
    (wt / "Temp").mkdir()
    junction(wt / "Temp" / "build", data)
    git("worktree", "lock", "--reason", "audit lock", str(locked))
    (dirty / "a.txt").write_text("changed\n")
    before = digest(data)
    run = run_tool("--audit")
    rows = {os.path.normcase(os.path.abspath(r["path"])): r for r in (run.doc or {}).get("worktrees", [])}

    def row(path):
        return rows.get(os.path.normcase(os.path.abspath(str(path))), {})
    r_wt, r_locked, r_dirty, r_main = row(wt), row(locked), row(dirty), row(REPO)
    link = (r_wt.get("links") or [{}])[0]
    target_ok = os.path.normcase(os.path.normpath(str(link.get("target")))) == os.path.normcase(os.path.normpath(str(data)))
    ok = (run.rc == 0 and r_main.get("main") is True and r_main.get("scanned") is False and len(r_wt.get("links", [])) == 1 and target_ok
          and link.get("kind") == "junction" and r_locked.get("locked") == "audit lock" and len(r_dirty.get("dirty") or []) == 1
          and wt.is_dir() and is_reparse_dir(wt / "Temp" / "build") and digest(data) == before and main_untouched())
    return ok, f"exit {run.rc}, rows {sorted(Path(p).name for p in rows)}, wt row {r_wt}"


@register("D4 --audit with a name that is not a worktree exits 1; no name without --audit, and a path that is no repository, exit 2")
def d4():
    unknown = run_tool("--audit", "no-such-worktree")
    nothing = run_tool(human=True)
    # the scratch lies inside the real checkout: a ceiling keeps git from finding that repository above a folder that is none
    not_repo = run_tool("--audit", repo=SCRATCH / "data", env={"GIT_CEILING_DIRECTORIES": str(SCRATCH)})
    ok = unknown.rc == 1 and nothing.rc == 2 and not_repo.rc == 2
    return ok, f"unknown {unknown.rc}, nothing {nothing.rc}, not a repo {not_repo.rc}"


@register("D5 the human output names what happened: removed, links unlinked, targets intact; --json writes one document and nothing else")
def d5():
    wt = new_wt("d5")
    data = make_data("d5")
    (wt / "Temp").mkdir()
    junction(wt / "Temp" / "build", data)
    human = run_tool(str(wt), human=True)
    wt2 = new_wt("d5b")
    (wt2 / "Temp").mkdir()
    junction(wt2 / "Temp" / "build", data)
    machine = run_tool(str(wt2))
    ok = ("[removed]" in human.out and "1 link unlinked, 1 target intact" in human.out and human.rc == 0
          and machine.doc is not None and machine.doc.get("schema") == "zethus.worktree_rm/1" and machine.out.lstrip().startswith("{") and machine.out.rstrip().endswith("}"))
    return ok, f"human: {human.out[:200]!r}"


# ------------------------------------------------------------------------------------------------- E: the guarantees under stress
@contextlib.contextmanager
def patched(obj, name: str, value):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


def load_tool():
    spec = importlib.util.spec_from_file_location("worktree_rm_under_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules["worktree_rm_under_test"] = module
    spec.loader.exec_module(module)
    return module


def entry_for(path: Path):
    entries = tool.list_worktrees(REPO)
    return next(e for e in entries if os.path.normcase(os.path.abspath(str(e.path))) == os.path.normcase(os.path.abspath(str(path)))), entries[0]


def planted(label: str, links=(("Temp", "build"),)):
    wt = new_wt(label)
    data = make_data(label)
    (wt / "Temp").mkdir(exist_ok=True)
    paths = []
    for parts in links:
        link = wt.joinpath(*parts)
        junction(link, data)
        paths.append(link)
    return wt, data, paths


def half_way(path):
    return subprocess.CompletedProcess([], 255, "", f"error: failed to delete '{path}': Directory not empty")


@register("E1 git stopping half way ('failed to delete') is finished by a walk that never enters a link, the registration is dropped, the target is whole")
def e1():
    wt, data, _ = planted("e1")
    (wt / "Temp" / "ro").mkdir()
    ro = wt / "Temp" / "ro" / "readonly.txt"
    ro.write_text("ro\n")
    ro.chmod(stat.S_IREAD)
    before = digest(data)
    entry, main = entry_for(wt)
    calls: list[bool] = []
    real = tool.git_remove

    def stub(main_path, path, force):
        calls.append(force)
        return half_way(path) if len(calls) == 1 else real(main_path, path, force)
    with patched(tool, "git_remove", stub):
        res = tool.remove_one(entry, main, force=False, dry_run=False)
    ok = res.outcome == "removed" and res.removed_by == "fallback" and not wt.exists() and not is_registered(wt) and digest(data) == before and len(calls) == 2 and calls[1] is True
    return ok, f"{res.outcome}/{res.removed_by}: {res.reason}; exists {wt.exists()}; calls {calls}"


@register("E2 any other git refusal is respected: nothing is deleted beyond the links, and the links to put back are listed")
def e2():
    wt, data, _ = planted("e2")
    (wt / "Temp" / "keep.txt").write_text("mine\n")
    before = digest(data)
    entry, main = entry_for(wt)
    calls = []

    def stub(main_path, path, force):
        calls.append(force)
        return subprocess.CompletedProcess([], 128, "", f"fatal: '{path}' contains modified or untracked files, use --force to delete it")
    with patched(tool, "git_remove", stub):
        res = tool.remove_one(entry, main, force=False, dry_run=False)
    ok = (res.outcome == "failed" and wt.is_dir() and (wt / "Temp" / "keep.txt").exists() and is_registered(wt) and len(calls) == 1
          and any("mklink" in line for line in res.recreate) and digest(data) == before)
    return ok, f"{res.outcome}: {res.reason}; recreate {res.recreate}; calls {calls}"


@register("E3 a link that cannot be unlinked stops the run BEFORE git is called, and the links already unlinked are listed")
def e3():
    wt, data, paths = planted("e3", links=(("Temp", "build"), ("Temp", "second"), ("x.lnk",)))
    before = digest(data)
    entry, main = entry_for(wt)
    calls = []
    real_unlink = tool.unlink_link
    state = {"n": 0}

    def stuck(path):
        state["n"] += 1
        return False if state["n"] == 2 else real_unlink(path)
    with patched(tool, "unlink_link", stuck), patched(tool, "git_remove", lambda m, p, f: calls.append(1) or half_way(p)):
        res = tool.remove_one(entry, main, force=False, dry_run=False)
    ok = res.outcome == "failed" and not calls and wt.is_dir() and is_registered(wt) and digest(data) == before and len(res.recreate) == 1
    return ok, f"{res.outcome}: {res.reason}; git called {len(calls)}x; recreate {res.recreate}"


@register("E4 a link that is still there after unlinking (an unlink that lied) stops the run before git is called")
def e4():
    wt, data, _ = planted("e4")
    before = digest(data)
    entry, main = entry_for(wt)
    calls = []
    with patched(tool, "unlink_link", lambda path: True), patched(tool, "git_remove", lambda m, p, f: calls.append(1) or half_way(p)):
        res = tool.remove_one(entry, main, force=False, dry_run=False)
    ok = res.outcome == "failed" and not calls and wt.is_dir() and digest(data) == before and "still there" in res.reason
    return ok, f"{res.outcome}: {res.reason}; git called {len(calls)}x"


@register("E5 a target that changed under the removal is reported as damaged and the exit code is 1; one that vanished is too")
def e5():
    problems = []
    for how in ("file", "target"):
        wt, data, _ = planted("e5" + how)
        entry, main = entry_for(wt)
        real = tool.git_remove

        def stub(main_path, path, force, how=how, data=data, real=real):
            if how == "file":
                (data / "stamp.json").unlink()
                (data / "windows-msvc-hip-release" / "bin" / "zethus-core.exe").write_bytes(b"")
            else:
                safe_rmtree(data)
            return real(main_path, path, force)
        buf = io.StringIO()
        with patched(tool, "git_remove", stub), patched(tool, "RECHECK_DELAYS", ()), contextlib.redirect_stdout(buf):
            code = tool.main(["--repo", str(REPO), str(wt)])
        text = buf.getvalue()
        if code != 1 or "TARGET DAMAGED" not in text or wt.exists():
            problems.append(f"{how}: exit {code}, output {text[:160]!r}, exists {wt.exists()}")
    return not problems, "; ".join(problems)


@register("E6 a reparse point of a kind the helper does not unlink refuses the removal, and nothing is unlinked")
def e6():
    wt, data, paths = planted("e6", links=(("Temp", "build"), ("x.lnk",)))
    before = digest(data)
    entry, main = entry_for(wt)
    calls = []
    real_kind = tool.dir_link_kind

    def kind(path, entry=None):
        return "other" if os.path.basename(str(path)) == "x.lnk" else real_kind(path, entry)
    with patched(tool, "dir_link_kind", kind), patched(tool, "git_remove", lambda m, p, f: calls.append(1) or half_way(p)):
        res = tool.remove_one(entry, main, force=False, dry_run=False)
    ok = res.outcome == "refused" and not calls and all(is_reparse_dir(p) for p in paths) and digest(data) == before and is_registered(wt)
    return ok, f"{res.outcome}: {res.reason}"


@register("E7 a directory that cannot be listed refuses the removal (a link inside could not be found), and nothing is unlinked")
def e7():
    wt, data, paths = planted("e7")
    (wt / "Temp" / "sealed").mkdir()
    before = digest(data)
    entry, main = entry_for(wt)
    calls = []
    real_scandir = os.scandir
    sealed = os.path.normcase(os.path.abspath(str(wt / "Temp" / "sealed")))

    def scandir(path="."):
        if os.path.normcase(os.path.abspath(str(path))) == sealed:
            raise PermissionError(13, "Access is denied", str(path))
        return real_scandir(path)
    with patched(os, "scandir", scandir), patched(tool, "git_remove", lambda m, p, f: calls.append(1) or half_way(p)):
        res = tool.remove_one(entry, main, force=False, dry_run=False)
    ok = res.outcome == "refused" and not calls and all(is_reparse_dir(p) for p in paths) and digest(data) == before and "could not be listed" in res.reason
    return ok, f"{res.outcome}: {res.reason}"


@register("E8 a scan never enters a link: nothing under any target is listed, and a cycle ends")
def e8():
    wt, data, _ = planted("e8", links=(("Temp", "build"), ("Temp", "loop")))
    (wt / "Temp" / "loop").rmdir()
    junction(wt / "Temp" / "loop", wt)
    scanned: list[str] = []
    real_scandir = os.scandir

    def watching(path="."):
        scanned.append(os.path.normcase(os.path.abspath(str(path))))
        return real_scandir(path)
    with patched(os, "scandir", watching):
        links, unreadable = tool.links_under(wt)
    target_root = os.path.normcase(os.path.abspath(str(data)))
    entered = [p for p in scanned if p.startswith(target_root)]
    wt_root = os.path.normcase(os.path.abspath(str(wt)))
    again = [p for p in scanned if p.startswith(os.path.join(wt_root, "temp", "loop"))]
    ok = len(links) == 2 and not unreadable and not entered and not again and len(scanned) < 20
    return ok, f"links {[l.rel for l in links]}, scanned {len(scanned)}, entered target {entered[:2]}, entered loop {again[:2]}"


@register("E9 a target that lost an entry or all of them reads as a loss; an untouched one, an added entry and a rewritten file do not; a capped listing is read by its complete levels")
def e9():
    data = make_data("e9")
    problems = []
    first = tool.fingerprint(data)
    if not first or tool.lost_entries(first, tool.fingerprint(data)) != []:
        problems.append("an untouched target reads as a loss")
    before = tool.fingerprint(data)
    (data / "windows-msvc-release" / "new.bin").write_bytes(b"n")                        # a build beside the removal adds a file
    (data / "windows-msvc-hip-release" / "lib" / "core.lib").write_bytes(b"x" * 9999)    # and relinks another
    (data / "brand-new-folder").mkdir()
    if tool.lost_entries(before, tool.fingerprint(data)) != []:
        problems.append("an added entry or a rewritten file reads as a loss")
    for what, change in {
        "a file deleted three levels down": lambda: (data / "windows-msvc-hip-release" / "bin" / "zethus-core.pdb").unlink(),
        "a file at the top deleted": lambda: (data / "stamp.json").unlink(),
        "a folder renamed": lambda: (data / "obj").rename(data / "obj2"),
        "everything gone": lambda: [safe_rmtree(child) for child in list(data.iterdir())],
    }.items():
        before = tool.fingerprint(data)
        change()
        if not tool.lost_entries(before, tool.fingerprint(data)):
            problems.append(f"missed: {what}")
    if tool.lost_entries(tool.fingerprint(data), None) is not None:
        problems.append("a target that is gone reads as a list")
    if tool.fingerprint(data / "no-such-folder") is not None or tool.fingerprint(data.parent / "a-file-not-a-folder") is not None:
        problems.append("a non-directory has a fingerprint")
    capped = SCRATCH / "e9-capped"
    for name in ("d1", "d2", "d3"):
        (capped / name).mkdir(parents=True)
        for i in range(8):
            (capped / name / f"f{i}").write_text("x")
    with patched(tool, "FINGERPRINT_CAP", 12):
        before = tool.fingerprint(capped)
        (capped / "a0").mkdir()                                                           # sorts first: pushes the level below past the cap
        if before.complete != 1 or tool.lost_entries(before, tool.fingerprint(capped)) != []:
            problems.append(f"a capped listing read as a loss (complete levels {before.complete})")
        before = tool.fingerprint(capped)
        safe_rmtree(capped / "d3")
        if "d3/" not in (tool.lost_entries(before, tool.fingerprint(capped)) or []):
            problems.append("a folder lost from a capped target was missed")
    return not problems, "; ".join(problems)


@register("E18 a loss that is made good within the pause (a build relinking beside the removal) is not damage; an addition or a rewrite never is")
def e18():
    import threading
    problems = []
    for how in ("relinked", "added_and_rewritten"):
        wt, data, _ = planted("e18" + how[:3])
        entry, main = entry_for(wt)
        real = tool.git_remove
        victim = data / "windows-msvc-release" / "bin" / "zethus-core.exe"
        content = victim.read_bytes()

        def stub(main_path, path, force, how=how, data=data, victim=victim, content=content, real=real):
            if how == "relinked":
                victim.unlink()
                threading.Timer(0.3, lambda: victim.write_bytes(content)).start()
            else:
                (data / "obj" / "late-object.obj").write_bytes(b"new")
                victim.write_bytes(content + b"relinked")
            return real(main_path, path, force)
        with patched(tool, "git_remove", stub), patched(tool, "RECHECK_DELAYS", (0.8,)):
            res = tool.remove_one(entry, main, force=False, dry_run=False)
        time.sleep(0.4)
        if res.outcome != "removed" or any(l.state != "intact" for l in res.links):
            problems.append(f"{how}: {res.outcome}: {res.reason}")
    return not problems, "; ".join(problems)


@register("E10 a worktree that holds the main worktree is refused before anything is read or changed")
def e10():
    entries = tool.list_worktrees(REPO)
    main = entries[0]
    parent = tool.Worktree(path=SCRATCH, head="0" * 40, detached=True)
    calls = []
    os.chdir(ROOT)                          # the working directory is not inside the fake entry, so only the main-worktree rule can refuse it
    try:
        with patched(tool, "git_remove", lambda m, p, f: calls.append(1) or half_way(p)):
            res = tool.remove_one(parent, main, force=True, dry_run=False)
    finally:
        os.chdir(SCRATCH)
    return res.outcome == "refused" and "holds the main worktree" in res.reason and not calls and REPO.is_dir() and main_untouched(), f"{res.outcome}: {res.reason}"


@register("E11 a worktree whose directory is already gone is dropped from the registry (and a dry run says so)")
def e11():
    wt = new_wt("e11")
    safe_rmtree(wt)
    entry, main = entry_for(wt)
    dry = tool.remove_one(entry, main, force=False, dry_run=True)
    still = is_registered(wt)
    res = tool.remove_one(entry, main, force=False, dry_run=False)
    ok = dry.outcome == "would_remove" and still and res.outcome == "removed" and res.removed_by == "registration" and not is_registered(wt)
    return ok, f"dry {dry.outcome}, still registered {still}, real {res.outcome}/{res.removed_by}"


@register("E12 a worktree whose root is itself a link is refused, and neither it nor what it points at is touched")
def e12():
    wt, data, paths = planted("e12")
    root_link = SCRATCH / "e12root.lnk"
    junction(root_link, wt)
    before, wt_before = digest(data), digest(wt)
    entry, main = entry_for(wt)
    fake = tool.Worktree(path=root_link, head=entry.head, detached=True)
    calls = []
    try:
        with patched(tool, "git_remove", lambda m, p, f: calls.append(1) or half_way(p)):
            res = tool.remove_one(fake, main, force=True, dry_run=False)
        intact = wt.is_dir() and all(is_reparse_dir(p) for p in paths) and digest(wt) == wt_before and digest(data) == before and is_registered(wt)
    finally:
        os.rmdir(root_link)
    return res.outcome == "refused" and "root is itself a link" in res.reason and not calls and intact, f"{res.outcome}: {res.reason}; git called {len(calls)}x"


@register("E13 unlink_link removes a link and never a real directory")
def e13():
    data = make_data("e13")
    link = SCRATCH / "e13.lnk"
    junction(link, data)
    real = SCRATCH / "e13-real"
    real.mkdir()
    refused_real = tool.unlink_link(real) is False and real.is_dir()
    held = SCRATCH / "e13-held"
    (held / "inner").mkdir(parents=True)
    refused_held = tool.unlink_link(held) is False and (held / "inner").is_dir()
    removed_link = tool.unlink_link(link) is True and not os.path.lexists(link) and (data / "stamp.json").exists()
    return refused_real and refused_held and removed_link, f"empty real dir refused {refused_real}, real dir with content refused {refused_held}, link removed {removed_link}"


@register("E14 git is told --force only when it was asked for")
def e14():
    problems = []
    for asked in (False, True):
        wt, data, _ = planted(f"e14{'f' if asked else 'n'}")
        entry, main = entry_for(wt)
        seen: list[list[str]] = []
        real_git = tool.git

        def recording(repo, *args, **kwargs):
            if args[:2] == ("worktree", "remove"):
                seen.append(list(args))
            return real_git(repo, *args, **kwargs)
        with patched(tool, "git", recording):
            res = tool.remove_one(entry, main, force=asked, dry_run=False)
        forced = bool(seen) and "--force" in seen[0]
        if res.outcome != "removed" or forced != asked:
            problems.append(f"asked {asked}: {res.outcome}, git saw {seen}")
    return not problems, "; ".join(problems)


@register("E15 a failed `git status` refuses the removal (the helper cannot tell the tree is clean), and nothing is unlinked")
def e15():
    wt, data, paths = planted("e15")
    entry, main = entry_for(wt)
    calls = []
    with patched(tool, "dirty_entries", lambda path: ([], "git status failed (128): fatal")), patched(tool, "git_remove", lambda m, p, f: calls.append(1) or half_way(p)):
        res = tool.remove_one(entry, main, force=False, dry_run=False)
    return res.outcome == "refused" and not calls and all(is_reparse_dir(p) for p in paths) and is_registered(wt), f"{res.outcome}: {res.reason}"


@register("E16 the walk that finishes what git left deletes a tree with links in it, read-only files too, and never enters a link")
def e16():
    data = make_data("e16")
    tree = SCRATCH / "e16-tree"
    (tree / "a" / "b").mkdir(parents=True)
    ro = tree / "a" / "ro.txt"
    ro.write_text("ro\n")
    ro.chmod(stat.S_IREAD)
    junction(tree / "a" / "b" / "deep.lnk", data)
    junction(tree / "top.lnk", data)
    before = digest(data)
    stuck: list[str] = []
    tool.delete_tree_without_following(str(tree), stuck)
    return not tree.exists() and not stuck and digest(data) == before, f"tree left: {tree.exists()}, stuck {stuck}, target changed: {digest(data) != before}"


@register("E17 a link that appears in what git left behind stops the clean-up (nothing more is deleted) instead of being walked into")
def e17():
    wt, data, _ = planted("e17")
    (wt / "Temp" / "keep.txt").write_text("mine\n")
    before = digest(data)
    entry, main = entry_for(wt)

    def stub(main_path, path, force):
        junction(Path(path) / "Temp" / "late.lnk", data)         # what a build or an editor might make while git works
        return half_way(path)
    with patched(tool, "git_remove", stub):
        res = tool.remove_one(entry, main, force=False, dry_run=False)
    ok = res.outcome == "failed" and "a link is in what is left" in res.reason and (wt / "Temp" / "keep.txt").exists() and digest(data) == before
    return ok, f"{res.outcome}: {res.reason}; keep.txt there: {(wt / 'Temp' / 'keep.txt').exists()}"


# ------------------------------------------------------------------------------------------------- G: the launch-time guard (Z-535)
@register("G1 a tree holding a frontend/node_modules junction is REFUSED by --guard, the junction is named with its target, nothing is unlinked")
def g1():
    wt = new_wt("g1")
    data = make_data("g1")
    (wt / "frontend").mkdir()
    junction(wt / "frontend" / "node_modules", data)
    before = digest(data)
    run = run_tool("--guard", str(wt))
    doc = run.doc or {}
    row = (doc.get("worktrees") or [{}])[0]
    link = (row.get("links") or [{}])[0]
    ok = (run.rc == 1 and doc.get("mode") == "guard" and row.get("refused") is True
          and link.get("rel") == "frontend\\node_modules" and os.path.normcase(link.get("target") or "") == os.path.normcase(str(data))
          and link.get("target_entries") is not None and link.get("target_entries") > 0
          and os.path.lexists(wt / "frontend" / "node_modules") and is_reparse_dir(wt / "frontend" / "node_modules")
          and digest(data) == before and is_registered(wt))
    return ok, f"rc {run.rc}; row {json.dumps(row)[:280]}"


@register("G2 the guard names a junction the removal path would find three levels down, and still unlinks nothing")
def g2():
    wt = new_wt("g2")
    data = make_data("g2")
    junction(wt / "pkg" / "vendor" / "cache", data)
    before = digest(data)
    run = run_tool("--guard", str(wt))
    rels = [l.get("rel") for l in ((run.doc or {}).get("worktrees") or [{}])[0].get("links") or []]
    ok = run.rc == 1 and rels == ["pkg\\vendor\\cache"] and is_reparse_dir(wt / "pkg" / "vendor" / "cache") and digest(data) == before
    return ok, f"rc {run.rc}; links {rels}"


@register("G3 a tree with no reparse point is CLEAR (exit 0) and the guard removes nothing")
def g3():
    wt = new_wt("g3")
    (wt / "Temp").mkdir()
    (wt / "Temp" / "mine.txt").write_text("keep\n")
    run = run_tool("--guard", str(wt))
    ok = run.rc == 0 and ((run.doc or {}).get("worktrees") or [{}])[0].get("refused") is False \
        and (wt / "Temp" / "mine.txt").exists() and is_registered(wt)
    return ok, f"rc {run.rc}"


@register("G4 a refusal names the tree and its reason in the human output too (a launcher reads the words, not the JSON)")
def g4():
    wt = new_wt("g4")
    data = make_data("g4")
    (wt / "frontend").mkdir()
    junction(wt / "frontend" / "node_modules", data)
    run = run_tool("--guard", str(wt), human=True)
    ok = (run.rc == 1 and "[REFUSED]" in run.out and "frontend\\node_modules" in run.out and str(data) in run.out
          and "nothing was unlinked or removed" in run.out and is_reparse_dir(wt / "frontend" / "node_modules"))
    return ok, f"rc {run.rc}; out {run.out.strip()[:280]}"


@register("G5 a directory that cannot be listed is refused by the guard (a link inside could not be found)")
def g5():
    wt = new_wt("g5")
    data = make_data("g5")
    locked = wt / "Temp" / "locked"
    junction(wt / "Temp" / "node_modules", data)
    locked.mkdir(parents=True)
    (locked / "inside.txt").write_text("x\n")
    before = digest(data)
    entry, main = entry_for(wt)
    import importlib.util
    spec = importlib.util.spec_from_file_location("worktree_rm_under_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules["worktree_rm_under_test"] = module
    spec.loader.exec_module(module)
    real = module.links_under

    def blind(root):
        links, problems = real(root)
        return links, problems + [f"{locked}: could not be listed (forced for the check)"]
    with patched(module, "links_under", blind):
        row = module.guard_one(entry)
    ok = row.get("refused") is True and "could not be listed" in row.get("reason", "") and digest(data) == before
    return ok, f"refused {row.get('refused')}; {row.get('reason')[:160]}"


# ------------------------------------------------------------------------------------------------- driver
MARKER = ".worktree_rm_probe_scratch"


def build_scratch() -> None:
    """A fresh scratch. A directory this probe did not make is never cleaned (a wrong --scratch must not delete someone's checkout)."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    children = list(SCRATCH.iterdir())
    if children and not (SCRATCH / MARKER).exists():
        raise SystemExit(f"probe_worktree_rm: {SCRATCH} is not empty and not a scratch of this probe; not cleaning it")
    for child in children:
        safe_rmtree(child)
    (SCRATCH / MARKER).write_text("scratch of tools/ops/probe_worktree_rm.py; safe to delete\n", encoding="utf-8")
    REPO.mkdir(parents=True)
    git("init", "-q", "-b", "main", cwd=REPO)
    git("config", "user.email", "probe@example.invalid")
    git("config", "user.name", "probe")
    git("config", "core.autocrlf", "false")
    (REPO / ".gitignore").write_text("Temp/\nnode_modules/\ncache/\n*.lnk\n", encoding="utf-8")
    (REPO / "a.txt").write_text("a\n", encoding="utf-8")
    (REPO / "pkg" / "vendor").mkdir(parents=True)
    (REPO / "pkg" / "vendor" / ".keep").write_text("", encoding="utf-8")
    git("add", "-A")
    git("-c", "commit.gpgsign=false", "commit", "-q", "-m", "base")
    (REPO / "Temp" / "worktrees").mkdir(parents=True)


def main() -> int:
    global TOOL, SCRATCH, REPO, tool
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool", default=str(TOOL), help="the helper under test (default: tools/ops/worktree_rm.py of this checkout)")
    parser.add_argument("--scratch", default=str(SCRATCH), help="where the throwaway repository goes (default: Temp/qa_scratch/worktree_rm_probe)")
    parser.add_argument("--only", default="", help="comma separated groups to run, e.g. B,C")
    parser.add_argument("--keep", action="store_true", help="leave the scratch behind")
    args = parser.parse_args()
    if os.name != "nt":
        print("probe_worktree_rm: junctions are a Windows thing; nothing to check here")
        return 0
    TOOL, SCRATCH = Path(args.tool).resolve(), Path(args.scratch).resolve()
    REPO = SCRATCH / "repo"
    wanted = {part.strip().upper() for part in args.only.split(",") if part.strip()}
    started = time.time()
    build_scratch()
    os.chdir(SCRATCH)
    tool = load_tool()
    for runner in CASES:
        if wanted and runner.group not in wanted:
            continue
        runner()
    if not args.keep:
        os.chdir(ROOT)
        safe_rmtree(SCRATCH)
    failed = [name for name, ok, _ in results if not ok]
    print(f"verdict: {'GREEN' if not failed else 'RED (' + str(len(failed)) + ' failed)'} - {len(results) - len(failed)}/{len(results)} checks in {time.time() - started:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
