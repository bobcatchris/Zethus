#!/usr/bin/env python
"""CPU-only probe for tools/ops/core_freshness.py (Z-230): is this core the one main describes?

The rule under test: a core is stale when the commit it was built from does not hold the last change to a COMPILED INPUT (the compiled
extensions and the CMake files under native/ with the tests and native/tools excluded, the kernel sources, the two root CMake files). A commit that touches
only a tool, a doc, a manifest, a qualification stamp or a test does not move that line (Cursor's 07:20 letter: the Z-205 slice made every
core on the machine read "stale" with nothing compiled changed).

Every case runs against a throwaway git repository with a fake `zethus-core` (a script that prints the real version line), the way the
launcher and the QA probe use the tool. Nothing here touches the real repository or the card, except group D, which only reads
`git ls-files` of the real tree.

Groups
  A  commits that change nothing a build reads leave a core fresh (tool, stamp, manifest, doc, a python file, a test, the test CMake file,
     a host-side tool's C++ source and its CMake file)
  B  every kind of compiled input makes a core stale, and the verdict names the file (one case per extension and per CMake file)
  C  lineage: a core built from the commit that holds the last compiled change is fresh whatever came after it; a core built from a side
     branch is stale; a modified build, a missing binary and an unreadable version line keep their verdicts; the command line's exit codes
  D  the rule against the real tree: every tracked file under native/ that is not obviously not compiled is matched by COMPILED_INPUTS
     (a new compiled file type must be added to the rule, not discovered by a stale core)
  E  a git that cannot answer (Z-500, Z-531): a hang reads stale and names itself, every git call is bounded and the four share one budget,
     a git that fails or cannot be run reads unknown, a modified build stays stale; a fake git inside the tool's own namespace, no sleep

    python tools/ops/probe_core_freshness.py [--keep] [--tool PATH] [--no-receipt] [--only ABCD]
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SCRATCH_BASE = ROOT / "Temp" / "qa_scratch" / "freshness_probe"
TOOL: Path = ROOT / "tools" / "ops" / "core_freshness.py"

results: list[dict] = []
NOTES: list[dict] = []

# the tree the fixture starts from: one file of every kind the rule has to tell apart
BASE_FILES = {
    "native/core/src/a.cpp": "int a;\n",
    "native/core/include/b.hpp": "// b\n",
    "native/CMakeLists.txt": "project(z)\n",
    "native/tests/t_test.cpp": "int t;\n",
    "native/tests/CMakeLists.txt": "add_executable(t)\n",
    "native/tools/CMakeLists.txt": "add_executable(lora_fixture lora_fixture.cpp)\n",
    "native/tools/lora_fixture.cpp": "int fixture;\n",
    "native/manifests/m.json": "{}\n",
    "native/qualification/stamp.json": "{}\n",
    "native/tools/gateway_session/door.ps1": "# door\n",
    "native/tools/build.ps1": "# build\n",
    "docs/x.md": "doc\n",
    "backend/app/kernels/__init__.py": "# kernels\n",
    "backend/app/kernels/src/k.hip": "// k\n",
    "CMakeLists.txt": "project(root)\n",
    "CMakePresets.json": "{}\n",
}

# commits that touch nothing a build reads (group A) and compiled inputs (group B)
NOT_COMPILED = [
    ("a tool script new under native/tools", "native/tools/gateway_session/adapter_session.ps1", "# session\n"),
    ("a python tool under native/tools", "native/tools/gateway_session/adapter_check.py", "print(1)\n"),
    ("a qualification stamp", "native/qualification/stamp.json", '{"stamp": 2}\n'),
    ("a manifest", "native/manifests/m.json", '{"m": 2}\n'),
    ("a document", "docs/x.md", "doc 2\n"),
    ("a python file beside the kernel sources", "backend/app/kernels/__init__.py", "# kernels 2\n"),
    ("a test source (a separate executable)", "native/tests/t_test.cpp", "int t2;\n"),
    ("the test CMake file", "native/tests/CMakeLists.txt", "add_executable(t2)\n"),
    ("a new test source", "native/tests/new_test.cpp", "int n;\n"),
    ("a host-side tool's C++ source (native/tools builds separate executables)", "native/tools/lora_fixture.cpp", "int fixture2;\n"),
    ("a new host-side tool source", "native/tools/microbench/bench.hip", "// bench\n"),
    ("the tools CMake file", "native/tools/CMakeLists.txt", "add_executable(lora_fixture2 lora_fixture.cpp)\n"),
]
COMPILED = [
    ("a .cpp", "native/core/src/a.cpp", "int a2;\n"),
    ("a new .cpp", "native/core/src/new.cpp", "int n;\n"),
    ("a .hpp", "native/core/include/b.hpp", "// b2\n"),
    ("a .h", "native/formats/c.h", "// c\n"),
    ("a .c", "native/runtime/d.c", "int d;\n"),
    ("a .hip", "native/backends/hip/e.hip", "// e\n"),
    ("a .cu", "native/backends/cuda/f.cu", "// f\n"),
    ("a .cuh", "native/backends/cuda/g.cuh", "// g\n"),
    ("a .cmake module", "native/cmake/h.cmake", "# h\n"),
    ("a configure template (.in)", "native/cmake/version.h.in", "#define V @V@\n"),
    ("the native CMakeLists.txt", "native/CMakeLists.txt", "project(z2)\n"),
    ("a CMakeLists.txt two levels down", "native/core/src/sub/CMakeLists.txt", "add_library(s)\n"),
    ("a kernel source", "backend/app/kernels/src/k.hip", "// k2\n"),
    ("a script in the kernel source folder (the plugin build reads it)", "backend/app/kernels/src/build.ps1", "# b\n"),
    ("the root CMakeLists.txt", "CMakeLists.txt", "project(root2)\n"),
    ("CMakePresets.json", "CMakePresets.json", '{"presets": 2}\n'),
]


def check(cid: str, text: str, ok: bool, detail: str = "") -> bool:
    results.append({"id": cid, "text": text, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {cid} {text}" + (f"  ({detail})" if detail and not ok else ""))
    return bool(ok)


def holds(cid: str, text: str, fn) -> bool:
    """A guard so a mutant (or a bug) that makes a probe step raise is a FAIL, not an aborted probe."""
    try:
        return check(cid, text, bool(fn()))
    except Exception as exc:                                    # noqa: BLE001
        return check(cid, text, False, f"{type(exc).__name__}: {exc}")


def _rm(path: Path) -> None:
    def onerror(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass
    shutil.rmtree(path, onerror=onerror)


def load_tool(path: Path):
    spec = importlib.util.spec_from_file_location("core_freshness_under_probe", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["core_freshness_under_probe"] = mod
    spec.loader.exec_module(mod)
    return mod


GIT_ENV = dict(os.environ, GIT_AUTHOR_NAME="probe", GIT_AUTHOR_EMAIL="p@example.invalid", GIT_COMMITTER_NAME="probe",
               GIT_COMMITTER_EMAIL="p@example.invalid", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)


def g(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=GIT_ENV)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {(done.stderr or done.stdout).strip()[:200]}")
    return done.stdout.strip()


class Lab:
    def __init__(self, base: Path):
        self.base = base
        self.n = 0

    def repo(self) -> tuple[Path, str]:
        """A fresh repository on `main` holding BASE_FILES; returns it and the commit every case branches from."""
        self.n += 1
        repo = self.base / f"repo{self.n}"
        repo.mkdir(parents=True)
        g(repo, "init", "-q", "-b", "main")
        for rel, text in BASE_FILES.items():
            path = repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        g(repo, "add", "-A")
        g(repo, "commit", "-q", "-m", "base")
        return repo, g(repo, "rev-parse", "HEAD")

    def commit(self, repo: Path, rel: str, text: str, subject: str = "change") -> str:
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        g(repo, "add", "-A")
        g(repo, "commit", "-q", "-m", subject)
        return g(repo, "rev-parse", "HEAD")

    def core(self, name: str, built_from: str, sources: str = "clean") -> Path:
        """A fake zethus-core: `<exe> version` prints the real version line."""
        line = f"zethus-core 0.1.0 (git {built_from[:12]}, native sources {sources})"
        if os.name == "nt":
            exe = self.base / f"{name}.cmd"
            exe.write_bytes(f"@echo off\r\necho {line}\r\n".encode("ascii"))     # bytes: write_text would turn \n into \r\n again
        else:
            exe = self.base / f"{name}.sh"
            exe.write_bytes(f"#!/bin/sh\necho '{line}'\n".encode("ascii"))
            exe.chmod(0o755)
        return exe


# ------------------------------------------------------------------------------------------------- A and B: one commit, one verdict
def group_ab(lab: Lab, mod, which: str) -> None:
    cases = NOT_COMPILED if which == "A" else COMPILED
    repo, base = lab.repo()
    core = lab.core(f"core_{which}", base)
    holds(f"{which}0", "the fixture's own core, built from the base commit, is fresh before any case",
          lambda: mod.check(core, repo).fresh is True)
    for i, (text, rel, body) in enumerate(cases, 1):
        g(repo, "checkout", "-q", "-B", f"case_{which}{i}", base)
        sha = lab.commit(repo, rel, body, f"{text}: {rel}")
        verdict = mod.check(core, repo)
        if which == "A":
            holds(f"A{i}", f"{text} ({rel}) does not make a core stale",
                  lambda v=verdict: v.fresh is True and v.reason == "")
        else:
            holds(f"B{i}", f"{text} ({rel}) makes a core stale, and the verdict names the file",
                  lambda v=verdict, rel=rel, sha=sha: v.fresh is False and v.last_native_change == sha
                  and rel in v.changed_since_build and rel in v.reason)
    g(repo, "checkout", "-q", "main")


def group_b_extra(lab: Lab, mod) -> None:
    """Several compiled changes: the reason lists a handful and says there are more."""
    repo, base = lab.repo()
    core = lab.core("core_many", base)
    for k in range(7):
        lab.commit(repo, f"native/core/src/m{k}.cpp", f"int m{k};\n", f"m{k}")
    v = mod.check(core, repo)
    holds("B17", "seven changed compiled files: the verdict lists them all in changed_since_build and the reason shows four and an ellipsis",
          lambda: v.fresh is False and len(v.changed_since_build) == 7 and "..." in v.reason and v.reason.count("native/core/src/m") == 4)


# ------------------------------------------------------------------------------------------------- C: lineage and the command line
def group_c(lab: Lab, mod) -> None:
    # C1: built from the commit that holds the last compiled change, tools and stamps came after: fresh (the 07:26 case)
    repo, base = lab.repo()
    built = lab.commit(repo, "native/core/src/a.cpp", "int a2;\n", "the last compiled change")
    core = lab.core("core_after", built)
    lab.commit(repo, "native/tools/gateway_session/adapter_session.ps1", "# s\n", "a tool")
    lab.commit(repo, "native/qualification/stamp.json", '{"s": 2}\n', "a stamp")
    lab.commit(repo, "docs/x.md", "d2\n", "a doc")
    v = mod.check(core, repo)
    holds("C1", "a core built from the last compiled change is fresh however many tool, stamp and doc commits followed it",
          lambda: v.fresh is True and v.built_from == built[:12])

    # C2: a compiled change after the build: stale; the next build (from the new head) is fresh again
    lab.commit(repo, "native/core/src/a.cpp", "int a3;\n", "a compiled change after the build")
    v = mod.check(core, repo)
    new_core = lab.core("core_rebuilt", g(repo, "rev-parse", "HEAD"))
    holds("C2", "a compiled change after the build makes it stale; a core rebuilt from the new head is fresh",
          lambda: v.fresh is False and mod.check(new_core, repo).fresh is True)

    # C3: a core built from a side branch that lacks the last compiled change: stale by lineage
    repo, base = lab.repo()
    g(repo, "checkout", "-q", "-b", "side", base)
    side = lab.commit(repo, "native/core/src/side.cpp", "int s;\n", "side branch compiled change")
    g(repo, "checkout", "-q", "main")
    lab.commit(repo, "native/core/src/other.cpp", "int o;\n", "main's compiled change")
    core = lab.core("core_side", side)
    v = mod.check(core, repo)
    holds("C3", "a core built from a branch that does not hold main's last compiled change is stale (lineage, not a clock)",
          lambda: v.fresh is False and "does not hold the last change" in v.reason)

    # C4: modified sources, missing binary, unreadable version line
    repo, base = lab.repo()
    modified = lab.core("core_modified", base, sources="modified")
    v = mod.check(modified, repo)
    holds("C4", "a build from modified native sources is stale by definition, with or without later commits",
          lambda: v.fresh is False and "modified" in v.reason)
    v = mod.check(lab.base / "no_such_core.cmd", repo)
    holds("C5", "a binary that does not exist is unknown, not stale", lambda: v.fresh is None and "does not exist" in v.reason)
    junk = lab.base / ("junk.cmd" if os.name == "nt" else "junk.sh")
    junk.write_bytes(b"@echo off\r\necho not a version line\r\n" if os.name == "nt" else b"#!/bin/sh\necho nope\n")
    junk.chmod(0o755)
    v = mod.check(junk, repo)
    holds("C6", "a version line that cannot be read is unknown", lambda: v.fresh is None and "unreadable" in v.reason)

    # C7: the repository without any compiled input yet: nothing to be older than
    empty = lab.base / "repo_nothing_compiled"
    empty.mkdir()
    g(empty, "init", "-q", "-b", "main")
    (empty / "README.md").write_text("x\n", encoding="utf-8")
    g(empty, "add", "-A")
    g(empty, "commit", "-q", "-m", "readme")
    core = lab.core("core_nothing", g(empty, "rev-parse", "HEAD"))
    v = mod.check(core, empty)
    holds("C7", "a tree with no compiled input in its history cannot make a core stale", lambda: v.fresh is True)

    # C8: the command line: exit 0 / 1 / 2 and the JSON verdict
    repo, base = lab.repo()
    fresh_core = lab.core("cli_fresh", base)
    lab.commit(repo, "native/core/src/a.cpp", "int cli;\n", "compiled change")
    stale = subprocess.run([sys.executable, str(TOOL), str(fresh_core), "--repo", str(repo), "--json"], capture_output=True, text=True)
    lab.commit(repo, "docs/x.md", "d3\n", "doc after")
    rebuilt = lab.core("cli_rebuilt", g(repo, "rev-parse", "HEAD"))
    fresh = subprocess.run([sys.executable, str(TOOL), str(rebuilt), "--repo", str(repo), "--json"], capture_output=True, text=True)
    unknown = subprocess.run([sys.executable, str(TOOL), str(lab.base / "nope.cmd"), "--repo", str(repo)], capture_output=True, text=True)
    holds("C8", "the command line: exit 1 and verdict stale with the changed file; exit 0 and fresh; exit 2 for a missing binary",
          lambda: stale.returncode == 1 and json.loads(stale.stdout)["verdict"] == "stale"
          and json.loads(stale.stdout)["changed_since_build"] == ["native/core/src/a.cpp"]
          and fresh.returncode == 0 and json.loads(fresh.stdout)["verdict"] == "fresh" and unknown.returncode == 2)

    # C9 (Z-385): the bare command judges the build output, and says so when the launcher's core exists and was not the one judged;
    # a named core and --json get no note
    bare_repo, _ = lab.repo()
    hip = bare_repo / "Temp" / "cores" / "hip-main"
    hip.mkdir(parents=True, exist_ok=True)
    (hip / "zethus-core.exe").write_bytes(b"only its existence matters to the note")
    bare = subprocess.run([sys.executable, str(TOOL), "--repo", str(bare_repo)], capture_output=True, text=True)
    bare_json = subprocess.run([sys.executable, str(TOOL), "--repo", str(bare_repo), "--json"], capture_output=True, text=True)
    named = subprocess.run([sys.executable, str(TOOL), str(lab.base / "nope.cmd"), "--repo", str(bare_repo)], capture_output=True, text=True)
    holds("C9", "the bare command names the launcher's core (Temp/cores/hip-main) as the one it did not judge; a named core and --json get no note",
          lambda: "[note]" in bare.stdout and "hip-main" in bare.stdout and "[note]" not in named.stdout
          and "[note]" not in bare_json.stdout and json.loads(bare_json.stdout)["verdict"] == "unknown")


# ------------------------------------------------------------------------------------------------- D: the rule against the real tree
NOT_COMPILED_EXTENSIONS = {".json", ".py", ".ps1", ".md", ".safetensors", ".gitignore", ".txt", ".yml", ".yaml", ".toml", ".sh", ".bat", ".cmd", ""}


def group_d(mod) -> None:
    tracked = g(ROOT, "ls-files", "native", "backend/app/kernels/src", "CMakeLists.txt", "CMakePresets.json").splitlines()
    matched = set(g(ROOT, "ls-files", "--", *mod.COMPILED_INPUTS).splitlines())

    def looks_compiled(rel: str) -> bool:
        if rel.startswith(("native/tests/", "native/tools/")):        # separate executables, never part of the core
            return False
        name = rel.rsplit("/", 1)[-1]
        if name == "CMakeLists.txt":
            return True
        ext = os.path.splitext(name)[1].lower()
        if name.endswith(".h.in") or ext == ".in":
            return True
        return ext not in NOT_COMPILED_EXTENSIONS and not rel.startswith(("native/tools/", "native/qualification/", "native/manifests/"))

    expected = {rel for rel in tracked if looks_compiled(rel) and not rel.startswith("backend/app/kernels/src/")}
    missing = sorted(expected - matched)
    holds("D1", "every tracked file under native/ that looks compiled is matched by COMPILED_INPUTS (a new compiled file type is a decision, "
          "not a surprise)" + (f" [missing: {missing[:5]}]" if missing else ""), lambda: not missing)
    in_tests = sorted(p for p in matched if p.startswith("native/tests/"))
    holds("D2", "nothing under native/tests/ is matched (the tests are separate executables)", lambda: not in_tests)
    odd = sorted(p for p in matched if p.startswith(("native/tools/", "native/qualification/", "native/manifests/")))
    holds("D3", "nothing under native/tools, native/qualification or native/manifests is matched (host-side tools are separate executables)"
          + (f" [{odd[:5]}]" if odd else ""), lambda: not odd)
    kernel_src = sorted(p for p in tracked if p.startswith("backend/app/kernels/src/"))
    holds("D4", "every file of the kernel source folder is matched (the plugin the HIP set loads is built from it)",
          lambda: set(kernel_src) <= matched and bool(kernel_src))


# ------------------------------------------------------------------------------------------------- E: a git that cannot answer (Z-500, Z-531)
class FakeSubprocess:
    """What the tool sees as `subprocess` while a case runs: scripted for `git`, the real module for everything else (the fake core's `version`).
    The probe replaces the TOOL's own `subprocess` name, never the shared module, so nothing leaks into the probe or into the next case."""

    TimeoutExpired = subprocess.TimeoutExpired

    def __init__(self, git, version=None):
        self.git = git                      # fn(argv, kw) -> CompletedProcess, or raises
        self.version = version              # fn(argv, kw) for the core's own `version` run (Z-531 e); None = the real one
        self.version_timeouts: list = []    # the timeout each `version` run was given
        self.calls: list[tuple[list, object]] = []      # (the git arguments after -C <repo>, the timeout it was given)

    def run(self, argv, *a, **kw):
        if isinstance(argv, (list, tuple)) and argv and argv[0] == "git":
            self.calls.append((list(argv[3:6]), kw.get("timeout")))
            return self.git(argv, kw)
        if self.version is not None:
            self.version_timeouts.append(kw.get("timeout"))
            return self.version(argv, kw)
        return subprocess.run(argv, *a, **kw)


class FakeClock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def monotonic(self) -> float:
        return self.now


@contextlib.contextmanager
def scripted_git(mod, git, clock=None, version=None):
    saved = (mod.subprocess, getattr(mod, "time", None))
    fake = FakeSubprocess(git, version)
    mod.subprocess = fake
    if clock is not None:
        mod.time = clock
    try:
        yield fake
    finally:
        mod.subprocess = saved[0]
        if saved[1] is not None:
            mod.time = saved[1]


def _real_git(argv, kw):
    return subprocess.run(argv, **kw)


def _check(mod, core, repo):
    try:
        return mod.check(core, repo)
    except Exception as exc:                                        # noqa: BLE001 - a case that raises is a FAIL of that case, not the end of the group
        return exc


def group_e(lab: Lab, mod) -> None:
    repo, base = lab.repo()
    core = lab.core("core_E", base)
    with scripted_git(mod, _real_git):
        v = _check(mod, core, repo)
    holds("E0", "the fixture itself: a core built from the base commit reads fresh through the scripted-git wrapper that delegates to the real git",
          lambda: v.fresh is True)
    lab.commit(repo, "native/core/src/a.cpp", "int e1;\n", "a compiled change after the build")        # now the core is stale: all four git calls run

    def hang(argv, kw):
        raise subprocess.TimeoutExpired(cmd=argv, timeout=kw.get("timeout"))

    with scripted_git(mod, hang) as fake:
        v = _check(mod, core, repo)
    holds("E1", "a git that does not answer reads NOT fresh (stale, exit 1), names the timeout, says nothing about lineage, and stops after one call",
          lambda: v.fresh is False and "git did not answer" in v.reason and not v.last_native_change and not v.changed_since_build
          and len(fake.calls) == 1)

    with scripted_git(mod, _real_git) as fake:
        v = _check(mod, core, repo)
    holds("E2", "every git call of a check carries a timeout: all four, each above 0 and at most GIT_TIMEOUT_S",
          lambda: v.fresh is False and len(fake.calls) == 4
          and all(isinstance(t, (int, float)) and 0 < t <= mod.GIT_TIMEOUT_S for _, t in fake.calls))

    def fails(argv, kw):
        return subprocess.CompletedProcess(argv, 128, stdout="", stderr="fatal: not a git repository")

    with scripted_git(mod, fails):
        v = _check(mod, core, repo)
    holds("E3", "a git that FAILS (exit 128) reads unknown, not fresh and not 'no native history', and the reason names the exit",
          lambda: v.fresh is None and v.verdict == "unknown" and "exit 128" in v.reason and not v.last_native_change)

    def absent(argv, kw):
        raise FileNotFoundError(2, "git is not installed")

    ok = False
    with scripted_git(mod, absent):
        try:
            v = _check(mod, core, repo)
            ok = v.fresh is None and "could not be run" in v.reason
        except Exception:                                           # noqa: BLE001 - the point is that nothing escapes check()
            ok = False
    holds("E4", "a git that cannot be run at all reads unknown with a reason, and no exception leaves check()", lambda: ok)

    clock = FakeClock()
    seen: list = []

    def slow(argv, kw):
        seen.append(kw.get("timeout"))
        clock.now += 20.0                   # every git call 'takes' 20 s of the budget
        return subprocess.run(argv, **kw)

    with scripted_git(mod, slow, clock) as fake:
        v = _check(mod, core, repo)
    holds("E5", "the four git calls share one budget: 30 s, then 10 s left for the second, and no third git is started once it is spent",
          lambda: seen == [30.0, 10.0] and len(fake.calls) == 2 and v.fresh is False and "git did not answer" in v.reason)

    modified = lab.core("core_E_modified", base, sources="modified")
    with scripted_git(mod, fails):
        v = _check(mod, modified, repo)
    holds("E6", "a build from modified sources stays stale when git also fails (that verdict needs no git)",
          lambda: v.fresh is False and "modified" in v.reason)

    plain = lab.base / "not_a_repository"
    plain.mkdir()
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(lab.base))     # git may not look above the lab, so this really is 'not a repository'
    cli = subprocess.run([sys.executable, str(TOOL), str(core), "--repo", str(plain), "--json"], capture_output=True, text=True, env=env)
    holds("E7", "the command line on a directory that is not a repository (real git, exit 128): exit 2, verdict unknown",
          lambda: cli.returncode == 2 and json.loads(cli.stdout)["verdict"] == "unknown")

    # Z-531 e (QA's 60 s word): the version run is inside the budget, so a check never takes more than GIT_TIMEOUT_S in all
    clock = FakeClock()
    seen = []

    def slow_version(argv, kw):
        clock.now += 12.0                   # the core's `version` 'takes' 12 s of the budget
        return subprocess.run(argv, **kw)

    def spy_git(argv, kw):
        seen.append(kw.get("timeout"))
        return subprocess.run(argv, **kw)

    with scripted_git(mod, spy_git, clock, slow_version) as fake:
        v = _check(mod, core, repo)
    holds("E8", "the version run is inside the one budget: it is given the whole 30 s, and the first git then gets what is left (18 s after a 12 s version run)",
          lambda: fake.version_timeouts == [30.0] and seen[:1] == [18.0] and v.fresh is False)

    clock = FakeClock()

    def wedged_version(argv, kw):
        clock.now += kw["timeout"]          # a core that never answers: the whole budget goes
        raise subprocess.TimeoutExpired(cmd=argv, timeout=kw["timeout"])

    with scripted_git(mod, spy_git, clock, wedged_version) as fake:
        seen.clear()
        v = _check(mod, core, repo)
    holds("E9", "a core whose `version` never answers reads unknown within the one budget, names the version run (not git), and no git is started",
          lambda: v.fresh is None and "version" in v.reason and "git did not answer" not in v.reason and seen == [] and fake.version_timeouts == [30.0])


def main() -> int:
    global TOOL
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the throwaway repositories")
    ap.add_argument("--tool", default=None, help="run against this copy of core_freshness.py (the mutation harness)")
    ap.add_argument("--no-receipt", action="store_true")
    ap.add_argument("--only", default="", help="run only these groups, e.g. AB")
    args = ap.parse_args()
    if args.tool:
        TOOL = Path(args.tool).resolve()
    started = time.monotonic()
    base = SCRATCH_BASE / time.strftime("%Y%m%d-%H%M%S") / f"p{os.getpid()}"
    base.mkdir(parents=True)
    lab = Lab(base)
    mod = load_tool(TOOL)
    only = set(args.only.upper())
    steps = (("A", lambda: group_ab(lab, mod, "A")), ("B", lambda: (group_ab(lab, mod, "B"), group_b_extra(lab, mod))),
             ("C", lambda: group_c(lab, mod)), ("D", lambda: group_d(mod)), ("E", lambda: group_e(lab, mod)))
    for tag, fn in steps:
        if only and tag not in only:
            continue
        try:
            fn()
        except Exception as exc:                                  # noqa: BLE001
            check(f"{tag}-setup", f"group {tag} ran to the end", False, f"{type(exc).__name__}: {exc}")
    passed = sum(1 for r in results if r["ok"])
    failed = [r["id"] for r in results if not r["ok"]]
    print(f"\n{passed} PASS / {len(failed)} FAIL  ({time.monotonic() - started:.0f} s)  core_freshness.py={TOOL}")
    if failed:
        print("failed:", ", ".join(failed))
    if not args.no_receipt:
        out = ROOT / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        try:
            rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        except Exception:                                         # noqa: BLE001
            rev = "unknown"
        path = out / f"{time.strftime('%Y%m%d-%H%M%S')}_core_freshness_probe.json"
        path.write_text(json.dumps({"probe": "tools/ops/probe_core_freshness.py", "task": "Z-230", "tree": rev,
                                    "tool": str(TOOL), "seconds": round(time.monotonic() - started, 1),
                                    "passed": passed, "failed": len(failed), "results": results, "notes": NOTES}, indent=2) + "\n",
                        encoding="utf-8")
        print("receipt:", path)
    if not failed and not args.keep:
        _rm(base)
    else:
        print("scratch kept:", base)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
