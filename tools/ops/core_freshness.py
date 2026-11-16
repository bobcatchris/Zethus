#!/usr/bin/env python
"""Is this zethus-core.exe the core the tree's native sources describe? (lineage, not a clock; CPU only, header read.)

    python tools/ops/core_freshness.py [EXE] [--repo DIR] [--json]
        EXE defaults to the core `start_native_core.ps1` starts: Temp/build/windows-msvc-release/bin/zethus-core.exe
        (the owner's launcher, start_zethus.ps1, starts Temp/cores/hip-main/zethus-core.exe instead: name that path to judge it;
        the bare command can read stale for the build output while the launcher's core is fresh, or the other way round)
        exit 0  fresh     built clean from a commit that already holds every change to a compiled input this tree has
        exit 1  stale     built from modified native sources, or from a commit older than the last change to a compiled input
        exit 2  unknown   the binary is missing, or its version line cannot be read

Why lineage: the gateway and the Studio carry copies of what the core accepts (the LoRA gate, the sampling values, the
camera move), and a binary built an hour before a native change still answers with the old door. File times lie (a
checkout, a copy, a rebuild of the same tree), so the test is the one question git can answer: does the commit the binary
says it was built from descend from the last commit that touched a COMPILED INPUT (below)? `zethus-core version` prints
`zethus-core 0.1.0 (git <sha12>, native sources clean|modified)`; "modified" means the build saw uncommitted native edits,
so it cannot be traced to a commit and is stale by definition (build from a clean tree to qualify it).

Why compiled inputs (Z-230, Cursor's 07:20 letter, option (a)): the first reading of "the last native change" was `git log -1 -- native`,
so a tool, a doc or a qualification stamp under native/ made every core "stale" although nothing a rebuild reads had changed (the
manifests and the stamps are read by the core at run time, the tests and the host-side tools are separate executables, the scripts are scripts). The slice that
added `native/tools/gateway_session/` did that to all three cores on the machine at 07:26 and sent the launcher's refusal (Z-218) at
cores that were exactly what main describes. A rebuild costs an hour; a false "stale" is paid in full, so the rule is the files a
build reads, `COMPILED_INPUTS`: the compiled extensions and the CMake files under native/ (the tests and native/tools excluded), the kernel sources
under backend/app/kernels/src (the plugin the HIP set loads is built from them) and the two root CMake files. A commit that touches
anything else does not move the line; one that touches any of them does, and the verdict names the files.

`tools/ops/probe_lora_route_truth.py` imports `check()`; `start_native_core.ps1` can call the CLI (`$LASTEXITCODE`);
`tools/ops/probe_core_freshness.py` pins the rule (throwaway repository, fake core, one case per input kind).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_EXE = Path("Temp") / "build" / "windows-msvc-release" / "bin" / "zethus-core.exe"
# start_zethus.ps1's default -CoreDir: the core the owner's launcher starts (Z-385: the bare command does not judge it)
LAUNCHER_CORE = Path("Temp") / "cores" / "hip-main" / "zethus-core.exe"

# What a rebuild of the core reads (git pathspecs; an `exclude` entry removes paths from the others). Everything else under native/
# (manifests, qualification stamps, tools, docs, the Python and PowerShell files) is read at run time or not at all.
COMPILED_INPUTS = (
    ":(glob)native/**/*.cpp", ":(glob)native/**/*.hpp", ":(glob)native/**/*.h", ":(glob)native/**/*.c",
    ":(glob)native/**/*.hip", ":(glob)native/**/*.cu", ":(glob)native/**/*.cuh",
    ":(glob)native/**/*.cmake", ":(glob)native/**/*.in", ":(glob)native/**/CMakeLists.txt",
    ":(glob)native/**/*.am", ":(glob)native/**/*.ac", ":(glob)native/**/*.rc",
    ":(glob)backend/app/kernels/src/**",
    ":(glob)CMakeLists.txt", ":(glob)CMakePresets.json",
    ":(exclude,glob)native/tests/**", ":(exclude,glob)native/tools/**",   # separate executables (native/tools/CMakeLists.txt: "build products beside the tests")
)


@dataclass
class Freshness:
    exe: str
    fresh: bool | None = None          # True fresh, False stale, None unknown
    built_from: str = ""               # the commit the binary names
    sources: str = ""                  # "clean" | "modified"
    last_native_change: str = ""       # the newest commit that touched a compiled input in this tree (the name predates Z-230)
    last_native_change_time: str = ""
    changed_since_build: list[str] = field(default_factory=list)   # compiled inputs that differ between the build's commit and that change
    reason: str = ""                   # why it is stale/unknown, in a sentence; empty when fresh

    @property
    def verdict(self) -> str:
        return {True: "fresh", False: "stale", None: "unknown"}[self.fresh]


GIT_TIMEOUT_S = 30     # the budget of ONE check(): the version run and its four git calls share it (Z-531 d, e); a git call outside check() gets all of it


def _git(repo: Path, *args: str, deadline: float | None = None) -> tuple[int, str]:
    """git, with a bound. Z-500: without one, a `git` waiting on the index lock a concurrent git holds (a landing, a CI
    run, another window's `git status`) blocks this check for as long as the lock is held - the launcher stall read 150 s.
    A timeout is reported the way `check()` already reports every other failure: as not fresh, with a reason a reader can
    act on, which `start_zethus.ps1` renders through `Refuse 3` as a named refusal. -1 is a code no real git returns, so a
    timeout cannot be mistaken for a git answer."""
    bound = GIT_TIMEOUT_S if deadline is None else deadline - time.monotonic()
    if bound <= 0:                                   # the budget is spent: do not start another git
        return -1, f"git did not answer within {GIT_TIMEOUT_S} s (a lock held by another git?)"
    try:
        done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=bound)
    except subprocess.TimeoutExpired:
        return -1, f"git did not answer within {GIT_TIMEOUT_S} s (a lock held by another git?)"
    except OSError as exc:
        return -2, f"git could not be run: {exc}"
    return done.returncode, done.stdout.strip()


def check(exe: Path | str, repo: Path | str) -> Freshness:
    exe, repo = Path(exe), Path(repo)
    out = Freshness(exe=str(exe))
    if not exe.is_file():
        out.reason = f"{exe} does not exist (build it: powershell -File native\\tools\\build.ps1)"
        return out
    deadline = time.monotonic() + GIT_TIMEOUT_S    # ONE budget for the whole check: the version run and every git call below (Z-531 e, QA's 60 s word): the worst case is 30 s, not 30 + 30
    try:
        done = subprocess.run([str(exe), "version"], capture_output=True, text=True, timeout=deadline - time.monotonic())
    except subprocess.TimeoutExpired:
        out.reason = f"`{exe.name} version` did not run: no answer within {GIT_TIMEOUT_S} s (the budget of this check)"
        return out
    except OSError as exc:
        out.reason = f"`{exe.name} version` did not run: {exc}"
        return out
    line = done.stdout.splitlines()[0] if done.stdout else ""
    m = re.search(r"\(git ([0-9a-f]+), native sources (\w+)\)", line)
    if not m:
        out.reason = f"the version line is unreadable: {line!r}"
        return out
    out.built_from, out.sources = m.groups()
    code, last = _git(repo, "log", "-1", "--format=%H", "--", *COMPILED_INPUTS, deadline=deadline)
    if code == -1:
        # Z-500: git did not answer. Say so, and say nothing about lineage - a timeout is not "no native history".
        out.fresh = False
        out.reason = last
        return out
    if code == 0 and last:
        out.last_native_change = last
        tcode, when = _git(repo, "log", "-1", "--format=%cI", last, deadline=deadline)
        if tcode != -1:
            out.last_native_change_time = when
    if out.sources != "clean":
        out.fresh = False
        out.reason = (f"it was built from {out.sources} native sources (commit {out.built_from} plus uncommitted edits), "
                      "so it cannot be traced to a commit; rebuild from a clean tree")
        return out
    if code != 0:
        # Z-531: git could not be asked (not a repository, dubious ownership, a damaged .git, git not installed). That is not "no native history":
        # the lineage is unknown (exit 2), and the reason says why. Only a git that answered with nothing (code 0, empty) means no history.
        out.reason = last if code == -2 else (f"git could not read the history of {repo} (exit {code}), so the lineage of the core is unknown "
                                              "(is it a repository this user may read?)")
        return out
    if not out.last_native_change:
        out.fresh = True                         # no native history in this tree to be older than
        return out
    held, hout = _git(repo, "merge-base", "--is-ancestor", out.last_native_change, out.built_from, deadline=deadline)
    if held == -1:
        out.fresh = False
        out.reason = hout
        return out
    if held == 0:
        out.fresh = True
    elif held == 1:
        out.fresh = False
        dcode, listed = _git(repo, "diff", "--name-only", out.built_from, out.last_native_change, "--", *COMPILED_INPUTS, deadline=deadline)
        out.changed_since_build = listed.splitlines() if dcode == 0 else []
        shown = ", ".join(out.changed_since_build[:4]) + (", ..." if len(out.changed_since_build) > 4 else "")
        out.reason = (f"it was built from {out.built_from}, which does not hold the last change to a compiled input "
                      f"{out.last_native_change[:12]} ({out.last_native_change_time})" + (f": {shown}" if shown else "")
                      + "; rebuild: powershell -File native\\tools\\build.ps1")
    else:
        out.reason = f"git could not compare {out.built_from} with {out.last_native_change[:12]} (is the commit in this repository?)"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("exe", nargs="?", help="the zethus-core.exe to judge (default: the build output start_native_core.ps1 starts, "
                                           "Temp/build/windows-msvc-release/bin; the owner's launcher starts Temp/cores/hip-main, so name that path to judge it)")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    repo = Path(args.repo)
    result = check(Path(args.exe) if args.exe else repo / DEFAULT_EXE, repo)
    if args.json:
        print(json.dumps({**asdict(result), "verdict": result.verdict}, indent=2))
    else:
        print(f"[core] {result.exe}: {result.verdict}" + (f" - {result.reason}" if result.reason else
              f" (built from {result.built_from}, native sources {result.sources})"))
        if not args.exe and (repo / LAUNCHER_CORE).exists():
            print(f"[note] that is the build output, not the core the owner's launcher starts; to judge the launcher's core pass {repo / LAUNCHER_CORE}")
    return {True: 0, False: 1, None: 2}[result.fresh]


if __name__ == "__main__":
    sys.exit(main())
