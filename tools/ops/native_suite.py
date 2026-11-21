"""The native suite, as one command: build the preset, run the named ctest targets, say which failed, exit with how many.

Why it exists. `tools/ops/ci_check.py` has no native stage, so a red native test (`ipc_engine_test` sat red on main from Z-319, 11-02 11:02, until Z-454) never showed in a
GREEN line. QA's conditional stage in `ci_check.py` calls this and nothing else. It starts no GPU process and takes no lease: it drives `native/tools/build.ps1 -Test -Filter`,
which only compiles and runs the CPU tests (the GPU-labelled ones are excluded by the presets).

Run:   python tools/ops/native_suite.py [--preset windows-msvc-release] [--strict] [--require [a,b,...]] [--json PATH] [--targets a,b,...] [--repo DIR]
Judge a saved ctest output instead of building (what `probe_native_suite.py` does):   python tools/ops/native_suite.py --from-log ctest_output.txt

Output, one line each:
  native_suite: <passed> passed, <failed> failed, <missing> not in this tree, build <ok|FAILED>, <seconds> s        (the totals)
  FAILED <name>: <what ctest said>                                                        (one per failed target)
  NOT IN THIS TREE <name> ...                                                             (one per named target the tree has no test of)
  native_suite: exit <n>
Exit: the number of failures, at most 255. A failed build is every named target failed ("not run: the build failed"), so it exits with the number of targets and never with 0.
A named target the tree does not have (Z-403's three until that branch lands) is listed and not counted; `--strict` counts it, which is what a tree that is supposed to have
them runs with. `--require` (bare: ipc_engine_test, ltx25_pipeline_test, ltx25_joint_test, wan22_pipeline_test) fails a run in which one of those is missing even without `--strict`, so a core
test that was renamed or deleted cannot read as a clean run; QA's stage uses it until the slice and Z-403 have landed and `--strict` after. A target that ctest ran and reported anything but Passed is a failure (Failed, Timeout, Not Run, Exception, and Skipped in strict mode).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRESET = "windows-msvc-release"

# The core's own four (Z-454's door test, the pipeline with the mux wait and the cancel-point tests, the sliced process wait, the joint model's create), then Z-403's three
# (the Q6_K reserve, its wiring and the score budget), which exist only once that branch has landed.
DEFAULT_TARGETS = (
    "ipc_engine_test",
    "ltx25_pipeline_test",
    "process_wait_test",
    "ltx25_joint_test",
    "ltx25_q6k_reserve_test",
    "ltx25_q6k_wiring_test",
    "ltx25_score_budget_test",
    # Z-351b's two cases (Cursor's slice, `54df1744` and `a77decb1`) live here: the Q6_K decode asks
    # the cancel between slices, and the test that says so is these two. Without them in the defaults
    # a run could be green while the ask had been deleted - the Z-454 pattern, one layer down.
    "gguf_weights_test",
    "ltx25_block_test",
    # Z-833's still-image family lane: the six 2D families' ids, schedules and 32-pixel grid against the
    # engine's own table, and the plan rounding a request goes through. Host code only, a second to run.
    "dit2d_test",
    "wan22_pipeline_test",
    # Z-839 Step 1a: the truth-repair guards. Dit2dPipeline::run and the Qwen 9B encoder/enhancer must refuse
    # with Errc::Unsupported until real inference lands - no fabricated outcome, embeddings or prompt text.
    # Host code only (zethus_dit2d / zethus_qwen9b), a second to run.
    "dit2d_pipeline_test",
    "qwen9b_text_test",
    # Z-839 Step 4: the unified Qwen3-VL backbone (4B/8B/32B + MRoPE + NVFP4). Host code only.
    "qwen_vl_test",
    # Z-839 Step 5: H3VideoVae, H3AudioVae, and native video muxing. Host code only.
    "h3_vae_test",
    # Stage B1/B2 of the native still-image DiT lane (docs/NATIVE_DIT2D_PLAN.md): the native
    # DiT blocks, smoke tests on the mock backend.
    "dit2d_block_test",
    "dit2d_krea_block_test",
    "dit2d_ladder_test",
    "dit2d_k2_dit_test",
    "dit2d_qwen21_dit_test",
    "dit2d_qwen_vae_test",
    "dit2d_adapter_test",
    "dit2d_manifest_test",
    # Z-839 Step 1b: the native tokenizer's HF parity gate. Pure-host unit cases always run; hf_parity holds
    # every token ID bit-for-bit against the committed golden on the real Qwen tokenizer.json files (skipped
    # without ckpts). Host code only (zethus_tokenizers), a second to run.
    "tokenizer_test",
    # Z-839 Step 1c.1: the native outward spatial-outpainting placement. Pure-host unit cases always run;
    # parity holds every field bit-for-bit against the committed golden (no ckpts needed). Host code only
    # (zethus_media), a second to run.
    "outpaint_test",
    # Z-841 Step 1c.2 increment 1: the bit-exact media geometry (EXIF orientation transforms + Qwen2.1
    # grid dims). Pure-host unit cases always run; parity holds every pixel byte and dimension
    # bit-for-bit against the committed golden. Host code only (zethus_media), a second to run.
    "media_geometry_test",
    # Z-841 Step 1c.2 increment 2: PNG/JPEG/WebP decode & encode, EXIF header extraction, resize
    # filters, data-URL/base64, grid snap, and outpaint canvas composition against committed PIL golden.
    "media_image_test",
    # Z-839 Step 1d: standalone `zethus-core generate` CLI (usage/adapters/refusals) and IPC wire codecs.
    "cli_test",
    "ipc_wire_test",
)

# Missing required targets fail even without --strict; renamed core tests must not silently disappear.
DEFAULT_REQUIRED = ("ipc_engine_test", "ltx25_pipeline_test", "ltx25_joint_test", "wan22_pipeline_test")

MAX_EXIT = 255

# One ctest result line: "Test  #16: process_wait_test ..........   Passed    0.16 sec", "Test #19: ipc_engine_test ........***Failed    3.1 sec",
# "***Timeout 1200.00 sec", "***Not Run (Disabled)", "***Exception: SegFault".
RESULT = re.compile(r"Test\s+#\d+:\s+(?P<name>\S+)\s+\.+\s*(?P<stars>\*{3})?(?P<status>[A-Za-z][^\r\n]*?)(?:\s+[\d.]+\s+sec)?\s*$")


@dataclass
class Verdict:
    targets: tuple[str, ...]
    results: dict[str, str] = field(default_factory=dict)   # target -> ctest's status word(s)
    build_ok: bool = True
    strict: bool = False
    required: tuple[str, ...] = ()   # targets whose absence is a failure even when not strict (--require)
    seconds: float = 0.0
    timed_out: bool = False   # the whole build-and-run hit its limit and was killed, tree and all

    @property
    def passed(self) -> list[str]:
        return [t for t in self.targets if self.build_ok and self.results.get(t) == "Passed"]

    @property
    def failed(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for t in self.targets:
            if not self.build_ok:
                out.append((t, "not run: the build timed out and was killed" if self.timed_out else "not run: the build failed"))
                continue
            status = self.results.get(t)
            if status is None:
                if self.timed_out:
                    out.append((t, "timed out: no result before the limit (the run was killed)"))
                continue  # otherwise missing, below
            if status == "Passed":
                continue
            if status.startswith("Skipped") and not self.strict:
                continue
            out.append((t, status))
        if self.build_ok and self.strict:
            out.extend((t, "not in this tree (strict)") for t in self.missing)
        elif self.build_ok and not self.timed_out and not self.results:
            # Not one named test exists: a renamed ctest target or a wrong filter would otherwise read as a clean run of nothing.
            out.append(("(all named targets)", "none of them is in this tree: nothing ran"))
        if self.build_ok and not self.strict and not self.timed_out:
            # --require: a required test the tree does not have fails the run even when not strict (strict has counted every missing one above).
            out.extend((t, "required test not in this tree (--require)") for t in self.missing if t in self.required)
        return out

    @property
    def missing(self) -> list[str]:
        if not self.build_ok or self.timed_out:
            return []
        return [t for t in self.targets if t not in self.results]

    @property
    def exit_code(self) -> int:
        return min(len(self.failed), MAX_EXIT)


def parse_ctest(text: str) -> dict[str, str]:
    """target -> status for every result line in a ctest output (the last line for a name wins: a rerun's)."""
    results: dict[str, str] = {}
    for line in text.splitlines():
        m = RESULT.search(line)
        if m:
            results[m.group("name")] = m.group("status").strip()
    return results


def judge(text: str, targets: tuple[str, ...], build_ok: bool, strict: bool, seconds: float = 0.0, timed_out: bool = False, required: tuple[str, ...] = ()) -> Verdict:
    parsed = parse_ctest(text)
    return Verdict(targets=targets, results={t: s for t, s in parsed.items() if t in targets}, build_ok=build_ok, strict=strict, required=required, seconds=seconds, timed_out=timed_out)


def lines_of(v: Verdict) -> list[str]:
    out = [f"native_suite: {len(v.passed)} passed, {len(v.failed)} failed, {len(v.missing)} not in this tree, "
           f"build {'ok' if v.build_ok else 'FAILED'}{', TIMED OUT' if v.timed_out else ''}, {v.seconds:.1f} s"]
    out += [f"FAILED {name}: {why}" for name, why in v.failed]
    if not v.strict:
        out += [f"NOT IN THIS TREE {name} (listed, not counted; --strict counts it)" for name in v.missing if name not in v.required]
    out.append(f"native_suite: exit {v.exit_code}")
    return out


def shell() -> list[str]:
    for exe in ("pwsh", "powershell"):
        found = shutil.which(exe)
        if found:
            return [found, "-NoProfile", "-File"]
    raise SystemExit("native_suite: neither pwsh nor powershell is on PATH (the build driver is native/tools/build.ps1)")


def kill_tree(proc: subprocess.Popen) -> None:
    """Ends `proc` and everything it started. A test that wedges (the sliced wait's wedged-child case with its cancel ignored hangs for good) is a grandchild of the build driver, and ctest's
    own --timeout did not reap it on this machine (QA's Z-455 note), so a limit that killed only the driver would leave the hung binary holding the build tree."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def run_capture_rc(cmd: list[str], cwd: Path, timeout_s: float, env: dict | None = None) -> tuple[str, bool, int | None]:
    """(stdout + stderr, timed_out, exit code). On the limit the whole process tree is killed and what it had printed is kept; the exit code is None then."""
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=env)
    try:
        text, _ = proc.communicate(timeout=timeout_s)
        return text or "", False, proc.returncode
    except subprocess.TimeoutExpired:
        kill_tree(proc)
        try:
            text, _ = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            text = ""
        return (text or "") + "\n[native_suite] timed out\n", True, None


def run_capture(cmd: list[str], cwd: Path, timeout_s: float, env: dict | None = None) -> tuple[str, bool]:
    """(stdout + stderr, timed_out). On the limit the whole process tree is killed and what it had printed is kept."""
    text, timed_out, _ = run_capture_rc(cmd, cwd, timeout_s, env)
    return text, timed_out


POSIX_PRESET = "linux-gcc-release"


def has_powershell() -> bool:
    return any(shutil.which(exe) for exe in ("pwsh", "powershell"))


def posix_build_and_run(repo: Path, preset: str, pattern: str, timeout_s: int) -> tuple[str, bool]:
    """The same two steps without PowerShell, for a Linux checkout (the AMD and NVIDIA lanes' hosts; build.ps1 is the Windows driver): configure and build the
    preset (the Windows default name maps to the host preset, linux-gcc-release: host libraries, mock backend, the CPU tests, GPU-labelled tests excluded), then
    `ctest --preset P -R pattern`. It prints "[build] ctest" between the two, the marker the Windows driver prints, so one judge reads both. Temp is the repo's own
    (AGENTS.md rule 2) and the build takes ZETHUS_NATIVE_JOBS jobs (default 3: this host is also somebody's desktop; run the suite under `nice` to be gentler still)."""
    preset = POSIX_PRESET if preset == DEFAULT_PRESET else preset
    scratch = repo / "Temp" / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TMPDIR": str(scratch)}
    jobs = os.environ.get("ZETHUS_NATIVE_JOBS", "3")
    begun = time.monotonic()
    text = ""
    for cmd in (["cmake", "--preset", preset], ["cmake", "--build", "--preset", preset, "-j", jobs]):
        if not shutil.which(cmd[0]):
            return text + f"\n[native_suite] build failed: {cmd[0]} is not on PATH\n", False
        left = max(1.0, timeout_s - (time.monotonic() - begun))
        out, timed_out, code = run_capture_rc(cmd, repo, left, env)
        text += out
        if timed_out:
            return text, True
        if code != 0:
            return text + f"\n[native_suite] build failed: {' '.join(cmd[:2])} exited {code}\n", False
    text += "\n[build] ctest\n"
    left = max(1.0, timeout_s - (time.monotonic() - begun))
    out, timed_out = run_capture(["ctest", "--preset", preset, "-R", pattern], repo, left, env)
    return text + out, timed_out


def build_and_run(repo: Path, preset: str, targets: tuple[str, ...], timeout_s: int) -> tuple[str, bool, float, bool]:
    """build.ps1 -Preset P -Test -Filter '^(a|b|...)$': builds everything (ctest needs the exes), then runs only the named tests. Returns (output, build_ok, seconds, timed_out).

    With no PowerShell on a non-Windows host the same steps run through cmake and ctest (posix_build_and_run)."""
    pattern = "^(" + "|".join(re.escape(t) for t in targets) + ")$"
    begun = time.monotonic()
    if sys.platform != "win32" and not has_powershell():
        text, timed_out = posix_build_and_run(repo, preset, pattern, timeout_s)
        return text, "[build] ctest" in text, time.monotonic() - begun, timed_out
    cmd = shell() + [str(repo / "native" / "tools" / "build.ps1"), "-Preset", preset, "-Test", "-Filter", pattern]
    text, timed_out = run_capture(cmd, repo, timeout_s)
    # The build ended well when its driver printed that it started ctest: the driver prints "[build] ctest" only after the build step passed.
    build_ok = "[build] ctest" in text
    return text, build_ok, time.monotonic() - begun, timed_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--preset", default=DEFAULT_PRESET)
    # The count is read from DEFAULT_TARGETS rather than typed: the help said "the seven" for a day after the
    # defaults grew to nine (Argon's 18:53 nit), which is the same defect as a probe that hard-codes the size of
    # the thing it checks - the number in the sentence has to come from the thing itself.
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS),
                    help=f"comma-separated ctest names (default: the {len(DEFAULT_TARGETS)} named in the module doc)")
    ap.add_argument("--strict", action="store_true", help="a named target the tree does not have counts as a failure")
    ap.add_argument("--require", nargs="?", const=",".join(DEFAULT_REQUIRED), default="", metavar="a,b,...",
                    help="these targets must be in the tree: one that is missing fails the run even without --strict (bare --require: " + ",".join(DEFAULT_REQUIRED) + ")")
    ap.add_argument("--json", metavar="PATH", help="also write the verdict as JSON")
    ap.add_argument("--repo", default=str(ROOT), help="the tree to build and test (default: the one this script is in)")
    ap.add_argument("--from-log", metavar="PATH", help="judge a saved ctest output; builds nothing (build is taken as ok unless the text says '[native_suite] build failed')")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds the whole build-and-run may take (default 3600)")
    args = ap.parse_args(argv)
    targets = tuple(t.strip() for t in args.targets.split(",") if t.strip())
    required = tuple(t.strip() for t in args.require.split(",") if t.strip())
    targets += tuple(t for t in required if t not in targets)   # a required test is run even if --targets did not name it
    if not targets:
        print("native_suite: no targets named", file=sys.stderr)
        return MAX_EXIT

    if args.from_log:
        text = Path(args.from_log).read_text(encoding="utf-8", errors="replace")
        timed_out = "[native_suite] timed out" in text
        v = judge(text, targets, "[native_suite] build failed" not in text and (not timed_out or "[build] ctest" in text), args.strict, 0.0, timed_out, required)
    else:
        text, build_ok, seconds, timed_out = build_and_run(Path(args.repo), args.preset, targets, args.timeout)
        v = judge(text, targets, build_ok, args.strict, seconds, timed_out, required)
        if not build_ok:
            tail = [ln for ln in text.splitlines() if ln.strip()][-12:]
            print("native_suite: the build did not reach ctest; its last lines:")
            print("\n".join("  | " + ln for ln in tail))

    for line in lines_of(v):
        print(line)
    if args.json:
        Path(args.json).write_text(json.dumps({
            "preset": args.preset, "repo": args.repo, "strict": args.strict, "required": list(required), "build_ok": v.build_ok, "seconds": round(v.seconds, 1),
            "passed": v.passed, "failed": [{"name": n, "why": w} for n, w in v.failed], "missing": v.missing, "exit": v.exit_code,
        }, indent=2), encoding="utf-8")
    return v.exit_code


if __name__ == "__main__":
    sys.exit(main())
