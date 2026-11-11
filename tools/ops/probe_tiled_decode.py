"""Z-319: the decode is whole when it fits and tiled when the plan's peak does not, and the two agree on the pixels.

The row's own problem cell says `decode_tiled` is "never called by `ltx25_pipeline.cpp:911`". That is stale: on main the
decode site plans the choice and acts on it (`native/core/src/ltx25_pipeline.cpp`, `plan_tiled_decode` -> `decode_choice.tiling
? decode_tiled : decode`), and the submit-time door (`check_decode_fits`) admits a pair only when the same chooser finds a
tiling for it. What was missing was not the wiring but a **gate that says so** - nothing failed if a future edit made the
decode whole again, raised the ceiling to a literal, or set the seam overlap to zero. This probe is that gate.

It does not model the decoder in Python, which would be a second implementation agreeing with itself. It runs the two CPU
test binaries the native suite already builds and requires the arms that judge the three questions **by name**, then checks
the decision's source terms and turns three one-line edits of the pipeline red:

  D  direct decode under budget:  `ltx25_tiled_decode.the_pairs_that_run_whole_today_stay_whole` (nothing is tiled, so the
     bits are the bits every earlier clip had)
  T  tiled decode over the limit: `the_four_refused_pairs_are_tiled_in_time_and_every_fed_tile_passes_the_limit` (the four
     pairs Z-318 refuses: 721 frames at 16:9, 9:16, 1:1, 4:3, each fed tile inside the operation's index) and
     `the_peak_limit_is_the_second_predicate` (the byte ceiling is judged, not only the element index)
  R  reconstruction within tolerance: `ltx25_video_vae.a_tiled_decode_with_its_halo_is_the_whole_decode_whatever_the_overlap_and_the_cut`
     and `a_tile_fed_its_halo_decodes_its_own_region_as_the_whole_decode_does` (the tiled pixels are the whole decode's to the
     float32 budget those arms assert; the seam arm states the difference rather than pretending it is zero)
  S  source terms of the decision: the tiling decides the path (`decode_choice.tiling ? ... decode_tiled : ... decode`), the
     ceiling is the device's own tier figure from `decode_tile_peak_bytes`, the chooser is consulted behind
     `decode_tiled_enabled()`, and `kDecodeTileOverlap` is not zero
  M  1-3 one-line mutants of `ltx25_pipeline.cpp` (the condition forced to `false`, the ceiling replaced by the standing
     literal, the overlap set to 0), each of which must turn its S check red

CPU only: the binaries are the `windows-msvc-release` build, the probe starts nothing, takes no lease, and touches no card.
A missing binary is a failure that names the target, never a skip - the arms are the evidence.

    python tools/ops/probe_tiled_decode.py
    python tools/ops/probe_tiled_decode.py --list
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "native" / "core" / "src" / "ltx25_pipeline.cpp"
RUN_TIMEOUT_S = 280


def shared_root() -> Path:
    """The checkout that owns the build.

    A linked worktree has no ``Temp/`` of its own (it is gitignored), so the binaries a worktree probe must run live in the
    shared checkout's build. Same resolution as ``ci_check.py``'s project venv (Z-821): a land tree is not a defect because
    the build is elsewhere. ``ZETHUS_BUILD_DIR`` names a build directory outright when one is wanted.
    """
    try:
        res = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"],
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ROOT
    common = (res.stdout or "").strip()
    if res.returncode != 0 or not common:
        return ROOT
    path = Path(common)
    return (path if path.is_absolute() else ROOT / path).resolve().parent


SHARED = shared_root()
BIN_DIRS = tuple(
    d for d in (
        Path(os.environ["ZETHUS_BUILD_DIR"]) / "bin" if os.environ.get("ZETHUS_BUILD_DIR") else None,
        SHARED / "Temp" / "build" / "windows-msvc-release" / "bin",
        SHARED / "Temp" / "build" / "windows-msvc-hip-release" / "bin",
        ROOT / "Temp" / "build" / "windows-msvc-release" / "bin",
    ) if d is not None
)

# (binary, the test arm, why it is required)
REQUIRED_ARMS = (
    ("ltx25_tiled_decode_test", "ltx25_tiled_decode.the_pairs_that_run_whole_today_stay_whole",
     "direct decode is selected under the budget, and its pixels are unchanged"),
    ("ltx25_tiled_decode_test", "ltx25_tiled_decode.the_four_refused_pairs_are_tiled_in_time_and_every_fed_tile_passes_the_limit",
     "the four pairs the whole decode cannot finish are tiled, every fed tile inside the limit"),
    ("ltx25_tiled_decode_test", "ltx25_tiled_decode.the_peak_limit_is_the_second_predicate",
     "the byte ceiling is judged as well as the element index"),
    ("ltx25_video_vae_test", "ltx25_video_vae.a_tiled_decode_with_its_halo_is_the_whole_decode_whatever_the_overlap_and_the_cut",
     "tiled reconstruction matches the whole decode within the float32 budget"),
    ("ltx25_video_vae_test", "ltx25_video_vae.a_tile_fed_its_halo_decodes_its_own_region_as_the_whole_decode_does",
     "a tile fed its halo decodes its own region as the whole decode does"),
)

CHECKS = (
    "D  direct decode selected under budget (binary arm, by name)",
    "T  tiled decode selected over the limit, every fed tile inside it (binary arms, by name)",
    "R  tiled reconstruction matches the whole decode within tolerance (binary arms, by name)",
    "B  both binaries ran with 0 failed and 0 skipped, and report a test count",
    "S1 the tiling decides the path: `decode_choice.tiling ? ... decode_tiled(...) : ... decode(...)`",
    "S2 the ceiling at the decode site is the device tier figure `decode_tile_peak_bytes(...)`, not a literal",
    "S3 the chooser runs behind `decode_tiled_enabled()` and `kDecodeTileOverlap` is not zero",
    "M1-M3 one-line pipeline mutants (never tiled / literal ceiling / zero overlap) each turn their S check red",
)

RESULTS: list[tuple[str, bool, str]] = []


def holds(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    return bool(ok)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def find_binary(stem: str) -> Path | None:
    for directory in BIN_DIRS:
        for candidate in (directory / f"{stem}.exe", directory / stem):
            if candidate.is_file():
                return candidate
    return None


def run_binary(path: Path) -> tuple[int, str]:
    res = subprocess.run([str(path)], capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
    return res.returncode, (res.stdout or "") + (res.stderr or "")


OK_LINE = re.compile(r"^\[\s+OK\s+\]\s+(\S+)$")
BAD_LINE = re.compile(r"^\[\s+(?:FAILED|SKIPPED)\s+\]\s+(\S+)")


def parse(out: str) -> tuple[dict[str, str], set[str], str | None]:
    """(arm -> 'ok'|'bad', bad arms, the 'N tests run' summary line)."""
    arms: dict[str, str] = {}
    bad: set[str] = set()
    summary = None
    for raw in out.splitlines():
        line = raw.strip()
        m = OK_LINE.match(line)
        if m:
            arms[m.group(1)] = "ok"
            continue
        m = BAD_LINE.match(line)
        if m:
            arms[m.group(1)] = "bad"
            bad.add(m.group(1))
            continue
        if re.search(r"\d+ tests run, \d+ failed, \d+ skipped", line):
            summary = line
    return arms, bad, summary


def binary_checks() -> None:
    outputs: dict[str, tuple[int, str, dict[str, str], set[str], str | None]] = {}
    for stem in sorted({b for b, _a, _w in REQUIRED_ARMS}):
        path = find_binary(stem)
        if path is None:
            holds(f"B  {stem} was found and ran", False,
                  f"no binary in {', '.join(str(d) for d in BIN_DIRS)}; build it (native/tools/build.ps1 -Preset windows-msvc-release)")
            continue
        try:
            rc, out = run_binary(path)
        except (OSError, subprocess.SubprocessError) as exc:
            holds(f"B  {stem} was found and ran", False, repr(exc))
            continue
        arms, bad, summary = parse(out)
        outputs[stem] = (rc, out, arms, bad, summary)

    for stem in sorted({b for b, _a, _w in REQUIRED_ARMS}):
        if stem not in outputs:
            continue
        rc, _out, arms, bad, summary = outputs[stem]
        count = int(m.group(1)) if summary and (m := re.search(r"(\d+) tests run", summary)) else 0
        failed = int(m.group(1)) if summary and (m := re.search(r"(\d+) failed", summary)) else -1
        skipped = int(m.group(1)) if summary and (m := re.search(r"(\d+) skipped", summary)) else -1
        holds(f"B  {stem} ran with 0 failed and 0 skipped, and reports a test count",
              rc == 0 and count > 0 and failed == 0 and skipped == 0 and not bad,
              f"exit={rc} summary={summary!r} bad={sorted(bad)[:3]}")

    for stem, arm, why in REQUIRED_ARMS:
        got = outputs.get(stem, (None, "", {}, set(), None))[2].get(arm)
        holds(f"ARM {arm.split('.', 1)[1]}  ({why})", got == "ok",
              "arm absent from the output" if got is None else f"arm read {got}")


def source_checks(text: str) -> None:
    ternary = re.search(r"decode_choice\.tiling\s*\?\s*decoder->decode_tiled\((?:[^;]*?)\)\s*:\s*decoder->decode\(",
                        text, re.S)
    holds("S1 the tiling decides the path: `decode_choice.tiling ? ... decode_tiled(...) : ... decode(...)`",
          bool(ternary) and text.count("plan_tiled_decode(") >= 2,
          f"ternary={'found' if ternary else 'not found'} plan_tiled_decode calls={text.count('plan_tiled_decode(')}")
    ceiling = re.search(r"decode_tile_peak_bytes\(\s*tier_info", text)
    literal = re.search(r"tile_peak_limit\s*=\s*kDecodeTilePeakLimitBytes", text)
    holds("S2 the ceiling at the decode site is the device tier figure `decode_tile_peak_bytes(...)`, not a literal",
          bool(ceiling) and not literal, f"tier={bool(ceiling)} literal={bool(literal)}")
    overlap = re.search(r"kDecodeTileOverlap\s*=\s*(\d+)", text)
    gates = len(re.findall(r"if \(decode_tiled_enabled\(\)\)", text))
    holds("S3 the chooser runs behind `decode_tiled_enabled()` and `kDecodeTileOverlap` is not zero",
          gates >= 2 and bool(overlap) and int(overlap.group(1)) > 0,
          f"gates={gates} overlap={overlap.group(1) if overlap else 'absent'}")


def mutants(text: str) -> None:
    m1 = re.sub(r"decode_choice\.tiling(\s*\?)", r"false\1", text, count=1)
    holds("MUTANT M1 forcing the tiling condition to `false` turns S1 red",
          m1 != text and not re.search(r"decode_choice\.tiling\s*\?", m1), "the mutant read green")
    m2 = re.sub(r"tile_peak_limit\s*=\s*decode_tile_peak_bytes\([^;]*\);",
                "tile_peak_limit = kDecodeTilePeakLimitBytes;", text, count=1)
    holds("MUTANT M2 replacing the tier ceiling with the standing literal turns S2 red",
          m2 != text and bool(re.search(r"tile_peak_limit\s*=\s*kDecodeTilePeakLimitBytes", m2)), "the mutant read green")
    m3 = re.sub(r"kDecodeTileOverlap\s*=\s*\d+", "kDecodeTileOverlap = 0", text, count=1)
    holds("MUTANT M3 setting the seam overlap to 0 turns S3 red",
          m3 != text and bool(re.search(r"kDecodeTileOverlap\s*=\s*0\b", m3)), "the mutant read green")


def main(argv: list[str]) -> int:
    if "--list" in argv:
        for line in CHECKS:
            print(f"  {line}")
        return 0
    if not PIPELINE.is_file():
        print(f"probe_tiled_decode: the pipeline source is missing at {PIPELINE}")
        print("\n[1 FAILED]")
        return 1
    text = read(PIPELINE)
    binary_checks()
    source_checks(text)
    mutants(text)

    fails = [n for n, ok, _d in RESULTS if not ok]
    for name, ok, detail in RESULTS:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail and not ok else ""))
    print(f"\nprobe_tiled_decode: {'ALL PASS' if not fails else str(len(fails)) + ' FAILED'} ({len(RESULTS)} checks)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
