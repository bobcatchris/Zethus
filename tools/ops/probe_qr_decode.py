r"""Hold the QR encoder (frontend/src/lib/qr.ts) against an independent decoder (OpenCV's), BOARD Z-024.

    python tools/ops/probe_qr_decode.py

`node tools/ops/probe_qr.mjs --emit` encodes a corpus: phone links of the shapes the dev server prints, every
version from a text that just fills it and one that just spills into it, every version drawn for a short text,
all eight masks on four shapes, UTF-8 text. This script paints each code as an image (a quiet zone round it) and
asks OpenCV (two detectors) and, when it is installed, ZXing-C++ (the reader behind most phone scanners) to
read it back; the text has to come back byte for byte. It also reads the two things a person
really sees (the terminal's block lines and the page's SVG path) against a dark surround, checks that damaged
codes are still read (the error correction works) and that a wrecked one is not (the decoder is really looking).
With Nayuki's qrcodegen installed it also holds every code and the penalty score of each of its eight masks
against that reference encoder (same text, byte mode, level M): the matrices have to be the same module for module,
which fixes everything a decoder would let slip, such as pad bytes, the order of the error correction codewords,
the placement of the last columns and the choice of the mask.
CPU only; needs `node` on the PATH and the venv's OpenCV and numpy. ZXing-C++ and qrcodegen are optional:

    python -m pip install --target S:\Zethus\Temp\pip-zxing --no-deps zxing-cpp
    python -m pip install --target S:\Zethus\Temp\pip-qrcodegen --no-deps qrcodegen

(Temp is the repo's scratch place and is gitignored; without them the ZXing and the reference-encoder checks are skipped.)
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Temp" / "pip-zxing"))
sys.path.insert(0, str(ROOT / "Temp" / "pip-qrcodegen"))
try:
    import zxingcpp
except ImportError:
    zxingcpp = None
try:
    import qrcodegen
except ImportError:
    qrcodegen = None
failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    if not ok:
        failures += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f"   {detail}"))


def emit() -> list[dict]:
    done = subprocess.run(
        ["node", str(ROOT / "tools" / "ops" / "probe_qr.mjs"), "--emit"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    if done.returncode != 0:
        raise SystemExit(f"probe_qr.mjs --emit failed:\n{done.stderr}")
    return json.loads(done.stdout)


def paint(grid: np.ndarray, quiet: int = 4, scale: int = 8, surround: int = 255, surround_modules: int = 0) -> np.ndarray:
    """Dark modules are 0, light 255; a light quiet zone, then (optionally) a darker surround like a terminal's."""
    padded = np.pad(grid, quiet, constant_values=255)
    if surround_modules:
        padded = np.pad(padded, surround_modules, constant_values=surround)
    return np.kron(padded, np.ones((scale, scale), dtype=np.uint8))


def matrix(rows: list[str]) -> np.ndarray:
    return np.array([[0 if ch == "1" else 255 for ch in row] for row in rows], dtype=np.uint8)


def read_with(detector, image: np.ndarray) -> bytes:
    if hasattr(detector, "detectAndDecodeBytes"):
        data, _points, _straight = detector.detectAndDecodeBytes(image)
        return bytes(data) if data else b""
    text, _points, _straight = detector.detectAndDecode(image)
    return text.encode("utf-8")


def decode_all(image: np.ndarray) -> dict[str, bytes]:
    """What each of OpenCV's two QR detectors reads from the picture. They find the code differently (the classic
    one by its finder-pattern lines, the Aruco-based one by its corners); either one failing to find a valid code
    says something about the detector, both failing says something about the code."""
    got = {"classic": read_with(cv2.QRCodeDetector(), image), "aruco": read_with(cv2.QRCodeDetectorAruco(), image)}
    if zxingcpp is not None:
        found = zxingcpp.read_barcodes(image, formats=zxingcpp.BarcodeFormat.QRCode)
        got["zxing"] = bytes(found[0].bytes) if found else b""
    return got


def readers(image: np.ndarray, want: bytes) -> str:
    got = decode_all(image)
    return "+".join(name for name, data in got.items() if data == want)


def terminal_grid(lines: list[str], quiet_in_lines: bool = True) -> np.ndarray:
    """The block lines back into modules (dark 0, light 255): space, upper half, lower half, full block."""
    rows: list[list[int]] = []
    for line in lines:
        body = re.sub(r"\x1b\[[0-9;]*m", "", line)
        rows.append([0 if ch in "\u2580\u2588" else 255 for ch in body])
        rows.append([0 if ch in "\u2584\u2588" else 255 for ch in body])
    return np.array(rows, dtype=np.uint8)


def svg_grid(path: str, box: int) -> np.ndarray:
    grid = np.full((box, box), 255, dtype=np.uint8)
    for x, y, w, back in re.findall(r"M(\d+) (\d+)h(\d+)v1h-(\d+)z", path):
        grid[int(y), int(x):int(x) + int(w)] = 0
    return grid


if "--log" in sys.argv:
    # The code a real `npm run dev:lan` run printed, read back from its log. Make the log with colour forced on:
    #   $env:FORCE_COLOR = "1"; npm run dev:lan *> Temp\vite_lan.log        (then stop the server)
    #   python tools/ops/probe_qr_decode.py --log Temp\vite_lan.log
    log = Path(sys.argv[sys.argv.index("--log") + 1])
    text = log.read_text(encoding="utf-8")
    links = re.findall(r"->\s+(http://\S+)\s+\(", text)
    block = [line[2:] for line in text.splitlines() if line.startswith("  \x1b[30;107m")]
    check("the log lists at least one phone link", bool(links), "no '->  http://...' line")
    check("the log has the code's block lines, indented, black on bright white", bool(block), "was FORCE_COLOR=1 set?")
    if links and block:
        widths = {len(re.sub(r"\x1b\[[0-9;]*m", "", line)) for line in block}
        check("every block line has the same width", len(widths) == 1, str(widths))
        got = decode_all(paint(terminal_grid(block), quiet=0, scale=6, surround=24, surround_modules=6))
        who = "+".join(name for name, data in got.items() if data == links[0].encode("utf-8"))
        check(f"the printed code reads back as the first link, key and all [{who}]", bool(who))
        check("... and not as any of the other links", all(link.encode("utf-8") not in got.values() for link in links[1:]))
    print("ALL PASS" if failures == 0 else f"{failures} FAILED")
    sys.exit(0 if failures == 0 else 1)

cases = emit()
print(f"corpus: {len(cases)} codes, versions {sorted({c['version'] for c in cases})}, masks {sorted({c['mask'] for c in cases})}")

# -- 1. every code, read back --------------------------------------------------------------------------------------
print("== every code of the corpus, read back by OpenCV ==")
unread, classic_missed, aruco_missed = [], [], []
for case in cases:
    grid = matrix(case["rows"])
    want = case["text"].encode("utf-8")
    who = readers(paint(grid), want)
    if not who:
        unread.append((case["label"], case["version"], case["mask"]))
    if "classic" not in who:
        classic_missed.append(f"{case['label']} (mask {case['mask']})")
    if "aruco" not in who:
        aruco_missed.append(f"{case['label']} (mask {case['mask']})")
check(f"all {len(cases)} codes decode to their text, byte for byte, by at least one of OpenCV's two detectors", not unread, "; ".join(str(b) for b in unread[:6]))
print(f"      classic detector read {len(cases) - len(classic_missed)}/{len(cases)}" + (f", missed: {'; '.join(classic_missed)}" if classic_missed else ""))
print(f"      aruco detector read   {len(cases) - len(aruco_missed)}/{len(cases)}" + (f", missed: {'; '.join(aruco_missed)}" if aruco_missed else ""))
if zxingcpp is not None:
    zxing_missed = [
        f"{case['label']} (mask {case['mask']})" for case in cases
        if "zxing" not in readers(paint(matrix(case["rows"])), case["text"].encode("utf-8"))
    ]
    print(f"      zxing-cpp read        {len(cases) - len(zxing_missed)}/{len(cases)}" + (f", missed: {'; '.join(zxing_missed)}" if zxing_missed else ""))
    check("ZXing-C++ (the reader behind most phone scanners) reads every code of the corpus", not zxing_missed, "; ".join(zxing_missed[:6]))
else:
    print("      zxing-cpp not installed: its checks are skipped (see the header of this file)")
check("each detector reads the large majority on its own (a code only one of them misses is a detector quirk, not a bad code)",
      len(classic_missed) <= len(cases) // 10 and len(aruco_missed) <= len(cases) // 10)
check("the corpus covers versions 1 to 10 and all 8 masks",
      {c["version"] for c in cases} == set(range(1, 11)) and {c["mask"] for c in cases} == set(range(8)))
sizes_ok = all(len(c["rows"]) == 17 + 4 * c["version"] and all(len(r) == len(c["rows"]) for r in c["rows"]) for c in cases)
check("every matrix is square with the side its version says", sizes_ok)
by_label = {c["label"]: c for c in cases}
check("a text that just fits a version gives that version, one byte more gives the next",
      all(by_label[f"v{v} full"]["version"] == v for v in range(1, 11)) and all(by_label[f"v{v} first byte"]["version"] == v for v in range(2, 11)))

# -- 1b. against a reference encoder -------------------------------------------------------------------------------
print("== every code and mask score against Nayuki's qrcodegen ==")
if qrcodegen is None:
    print("      qrcodegen is not installed: the reference-encoder checks are skipped (see the header of this file)")
else:
    def reference(case: dict, mask: int):
        """The same text in byte mode (the only mode this encoder has), level M, never raised to a higher level."""
        options = case.get("options") or {}
        segment = qrcodegen.QrSegment.make_bytes(case["text"].encode("utf-8"))
        return qrcodegen.QrCode.encode_segments([segment], qrcodegen.QrCode.Ecc.MEDIUM, options.get("minVersion", 1), 10, mask, False)

    def reference_rows(ref) -> list[str]:
        return ["".join("1" if ref.get_module(x, y) else "0" for x in range(ref.get_size())) for y in range(ref.get_size())]

    differing = []
    for case in cases:
        ref = reference(case, (case.get("options") or {}).get("mask", -1))
        if reference_rows(ref) != case["rows"] or ref.get_mask() != case["mask"] or ref.get_version() != case["version"]:
            differing.append(f"{case['label']} (v{case['version']} mask {case['mask']} vs v{ref.get_version()} mask {ref.get_mask()})")
    check(f"all {len(cases)} codes are the reference's own, module for module, with the version and mask it chose",
          not differing, "; ".join(differing[:5]))
    if hasattr(qrcodegen.QrCode, "_get_penalty_score"):
        # a private method of the library (version 1.8.0): skipped if a newer one drops it
        off = []
        for case in cases:
            theirs = [reference({**case, "options": {**(case.get("options") or {}), "mask": m}}, m)._get_penalty_score() for m in range(8)]
            if theirs != case["penalties"]:
                off.append(f"{case['label']}: {case['penalties']} vs {theirs}")
        check(f"the penalty score of each of the 8 masks equals the reference's, in all {len(cases)} codes ({8 * len(cases)} scores)",
              not off, "; ".join(off[:2]))
    else:
        print("      this qrcodegen has no penalty score to compare: that check is skipped")

# -- 2. what a person sees ---------------------------------------------------------------------------------------
print("== the terminal and the page, as drawn ==")
shown = [c for c in cases if "terminal" in c]
for case in shown:
    want = case["text"].encode("utf-8")
    grid = terminal_grid(case["terminal"])
    # a terminal is dark round the white block: draw that, with the terminal's own 2-module margin
    who = readers(paint(grid, quiet=0, scale=6, surround=24, surround_modules=6), want)
    check(f"terminal blocks of '{case['label']}' (v{case['version']}) are read against a dark surround [{who}]", bool(who))
    box = case["svg"]["viewBox"]
    who = readers(paint(svg_grid(case["svg"]["path"], box), quiet=0, scale=5, surround=24, surround_modules=6), want)
    check(f"the page's SVG of '{case['label']}' is read against a dark surround [{who}]", bool(who))

# -- 3. error correction -----------------------------------------------------------------------------------------
print("== damage ==")
rng = np.random.default_rng(20261026)
for label in ("v4 full", "v5 full", "v8 full", "v10 full", "phone link"):
    case = by_label[label]
    grid = matrix(case["rows"])
    n = grid.shape[0]
    damaged = grid.copy()
    # 6 flips inside the data area (away from finders, timing lines and the format strips)
    flips = 0
    while flips < 6:
        x, y = (int(v) for v in rng.integers(9, n - 9, size=2))
        if x == 6 or y == 6:
            continue
        damaged[y, x] = 255 - damaged[y, x]
        flips += 1
    who = readers(paint(damaged), case["text"].encode("utf-8"))
    check(f"{label} (v{case['version']}): 6 flipped modules are corrected and the text comes back [{who}]", bool(who))
case = by_label["v5 full"]
grid = matrix(case["rows"])
wrecked = grid.copy()
n = grid.shape[0]
for y in range(9, n - 9):
    for x in range(9, n - 9):
        if rng.random() < 0.45:
            wrecked[y, x] = 255 - wrecked[y, x]
check("a wrecked code (45% of the data area flipped) is not read as its text by either detector: they really check",
      not readers(paint(wrecked), case["text"].encode("utf-8")))
v4 = by_label["v4 full"]
other = decode_all(paint(matrix(v4["rows"])))
check("two different codes read as two different texts", v4["text"].encode("utf-8") in other.values() and case["text"].encode("utf-8") not in other.values())

print("ALL PASS" if failures == 0 else f"{failures} FAILED")
sys.exit(0 if failures == 0 else 1)
