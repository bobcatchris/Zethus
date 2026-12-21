#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden cases for the Veda block-sparse attention kernels (Z-127): ragged and full 128-slot tiles, the
selection lists, and the reference output every implementation is judged against.

The kernel this is about
    models/minimax_h3/veda/sparse_bf16.py (the reference engine's copy, digested in the summary) is a Triton
    kernel on RDNA3 that runs bf16 WMMA with fp32 accumulation, an online softmax over 32 keys at a time and a
    bf16 probability matrix. backend/app/kernels/src/veda_sparse_rdna3.hip is its HIP replacement and was measured
    bit-identical to it on a gfx1100 card. This tool produces the cases that comparison is repeated on, without a
    GPU, so the case set itself is reviewable and stable.

What the CPU reference is (and is not)
    Every value is what the kernels' own operation order would produce, with each sum taken exactly (in double,
    where a bf16 product is exact) and rounded once to float32 where the device rounds once: the score, the row
    sum, the accumulator update. P is rounded once to bf16 (round to nearest even) for the P V product, the output
    is divided with IEEE float32 division and rounded once to bf16. exp2 is the double-precision value rounded
    once to float32, which is also what the native host reference (native/backends/common/src/host_attn.cpp)
    computes.

    It is not bit-identical to the hardware on arbitrary data, and not even on integer data: the matrix cores do
    not compute a correctly rounded sum of their products (measured on this card: a bf16 dot product of integer
    operands in {-1, 0, 1}, whose exact sum is an integer, differs from that integer in half of the elements by up
    to 3e-8 relative), and exp2 is a hardware approximation. Bit identity with the Triton kernel is therefore
    established by a GPU capture (--capture, run under the hardware lease), which records the Triton kernel's own
    output for these cases; hip_veda_test requires 0 differing bf16 bits against it. The CPU reference is the
    independent check of everything else: the selection lists, the masking, the ragged tiles, the online softmax's
    operation order and the output rounding, to 1e-4 relative L2 on random data.

    The integer case is built so that every value is an exact integer or a power of two (integer scores with
    scale 1.0, integer score differences, P in a handful of powers of two, V in {-1, 0, 1}), so the only
    difference left is the matrix core's own sub-ulp dot noise: agreement with the reference is ~1e-6 relative
    instead of ~1e-4, and the case pins the near-zero output behaviour, where a sum that cancels to zero is the
    hardest thing for the rounding to agree on.

Outputs
    Temp/golden/h3_veda_cases.safetensors     q, k, v (BF16, (slots, heads, 128)), index, count, valid (I32) and
                                              the CPU reference output (BF16) for every case (not committed)
    Temp/golden/h3_veda_triton.safetensors    --capture only: the Triton kernel's own output for the same cases
    native/tests/data/h3_veda_golden.json     the committed summary: schema, kernel digest, case parameters,
                                              every tensor's shape and SHA-256, the capture's digests and its
                                              distance from the reference (under 500 KB)

Usage
    python native/tools/h3_veda_golden.py                      # CPU only, no device visible
    python native/tools/h3_veda_golden.py --capture            # + a GPU capture (needs the lease)
    python native/tools/h3_veda_golden.py --out-dir ... --summary ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
GOLDEN_DIR = REPO / "Temp" / "golden"
SUMMARY_PATH = REPO / "native" / "tests" / "data" / "h3_veda_golden.json"
CASES_FILE = "h3_veda_cases.safetensors"
TRITON_FILE = "h3_veda_triton.safetensors"

SCHEMA = "zethus.native.h3_veda_golden/1"
TILE = 128
BLOCK_N = 32
HEAD_DIM = 128
MAX_LIST = 256
LOG2E = 1.4426950408889634
DEFAULT_CONFIG = (128, 32, 8, 1, 4)  # (BLOCK_M, BLOCK_N, num_warps, num_stages, waves_per_eu) of sparse_bf16.py

# The Triton kernel this repository's HIP kernel must match; digested into the summary so a stale golden is visible.
REFERENCE_SOURCE = Path("models/minimax_h3/veda/sparse_bf16.py")


def reference_engine() -> Path:
    return Path(os.environ.get("ZETHUS_REFERENCE_ENGINE", r"G:\1ai\Zethus"))


# ------------------------------------------------------------------------------------------------ bf16 arithmetic
def bf16_bits(values: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bits, round to nearest even (the conversion Triton's .to(bf16) and the kernels emit)."""
    u = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rounding) >> np.uint32(16)).astype(np.uint16)


def bf16_values(bits: np.ndarray) -> np.ndarray:
    """bf16 bits -> float32."""
    return (np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def exp2_f32(values: np.ndarray) -> np.ndarray:
    """2^x: the double-precision value (numpy's exp2 on float64) rounded once to float32."""
    return np.exp2(np.asarray(values, dtype=np.float64)).astype(np.float32)


def rel_l2(got: np.ndarray, want: np.ndarray, keep: np.ndarray | None = None) -> tuple[float, float, int]:
    """(rel L2, largest absolute error, differing bf16 bit patterns) over the kept elements."""
    if keep is not None:
        got = got[keep]
        want = want[keep]
    a = bf16_values(got).astype(np.float64)
    b = bf16_values(want).astype(np.float64)
    diff = a - b
    norm = float(np.dot(b, b))
    rel = float(math.sqrt(float(np.dot(diff, diff)) / norm)) if norm > 0.0 else float(math.sqrt(float(np.dot(diff, diff))))
    return rel, float(np.max(np.abs(diff))) if diff.size else 0.0, int(np.count_nonzero(got != want))


# ------------------------------------------------------------------------------------------------ the case set
CASES = (
    # ragged: the last two tiles are partially filled (77 and 100 real rows), video rows keep 4 video tiles plus
    # every text/audio tile, the text/audio rows keep all of them -- the shape of a short H3 clip.
    dict(name="ragged_14h_12t_keep4", heads=14, video_tiles=10, other_tiles=2, keep=4, seed=1101,
         q_scale=1.0, k_scale=1.5, v_scale=1.0, partial=((9, 77), (11, 100)), integer=False),
    # full: no partially filled tile at all, a longer selection.
    dict(name="full_14h_12t_keep12", heads=14, video_tiles=10, other_tiles=2, keep=12, seed=1102,
         q_scale=1.0, k_scale=1.5, v_scale=1.0, partial=(), integer=False),
    # the whole head-group remainder path: 56 heads (four groups of 14), a peaked score distribution, short lists.
    dict(name="ragged_56h_8t_keep2", heads=56, video_tiles=6, other_tiles=2, keep=2, seed=1103,
         q_scale=4.0, k_scale=4.0, v_scale=1.0, partial=((5, 33), (7, 15)), integer=False),
    # integer scores, exact powers of two for P, integer V: the low-noise case (see the module docstring). It pins
    # the masking, the near-zero output regime and the row sum, and agrees with the reference to ~1e-6 relative.
    dict(name="integer_4h_4t_keep2", heads=4, video_tiles=3, other_tiles=1, keep=2, seed=1104,
         q_scale=1.0, k_scale=1.0, v_scale=1.0, partial=((2, 96),), integer=True),
)


# The production shape the kernel's time budget is quoted for (veda_sparse_rdna3.hip's header: 14 heads x 118 query
# tiles of a 832x480x124 clip, 3.75 ms on gfx1100 against 5.40 ms for the Triton kernel; the acceptance budget is
# 3.85 ms, and the reference engine's sparse_hip.py records the same measurement as 80 TFLOP/s effective). The test
# synthesises this shape itself -- it is a timing case, not a golden case -- and reads these numbers from the summary
# so the committed record and the run cannot drift apart. Speed is judged in effective TFLOP/s (a 3.75 ms call is 80)
# because the absolute time follows the card's clock on the day: the floor is the bottom of the band measured on this
# card, 60 TFLOP/s (5.0 ms), which a lost inline or a bad launch lands well below, and the absolute budget is enforced
# as well whenever the card is at 80 or above.
TIMING = dict(heads=14, video_tiles=115, other_tiles=5, keep=12, partial=((114, 77), (119, 100)),
              budget_ms=3.85, reference_ms=3.75, reference_tflops=80.0, floor_tflops=60.0,
              source="veda_sparse_rdna3.hip header (14 heads x 118 query tiles, 3.75 ms = 80 TFLOP/s effective)")


def default_scale() -> np.float32:
    return np.float32(LOG2E / math.sqrt(HEAD_DIM))


def selection(heads: int, tiles: int, video_tiles: int, keep: int, valid: np.ndarray, rng: np.random.Generator):
    """Veda's selection: ascending kept tiles, the diagonal always kept, video rows see every text/audio tile."""
    index = np.zeros((heads, tiles, tiles), dtype=np.int32)
    count = np.zeros((heads, tiles), dtype=np.int32)
    for head in range(heads):
        for row in range(tiles):
            if row < video_tiles:
                chosen = set(int(v) for v in rng.choice(video_tiles, size=min(keep, video_tiles), replace=False)) | {row}
                chosen |= set(range(video_tiles, tiles))
            else:
                chosen = set(range(tiles))
            chosen = sorted(t for t in chosen if valid[t] > 0)
            if not chosen:
                chosen = [row]
            index[head, row, : len(chosen)] = chosen
            count[head, row] = len(chosen)
    return index, count


def build_case(case: dict) -> dict:
    heads = case["heads"]
    video_tiles = case["video_tiles"]
    other_tiles = case["other_tiles"]
    tiles = video_tiles + other_tiles
    slots = tiles * TILE
    valid = np.full((tiles,), TILE, dtype=np.int32)
    for tile, rows in case["partial"]:
        valid[tile] = rows
    rng = np.random.default_rng(case["seed"])
    row_valid = (np.arange(slots) % TILE) < np.repeat(valid, TILE)

    if case["integer"]:
        # q and k live in two channels with values -1, 0, 1; v is -1, 0, 1 in every channel; the scale is 1.0, so a
        # score is an integer in [-2, 2] and every rounding downstream of it is exact (see the docstring). The score
        # dot itself is the matrix core's, whose sum is not correctly rounded; that sub-ulp noise is what is left.
        q = np.zeros((slots, heads, HEAD_DIM), dtype=np.float32)
        k = np.zeros((slots, heads, HEAD_DIM), dtype=np.float32)
        q[:, :, 0:2] = rng.integers(-1, 2, size=(slots, heads, 2)).astype(np.float32)
        k[:, :, 0:2] = rng.integers(-1, 2, size=(slots, heads, 2)).astype(np.float32)
        v = rng.integers(-1, 2, size=(slots, heads, HEAD_DIM)).astype(np.float32)
        scale = np.float32(1.0)
    else:
        q = rng.standard_normal((slots, heads, HEAD_DIM), dtype=np.float32) * np.float32(case["q_scale"])
        k = rng.standard_normal((slots, heads, HEAD_DIM), dtype=np.float32) * np.float32(case["k_scale"])
        v = rng.standard_normal((slots, heads, HEAD_DIM), dtype=np.float32) * np.float32(case["v_scale"])
        scale = default_scale()
    q[~row_valid] = 0.0
    k[~row_valid] = 0.0
    v[~row_valid] = 0.0
    index, count = selection(heads, tiles, video_tiles, case["keep"], valid, rng)
    return dict(q=bf16_bits(q), k=bf16_bits(k), v=bf16_bits(v), index=index, count=count, valid=valid, scale=scale)


def reference_attend(case_arrays: dict) -> np.ndarray:
    """The CPU reference of sparse_bf16.py's numerics (see the module docstring). Returns bf16 bits."""
    q_bits, k_bits, v_bits = case_arrays["q"], case_arrays["k"], case_arrays["v"]
    index, count, valid = case_arrays["index"], case_arrays["count"], case_arrays["valid"]
    scale = case_arrays["scale"]
    slots, heads, dim = q_bits.shape
    tiles = slots // TILE
    q = bf16_values(q_bits).astype(np.float64)
    k = bf16_values(k_bits).astype(np.float64)
    v = bf16_values(v_bits).astype(np.float64)
    out = np.zeros((slots, heads, dim), dtype=np.uint16)
    for head in range(heads):
        for query_tile in range(tiles):
            q0 = query_tile * TILE
            acc = np.zeros((TILE, dim), dtype=np.float32)
            running_max = np.full((TILE,), -1e30, dtype=np.float32)
            running_sum = np.zeros((TILE,), dtype=np.float32)
            listed = int(min(int(count[head, query_tile]), MAX_LIST))
            for entry in range(listed):
                tile = int(index[head, query_tile, entry])
                real = int(min(max(int(valid[tile]), 0), TILE))
                for sub in range(TILE // BLOCK_N):
                    rows = min(max(real - sub * BLOCK_N, 0), BLOCK_N)
                    if rows == 0:
                        continue
                    key0 = tile * TILE + sub * BLOCK_N
                    keys = k[key0:key0 + rows, head, :]                 # (rows, 128), exact bf16 values
                    # The score: the exact dot in double, rounded once to float32, then multiplied by the scale
                    # with its own rounding -- the kernels' order (scale after the product).
                    scores = (q[q0:q0 + TILE, head, :] @ keys.T).astype(np.float32) * scale
                    block_max = scores.max(axis=1)
                    m_new = np.maximum(running_max, block_max)
                    alpha = exp2_f32(running_max - m_new)
                    p = exp2_f32(scores - m_new[:, None])
                    p_bf = bf16_values(bf16_bits(p))
                    # The row sum is taken from the float32 P, before the bf16 rounding the P V product uses.
                    psum = p.astype(np.float64).sum(axis=1)
                    running_sum = (running_sum.astype(np.float64) * alpha.astype(np.float64) + psum).astype(np.float32)
                    acc = (acc.astype(np.float64) * alpha[:, None].astype(np.float64)
                           + p_bf.astype(np.float64) @ v[key0:key0 + rows, head, :]).astype(np.float32)
                    running_max = m_new
            divisor = np.where(running_sum > 0.0, running_sum, np.float32(1.0)).astype(np.float32)
            out[q0:q0 + TILE, head, :] = bf16_bits(acc / divisor[:, None])
    return out


def output_rows(case_arrays: dict) -> np.ndarray:
    """The real rows of every tile: the padding rows of a tile are never an output."""
    _, heads, dim = case_arrays["q"].shape
    slots = case_arrays["q"].shape[0]
    keep = np.zeros((slots, heads, dim), dtype=bool)
    row_valid = (np.arange(slots) % TILE) < np.repeat(case_arrays["valid"], TILE)
    keep[row_valid, :, :] = True
    return keep


# ------------------------------------------------------------------------------------------------ safetensors
def write_safetensors(path: Path, tensors: list[tuple[str, str, tuple[int, ...], bytes]]) -> None:
    """Writes the files the native reader opens. Every tensor is stored contiguously in the order given."""
    header: dict[str, object] = {}
    offset = 0
    for name, dtype, shape, data in tensors:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    header["__metadata__"] = {"format": "pt", "generator": "native/tools/h3_veda_golden.py"}
    text = json.dumps(header, separators=(",", ":")).encode("utf-8")
    text += b" " * ((8 - (len(text) % 8)) % 8)  # the format pads the header to an 8-byte boundary
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(text)))
        handle.write(text)
        for _, _, _, data in tensors:
            handle.write(data)


def tensor_record(name: str, dtype: str, shape: tuple[int, ...], data: bytes) -> dict:
    return {"name": name, "dtype": dtype, "shape": list(shape), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ------------------------------------------------------------------------------------------------ the Triton capture
def capture(cases: list[dict], arrays: list[dict], references: list[np.ndarray], out_path: Path) -> dict:
    """Runs the Triton kernel on the GPU for every case and records its output. Needs the hardware lease."""
    if os.environ.get("ZETHUS_GPU_LEASE_HELD") != "1":
        raise SystemExit("--capture runs the Triton kernel on the GPU; take the lease first "
                         "(python tools/ops/gpu_lease.py acquire ...) so ZETHUS_GPU_LEASE_HELD=1 is exported")
    engine = reference_engine()
    if not (engine / REFERENCE_SOURCE).is_file():
        raise SystemExit(f"the reference engine's {REFERENCE_SOURCE} is not under {engine} (set ZETHUS_REFERENCE_ENGINE)")
    sys.path.insert(0, str(engine))
    import torch  # noqa: PLC0415 - the CPU path must not need torch at all
    from models.minimax_h3.veda import sparse_bf16  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise SystemExit("--capture needs a visible AMD GPU (torch reports no device)")
    device = torch.device("cuda:0")
    started = time.perf_counter()
    records: list[tuple[str, str, tuple[int, ...], bytes]] = []
    against_reference: dict[str, dict] = {}
    entries: dict[str, str] = {}
    for case, data, reference in zip(cases, arrays, references):
        name = case["name"]
        q = torch.from_numpy(data["q"]).to(device).view(torch.bfloat16)
        k = torch.from_numpy(data["k"]).to(device).view(torch.bfloat16)
        v = torch.from_numpy(data["v"]).to(device).view(torch.bfloat16)
        index = torch.from_numpy(data["index"]).to(device)
        count = torch.from_numpy(data["count"]).to(device)
        valid = torch.from_numpy(data["valid"]).to(device)
        scale = float(data["scale"])
        tiles = q.shape[0] // TILE
        heads = q.shape[1]
        if case["integer"]:
            # The shipped entry point fixes its scale to LOG2E / sqrt(128); the integer case is built for scale 1.0,
            # so the kernel itself is launched with that scale (same launch geometry as attend()).
            out = torch.empty_like(q)
            grid = (tiles * (TILE // 128), heads)
            sparse_bf16._sparse_attention_kernel[grid](
                q, k, v, index, count, valid, out, q.stride(0), q.stride(1), index.stride(0), index.stride(1), tiles, scale,
                D=HEAD_DIM, TILE=TILE, BLOCK_M=DEFAULT_CONFIG[0], BLOCK_N=DEFAULT_CONFIG[1],
                num_warps=DEFAULT_CONFIG[2], num_stages=DEFAULT_CONFIG[3], waves_per_eu=DEFAULT_CONFIG[4])
            entries[name] = "sparse_bf16._sparse_attention_kernel with qk_scale = 1.0"
        else:
            out = sparse_bf16.attend(q, k, v, index, count, valid)
            entries[name] = "sparse_bf16.attend (qk_scale = LOG2E / sqrt(128))"
        torch.cuda.synchronize()
        got = out.view(torch.int16).cpu().numpy().view(np.uint16)
        keep = output_rows(data)
        rel, max_abs, differing = rel_l2(got, reference, keep)
        against_reference[name] = {"elements": int(keep.sum()), "rel_l2": rel, "max_abs": max_abs, "differing_bits": differing}
        payload = got.tobytes()
        records.append((f"{name}/out", "BF16", got.shape, payload))
        del q, k, v, index, count, valid, out, got
        torch.cuda.empty_cache()
    write_safetensors(out_path, records)
    properties = torch.cuda.get_device_properties(0)
    return {
        "present": True,
        "file": out_path.name,
        "file_sha256": sha256_of(out_path),
        "device": properties.name,
        "architecture": getattr(properties, "gcnArchName", ""),
        "torch": torch.__version__,
        "hip": torch.version.hip or "",
        "triton": getattr(__import__("triton"), "__version__", ""),
        "entries": entries,
        "tensors": [tensor_record(n, d, s, b) for n, d, s, b in records],
        "against_reference": against_reference,
        "seconds": time.perf_counter() - started,
    }


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    parser = argparse.ArgumentParser(description="Golden cases for the Veda block-sparse attention kernels.")
    parser.add_argument("--out-dir", default=str(GOLDEN_DIR), help="where the scratch tensors go (default Temp/golden)")
    parser.add_argument("--summary", default=str(SUMMARY_PATH), help="the committed summary JSON")
    parser.add_argument("--capture", action="store_true", help="also run the Triton kernel on the GPU (needs the lease)")
    parser.add_argument("--case", action="append", default=None, help="only this case (repeatable)")
    args = parser.parse_args()

    # No device may be visible to the CPU path: it is a reference and must not take part in the GPU lease.
    if not args.capture:
        os.environ["HIP_VISIBLE_DEVICES"] = "-1"
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary)

    selected = [c for c in CASES if args.case is None or c["name"] in args.case]
    if not selected:
        raise SystemExit(f"no case matches {args.case}")

    engine_source = reference_engine() / REFERENCE_SOURCE
    kernel = {
        "source": str(REFERENCE_SOURCE).replace("\\", "/"),
        "engine": str(reference_engine()),
        "sha256": sha256_of(engine_source) if engine_source.is_file() else "",
        "module": "models/minimax_h3/veda/sparse_bf16.py",
        "tile": TILE,
        "block_n": BLOCK_N,
        "head_dim": HEAD_DIM,
        "max_list": MAX_LIST,
        "config": list(DEFAULT_CONFIG),
        "scale_log2e_default": float(default_scale()),
        "scale_log2e_default_bits": int(default_scale().view(np.uint32)),
    }

    records: list[tuple[str, str, tuple[int, ...], bytes]] = []
    cases_doc: list[dict] = []
    arrays: list[dict] = []
    references: list[np.ndarray] = []
    started = time.perf_counter()
    for case in selected:
        data = build_case(case)
        reference = reference_attend(data)
        arrays.append(data)
        references.append(reference)
        name = case["name"]
        slots = data["q"].shape[0]
        tiles = slots // TILE
        keep = output_rows(data)
        files = [
            (f"{name}/q", "BF16", data["q"]),
            (f"{name}/k", "BF16", data["k"]),
            (f"{name}/v", "BF16", data["v"]),
            (f"{name}/index", "I32", data["index"]),
            (f"{name}/count", "I32", data["count"]),
            (f"{name}/valid", "I32", data["valid"]),
            (f"{name}/ref", "BF16", reference),
        ]
        tensor_docs = []
        for tensor_name, dtype, values in files:
            payload = values.tobytes()
            records.append((tensor_name, dtype, tuple(values.shape), payload))
            tensor_docs.append(tensor_record(tensor_name, dtype, tuple(values.shape), payload))
        cases_doc.append({
            "name": name,
            "heads": case["heads"],
            "tiles": tiles,
            "slots": slots,
            "video_tiles": case["video_tiles"],
            "other_tiles": case["other_tiles"],
            "keep": case["keep"],
            "seed": case["seed"],
            "partial_rows": [[int(t), int(r)] for t, r in case["partial"]],
            "integer_scores": bool(case["integer"]),
            "scale_log2e": float(data["scale"]),
            "scale_log2e_bits": int(data["scale"].view(np.uint32)),
            "listed": {"min": int(data["count"].min()), "max": int(data["count"].max()),
                       "mean": float(data["count"].mean())},
            "real_rows": int(keep.sum()),
            "tensors": tensor_docs,
        })
        print(f"[case] {name:24s} heads {case['heads']:2d} tiles {tiles:2d} keep {case['keep']:2d} "
              f"listed {int(data['count'].min())}..{int(data['count'].max())} rows {int(keep.sum())}")

    cases_path = out_dir / CASES_FILE
    write_safetensors(cases_path, records)
    print(f"[golden] {cases_path} ({cases_path.stat().st_size / 1e6:.1f} MB)")

    capture_doc: dict = {"present": False}
    if args.capture:
        triton_path = out_dir / TRITON_FILE
        capture_doc = capture(selected, arrays, references, triton_path)
        print(f"[capture] {triton_path} ({triton_path.stat().st_size / 1e6:.1f} MB) in {capture_doc['seconds']:.1f} s")
        for name, stats in capture_doc["against_reference"].items():
            print(f"[capture] {name:24s} vs reference: rel L2 {stats['rel_l2']:.3e}  max|d| {stats['max_abs']:.3e}  "
                  f"differing bits {stats['differing_bits']}/{stats['elements']}")

    summary = {
        "schema": SCHEMA,
        "generator": "native/tools/h3_veda_golden.py",
        "kernel": kernel,
        "model": {
            "name": "CPU reference of sparse_bf16.py: bf16 storage, exact (double) sums rounded once to float32, "
                    "32-key online softmax, bf16 round-to-nearest-even P and output, IEEE output division",
            "exp2": "double precision, rounded once to float32",
            "reference_impl": "native/backends/common/src/host_attn.cpp",
            "integer_case": "integer scores and powers of two for P; the matrix core's own dot noise is the "
                            "only difference left (~1e-6 relative measured against the Triton capture)",
            "random_cases": "the matrix core's accumulation order and exp2 differ; ~1e-4 relative L2 measured",
        },
        "timing": dict(TIMING, tiles=TIMING["video_tiles"] + TIMING["other_tiles"],
                       slots=(TIMING["video_tiles"] + TIMING["other_tiles"]) * TILE,
                       partial_rows=[[int(a), int(b)] for a, b in TIMING["partial"]]),
        "cases_file": CASES_FILE,
        "cases_sha256": sha256_of(cases_path),
        "cases": cases_doc,
        "capture": capture_doc,
        "seconds": time.perf_counter() - started,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[summary] {summary_path} ({summary_path.stat().st_size / 1e3:.1f} KB)")
    print(f"[done] {len(selected)} cases in {summary['seconds']:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
