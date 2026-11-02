"""CPU-only probe: where each stage's resident Q6_K cache puts its entries (Z-299, Argon msg-125 section 5).

The cache is per stage. A joint block is three stages (the video stream's Ltx25Block, the audio stream's, and the cross attention), each a StageOps with a cache of its own, and the
joint model streams the model's 48 blocks through the one resident block, so a stage's cache takes block 0's layers, then block 1's, and so on, each block's layers in the order the
stage reloads its slots (Ltx25Block: attn1 q k v out gate, attn2 q k v out gate, ff in, ff out; the cross attention: a2v then v2a, each q k v out gate). This probe replays that
sequence for each stage through

  (a) the rule Z-267 shipped (StageOps::q6k_cache_place at 70ae176c): the newest 64 MiB slab only, a new slab when the entry does not fit, the old tail never used again; and
  (b) the packer of this change (native/core/include/zethus/core/ltx25_q6k_pack.hpp): first fit across the open arenas, and arenas sized by a plan that the joint model makes once the
      first block that went through the cache has been placed (what it took, times the blocks to come),

and prints, per stage and in all, the entry bytes, the allocations, the bytes the allocations hold and the slack. With the checkpoint's own tensor table it also checks (a) against the two
receipts that bracket 70ae176c: if the replay of (a) is right, the core's bytes after the slabs (the 14:11 run, model_freed_mb) are the slab bytes plus the same remainder of non-cache
allocations that the 10:28 run's plugin count held on top of the entry bytes, and the slack of (a) is the growth between the two runs. A cause is a receipt field that moved between the two
runs compared (msg-125 R7), so those two fields are the only ones used.

    python tools/ops/probe_q6k_cache_placement.py --self-test        # hand-worked cases and a miniature GGUF; reads no checkpoint
    python tools/ops/probe_q6k_cache_placement.py --synthetic        # the model's dimensions with every linear Q6_K; reads no file
    python tools/ops/probe_q6k_cache_placement.py [--gguf PATH]      # the checkpoint's tensor table: its header only, never a weight

--synthetic prints the same `[q6k_pack]` lines as native/tests/models/ltx25_q6k_pack_test.cpp (ltx25_q6k_pack_test), which replays the same sequences through the C++ packer: the two
implementations of one arithmetic must print the same figures. The checkpoint's table differs from that sequence where a layer is not Q6_K in the file (a gate kept in F32, say):
those layers never enter the cache, and the probe counts them per stage so the difference is seen and not guessed.

Exit status: 0 when the figures are printed (and, for --self-test, every case holds); 3 when the placement of this change leaves more than 256 MiB of slack on the table it was given; 4 when a size this probe mirrors no longer equals the C++ constant it reads (Z-312: kQ6kSlabBytes, kQ6kArenaDefaultBytes, margin_bytes; checked before any arithmetic).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import struct
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MIB = 1 << 20
K_ALIGN = 256                       # Q6kPacker::kAlign: an entry starts at a multiple of this inside its arena
K_MIN_ENTRY = 16                    # Q6kPacker::kMinEntry
K_SLAB = 64 * MIB                   # StageOps::kQ6kSlabBytes: Z-267's slab, and the floor of the packer
K_ARENA_DEFAULT = 1024 * MIB        # kQ6kArenaDefaultBytes (ZETHUS_Q6K_ARENA_MB overrides it in the stage)
K_MARGIN = 4 * MIB                  # Q6kPacker::Config::margin_bytes
Q6K_VALUES, Q6K_BYTES = 256, 210    # one Q6_K block: 256 weights in 210 bytes
GGML_Q6_K = 14
SLACK_BAR_MIB = 256.0               # Z-299's done-when (msg-125 section 5(ii)): slack on the real tables at most 256 MB
LAYERS = 48                         # the 22B model's blocks

# The two receipts that bracket Z-267's 70ae176c, leg c1 of the Z-251 cell (msg-125 section 3).
PRE_SLAB_PLUGIN_MIB = 16701.5       # outputs/receipts/20261101-102831_z251_cell_check_fail.json (also ...102633_z251_judged_c1_pass.json), the 10:28 run: one allocation per entry
POST_SLAB_FREED_MIB = 19533.4       # outputs/receipts/20261101-141130_z251_cell_check_fail.json, the 14:11 run: model_freed_mb on the core's exit line
# Measured, not modelled (outputs/receipts/20261101-153200_z267_free_cost_bench.json and the first two runs of it): the cost of giving the shapes back.
MEASURED_FREE_SHAPES = "64 MiB slabs, 305 of them: 241-252 ms; 8 arenas of about 2.4 GB: 107-121 ms; 595 buffers of 33 MB: 274-296 ms; 1956 of 7 MB: 309-348 ms"

DEFAULT_REL = Path("ltx_video") / "ltx_2_5" / "ltx25_uncensored_v1.1-Q6_K.gguf"
SEARCH_ROOTS = (os.environ.get("ZETHUS_CKPTS_DIR", ""), r"S:\Zethus\ckpts", r"G:\1ai\Wan2GP\ckpts")

# The model's dimensions (BlockDims defaults, audio_block_dims(), CrossDims): what --synthetic and the C++ test build their sequences from.
VIDEO = dict(dim=4096, heads=32, head_dim=128, ff_dim=16384, context_dim=4096)
AUDIO = dict(dim=2048, heads=32, head_dim=64, ff_dim=8192, context_dim=2048)
CROSS = dict(heads=32, head_dim=64)

# The slots in the order the stages reload them (kLinearNames in ltx25_weights.cpp; cross_linear_slot_name and cross_module_name in ltx25_joint.cpp).
STREAM_SLOTS = ("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0", "attn1.to_gate_logits",
                "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0", "attn2.to_gate_logits", "ff.net.0.proj", "ff.net.2")
CROSS_SLOTS = ("to_q", "to_k", "to_v", "to_out.0", "to_gate_logits")
CROSS_MODULES = ("audio_to_video_attn", "video_to_audio_attn")      # a2v first, then v2a
STAGES = ("video", "audio", "cross")

GGML_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 30: "BF16"}
_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


# ------------------------------------------------------------------------------------------------------------- the GGUF header
# --- Z-312: the drift pin ------------------------------------------------------------------
# This probe mirrors three numbers out of the native core. If the core moves and the probe does
# not, the probe replays old sizes against a new binary and either passes on arithmetic that no
# longer describes the build or reds a good run naming nothing. So the values are READ OUT OF THE
# C++ TEXT here and a mismatch refuses, naming the constant, the file, the source value and this
# file's. A constant that has disappeared from the source counts as drift too - that is what a
# rename looks like from this side.
_CPP_SOURCES = ("native/core/src/ltx25_stage_ops.hpp", "native/core/src/ltx25_stage_ops.cpp",
                "native/core/include/zethus/core/ltx25_q6k_pack.hpp")


def _cpp_constant(sources, name: str, read=None) -> tuple[int | None, str]:
    """The byte value of a `NAME = N ull << S` / `NAME{N << S}` constant, or (None, why).

    Split on the shift rather than regex-matched across it: the two initialiser forms put different
    punctuation between the name and the digits, and matching `N << S` in one pattern kept picking
    the name's own digits (`uint64_t`) or failing outright on the brace-init form. Reading the last
    number before `<<` and the first after it is unambiguous for both forms. `read` is the file reader (the self-test hands it edited text)."""
    import re
    read = read or (lambda rel: (ROOT / rel).read_text(encoding="utf-8", errors="replace"))
    for rel in sources:
        try:
            text = read(rel)
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if name not in line or "//" in line.split(name)[0]:
                continue
            if "<<" not in line:
                continue
            left, right = line.split("<<", 1)
            before = re.findall(r"(\d+)", left.split(name)[-1])
            after = re.findall(r"(\d+)", right)
            if before and after:
                return int(before[-1]) << int(after[0]), f"{rel}:{lineno}"
    return None, f"not found in {', '.join(sources)}"


def pin_cpp_constants(read=None) -> tuple[list[str], list[str]]:
    """(mismatches, unstamped) - a mismatch refuses; a constant with no readable source warns.

    A mismatch is drift and must refuse: the arithmetic below would describe a build that no
    longer exists. A constant whose source cannot be found is NOT the same thing - it can be a
    rename, a different file, or a form this reader does not parse - so it is printed and does not
    refuse, because a pin that reds every run for its own blind spot is a pin someone deletes.
    On this tip all three resolve, the margin's brace form included, so nothing is unstamped today.
    `read` is the file reader, for the self-test."""
    problems: list[str] = []
    unstamped: list[str] = []
    for name, mine, label in (("kQ6kSlabBytes", K_SLAB, "K_SLAB"),
                              ("kQ6kArenaDefaultBytes", K_ARENA_DEFAULT, "K_ARENA_DEFAULT"),
                              ("margin_bytes", K_MARGIN, "K_MARGIN")):
        source, where = _cpp_constant(_CPP_SOURCES, name, read)
        if source is None:
            unstamped.append(f"{label} ({mine} bytes) has no readable source: {name} {where}")
        elif int(source) != int(mine):
            problems.append(f"{label} is {int(mine)} bytes but {name} is {int(source)} at {where}")
    return problems, unstamped


def _take(f, fmt: str, size: int):
    raw = f.read(size)
    if len(raw) != size:
        raise ValueError("the GGUF header ends early")
    return struct.unpack(fmt, raw)[0]


def _string(f) -> str:
    n = _take(f, "<Q", 8)
    raw = f.read(n)
    if len(raw) != n:
        raise ValueError("the GGUF header ends early inside a string")
    return raw.decode("utf-8", "replace")


def _skip_value(f, vtype: int) -> None:
    if vtype == 8:
        _string(f)
    elif vtype == 9:
        etype = _take(f, "<I", 4)
        count = _take(f, "<Q", 8)
        if etype == 8:
            for _ in range(count):
                _string(f)
        elif etype == 9:
            for _ in range(count):
                _skip_value(f, 9)
        else:
            f.seek(count * _SCALAR[etype], 1)
    else:
        f.seek(_SCALAR[vtype], 1)


def _read_table(f, file_size: int) -> dict:
    if f.read(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = _take(f, "<I", 4)
    if version not in (2, 3):
        raise ValueError(f"GGUF version {version} is not read here")
    n_tensors = _take(f, "<Q", 8)
    n_kv = _take(f, "<Q", 8)
    alignment = 32
    for _ in range(n_kv):
        key = _string(f)
        vtype = _take(f, "<I", 4)
        if key == "general.alignment" and vtype == 4:
            alignment = _take(f, "<I", 4)
        else:
            _skip_value(f, vtype)
    tensors = []
    for _ in range(n_tensors):
        name = _string(f)
        n_dims = _take(f, "<I", 4)
        dims = [_take(f, "<Q", 8) for _ in range(n_dims)]
        gtype = _take(f, "<I", 4)
        offset = _take(f, "<Q", 8)
        tensors.append((name, dims, gtype, offset))
    return {"alignment": alignment, "tensors": tensors, "file_size": file_size, "header_bytes": f.tell()}


def read_tensor_table(source) -> dict:
    """The tensor table of a GGUF file (a path, or a binary file object): name, dims (the innermost first), type and data offset of each tensor. Never reads a weight."""
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as f:
            return _read_table(f, os.path.getsize(source))
    return _read_table(source, 0)


# ------------------------------------------------------------------------------------------------------- the stages' entry sequences
def q6k_bytes(out_features: int, in_features: int) -> int:
    """The Q6_K bytes of a layer of `out_features` rows of `in_features` weights (a whole number of 256-weight blocks per row)."""
    return out_features * (in_features // Q6K_VALUES) * Q6K_BYTES


def synthetic_sequences(layers: int = LAYERS) -> dict:
    """Every linear of the model as Q6_K, per stage and per block, in the stages' slot order: the largest sequence a checkpoint can ask for."""
    def stream(d: dict) -> list[int]:
        inner = d["heads"] * d["head_dim"]
        return [q6k_bytes(inner, d["dim"]), q6k_bytes(inner, d["dim"]), q6k_bytes(inner, d["dim"]), q6k_bytes(d["dim"], inner), q6k_bytes(d["heads"], d["dim"]),
                q6k_bytes(inner, d["dim"]), q6k_bytes(inner, d["context_dim"]), q6k_bytes(inner, d["context_dim"]), q6k_bytes(d["dim"], inner), q6k_bytes(d["heads"], d["dim"]),
                q6k_bytes(d["ff_dim"], d["dim"]), q6k_bytes(d["dim"], d["ff_dim"])]

    def cross() -> list[int]:
        inner = CROSS["heads"] * CROSS["head_dim"]
        sizes: list[int] = []
        for query, key in ((VIDEO["dim"], AUDIO["dim"]), (AUDIO["dim"], VIDEO["dim"])):        # a2v: video queries, audio keys; v2a: the reverse
            sizes += [q6k_bytes(inner, query), q6k_bytes(inner, key), q6k_bytes(inner, key), q6k_bytes(query, inner), q6k_bytes(CROSS["heads"], query)]
        return sizes

    one = {"video": stream(VIDEO), "audio": stream(AUDIO), "cross": cross()}
    return {stage: {"per_block": [list(one[stage]) for _ in range(layers)], "missing": 0, "not_q6k": {}} for stage in STAGES}


def stage_tensor_names(layers: int) -> dict:
    """The GGUF tensor names each stage reloads, per block, in slot order (the weight tensors; the vectors and tables are not cached)."""
    def stream(prefix: str) -> list[list[str]]:
        return [[f"transformer_blocks.{i}.{prefix}{slot}.weight" for slot in STREAM_SLOTS] for i in range(layers)]

    cross = [[f"transformer_blocks.{i}.{module}.{slot}.weight" for module in CROSS_MODULES for slot in CROSS_SLOTS] for i in range(layers)]
    return {"video": stream(""), "audio": stream("audio_"), "cross": cross}


def block_count(table: dict) -> int:
    seen = [int(name.split(".")[1]) for name, _, _, _ in table["tensors"] if name.startswith("transformer_blocks.") and name.split(".")[1].isdigit()]
    return 1 + max(seen) if seen else 0


def table_sequences(table: dict, layers: int) -> dict:
    """The entries of each stage from the file: a layer that is Q6_K (2-D, rows of whole 256-weight blocks) is an entry of its Q6_K bytes; any other layer is counted and left out."""
    by_name = {name: (dims, gtype) for name, dims, gtype, _ in table["tensors"]}
    out = {}
    for stage, blocks in stage_tensor_names(layers).items():
        per_block: list[list[int]] = []
        missing = 0
        other: Counter = Counter()
        for names in blocks:
            sizes: list[int] = []
            for name in names:
                found = by_name.get(name)
                if found is None:
                    missing += 1
                    continue
                dims, gtype = found
                if gtype == GGML_Q6_K and len(dims) == 2 and dims[0] % Q6K_VALUES == 0:
                    sizes.append(q6k_bytes(dims[1], dims[0]))
                else:
                    other[GGML_NAMES.get(gtype, f"type {gtype}")] += 1
            per_block.append(sizes)
        out[stage] = {"per_block": per_block, "missing": missing, "not_q6k": dict(other)}
    return out


# ------------------------------------------------------------------------------------------------------------------ the placements
def align_up(n: int) -> int:
    return (n + K_ALIGN - 1) // K_ALIGN * K_ALIGN


def newest_only(sizes: list[int], slab: int = K_SLAB) -> tuple[list[int], list[int]]:
    """q6k_cache_place as Z-267 shipped it: the newest slab only; a new slab of max(slab, entry) when the entry does not fit; the old tail is never used again."""
    caps: list[int] = []
    used: list[int] = []
    for size in sizes:
        wanted = max(size, K_MIN_ENTRY)
        if caps:
            at = align_up(used[-1])
            if at + wanted <= caps[-1]:
                used[-1] = at + wanted
                continue
        caps.append(max(slab, wanted))
        used.append(wanted)
    return caps, used


class Packer:
    """Q6kPacker (ltx25_q6k_pack.hpp), a line for each line."""

    def __init__(self, arena_bytes: int = 0, floor_bytes: int = K_SLAB, margin_bytes: int = K_MARGIN):
        self.arena_bytes, self.floor_bytes, self.margin_bytes = arena_bytes, floor_bytes, margin_bytes
        self.caps: list[int] = []
        self.used: list[int] = []
        self.reserved = 0
        self.placed = 0
        self.planned = 0

    def place_open(self, nbytes: int):
        wanted = max(nbytes, K_MIN_ENTRY)
        for i, cap in enumerate(self.caps):
            at = align_up(self.used[i])
            if at <= cap and wanted <= cap - at:
                self.used[i] = at + wanted
                self.placed += nbytes
                return i, at
        return None

    def next_arena_bytes(self, nbytes: int, room=None) -> int:
        wanted = max(nbytes, K_MIN_ENTRY)
        size = self.floor_bytes
        if self.arena_bytes != 0 and self.planned > self.placed:
            size = min(self.arena_bytes, (self.planned - self.placed) + self.margin_bytes)
        size = max(size, wanted)
        if room is not None:
            size = min(size, max(wanted, room))
        return align_up(size)

    def open_arena(self, capacity: int, nbytes: int):
        self.caps.append(capacity)
        self.used.append(max(nbytes, K_MIN_ENTRY))
        self.reserved += capacity
        self.placed += nbytes
        return len(self.caps) - 1, 0

    def retry_bytes(self, failed: int, nbytes: int) -> int:
        return max(failed // 2 // K_ALIGN * K_ALIGN, align_up(max(nbytes, K_MIN_ENTRY)))

    def project_total(self, total: int) -> None:
        if self.planned == 0 and self.caps and total > self.placed:
            self.planned = total

    def project(self, blocks: int) -> None:
        if self.planned != 0 or blocks < 2 or self.placed == 0:
            return
        self.project_total(self.placed * blocks)

    def place(self, nbytes: int, room=None):
        """StageOps::q6k_cache_place with an allocation that never fails: an open arena, else a new one of the size the packer says."""
        spot = self.place_open(nbytes)
        return spot if spot is not None else self.open_arena(self.next_arena_bytes(nbytes, room), nbytes)

    @property
    def slack(self) -> int:
        return max(0, self.reserved - self.placed)


def replay_stage(per_block: list[list[int]], arena_bytes: int, plan: bool = True, budget=None, floor: int = K_SLAB, margin: int = K_MARGIN) -> dict:
    """One stage's first forward through the packer: block after block, the plan made (as Ltx25JointModel does, with the blocks still to come, the block just placed included)
    after the first block that placed something. `budget` (entry bytes, as StageOps' cache has) refuses an entry that does not fit it, and the room it leaves bounds an arena."""
    packer = Packer(arena_bytes, floor, margin)
    spots: list[tuple[int, int, int]] = []
    for b, sizes in enumerate(per_block):
        for nbytes in sizes:
            if budget is not None and packer.placed + nbytes > budget:
                continue
            room = None if budget is None else max(0, budget - packer.reserved)
            arena, offset = packer.place(nbytes, room)
            spots.append((arena, offset, max(nbytes, K_MIN_ENTRY)))
        if plan:
            packer.project(len(per_block) - b)
    sound = all(offset % K_ALIGN == 0 and offset + footprint <= packer.caps[arena] for arena, offset, footprint in spots)
    ordered = sorted(spots)
    for (a1, o1, n1), (a2, o2, _) in zip(ordered, ordered[1:]):
        if a1 == a2 and o1 + n1 > o2:
            sound = False
    tails = [(cap - used) / MIB for cap, used in zip(packer.caps, packer.used)] or [0.0]
    return {"entries": packer.placed, "arenas": len(packer.caps), "reserved": packer.reserved, "slack": packer.slack, "planned": packer.planned,
            "plan_minus_placed": packer.planned - packer.placed if packer.planned else None, "tail_mib_max": max(tails), "sound": sound,
            "caps": list(packer.caps)}


def flat(per_block: list[list[int]]) -> list[int]:
    return [size for sizes in per_block for size in sizes]


def compare(sequences: dict, arena_bytes: int) -> dict:
    """Per stage: Z-267's replay and this change's, and the totals."""
    stages = {}
    for stage in STAGES:
        per_block = sequences[stage]["per_block"]
        sizes = flat(per_block)
        caps, _ = newest_only(sizes)
        entries = sum(sizes)
        stages[stage] = {"entries": entries, "entry_count": len(sizes), "old_slabs": len(caps), "old_reserved": sum(caps), "old_slack": sum(caps) - entries,
                         "new": replay_stage(per_block, arena_bytes), "missing": sequences[stage]["missing"], "not_q6k": sequences[stage]["not_q6k"]}
    total = {"entries": sum(s["entries"] for s in stages.values()), "old_slabs": sum(s["old_slabs"] for s in stages.values()),
             "old_reserved": sum(s["old_reserved"] for s in stages.values()), "old_slack": sum(s["old_slack"] for s in stages.values()),
             "arenas": sum(s["new"]["arenas"] for s in stages.values()), "reserved": sum(s["new"]["reserved"] for s in stages.values()),
             "slack": sum(s["new"]["slack"] for s in stages.values()), "sound": all(s["new"]["sound"] for s in stages.values())}
    return {"stages": stages, "total": total}


def print_stage_lines(result: dict) -> None:
    """The lines ltx25_q6k_pack_test prints, field for field."""
    for stage in STAGES:
        s = result["stages"][stage]
        n = s["new"]
        print(f"[q6k_pack] {stage:<5} entries {s['entries'] / MIB:9.1f} MiB | Z-267 slabs {s['old_slabs']:3d} hold {s['old_reserved'] / MIB:9.1f} MiB (slack {s['old_slack'] / MIB:7.1f}) "
              f"| arenas {n['arenas']:2d} hold {n['reserved'] / MIB:9.1f} MiB (slack {n['slack'] / MIB:6.1f})")
    t = result["total"]
    print(f"[q6k_pack] all   entries {t['entries'] / MIB:9.1f} MiB | Z-267 slabs {t['old_slabs']:3d} hold {t['old_reserved'] / MIB:9.1f} MiB (slack {t['old_slack'] / MIB:7.1f}) "
          f"| arenas {t['arenas']:2d} hold {t['reserved'] / MIB:9.1f} MiB (slack {t['slack'] / MIB:6.1f})")


# --------------------------------------------------------------------------------------------------------------------- self-test
def _mini_gguf(tensors: list[tuple[str, list[int], int]]) -> bytes:
    """A GGUF v3 header with one key (general.alignment) and the given (name, dims, type) tensors; there is no data section."""
    def text(value: str) -> bytes:
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", 1)
    out += text("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
    offset = 0
    for name, dims, gtype in tensors:
        out += text(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<I", gtype) + struct.pack("<Q", offset)
        offset += 32
    return out


def self_test() -> int:
    failures: list[str] = []

    def case(name: str, ok: bool, detail: str = "") -> None:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))
        if not ok:
            failures.append(name)

    # Z-267's rule, by hand
    big = 52 * MIB + MIB // 2                                         # 52.5 MiB: a video feed-forward layer (16384 x 4096 -> 55,050,240 bytes)
    caps, _ = newest_only([big] * 3)
    case("three 52.5 MiB entries take three slabs and strand 11.5 MiB each", len(caps) == 3 and sum(caps) - 3 * big == 3 * 11 * MIB + 3 * MIB // 2, f"{len(caps)} slabs")
    case("a layer of 4096 x 4096 is 13.125 MiB, a feed-forward layer 52.5, a gate 0.1025", (q6k_bytes(4096, 4096), q6k_bytes(16384, 4096), q6k_bytes(32, 4096)) == (13762560, 55050240, 107520))
    caps, used = newest_only([100 * MIB, 8 * MIB])
    case("an entry larger than a slab gets a slab of its own size", caps == [100 * MIB, 64 * MIB] and used[0] == 100 * MIB, f"{[c // MIB for c in caps]} MiB")

    # the packer, by hand (the C++ tests' cases)
    sizes = [40 * MIB, 40 * MIB, 20 * MIB, 20 * MIB]
    old_caps, _ = newest_only(sizes)
    p = Packer()
    for size in sizes:
        p.place(size)
    case("first fit uses the tail the newest-slab rule strands: 3 slabs against 2 arenas", len(old_caps) == 3 and len(p.caps) == 2 and p.reserved == 128 * MIB and p.placed == 120 * MIB,
         f"{len(old_caps)} against {len(p.caps)}")

    p = Packer(floor_bytes=4096)
    p.place(100)
    spots = [p.place_open(100), p.place_open(100)]
    tiny = p.place_open(1)
    case("entries start on 256-byte boundaries and take at least sixteen bytes",
         spots == [(0, 256), (0, 512)] and tiny == (0, 768) and p.used == [768 + K_MIN_ENTRY] and p.placed == 301, f"{spots}, {tiny}, used {p.used}, placed {p.placed}")

    p = Packer(floor_bytes=1024)
    p.open_arena(p.next_arena_bytes(1000), 1000)
    case("an entry that does not fit the tail is not put past the arena", p.place_open(100) is None and p.place_open(1) is None and len(p.caps) == 1)

    p = Packer(arena_bytes=1024 * MIB)
    p.project(48)
    case("nothing placed, no plan", p.planned == 0)
    p.open_arena(p.next_arena_bytes(10 * MIB), 10 * MIB)
    p.project(1)
    case("one block is no plan", p.planned == 0)
    p.project(48)
    p.project(96)
    p.project_total(1)
    case("the first plan is the one that stands: 48 blocks of 10 MiB", p.planned == 480 * MIB and p.caps == [K_SLAB], f"planned {p.planned // MIB} MiB")

    p = Packer(arena_bytes=1024 * MIB)
    p.open_arena(p.next_arena_bytes(10 * MIB), 10 * MIB)
    p.project_total(30 * MIB)
    first = p.next_arena_bytes(10 * MIB)
    p.place_open(10 * MIB)
    p.place_open(10 * MIB)
    used_up = p.next_arena_bytes(10 * MIB)
    case("a plan's last arena is what is left and the margin; a plan used up returns to the floor", first == 24 * MIB and used_up == K_SLAB, f"{first // MIB} MiB, then {used_up // MIB} MiB")

    p = Packer(arena_bytes=1024 * MIB)
    p.open_arena(p.next_arena_bytes(13 * MIB), 13 * MIB)
    p.project_total(10000 * MIB)
    case("an arena is never larger than the room the budget has left, nor smaller than its entry",
         (p.next_arena_bytes(13 * MIB), p.next_arena_bytes(13 * MIB, 300 * MIB), p.next_arena_bytes(13 * MIB, 5 * MIB), p.next_arena_bytes(13 * MIB, 0)) == (1024 * MIB, 300 * MIB, 13 * MIB, 13 * MIB))

    p = Packer()
    asked, size = [1024 * MIB], 1024 * MIB
    while p.retry_bytes(size, 13 * MIB) < size:
        size = p.retry_bytes(size, 13 * MIB)
        asked.append(size)
    case("a refused arena is asked again at half, down to the entry", [a // MIB for a in asked] == [1024, 512, 256, 128, 64, 32, 16, 13], f"{[a // MIB for a in asked]}")

    # Z-312: the drift pin reads the sizes the C++ spells, and a constant changed there reads RED here, not in a window
    def edited(suffix: str, old: str, new: str):
        def read(rel: str) -> str:
            text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
            return text.replace(old, new) if rel.endswith(suffix) else text
        return read

    problems, unstamped = pin_cpp_constants()
    case("the three mirrored sizes are the ones the C++ spells, and each can be read", problems == [] and unstamped == [], f"{problems} {unstamped}")
    problems, unstamped = pin_cpp_constants(edited("ltx25_stage_ops.hpp", "kQ6kSlabBytes = 64ull", "kQ6kSlabBytes = 32ull"))
    case("MUTANT the stage's slab is halved in the C++: that constant, and only it, reads the drift", len(problems) == 1 and "K_SLAB" in problems[0] and unstamped == [], f"{problems} {unstamped}")
    problems, unstamped = pin_cpp_constants(edited("ltx25_q6k_pack.hpp", "margin_bytes{std::uint64_t{4}", "margin_bytes{std::uint64_t{8}"))
    case("MUTANT the packer's margin is doubled in the C++: that constant, and only it, reads the drift", len(problems) == 1 and "K_MARGIN" in problems[0] and unstamped == [], f"{problems} {unstamped}")
    problems, unstamped = pin_cpp_constants(lambda rel: "")
    case("MUTANT the constants are not where the probe reads them: all three say so", len(problems) + len(unstamped) == 3, f"{problems} {unstamped}")

    block = [10 * MIB, 6 * MIB, 4 * MIB]
    planned = replay_stage([list(block) for _ in range(50)], 256 * MIB, floor=16 * MIB, margin=2 * MIB)
    flat_run = replay_stage([list(block) for _ in range(50)], 0, floor=16 * MIB, margin=2 * MIB)
    case("a plan makes the arenas few and cuts the last to the end", planned["entries"] == flat_run["entries"] == 1000 * MIB and planned["arenas"] * 4 < flat_run["arenas"]
         and planned["slack"] <= planned["arenas"] * 10 * MIB + 2 * MIB and planned["sound"] and flat_run["sound"], f"{planned['arenas']} arenas against {flat_run['arenas']}")
    tight = replay_stage([list(block) for _ in range(50)], 1024 * MIB, budget=400 * MIB)
    case("a budget holding part of the entries bounds what the arenas reserve", tight["entries"] <= 400 * MIB and tight["reserved"] <= 420 * MIB and tight["sound"],
         f"entries {tight['entries'] // MIB} MiB, reserved {tight['reserved'] // MIB} MiB")

    # the real model's sequences, by hand: the video stage is four slabs a block (the two attention groups of 52.6 MiB, then the two feed-forward layers of 52.5), 192 in all
    seq = synthetic_sequences()
    video = seq["video"]["per_block"][0]
    case("a video block is 12 entries of 210.2 MiB", len(video) == 12 and sum(video) == 220416000, f"{len(video)} entries, {sum(video)} bytes")
    result = compare(seq, K_ARENA_DEFAULT)
    v = result["stages"]["video"]
    case("Z-267's placer takes 4 slabs a block on the video stage, 192 slabs, 2,198 MiB of slack", v["old_slabs"] == 4 * LAYERS and abs(v["old_slack"] / MIB - 2198.2) < 0.1,
         f"{v['old_slabs']} slabs, slack {v['old_slack'] / MIB:.1f} MiB")
    t = result["total"]
    case("with every layer Q6_K the placer of this change holds the three stages within 256 MiB of their entries", t["slack"] <= SLACK_BAR_MIB * MIB and t["sound"], f"slack {t['slack'] / MIB:.1f} MiB")
    case("and in a few dozen allocations, where Z-267's were some three hundred", t["arenas"] <= 32 and t["old_slabs"] > 250, f"{t['arenas']} against {t['old_slabs']}")

    # the GGUF reader and the table's sequences, on a miniature file (two blocks; 256 weights a row, so a layer's bytes are 210 times its rows)
    layers_in = []
    for i in range(2):
        for index, slot in enumerate(STREAM_SLOTS):
            gtype = 0 if (i == 1 and slot == "attn1.to_gate_logits") else GGML_Q6_K          # one gate kept in F32 on block 1
            if i == 0 and slot == "ff.net.2":
                continue                                                                      # and one layer absent from block 0
            layers_in.append((f"transformer_blocks.{i}.{slot}.weight", [256, index + 1], gtype))
    layers_in.append(("transformer_blocks.1.audio_attn1.to_q.weight", [256, 7], GGML_Q6_K))
    layers_in.append(("transformer_blocks.0.attn1.q_norm.weight", [128], 0))
    table = read_tensor_table(io.BytesIO(_mini_gguf(layers_in)))
    case("the reader finds the tensors and the alignment", len(table["tensors"]) == len(layers_in) and table["alignment"] == 32 and block_count(table) == 2)
    sequences = table_sequences(table, block_count(table))
    mini_video = sequences["video"]
    want0 = [210 * (index + 1) for index in range(11)]                                        # block 0: slots 0..10, ff.net.2 absent
    want1 = [210 * (index + 1) for index in range(12) if index != 4]                          # block 1: the gate (slot 4) is F32
    case("the video stage's sequence is the Q6_K layers in slot order, with the others counted and left out",
         mini_video["per_block"] == [want0, want1] and mini_video["missing"] == 1 and mini_video["not_q6k"] == {"F32": 1}, f"{mini_video['per_block']}, missing {mini_video['missing']}, other {mini_video['not_q6k']}")
    case("the audio stage's names carry the audio_ prefix", sequences["audio"]["per_block"][1] == [210 * 7] and sequences["cross"]["per_block"] == [[], []])

    print(f"[self-test] {'all cases hold' if not failures else 'FAILED: ' + ', '.join(failures)}")
    return 0 if not failures else 1


# --------------------------------------------------------------------------------------------------------------------------- main
def find_gguf(explicit: str) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise SystemExit(f"[z299] {path} is not a file")
        return path
    for root in SEARCH_ROOTS:
        if root and (Path(root) / DEFAULT_REL).is_file():
            return Path(root) / DEFAULT_REL
    raise SystemExit(f"[z299] no {DEFAULT_REL} under any of {[r for r in SEARCH_ROOTS if r]}; pass --gguf")


def main() -> int:
    ap = argparse.ArgumentParser(description="Z-299: where each stage's resident Q6_K cache puts its entries (CPU only; the checkpoint's header at most)")
    ap.add_argument("--gguf", default="", help="the checkpoint (default: the Q6_K LTX 2.5 file under the checkpoint roots)")
    ap.add_argument("--synthetic", action="store_true", help="the model's dimensions with every linear Q6_K, no file")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arena-mb", type=int, default=K_ARENA_DEFAULT // MIB, help="the arena of a plan, in MiB (the stage's default)")
    ap.add_argument("--json", default="", help="write the result here (a run on a checkpoint writes one under outputs/receipts/ when this is not given)")
    args = ap.parse_args()
    if args.self_test:
        return self_test()

    # Z-312: the arithmetic below is only about THIS build if the mirrors still match the C++
    drift, unstamped = pin_cpp_constants()
    for line in unstamped:
        print(f"Z-312 note (not a refusal): {line}", file=sys.stderr)
    if drift:
        print("the probe's constants have drifted from the core's own (Z-312):", file=sys.stderr)
        for line in drift:
            print(f"  - {line}", file=sys.stderr)
        print("refusing: a plan computed from stale sizes would name the wrong build", file=sys.stderr)
        return 4

    arena_bytes = args.arena_mb * MIB
    doc: dict = {"schema": "zethus.z299-q6k-placement/v1", "generated": datetime.now().astimezone().isoformat(timespec="seconds"), "arena_mib": args.arena_mb}
    if args.synthetic:
        sequences = synthetic_sequences()
        doc["source"] = "synthetic: the model's dimensions, every linear Q6_K"
        print(f"[z299] {doc['source']}; arena of a plan {args.arena_mb} MiB, floor {K_SLAB // MIB} MiB, margin {K_MARGIN // MIB} MiB")
    else:
        path = find_gguf(args.gguf)
        table = read_tensor_table(path)
        table["file_size"] = os.path.getsize(path)
        layers = block_count(table)
        if layers == 0:
            raise SystemExit("[z299] the table holds no transformer_blocks.* tensor; nothing to place")
        sequences = table_sequences(table, layers)
        doc.update({"source": str(path), "file_mib": round(table["file_size"] / MIB, 1), "tensors": len(table["tensors"]), "blocks": layers})
        print(f"[z299] {path}  ({table['file_size'] / MIB:,.1f} MiB, {len(table['tensors'])} tensors, {layers} blocks, header {table['header_bytes']:,} bytes, alignment {table['alignment']})")
        print(f"[z299] arena of a plan {args.arena_mb} MiB, floor {K_SLAB // MIB} MiB, margin {K_MARGIN // MIB} MiB; the order is each stage's slot order, block after block")
        for stage in STAGES:
            s = sequences[stage]
            count = sum(len(b) for b in s["per_block"])
            print(f"[z299] {stage:<5} {count} Q6_K entries, {s['missing']} layers absent from the file, other types left out of the cache: {s['not_q6k'] or 'none'}")
        if all(sum(len(b) for b in sequences[stage]["per_block"]) == 0 for stage in STAGES):
            raise SystemExit("[z299] the file holds no Q6_K linear under those names; nothing to place")

    result = compare(sequences, arena_bytes)
    print_stage_lines(result)
    t = result["total"]
    for stage in STAGES:
        n = result["stages"][stage]["new"]
        shown = "none" if n["plan_minus_placed"] is None else f"{n['plan_minus_placed'] / MIB:+,.1f} MiB (planned less placed)"
        print(f"[z299] {stage:<5} plan {n['planned'] / MIB:,.1f} MiB, {shown}; largest tail {n['tail_mib_max']:.2f} MiB; addresses {'sound' if n['sound'] else 'NOT SOUND'}")

    doc["stages"] = {stage: {k: (v if k != "new" else {kk: vv for kk, vv in v.items() if kk != "caps"}) for k, v in result["stages"][stage].items()} for stage in STAGES}
    doc["total"] = t
    receipts_agree = None
    if not args.synthetic:
        entry_mib, slab_mib = t["entries"] / MIB, t["old_reserved"] / MIB
        resid_pre, resid_post = PRE_SLAB_PLUGIN_MIB - entry_mib, POST_SLAB_FREED_MIB - slab_mib
        growth = POST_SLAB_FREED_MIB - PRE_SLAB_PLUGIN_MIB
        receipts_agree = abs(resid_pre - resid_post) <= 32.0
        explains = abs(t["old_slack"] / MIB - growth) <= 32.0
        print(f"[z299] receipts: before the slabs the core's plugin count was {PRE_SLAB_PLUGIN_MIB:,.1f} MiB = entry bytes {entry_mib:,.1f} + {resid_pre:+,.1f}; after them it freed "
              f"{POST_SLAB_FREED_MIB:,.1f} MiB = slab bytes {slab_mib:,.1f} + {resid_post:+,.1f}")
        print(f"[z299] the two remainders (what is not the cache) agree within 32 MiB: {'YES' if receipts_agree else 'NO'} ({abs(resid_pre - resid_post):,.1f} MiB apart); "
              f"growth between the runs {growth:,.1f} MiB, the replay's slack {t['old_slack'] / MIB:,.1f} MiB: {'the slack explains it' if explains else 'the slack does not explain it'} (within 32 MiB)")
        doc["receipts"] = {"pre_slab_plugin_mib": PRE_SLAB_PLUGIN_MIB, "post_slab_freed_mib": POST_SLAB_FREED_MIB, "remainder_pre_mib": round(resid_pre, 1), "remainder_post_mib": round(resid_post, 1),
                           "remainders_agree_within_32_mib": receipts_agree, "growth_mib": round(growth, 1), "slack_explains_growth": explains}

    candidates = []
    for label, mb in (("no plan: 64 MiB arenas, first fit", 0), ("plan, 256 MiB arenas", 256), ("plan, 512 MiB arenas", 512), ("plan, 1 GiB arenas", 1024), ("plan, 2 GiB arenas", 2048)):
        c = compare(sequences, mb * MIB)["total"]
        candidates.append({"placement": label, "arenas": c["arenas"], "reserved_mib": round(c["reserved"] / MIB, 1), "slack_mib": round(c["slack"] / MIB, 1), "meets_bar": c["slack"] / MIB <= SLACK_BAR_MIB})
    print(f"[z299] {'placement (three stages together)':<40} {'allocs':>6} {'held MiB':>10} {'slack MiB':>10}  <= {SLACK_BAR_MIB:.0f}")
    print(f"[z299] {'Z-267: newest 64 MiB slab only':<40} {t['old_slabs']:>6} {t['old_reserved'] / MIB:>10,.1f} {t['old_slack'] / MIB:>10,.1f}  {'yes' if t['old_slack'] / MIB <= SLACK_BAR_MIB else 'no'}")
    for c in candidates:
        print(f"[z299] {c['placement']:<40} {c['arenas']:>6} {c['reserved_mib']:>10,.1f} {c['slack_mib']:>10,.1f}  {'yes' if c['meets_bar'] else 'no'}")
    print(f"[z299] measured free cost of shapes (not of these candidates): {MEASURED_FREE_SHAPES}")
    doc["candidates"] = candidates
    doc["measured_free_shapes"] = MEASURED_FREE_SHAPES

    bar_met = t["slack"] / MIB <= SLACK_BAR_MIB
    doc["bar_mib"] = SLACK_BAR_MIB
    doc["bar_met"] = bar_met
    print(f"[z299] slack of this change at {args.arena_mb} MiB arenas: {t['slack'] / MIB:,.1f} MiB against a bar of {SLACK_BAR_MIB:.0f}: {'MET' if bar_met else 'MISSED'}")

    out = args.json
    if not out and not args.synthetic:
        out = str(ROOT / "outputs" / "receipts" / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_z299_q6k_placement_probe.json")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(f"[z299] receipt: {out}")
    return 0 if bar_met else 3


if __name__ == "__main__":
    sys.exit(main())
