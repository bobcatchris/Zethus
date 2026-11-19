r"""Execute the mock backend plugin through its C ABI: queries, validation, and real GEMM arithmetic.

Host-only: the mock plugin is the reference backend, so no GPU context is opened. It loads the DLL the
native build produced (`Temp\build\<preset>\bin\zethus_backend_mock.dll`) and exercises the ABI end to end:
version negotiation, describe, the implementation list, gemm_check's rules, and two real products —
C = A*B row-major and y = x*W^T with trans_b — so the row-major to column-major swap is checked in
arithmetic, not only in source.

Coverage the tree does not have yet: `native/tests/backends/gemm_conformance.hpp` is not included by any
source or CMake target (Z-071). Until that suite is registered, this probe is the executable ABI check.

    python tools/ops/probe_native_plugin.py
    native\\tools\\build.ps1 -Test          # before it, or the probe skips cleanly

A tree with no `Temp\build` of its own (a landing worktree is a fresh checkout) points the probe at another one with
`ZETHUS_BUILD_ROOT=<dir holding the preset folders>`; without it such a tree skips, and a skip proves nothing.

    python tools/ops/probe_native_plugin.py --build-root <dir holding the preset folders>

does the same from the command line, for a caller that cannot set a variable (a LAND line's probe commands run without a shell). It beats
the variable, and it never skips: a build root that was named and holds no mock plugin is a FAIL, not a probe that proved nothing.
"""
import ctypes
import os
import sys
from ctypes import POINTER, byref, c_char_p, c_double, c_int32, c_int64, c_uint32, c_uint64, c_void_p
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
def _named_build_root() -> Path | None:
    """`--build-root DIR` (or `--build-root=DIR`) from the command line; None when it was not given."""
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--build-root" and i + 1 < len(args):
            return Path(args[i + 1])
        if arg.startswith("--build-root="):
            return Path(arg.split("=", 1)[1])
    return None


_NAMED_BUILD = _named_build_root()
if _NAMED_BUILD is not None:
    _BUILD = _NAMED_BUILD
else:
    _BUILD = Path(os.environ["ZETHUS_BUILD_ROOT"]) if os.environ.get("ZETHUS_BUILD_ROOT") else ROOT / "Temp" / "build"
_PREFERRED = ("windows-msvc-release", "windows-msvc-hip-release", "windows-msvc-asan")
_ALL = list(_BUILD.glob("*/bin/zethus_backend_mock.dll")) if _BUILD.is_dir() else []
_CANDIDATES = sorted(_ALL, key=lambda p: (_PREFERRED.index(p.parent.parent.name) if p.parent.parent.name in _PREFERRED else 99, str(p)))
DLL = _CANDIDATES[0] if _CANDIDATES else None
OK, INVALID, UNSUPPORTED, NOT_FOUND, VERSION = 0, 1, 2, 9, 5
F32, F16, BF16, I8, I32 = 1, 2, 3, 5, 9
MAXC = 16


class ZError(ctypes.Structure):
    _fields_ = [("struct_size", c_uint32), ("status", c_int32), ("vendor_code", c_int64),
                ("vendor_api", ctypes.c_char * 48), ("message", ctypes.c_char * 256)]


class Combo(ctypes.Structure):
    _fields_ = [("a", c_int32), ("b", c_int32), ("c", c_int32), ("compute", c_int32)]


class Desc(ctypes.Structure):
    _fields_ = [("struct_size", c_uint32), ("flags", c_uint32),
                ("m", c_int64), ("n", c_int64), ("k", c_int64), ("batch", c_int64),
                ("trans_a", c_uint32), ("trans_b", c_uint32),
                ("a_type", c_int32), ("b_type", c_int32), ("c_type", c_int32), ("compute_type", c_int32),
                ("lda", c_int64), ("ldb", c_int64), ("ldc", c_int64),
                ("stride_a", c_int64), ("stride_b", c_int64), ("stride_c", c_int64),
                ("alpha", c_double), ("beta", c_double), ("implementation", c_char_p)]


class BackendDesc(ctypes.Structure):
    _fields_ = [("struct_size", c_uint32), ("flags", c_uint32),
                ("name", ctypes.c_char * 32), ("vendor", ctypes.c_char * 32),
                ("version", ctypes.c_char * 48), ("build_libraries", ctypes.c_char * 160)]


class ImplInfo(ctypes.Structure):
    _fields_ = [("struct_size", c_uint32), ("flags", c_uint32),
                ("name", ctypes.c_char * 48), ("library", ctypes.c_char * 48),
                ("combo_count", c_uint32), ("reserved", c_uint32), ("combos", Combo * MAXC)]


class CtxOptions(ctypes.Structure):
    _fields_ = [("struct_size", c_uint32), ("flags", c_uint32), ("device_ordinal", c_int32), ("reserved", c_int32)]


class BufferRef(ctypes.Structure):
    _fields_ = [("buffer", c_uint64), ("offset_bytes", c_uint64)]


class GemmReport(ctypes.Structure):
    _fields_ = [("struct_size", c_uint32), ("implementation_index", c_uint32), ("implementation", ctypes.c_char * 48)]


ERROR_FN = POINTER(ZError)
TABLE_FIELDS = [
    ("describe", ctypes.CFUNCTYPE(c_int32, POINTER(BackendDesc), ERROR_FN)),
    ("impl_count", ctypes.CFUNCTYPE(c_int32, POINTER(c_uint32), ERROR_FN)),
    ("impl_info", ctypes.CFUNCTYPE(c_int32, c_uint32, POINTER(ImplInfo), ERROR_FN)),
    ("gemm_check", ctypes.CFUNCTYPE(c_int32, POINTER(Desc), ERROR_FN)),
    ("context_create", ctypes.CFUNCTYPE(c_int32, POINTER(CtxOptions), POINTER(c_void_p), ERROR_FN)),
    ("context_destroy", ctypes.CFUNCTYPE(c_int32, c_void_p, ERROR_FN)),
    ("context_info", ctypes.CFUNCTYPE(c_int32, c_void_p, c_void_p, ERROR_FN)),
    ("context_synchronize", ctypes.CFUNCTYPE(c_int32, c_void_p, ERROR_FN)),
    ("buffer_alloc", ctypes.CFUNCTYPE(c_int32, c_void_p, c_uint64, POINTER(c_uint64), ERROR_FN)),
    ("buffer_free", ctypes.CFUNCTYPE(c_int32, c_void_p, c_uint64, ERROR_FN)),
    ("buffer_upload", ctypes.CFUNCTYPE(c_int32, c_void_p, c_uint64, c_uint64, c_void_p, c_uint64, ERROR_FN)),
    ("buffer_download", ctypes.CFUNCTYPE(c_int32, c_void_p, c_uint64, c_uint64, c_void_p, c_uint64, ERROR_FN)),
    ("gemm_run", ctypes.CFUNCTYPE(c_int32, c_void_p, POINTER(Desc), POINTER(BufferRef), POINTER(BufferRef),
                                  POINTER(BufferRef), POINTER(GemmReport), ERROR_FN)),
]


class OpDesc11(ctypes.Structure):
    """zethus_op_desc as ABI 1.1 laid it out (72 bytes): what a 1.1 host sends, still valid for every 1.1 operation."""
    _fields_ = [("struct_size", c_uint32), ("flags", c_uint32), ("kind", c_int32), ("dtype", c_int32),
                ("aux_dtype", c_int32), ("reserved", c_int32),
                ("rows", c_int64), ("cols", c_int64), ("heads", c_int64), ("head_dim", c_int64),
                ("eps", c_double), ("scalar", c_double)]


class OpDesc(OpDesc11):
    """zethus_op_desc, ABI 1.2 (240 bytes): the 1.1 layout plus the geometry of CONV and DEPTH_TO_SPACE."""
    _fields_ = [("extent", c_int64 * 3), ("channels_in", c_int64), ("channels_out", c_int64), ("groups", c_int64),
                ("kernel", c_int64 * 3), ("stride", c_int64 * 3), ("dilation", c_int64 * 3),
                ("pad_before", c_int64 * 3), ("pad_after", c_int64 * 3)]


class OpDesc14(OpDesc):
    """zethus_op_desc, ABI 1.4: 1.2 plus the attention geometry (6 int64 fields, 288 bytes)."""
    _fields_ = [("attn_batch", c_int64), ("attn_key_rows", c_int64), ("attn_row_stride", c_int64),
                ("attn_index_head_stride", c_int64), ("attn_index_query_stride", c_int64),
                ("attn_head_group", c_int64)]


class OpDesc15(OpDesc14):
    """zethus_op_desc, ABI 1.5 (328 bytes): 1.4 plus the Veda tile-order geometry.

    Only the field names and order matter to this probe: it builds a descriptor of the right size and lets the
    backend judge the values, which is what the struct_size guard is for.
    """
    _fields_ = [("veda_head_first", c_int64), ("veda_tile_slots", c_int64), ("veda_row_stride", c_int64),
                ("veda_out_stride", c_int64), ("veda_video_tiles", c_int64)]


# What 1.1 appends after gemm_run. A 1.0 host never reads past gemm_run, so ApiTable (1.0) stays valid on a 1.1 plugin.
TABLE_FIELDS_1_1 = TABLE_FIELDS + [
    ("op_check", ctypes.CFUNCTYPE(c_int32, POINTER(OpDesc11), ERROR_FN)),
    ("op_run", ctypes.CFUNCTYPE(c_int32, c_void_p, POINTER(OpDesc11), POINTER(BufferRef), c_uint32, ERROR_FN)),
]


class ApiTable(ctypes.Structure):
    """The 1.0 view of the table."""
    _fields_ = [("struct_size", c_uint32), ("abi_major", c_uint32), ("abi_minor", c_uint32),
                ("reserved", c_uint32)] + TABLE_FIELDS


class ApiTable11(ctypes.Structure):
    """The 1.1 view: the same prefix plus op_check and op_run."""
    _fields_ = [("struct_size", c_uint32), ("abi_major", c_uint32), ("abi_minor", c_uint32),
                ("reserved", c_uint32)] + TABLE_FIELDS_1_1


# What ABI 1.10 appends after op_run: a mark on the stream, an upload ordered after a mark, and the fence that waits
# for the uploads to land. A host that only needs 1.9 never reads past op_run, so ApiTable11 stays valid on a 1.10
# plugin, and nothing after 1.10 appended to the table until 1.16 - 1.11 through 1.15 added operation kinds only.
TABLE_FIELDS_1_10 = TABLE_FIELDS_1_1 + [
    ("context_mark", ctypes.CFUNCTYPE(c_int32, c_void_p, POINTER(c_uint64), ERROR_FN)),
    ("buffer_upload_async", ctypes.CFUNCTYPE(c_int32, c_void_p, c_uint64, c_uint64, c_void_p, c_uint64, c_uint64,
                                             ERROR_FN)),
    ("context_fence_uploads", ctypes.CFUNCTYPE(c_int32, c_void_p, ERROR_FN)),
]


class ApiTable110(ctypes.Structure):
    """The 1.10 view: the 1.1 prefix plus op_check/op_run and the three upload entries."""
    _fields_ = [("struct_size", c_uint32), ("abi_major", c_uint32), ("abi_minor", c_uint32),
                ("reserved", c_uint32)] + TABLE_FIELDS_1_10


class ContextMemory(ctypes.Structure):
    """zethus_context_memory (ABI 1.16, 40 bytes): what context_memory writes - the plugin's own count of the device memory
    it holds for a context."""
    _fields_ = [("struct_size", c_uint32), ("reserved", c_uint32), ("live_bytes", c_uint64), ("peak_bytes", c_uint64),
                ("allocations", c_uint64), ("frees", c_uint64)]


CONTEXT_MEMORY_SIZE_1_16 = 40  # ZETHUS_CONTEXT_MEMORY_SIZE_1_16
BACKEND_FLAG_DEVICE, BACKEND_FLAG_MEMORY_COUNTERS = 1, 2  # describe's flag bits; the second is ABI 1.16
INTERNAL = 8  # ZETHUS_ERROR_INTERNAL
INVALID_HANDLE = 6  # ZETHUS_ERROR_INVALID_HANDLE

# What ABI 1.16 appends after context_fence_uploads: the plugin's own device-memory counters. A host that only needs 1.15 never
# reads past context_fence_uploads, so ApiTable110 stays valid on a 1.16 plugin up to that entry.
TABLE_FIELDS_1_16 = TABLE_FIELDS_1_10 + [
    ("context_memory", ctypes.CFUNCTYPE(c_int32, c_void_p, POINTER(ContextMemory), ERROR_FN)),
]


class ApiTable116(ctypes.Structure):
    """The 1.16 view: the 1.10 table plus context_memory."""
    _fields_ = [("struct_size", c_uint32), ("abi_major", c_uint32), ("abi_minor", c_uint32),
                ("reserved", c_uint32)] + TABLE_FIELDS_1_16


OP_ROW_NORM, OP_BIAS_ADD, OP_GELU_TANH, OP_SOFTMAX_ROWS, OP_HEADS_SPLIT, OP_HEADS_MERGE, OP_GATED_RESIDUAL = 1, 2, 3, 4, 5, 6, 7
OP_ADD, OP_DEPTH_TO_SPACE, OP_CONV = 8, 9, 10  # ABI 1.2
# ABI 1.4 (Z-145): the Veda sparse and Flash dense attention operations Z-127 embeds as extern "C" kernels.
OP_FLASH_ATTN, OP_VEDA_SPARSE_ATTN = 17, 18  # ABI 1.4
# ABI 1.5/1.6: the tile-order block took 1.5 (kinds 20..23) and DEQUANT_INT8 took 1.6 (24), the number 1.6 left free for
# it. TILE_SCORES (23) took the hole 1.6 left when the W8A8 work moved it to 1.7. All four are frozen in the header now.
OP_GATHER_TILES, OP_SCATTER_TILES, OP_TRIP_POOL, OP_TILE_SCORES = 20, 21, 22, 23  # ABI 1.5, TILE_SCORES 1.7
OP_DEQUANT_INT8 = 24  # ABI 1.6
OP_SCATTER_GATED = 19  # ABI 1.8 (frozen 1f60d57): the hole between the attention kinds and 1.5, FastH3's VSA return
# ABI 1.9 to 1.15, the W8A8 layer and the row passes of the H3 block: 25 and 26 are the two ends of an int8 layer,
# 27 the head's norm-and-rotation, 28 the gated activation of its feed-forward, 29 FastH3's tile selection on the
# device, 30 the storage-type conversion of a row and 31 the decode of a GGUF Q6_K weight (Z-182, ABI 1.15, 88316a44).
# 32 the decode of an NVFP4 weight (ABI 1.18); 33 and 34 the rounding of an activation to NVFP4 and the 4-bit matrix product (ABI 1.19).
# 35 the decode of a W4A8 weight to int8 rows (ABI 1.20). Nothing above 35 is assigned.
OP_ROTATE_QUANT_INT8, OP_DEQUANT_ACC = 25, 26  # ABI 1.9
OP_HEAD_ROPE = 27  # ABI 1.11
OP_SWIGLU_ACC = 28  # ABI 1.12
OP_VSA_SELECT = 29  # ABI 1.13
OP_CONVERT_ROWS = 30  # ABI 1.14
OP_DEQUANT_Q6_K = 31  # ABI 1.15
OP_DEQUANT_NVFP4 = 32  # ABI 1.18
OP_QUANT_NVFP4, OP_GEMM_NVFP4 = 33, 34  # ABI 1.19
OP_DEQUANT_W4A8 = 35  # ABI 1.20
OP_MAX_ASSIGNED = 35
ABI_MAX_BUFFERS = 8  # ZETHUS_OP_MAX_BUFFERS, unchanged by 1.4
VSA_SELECT_MAX_TILES = 1024  # ZETHUS_VSA_SELECT_MAX_TILES: the tiles one selection call may cover
VSA_SELECT_MAX_REGIONS = 8  # ZETHUS_VSA_SELECT_MAX_REGIONS: the rows of the region table
HEAD_ROPE_NORM = 1 << 0  # ZETHUS_HEAD_ROPE_NORM
CONVERT_AFFINE = 1 << 0  # ZETHUS_CONVERT_AFFINE
# The minor each frozen op set arrived in, so a future freeze is a lookup rather than a comment to re-derive. The
# values are ZETHUS_ABI_VERSION_MINOR's integer form ("1.9" is 9, "1.10" is 10), which is what the table reports and
# what keeps 1.9 and 1.10 in the right order - as floats 1.10 < 1.9, and a check written that way would pass a 1.9
# plugin through a 1.10 rule.
OP_KINDS_SINCE = {8: 2, 9: 2, 10: 2, OP_FLASH_ATTN: 4, OP_VEDA_SPARSE_ATTN: 4,
                  OP_GATHER_TILES: 5, OP_SCATTER_TILES: 5, OP_TRIP_POOL: 5,
                  OP_DEQUANT_INT8: 6, OP_TILE_SCORES: 7, OP_SCATTER_GATED: 8,
                  OP_ROTATE_QUANT_INT8: 9, OP_DEQUANT_ACC: 9, OP_HEAD_ROPE: 11,
                  OP_SWIGLU_ACC: 12, OP_VSA_SELECT: 13, OP_CONVERT_ROWS: 14, OP_DEQUANT_Q6_K: 15, OP_DEQUANT_NVFP4: 18,
                  OP_QUANT_NVFP4: 19, OP_GEMM_NVFP4: 19, OP_DEQUANT_W4A8: 20}
NORM_RMS, NORM_WEIGHT, NORM_SILU = 1, 2, 1 << 5
CONV_BIAS, CONV_REPLICATE_AXIS0 = 1, 1 << 1
D2S_DROP_FIRST, D2S_WIDTH_FIRST = 1, 1 << 1
OP_DESC_SIZE_1_1 = 72
F64 = 4


PASS = FAIL = 0


def check(ok, label, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"PASS  {label}")
    else:
        FAIL += 1
        print(f"FAIL  {label}" + (f"  [{detail}]" if detail else ""))


def new_err():
    e = ZError()
    e.struct_size = ctypes.sizeof(ZError)
    return e


def err_text(e):
    return e.message.decode("utf-8", "replace")


def desc(m, n, k, at=F32, bt=F32, ct=F32, cm=F32, trans_a=0, trans_b=0, lda=None, ldb=None, ldc=None, name=None):
    d = Desc()
    d.struct_size = ctypes.sizeof(Desc)
    d.m, d.n, d.k, d.batch = m, n, k, 1
    d.trans_a, d.trans_b = trans_a, trans_b
    d.a_type, d.b_type, d.c_type, d.compute_type = at, bt, ct, cm
    d.lda = lda if lda is not None else (m if trans_a else k)
    d.ldb = ldb if ldb is not None else (k if trans_b else n)
    d.ldc = ldc if ldc is not None else n
    d.alpha, d.beta = 1.0, 0.0
    d.implementation = name.encode() if name else None
    return d


def main():
    if DLL is None and _NAMED_BUILD is not None:
        # asked for by name, so not skipped: a probe that was pointed at a build and found nothing there proved nothing and says FAIL
        print(f"[FAIL] --build-root {_BUILD} holds no */bin/zethus_backend_mock.dll")
        return 1
    if DLL is None:
        print(f"[SKIP] no zethus_backend_mock.dll under {_BUILD}/*/bin; run native/tools/build.ps1 -Test first "
              "(or point ZETHUS_BUILD_ROOT at a build tree, or pass --build-root)")
        return 0
    print(f"[dll] {DLL}")
    lib = ctypes.WinDLL(str(DLL))
    get_api = lib.zethus_backend_get_api
    get_api.argtypes = [c_uint32, c_uint32, POINTER(c_void_p), ERROR_FN]
    get_api.restype = c_int32

    table_ptr = c_void_p()
    err = new_err()
    rc = get_api(1, 0, byref(table_ptr), byref(err))
    check(rc == OK and table_ptr.value, "zethus_backend_get_api(1.0) returns a table", f"rc={rc} {err_text(err)}")
    # Every GEMM check below reads the table through the 1.0 layout: the minor bumps only appended entries (1.1) or descriptor fields (1.2).
    api = ctypes.cast(table_ptr, POINTER(ApiTable)).contents
    api11 = ctypes.cast(table_ptr, POINTER(ApiTable11)).contents
    api110 = ctypes.cast(table_ptr, POINTER(ApiTable110)).contents
    api116 = ctypes.cast(table_ptr, POINTER(ApiTable116)).contents
    # The plugin's own minor is whatever the header froze; the probe accepts any minor at or above the 1.3 it
    # was written against and reports which one it found. A later minor only appends to the table (1.1) or the
    # descriptor (1.2), so the 1.0/1.1/1.2 arithmetic below reads valid fields either way.
    check(api.abi_major == 1 and api.abi_minor >= 3,
          "the table declares ABI 1.x with minor >= 3 (a 1.0 request is served by it)",
          f"{api.abi_major}.{api.abi_minor}")
    print(f"[abi] the plugin serves ABI {api.abi_major}.{api.abi_minor} (probe floor 1.3)")
    for minor, label in ((4, "the attention ops (FLASH_ATTN, VEDA_SPARSE_ATTN)"),
                         (5, "the Veda geometry ops (GATHER_TILES, SCATTER_TILES, TRIP_POOL)"),
                         (6, "DEQUANT_INT8, the int8 product scaled back to float"),
                         (7, "TILE_SCORES, the pooled q/k product of the Veda predictor"),
                         (8, "SCATTER_GATED, FastH3 Omni's gated VSA return (kind 19)"),
                         (9, "ROTATE_QUANT_INT8 and DEQUANT_ACC, the two ends of an int8 layer (kinds 25, 26)"),
                         (10, "the overlapping uploads (context_mark, buffer_upload_async, context_fence_uploads)"),
                         (11, "HEAD_ROPE, the H3 head's norm and rotation (kind 27)"),
                         (12, "SWIGLU_ACC, the gated int8 feed-forward's activation (kind 28)"),
                         (13, "VSA_SELECT, FastH3's tile selection on the device (kind 29)"),
                         (14, "CONVERT_ROWS, a row from one storage type to another (kind 30)"),
                         (15, "DEQUANT_Q6_K, the decode of a GGUF Q6_K weight on the device (kind 31)"),
                         (16, "context_memory, the plugin's own device-memory counters (flag MEMORY_COUNTERS, Z-242)"),
                         (18, "DEQUANT_NVFP4, the decode of an NVFP4 weight on the device (kind 32)"),
                         (19, "QUANT_NVFP4 and GEMM_NVFP4, an NVFP4 activation and the 4-bit matrix product (kinds 33, 34)"),
                         (20, "DEQUANT_W4A8, the decode of a W4A8 weight to int8 rows on the device (kind 35)")):
        if api.abi_minor >= minor:
            print(f"[abi]   ABI 1.{minor} frozen and served: {label}")
    # 1.2 through 1.9 appended no table entry, 1.10 appended the three upload ones, 1.11 through 1.15 appended none,
    # and 1.16 appended context_memory: the table of a plugin at the header's minor is exactly the layout of its
    # newest appending minor, so a plugin that grew it again (or a probe layout that dropped an entry) fails here
    # instead of reading a shifted function pointer.
    table_layout = 16 if api.abi_minor >= 16 else 10 if api.abi_minor >= 10 else 1
    expected_size = ctypes.sizeof({16: ApiTable116, 10: ApiTable110, 1: ApiTable11}[table_layout])
    check(api.struct_size == expected_size,
          f"the table's struct_size is the 1.{table_layout} layout's "
          f"({'1.16 added context_memory after context_fence_uploads' if table_layout == 16 else '1.10 added three upload entries after op_run' if table_layout == 10 else '1.1 added op_check and op_run'})",
          f"{api.struct_size} vs {expected_size}")
    if api.abi_minor >= 10:
        check(bool(api110.context_mark) and bool(api110.buffer_upload_async) and bool(api110.context_fence_uploads),
              "the ABI 1.10 upload entries are present (mark, upload_async, fence_uploads)")
    if api.abi_minor >= 16:
        check(bool(api116.context_memory), "the ABI 1.16 context_memory entry is present")
        check(ctypes.sizeof(ContextMemory) == CONTEXT_MEMORY_SIZE_1_16,
              "the probe's zethus_context_memory layout is the header's 40 bytes", f"{ctypes.sizeof(ContextMemory)}")
    check(bool(api11.op_check) and bool(api11.op_run), "op_check and op_run are present")
    check(ctypes.sizeof(OpDesc11) == OP_DESC_SIZE_1_1 and ctypes.sizeof(OpDesc) == 240,
          "the probe's descriptor layouts are the header's (72 bytes for 1.1, 240 for 1.2)",
          f"{ctypes.sizeof(OpDesc11)} / {ctypes.sizeof(OpDesc)}")
    check(ctypes.sizeof(OpDesc14) == 288 and ctypes.sizeof(OpDesc15) == 328,
          "the 1.4 and 1.5 descriptors are the header's sizes (288 and 328 bytes)",
          f"{ctypes.sizeof(OpDesc14)} / {ctypes.sizeof(OpDesc15)}")

    err = new_err()
    bad = c_void_p()
    rc = get_api(2, 0, byref(bad), byref(err))
    check(rc == VERSION, "a different ABI major is refused with VERSION", f"rc={rc}")
    # Every minor at or below the build's own must be served off the same table; a minor above it must be
    # refused with VERSION rather than answered with a table the build cannot honour. Written as a loop so a
    # later freeze (1.5, 1.6, ...) needs no edit here.
    for minor in range(1, api.abi_minor + 1):
        err = new_err()
        bad = c_void_p()
        rc = get_api(1, minor, byref(bad), byref(err))
        check(rc == OK and bad.value == table_ptr.value,
              f"a 1.{minor} request is served with the same table", f"rc={rc} {err_text(err)}")
    err = new_err()
    bad = c_void_p()
    rc = get_api(1, api.abi_minor + 1, byref(bad), byref(err))
    check(rc == VERSION and not bad.value,
          f"a request one minor above the build's own (1.{api.abi_minor + 1}) is refused with VERSION", f"rc={rc}")

    d = BackendDesc()
    d.struct_size = ctypes.sizeof(BackendDesc)
    err = new_err()
    rc = api.describe(byref(d), byref(err))
    name, vendor = d.name.decode(), d.vendor.decode()
    check(rc == OK and name == "mock" and vendor == "reference",
          "describe names the mock/reference backend", f"rc={rc} name={name!r} vendor={vendor!r}")

    count = c_uint32()
    err = new_err()
    rc = api.impl_count(byref(count), byref(err))
    check(rc == OK and count.value >= 2, "the implementation list is populated", f"rc={rc} count={count.value}")

    info = ImplInfo()
    info.struct_size = ctypes.sizeof(ImplInfo)
    err = new_err()
    rc = api.impl_info(0, byref(info), byref(err))
    impl_name = info.name.decode()
    check(rc == OK and impl_name == "reference_gemm" and info.combo_count >= 6,
          "implementation 0 is reference_gemm with its combos", f"rc={rc} name={impl_name!r} combos={info.combo_count}")

    cases = [
        ("row-major F32 m=2 n=3 k=2 is supported", desc(2, 3, 2), OK),
        ("F16 x F16 -> F32 (compute F32) is supported", desc(2, 3, 2, F16, F16, F32, F32), OK),
        ("I8 x I8 -> I32 is supported", desc(2, 3, 2, I8, I8, I32, I32), OK),
        ("a mixed F32 x BF16 combination is refused", desc(2, 3, 2, F32, BF16, F32, F32), UNSUPPORTED),
        ("a zero-sized product is refused", desc(0, 3, 2), INVALID),
        ("lda below k is refused", desc(2, 3, 2, lda=1), INVALID),
        ("a named implementation that lacks the combo is unsupported, not swapped",
         desc(2, 3, 2, BF16, BF16, F32, F32, name="reference_gemm_f32"), UNSUPPORTED),
        ("a named implementation that does not exist is NOT_FOUND", desc(2, 3, 2, name="no_such_impl"), NOT_FOUND),
    ]
    for label, descriptor, expected in cases:
        err = new_err()
        rc = api.gemm_check(byref(descriptor), byref(err))
        check(rc == expected, label, f"rc={rc} expected={expected} {err_text(err)}")

    # -- real arithmetic through the ABI: context, buffers, gemm_run --------------------------------
    opts = CtxOptions(); opts.struct_size = ctypes.sizeof(CtxOptions); opts.device_ordinal = 0
    ctx = c_void_p()
    err = new_err()
    rc = api.context_create(byref(opts), byref(ctx), byref(err))
    check(rc == OK and ctx.value, "context_create(ordinal 0)", f"rc={rc} {err_text(err)}")
    if rc != OK:
        return finish()

    def alloc(nbytes):
        h = c_uint64(); e = new_err()
        r = api.buffer_alloc(ctx, nbytes, byref(h), byref(e))
        check(r == OK and h.value, f"buffer_alloc({nbytes})", f"rc={r} {err_text(e)}")
        return h.value

    def upload(handle, data_bytes):
        buf = ctypes.create_string_buffer(data_bytes, len(data_bytes))
        e = new_err()
        return api.buffer_upload(ctx, handle, 0, ctypes.cast(buf, c_void_p), len(data_bytes), byref(e))

    def download(handle, nbytes):
        out = ctypes.create_string_buffer(nbytes)
        e = new_err()
        r = api.buffer_download(ctx, handle, 0, ctypes.cast(out, c_void_p), nbytes, byref(e))
        return r, out.raw

    def run_gemm(descriptor, a_bytes, b_bytes, c_bytes):
        a, b, c = alloc(len(a_bytes)), alloc(len(b_bytes)), alloc(len(c_bytes))
        check(upload(a, a_bytes) == OK and upload(b, b_bytes) == OK and upload(c, c_bytes) == OK,
              "buffer_upload A, B and C")
        refs = (BufferRef(a, 0), BufferRef(b, 0), BufferRef(c, 0), GemmReport())
        refs[3].struct_size = ctypes.sizeof(GemmReport)
        e = new_err()
        r = api.gemm_run(ctx, byref(descriptor), byref(refs[0]), byref(refs[1]), byref(refs[2]), byref(refs[3]), byref(e))
        check(r == OK, "gemm_run accepted the problem", f"rc={r} {err_text(e)}")
        check(api.context_synchronize(ctx, byref(new_err())) == OK, "context_synchronize")
        rc2, raw = download(c, len(c_bytes))
        check(rc2 == OK, "buffer_download C")
        return raw, refs[3].implementation.decode()

    import struct
    a = struct.pack("4f", 1.0, 2.0, 3.0, 4.0)          # 2x2 row-major
    b = struct.pack("6f", 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)  # 2x3 row-major
    zero = b"\x00" * 24
    raw, impl = run_gemm(desc(2, 3, 2), a, b, zero)
    got = struct.unpack("6f", raw)
    want = (21.0, 24.0, 27.0, 47.0, 54.0, 61.0)
    check(all(abs(x - y) < 1e-5 for x, y in zip(got, want)), "row-major C = A*B through the plugin", f"got={got} want={want} impl={impl}")

    # trans_b: y = x * W^T with W stored [out=3, in=2] row-major (the linear-layer layout in the header)
    w = struct.pack("6f", 1.0, 0.0, 0.0, 1.0, 1.0, 1.0)   # 3x2
    y_zero = b"\x00" * 24
    raw, _ = run_gemm(desc(2, 3, 2, trans_b=1), a, w, y_zero)
    got = struct.unpack("6f", raw)
    want = (1.0, 2.0, 3.0, 3.0, 4.0, 7.0)
    check(all(abs(x - y) < 1e-5 for x, y in zip(got, want)), "trans_b row-major y = x*W^T through the plugin", f"got={got} want={want}")

    # -- the 1.1 operations through the same context, against float64 arithmetic written here ---------------------
    def op_desc(kind, rows=0, cols=0, heads=0, head_dim=0, flags=0, dtype=F32, aux=0, eps=0.0, scalar=0.0,
                full=False, full15=False):
        """A descriptor of the 1.1 size (72 bytes, what every 1.1 host sends) unless `full` (1.2) or `full15` (1.5)."""
        d = OpDesc15() if full15 else (OpDesc() if full else OpDesc11())
        d.struct_size = ctypes.sizeof(d)
        d.kind, d.flags, d.dtype, d.aux_dtype = kind, flags, dtype, aux
        d.rows, d.cols, d.heads, d.head_dim, d.eps, d.scalar = rows, cols, heads, head_dim, eps, scalar
        return d

    def geometry_desc(kind, extent, cin, cout, flags=0, groups=0, kernel=(0, 0, 0), stride=(0, 0, 0), dilation=(0, 0, 0),
                      pad_before=(0, 0, 0), pad_after=(0, 0, 0), dtype=F32, aux=0):
        """A 1.2 descriptor of CONV or DEPTH_TO_SPACE: the geometry fields, rows/cols/heads/head_dim zero."""
        d = op_desc(kind, flags=flags, dtype=dtype, aux=aux, full=True)
        for field, value in (("extent", extent), ("kernel", kernel), ("stride", stride), ("dilation", dilation),
                             ("pad_before", pad_before), ("pad_after", pad_after)):
            getattr(d, field)[:] = list(value)
        d.channels_in, d.channels_out, d.groups = cin, cout, groups
        return d

    def op_check(d):
        e = new_err()
        return api11.op_check(byref(d), byref(e)), err_text(e)

    rc_ok, _ = op_check(op_desc(OP_GELU_TANH, rows=2, cols=3))
    check(rc_ok == OK, "op_check accepts GELU_TANH on F32")
    rc_bad, msg = op_check(op_desc(OP_GELU_TANH, rows=0, cols=3))
    check(rc_bad == INVALID and "rows" in msg, "op_check names the field it rejects", f"rc={rc_bad} {msg}")
    rc_f64, _ = op_check(op_desc(OP_GELU_TANH, rows=2, cols=3, dtype=F64))
    check(rc_f64 == UNSUPPORTED, "F64 activations are UNSUPPORTED, not substituted", f"rc={rc_f64}")
    rc_kind, _ = op_check(op_desc(99, rows=2, cols=3))
    check(rc_kind == UNSUPPORTED, "an operation kind from a later revision is UNSUPPORTED", f"rc={rc_kind}")

    def run_op(d, operands, out_index):
        """Uploads the float32 operands (the buffers in the order the ABI lists them), runs the operation and
        returns the floats now in operand `out_index`."""
        handles = []
        for values in operands:
            raw = struct.pack(f"{len(values)}f", *values)
            handle = alloc(len(raw))
            check(upload(handle, raw) == OK, "buffer_upload of an operation operand")
            handles.append(handle)
        refs = (BufferRef * len(handles))(*[BufferRef(h, 0) for h in handles])
        e = new_err()
        r = api11.op_run(ctx, byref(d), refs, len(handles), byref(e))
        check(r == OK, f"op_run (kind {d.kind}) accepted the operation", f"rc={r} {err_text(e)}")
        check(api.context_synchronize(ctx, byref(new_err())) == OK, "context_synchronize after an operation")
        count = len(operands[out_index])
        rc3, raw = download(handles[out_index], 4 * count)
        check(rc3 == OK, "buffer_download of an operation result")
        return struct.unpack(f"{count}f", raw)

    def close(got, want, label, rtol=1e-5, atol=1e-6):
        worst = max((abs(g - w) / (atol + rtol * abs(w)) for g, w in zip(got, want)), default=0.0)
        check(len(got) == len(want) and worst <= 1.0, label, f"worst error is {worst:.2f} tolerances")

    import math
    rows, cols = 2, 3
    x = [-2.0, -0.5, 0.0, 0.7, 1.5, 3.0]
    zeros = [0.0] * 6
    vec = [0.5, -1.0, 2.0]

    def gelu(v):
        return 0.5 * v * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (v + 0.044715 * v ** 3)))

    got = run_op(op_desc(OP_GELU_TANH, rows, cols), [x, zeros], 1)
    close(got, [gelu(v) for v in x], "GELU_TANH through the plugin")

    got = run_op(op_desc(OP_BIAS_ADD, rows, cols, aux=F32), [x, zeros, vec], 1)
    close(got, [x[r * cols + c] + vec[c] for r in range(rows) for c in range(cols)], "BIAS_ADD through the plugin")

    want = []
    for r in range(rows):
        row = x[r * cols:(r + 1) * cols]
        peak = max(row)
        e = [math.exp(v - peak) for v in row]
        want += [v / sum(e) for v in e]
    close(run_op(op_desc(OP_SOFTMAX_ROWS, rows, cols), [x, zeros], 1), want, "SOFTMAX_ROWS through the plugin")

    eps = 1e-6
    want = []
    for r in range(rows):
        row = x[r * cols:(r + 1) * cols]
        scale = 1.0 / math.sqrt(sum(v * v for v in row) / cols + eps)
        want += [row[c] * scale * vec[c] for c in range(cols)]
    got = run_op(op_desc(OP_ROW_NORM, rows, cols, flags=NORM_RMS | NORM_WEIGHT, aux=F32, eps=eps), [x, zeros, vec], 1)
    close(got, want, "ROW_NORM (RMS, WEIGHT) through the plugin")

    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    got = run_op(op_desc(OP_GATED_RESIDUAL, rows, cols, aux=F32), [x, a, vec, zeros], 3)
    close(got, [x[r * cols + c] + a[r * cols + c] * vec[c] for r in range(rows) for c in range(cols)],
          "GATED_RESIDUAL through the plugin")

    # -- the 1.2 operations: ADD, the SILU flag of ROW_NORM, DEPTH_TO_SPACE and CONV, against references written here -----
    def f32(values):
        """The values as the plugin sees them: rounded to float32."""
        return [struct.unpack("f", struct.pack("f", v))[0] for v in values]

    got = run_op(op_desc(OP_ADD, rows, cols), [x, a, zeros], 2)
    close(got, [u + v for u, v in zip(x, a)], "ADD through the plugin (a 72-byte descriptor: ADD needs no geometry)")
    got = run_op(op_desc(OP_ADD, rows, cols, full=True), [x, a, zeros], 2)
    close(got, [u + v for u, v in zip(x, a)], "ADD through the plugin (a 240-byte descriptor)")

    want = []
    for r in range(rows):
        row = x[r * cols:(r + 1) * cols]
        scale = 1.0 / math.sqrt(sum(v * v for v in row) / cols + eps)
        want += [(v * scale) / (1.0 + math.exp(-(v * scale))) for v in row]
    got = run_op(op_desc(OP_ROW_NORM, rows, cols, flags=NORM_RMS | NORM_SILU, eps=eps), [x, zeros], 1)  # no vectors: aux_dtype 0
    close(got, want, "ROW_NORM (RMS, SILU, no vectors) through the plugin")

    def depth_to_space_reference(xv, extent, channels, block, drop, width_first):
        e0, e1, e2 = extent
        s0, s1, s2 = block
        cin = channels * s0 * s1 * s2
        d = 1 if drop else 0
        o0, o1, o2 = e0 * s0 - d, e1 * s1, e2 * s2
        y = [0.0] * (o0 * o1 * o2 * channels)
        for t in range(e0):
            for h in range(e1):
                for w in range(e2):
                    for a_ in range(s0):
                        ot = t * s0 + a_ - d
                        if ot < 0:
                            continue
                        for b_ in range(s1):
                            for g_ in range(s2):
                                for ch in range(channels):
                                    src = ((ch * s0 + a_) * s2 + g_) * s1 + b_ if width_first else ((ch * s0 + a_) * s1 + b_) * s2 + g_
                                    y[((ot * o1 + h * s1 + b_) * o2 + w * s2 + g_) * channels + ch] = xv[((t * e1 + h) * e2 + w) * cin + src]
        return y

    extent, channels, block = (2, 2, 3), 2, (2, 2, 2)
    x_d2s = f32([math.sin(0.37 * i + 0.1) for i in range(2 * 2 * 3 * channels * 8)])
    for drop, width_first in ((False, False), (True, False), (True, True)):
        flags = (D2S_DROP_FIRST if drop else 0) | (D2S_WIDTH_FIRST if width_first else 0)
        out_count = (extent[0] * block[0] - (1 if drop else 0)) * extent[1] * block[1] * extent[2] * block[2] * channels
        d = geometry_desc(OP_DEPTH_TO_SPACE, extent, channels * 8, channels, flags=flags, stride=block)
        got = run_op(d, [x_d2s, [0.0] * out_count], 1)
        want = depth_to_space_reference(x_d2s, extent, channels, block, drop, width_first)
        check(len(got) == len(want) and all(g == w for g, w in zip(got, want)),
              f"DEPTH_TO_SPACE through the plugin (drop first {drop}, width first {width_first}) moves every value exactly")

    def conv_reference(xv, extent, cin, cout, groups, kernel, stride, dilation, pad_before, pad_after, replicate, wv, bv):
        out = [(pad_before[i] + extent[i] + pad_after[i] - dilation[i] * (kernel[i] - 1) - 1) // stride[i] + 1 for i in range(3)]
        cin_group, cout_group = cin // groups, cout // groups
        y = []
        for p0 in range(out[0]):
            for p1 in range(out[1]):
                for p2 in range(out[2]):
                    for co in range(cout):
                        group = co // cout_group
                        acc = bv[co] if bv else 0.0
                        for k0 in range(kernel[0]):
                            for k1 in range(kernel[1]):
                                for k2 in range(kernel[2]):
                                    pos = [p0 * stride[0] + k0 * dilation[0] - pad_before[0],
                                           p1 * stride[1] + k1 * dilation[1] - pad_before[1],
                                           p2 * stride[2] + k2 * dilation[2] - pad_before[2]]
                                    inside = True
                                    for axis in range(3):
                                        if pos[axis] < 0 or pos[axis] >= extent[axis]:
                                            if replicate[axis]:
                                                pos[axis] = min(max(pos[axis], 0), extent[axis] - 1)
                                            else:
                                                inside = False
                                    if not inside:
                                        continue
                                    base = ((pos[0] * extent[1] + pos[1]) * extent[2] + pos[2]) * cin + group * cin_group
                                    wbase = (((co * kernel[0] + k0) * kernel[1] + k1) * kernel[2] + k2) * cin_group
                                    for ci in range(cin_group):
                                        acc += wv[wbase + ci] * xv[base + ci]
                        y.append(acc)
        return y, out

    extent, cin, cout, groups, kernel = (3, 3, 4), 4, 6, 2, (3, 3, 3)
    pad = (1, 1, 1)
    x_conv = f32([math.sin(0.23 * i + 0.4) for i in range(3 * 3 * 4 * cin)])
    w_conv = f32([0.5 * math.cos(0.11 * i + 0.2) for i in range(cout * 27 * (cin // groups))])
    b_conv = f32([0.1 * (j - 2) for j in range(cout)])
    for replicate_axis0 in (False, True):
        want, out = conv_reference(x_conv, extent, cin, cout, groups, kernel, (1, 1, 1), (1, 1, 1), pad, pad,
                                   (replicate_axis0, False, False), w_conv, b_conv)
        flags = CONV_BIAS | (CONV_REPLICATE_AXIS0 if replicate_axis0 else 0)
        d = geometry_desc(OP_CONV, extent, cin, cout, flags=flags, groups=groups, kernel=kernel, stride=(1, 1, 1), dilation=(1, 1, 1),
                          pad_before=pad, pad_after=pad, aux=F32)
        got = run_op(d, [x_conv, [0.0] * (out[0] * out[1] * out[2] * cout), w_conv, b_conv], 1)
        close(got, want, f"CONV 3x3x3, groups 2, bias, zero padding{' with the first and last frame repeated' if replicate_axis0 else ''} "
                         "through the plugin", rtol=1e-5, atol=1e-5)
    # a strided, dilated convolution padded on one side only, without a bias
    w_strided = (w_conv * 4)[:cout * 12 * cin]
    want, out = conv_reference(x_conv, extent, cin, cout, 1, (2, 2, 3), (1, 2, 1), (2, 1, 1), (0, 1, 0), (0, 0, 1), (False,) * 3,
                               w_strided, None)
    d = geometry_desc(OP_CONV, extent, cin, cout, flags=0, groups=1, kernel=(2, 2, 3), stride=(1, 2, 1), dilation=(2, 1, 1),
                      pad_before=(0, 1, 0), pad_after=(0, 0, 1), aux=F32)
    got = run_op(d, [x_conv, [0.0] * (out[0] * out[1] * out[2] * cout), w_strided], 1)
    close(got, want, "CONV with stride, dilation and one-sided padding, no bias, through the plugin", rtol=1e-5, atol=1e-5)

    # the geometry rules
    rc_short, msg = op_check(op_desc(OP_CONV, flags=CONV_BIAS, aux=F32))
    check(rc_short == INVALID and "ABI 1.2" in msg, "a CONV descriptor of the 1.1 size is refused and the message names ABI 1.2",
          f"rc={rc_short} {msg}")
    rc_short, msg = op_check(op_desc(OP_DEPTH_TO_SPACE))
    check(rc_short == INVALID and "ABI 1.2" in msg, "a DEPTH_TO_SPACE descriptor of the 1.1 size is refused and the message names ABI 1.2",
          f"rc={rc_short} {msg}")
    stray = op_desc(OP_GELU_TANH, rows=2, cols=3, full=True)
    stray.channels_in = 4
    rc_stray, msg = op_check(stray)
    check(rc_stray == INVALID and "geometry" in msg, "a 1.1 operation that carries geometry is refused", f"rc={rc_stray} {msg}")
    rc_f16, _ = op_check(geometry_desc(OP_CONV, (3, 3, 4), 4, 6, groups=1, kernel=(1, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1),
                                       dtype=F16, aux=F16))
    check(rc_f16 in (OK, UNSUPPORTED), "CONV on F16 is either served or UNSUPPORTED by name, never INVALID", f"rc={rc_f16}")

    # -- ABI 1.4 readiness: the Veda/Flash attention operations (Z-145 header, Z-127 kernel + runner) ----------
    # The op kinds Z-145 freezes are FLASH_ATTN = 17 and VEDA_SPARSE_ATTN = 18. Until the header and the runner
    # land they must be UNSUPPORTED, never INVALID and never silently swapped for another operation; once this
    # build's minor reaches 4 they must be accepted by the reference the two backends share. The geometry fields
    # Z-145 appends (attn_n_tiles, attn_s_m, attn_i_h, attn_i_q, attn_head_group) are carried past the 1.2
    # layout, so a 1.3 descriptor that stops at CONV's fields still parses and the tail reads as zero.
    for kind, name, kwargs in ((OP_FLASH_ATTN, "FLASH_ATTN", {"aux": 0, "head_dim": 128}),
                               (OP_VEDA_SPARSE_ATTN, "VEDA_SPARSE_ATTN", {"aux": I32, "head_dim": 128})):
        # Veda's selection tables are int32, so its descriptor must carry aux_dtype I32 and a 128-wide head
        # (Z-145/Z-127); Flash takes no aux buffer. Sending a kind's real geometry matters - a bare descriptor
        # is rejected as INVALID for the wrong reason and would hide an unwired op behind a passing check.
        d = op_desc(kind, rows=2, cols=3, heads=4, **kwargs)
        d.head_dim = kwargs["head_dim"]
        rc_attn, msg = op_check(d)
        if api.abi_minor >= 4:
            check(rc_attn in (OK, UNSUPPORTED),
                  f"{name} (kind {kind}) is served or UNSUPPORTED by name on ABI 1.4, never INVALID",
                  f"rc={rc_attn} {msg}")
            if rc_attn == UNSUPPORTED:
                check(str(kind) in msg or name in msg.upper(),
                      f"{name}'s UNSUPPORTED message names the kind it refused, not a generic rejection",
                      msg[:80])
        else:
            check(rc_attn == UNSUPPORTED,
                  f"{name} (kind {kind}) is UNSUPPORTED before ABI 1.4, never substituted", f"rc={rc_attn} {msg}")

    # Veda's selection tables are int32; a descriptor that claims otherwise must be refused, not coerced.
    bad_aux = op_desc(OP_VEDA_SPARSE_ATTN, rows=2, cols=3, heads=4, aux=0)
    bad_aux.head_dim = 128
    rc_badaux, msg_badaux = op_check(bad_aux)
    check(rc_badaux != OK and "aux_dtype" in msg_badaux,
          "VEDA_SPARSE_ATTN without its I32 selection-table dtype is refused by name", f"rc={rc_badaux} {msg_badaux[:70]}")

    # ABI 1.5 (Z-127 follow-up): the Veda geometry ops. Their kinds are frozen; whether this backend implements
    # them is its own business, so UNSUPPORTED is a pass but must name the kind, and INVALID is never acceptable
    # (it would mean the descriptor is wrong, not that the op is absent).
    for kind, name, video_tiles in ((OP_GATHER_TILES, "GATHER_TILES", 0),
                                    (OP_SCATTER_TILES, "SCATTER_TILES", 0),
                                    (OP_TRIP_POOL, "TRIP_POOL", 2)):
        # The 1.5 ops carry their geometry in the fields 1.5 appended, so the descriptor must be the 1.5 size;
        # a 1.1-size one is refused for the wrong reason and would mask an unwired op. GATHER/SCATTER do not
        # pool, so the frozen wording wants their veda_video_tiles at 0; TRIP_POOL pools the leading video
        # tiles, so its descriptor names them. The strides stay 0 (the dense heads * head_dim default).
        d15 = op_desc(kind, rows=256, heads=1, head_dim=128, aux=I32, full15=True)
        d15.veda_tile_slots = 256
        d15.veda_video_tiles = video_tiles
        rc_v, msg_v = op_check(d15)
        if api.abi_minor >= 5:
            check(rc_v in (OK, UNSUPPORTED),
                  f"{name} (kind {kind}) is served or UNSUPPORTED by name on ABI 1.5, never INVALID",
                  f"rc={rc_v} {msg_v}")
            if rc_v == UNSUPPORTED:
                check(str(kind) in msg_v or name in msg_v.upper(),
                      f"{name}'s UNSUPPORTED message names the kind it refused, not a generic rejection",
                      msg_v[:80])
        else:
            check(rc_v == UNSUPPORTED,
                  f"{name} (kind {kind}) is UNSUPPORTED before ABI 1.5, never substituted", f"rc={rc_v} {msg_v}")
    # A 1.1-size descriptor for a 1.5 op must be refused because the geometry is missing, not accepted with it.
    if api.abi_minor >= 5:
        rc_short15, msg_short15 = op_check(op_desc(OP_GATHER_TILES, rows=256, heads=1, head_dim=128, aux=I32))
        check(rc_short15 == INVALID and "1.5" in msg_short15,
              "a GATHER_TILES descriptor below the ABI 1.5 size is refused and the message names 1.5",
              f"rc={rc_short15} {msg_short15[:70]}")
    check(OP_FLASH_ATTN == 17 and OP_VEDA_SPARSE_ATTN == 18,
          "the probe pins the two 1.4 attention kinds to Z-145's 17 and 18",
          f"{OP_FLASH_ATTN} / {OP_VEDA_SPARSE_ATTN}")
    check(ABI_MAX_BUFFERS == 8,
          "ZETHUS_OP_MAX_BUFFERS stays 8 (Veda's q, k, v, out, vt_scratch, index, count, valid)", str(ABI_MAX_BUFFERS))

    # ABI 1.8 (frozen 1f60d57, Z-148/FastH3): SCATTER_GATED, kind 19 - SCATTER_TILES with the row's trained
    # gate in it, the return of VSA attention to the packed rows. It reads SCATTER_TILES' fields (bf16 over
    # an I32 permutation, heads of 128, the 1.5 geometry); cols, eps, scalar, flags, veda_video_tiles and
    # every 1.2 geometry and 1.4 attention field are 0. Whether a backend implements it is its own business -
    # Unsupported by name is what a caller reads as "this backend cannot run VSA" - so OK and Unsupported
    # both pass and INVALID never does. The wording is exact about which wrong shapes are refused how: a
    # wrong dtype/aux/head_dim is Unsupported (the op exists, the shape is not served), while a nonzero field
    # the kind defines as zero is an invalid descriptor.
    def scatter_gated_desc(**overrides):
        d = op_desc(OP_SCATTER_GATED, rows=256, heads=1, head_dim=128, dtype=BF16, aux=I32, full15=True)
        d.veda_tile_slots = 256  # two tiles of 128
        d.veda_row_stride = 128
        d.veda_out_stride = 128
        for field, value in overrides.items():
            setattr(d, field, value)
        return d

    rc_sg, msg_sg = op_check(scatter_gated_desc())
    if api.abi_minor >= 8:
        check(rc_sg in (OK, UNSUPPORTED),
              "SCATTER_GATED (kind 19) is served or UNSUPPORTED by name on ABI 1.8, never INVALID",
              f"rc={rc_sg} {msg_sg}")
        if rc_sg == UNSUPPORTED:
            check("19" in msg_sg or "SCATTER_GATED" in msg_sg.upper(),
                  "SCATTER_GATED's UNSUPPORTED message names the kind it refused", msg_sg[:80])
        rc_sg_short, msg_sg_short = op_check(
            op_desc(OP_SCATTER_GATED, rows=256, heads=1, head_dim=128, dtype=BF16, aux=I32))
        check(rc_sg_short == INVALID and "1.5" in msg_sg_short,
              "a SCATTER_GATED descriptor below the ABI 1.5 size is refused and the message names 1.5",
              f"rc={rc_sg_short} {msg_sg_short[:70]}")
        for label, field, value in (("dtype F32", "dtype", F32),
                                    ("an F32 aux dtype", "aux_dtype", F32),
                                    ("head_dim 64", "head_dim", 64)):
            rc_w, msg_w = op_check(scatter_gated_desc(**{field: value}))
            check(rc_w == UNSUPPORTED,
                  f"SCATTER_GATED with {label} is UNSUPPORTED, not an invalid descriptor",
                  f"rc={rc_w} {msg_w[:60]}")
        for label, field, value in (("veda_video_tiles", "veda_video_tiles", 2),
                                    ("cols", "cols", 4),
                                    ("scalar", "scalar", 1.0),
                                    ("a 1.4 attention field", "attn_head_group", 1)):
            rc_z, msg_z = op_check(scatter_gated_desc(**{field: value}))
            check(rc_z == INVALID,
                  f"SCATTER_GATED with a nonzero {label} it defines as zero is an invalid descriptor",
                  f"rc={rc_z} {msg_z[:60]}")
    else:
        check(rc_sg == UNSUPPORTED,
              "SCATTER_GATED (kind 19) is UNSUPPORTED before ABI 1.8, never substituted", f"rc={rc_sg} {msg_sg[:60]}")
    check(OP_SCATTER_GATED == 19,
          "the probe pins SCATTER_GATED to ABI 1.8's kind 19 (the hole between the attention kinds and 1.5)",
          str(OP_SCATTER_GATED))

    # ABI 1.9 to 1.15: the row passes of the H3 block, the two ends of its int8 layer and the GGUF Q6_K decode. Each is a well formed
    # descriptor this backend either serves or declines by name - Unsupported is the honest answer for a plugin
    # without the kernel, INVALID never is. The rules asserted here are the header's, not this backend's: which
    # extents a kind uses, which types it reads and writes, which fields it defines as zero, and which wrong
    # shapes are well formed but unsupported rather than malformed. The two answers stay distinguishable because
    # validate_op_desc runs before the backend is asked, so a descriptor that breaks a stated rule is refused by
    # the ABI whatever the backend implements.
    def served_or_declined(kind, name, d):
        rc, msg = op_check(d)
        minor = OP_KINDS_SINCE[kind]
        if api.abi_minor >= minor:
            check(rc in (OK, UNSUPPORTED),
                  f"{name} (kind {kind}) is served or UNSUPPORTED by name on ABI 1.{minor}, never INVALID",
                  f"rc={rc} {msg}")
            if rc == UNSUPPORTED:
                check(str(kind) in msg or name in msg.upper(),
                      f"{name}'s UNSUPPORTED message names the kind it refused, not a generic rejection",
                      msg[:80])
        else:
            check(rc == UNSUPPORTED,
                  f"{name} (kind {kind}) is UNSUPPORTED before ABI 1.{minor}, never substituted", f"rc={rc} {msg}")

    # ROTATE_QUANT_INT8 (25, ABI 1.9): a BF16 row rotated in groups of 256, then quantized to int8 over one F32
    # row scale. scalar is the ConvRot group and the only value any kernel computes is 256; whole groups of
    # columns are a malformed request, a different group is a well formed one nothing computes.
    def rotate_quant_desc(**overrides):
        d = op_desc(OP_ROTATE_QUANT_INT8, rows=64, cols=512, dtype=BF16, aux=F32, scalar=256.0)
        for field, value in overrides.items():
            setattr(d, field, value)
        return d

    served_or_declined(OP_ROTATE_QUANT_INT8, "ROTATE_QUANT_INT8", rotate_quant_desc())
    for label, field, value in (("a non-multiple of the group", "cols", 500),
                                ("heads it does not use", "heads", 2)):
        rc_rq, msg_rq = op_check(rotate_quant_desc(**{field: value}))
        check(rc_rq == INVALID, f"ROTATE_QUANT_INT8 with {label} is a malformed descriptor", f"rc={rc_rq} {msg_rq[:64]}")
    for label, field, value in (("an F32 activation", "dtype", F32),
                                ("a BF16 scale", "aux_dtype", BF16),
                                ("a group other than 256", "scalar", 128.0)):
        rc_rq, msg_rq = op_check(rotate_quant_desc(**{field: value}))
        check(rc_rq == UNSUPPORTED,
              f"ROTATE_QUANT_INT8 with {label} is UNSUPPORTED (well formed, not what its kernels compute)",
              f"rc={rc_rq} {msg_rq[:64]}")

    # DEQUANT_ACC (26, ABI 1.9): the int32 sums of an int8 product scaled back, row scale then column scale, to
    # F32, BF16 or F16. scalar and flags are 0, the scales are F32.
    def dequant_acc_desc(**overrides):
        d = op_desc(OP_DEQUANT_ACC, rows=64, cols=512, dtype=BF16, aux=F32)
        for field, value in overrides.items():
            setattr(d, field, value)
        return d

    served_or_declined(OP_DEQUANT_ACC, "DEQUANT_ACC", dequant_acc_desc())
    for label, field, value in (("scalar", "scalar", 1.0), ("a flag bit it does not define", "flags", 1)):
        rc_dq, msg_dq = op_check(dequant_acc_desc(**{field: value}))
        check(rc_dq == INVALID, f"DEQUANT_ACC with a nonzero {label} is a malformed descriptor", f"rc={rc_dq} {msg_dq[:64]}")
    for label, field, value in (("an int8 result", "dtype", I8),
                                ("BF16 scales", "aux_dtype", BF16)):
        rc_dq, msg_dq = op_check(dequant_acc_desc(**{field: value}))
        check(rc_dq == UNSUPPORTED,
              f"DEQUANT_ACC with {label} is UNSUPPORTED (well formed, not what its kernels read or write)",
              f"rc={rc_dq} {msg_dq[:64]}")

    # HEAD_ROPE (27, ABI 1.11): a head's RMS norm and rotation. cols is the number of rotated PAIRS, so 2 * cols
    # channels must fit in head_dim; eps belongs to the norm and is 0 without NORM; the norm's weight is the only
    # aux the operation takes, and it must be there when NORM asks for it.
    def head_rope_desc(**overrides):
        d = op_desc(OP_HEAD_ROPE, rows=8, cols=16, heads=4, head_dim=64, dtype=BF16)
        for field, value in overrides.items():
            setattr(d, field, value)
        return d

    served_or_declined(OP_HEAD_ROPE, "HEAD_ROPE", head_rope_desc())
    rc_hr, msg_hr = op_check(head_rope_desc(flags=HEAD_ROPE_NORM, aux_dtype=F32, eps=1e-6))
    check(rc_hr in (OK, UNSUPPORTED),
          "HEAD_ROPE with NORM and an F32 weight is served or UNSUPPORTED by name, never INVALID",
          f"rc={rc_hr} {msg_hr[:64]}")
    for label, kw in (("more pairs than the head holds", {"cols": 33}),
                      ("eps without NORM", {"eps": 1e-6}),
                      ("a scalar it does not use", {"scalar": 1.0}),
                      ("NORM without the weight's type", {"flags": HEAD_ROPE_NORM})):
        rc_hr, msg_hr = op_check(head_rope_desc(**kw))
        check(rc_hr == INVALID, f"HEAD_ROPE with {label} is a malformed descriptor", f"rc={rc_hr} {msg_hr[:64]}")
    for label, kw in (("an F16 activation", {"dtype": F16}),
                      ("an I32 norm weight", {"flags": HEAD_ROPE_NORM, "aux_dtype": I32, "eps": 1e-6})):
        rc_hr, msg_hr = op_check(head_rope_desc(**kw))
        check(rc_hr == UNSUPPORTED, f"HEAD_ROPE with {label} is UNSUPPORTED (well formed, not what its kernels compute)",
              f"rc={rc_hr} {msg_hr[:64]}")

    # SWIGLU_ACC (28, ABI 1.12): the gated activation of the int8 feed-forward, silu(gate) * value over the two
    # int32 accumulators, in F32 or BF16 with F32 scales. flags and scalar are 0.
    def swiglu_acc_desc(**overrides):
        d = op_desc(OP_SWIGLU_ACC, rows=64, cols=512, dtype=BF16, aux=F32)
        for field, value in overrides.items():
            setattr(d, field, value)
        return d

    served_or_declined(OP_SWIGLU_ACC, "SWIGLU_ACC", swiglu_acc_desc())
    for label, field, value in (("a flag bit it does not define", "flags", 1 << 1), ("scalar", "scalar", 1.0)):
        rc_sw, msg_sw = op_check(swiglu_acc_desc(**{field: value}))
        check(rc_sw == INVALID, f"SWIGLU_ACC with a nonzero {label} is a malformed descriptor", f"rc={rc_sw} {msg_sw[:64]}")
    for label, field, value in (("an F16 result", "dtype", F16), ("BF16 scales", "aux_dtype", BF16)):
        rc_sw, msg_sw = op_check(swiglu_acc_desc(**{field: value}))
        check(rc_sw == UNSUPPORTED,
              f"SWIGLU_ACC with {label} is UNSUPPORTED (well formed, not what its kernels read or write)", f"rc={rc_sw} {msg_sw[:64]}")

    # VSA_SELECT (29, ABI 1.13): the one operation here that takes its geometry in the 1.5 fields - heads, cols
    # (the tiles) and veda_video_tiles (the last V of them); rows, head_dim, eps, scalar and the other four Veda
    # fields are 0. F32 scores, I32 tables, at most ZETHUS_VSA_SELECT_MAX_TILES tiles.
    def vsa_select_desc(**overrides):
        d = op_desc(OP_VSA_SELECT, heads=2, cols=64, dtype=F32, aux=I32, full15=True)
        d.veda_video_tiles = 56
        for field, value in overrides.items():
            setattr(d, field, value)
        return d

    served_or_declined(OP_VSA_SELECT, "VSA_SELECT", vsa_select_desc())
    rc_vs, msg_vs = op_check(op_desc(OP_VSA_SELECT, heads=2, cols=64, dtype=F32, aux=I32))
    check(rc_vs == INVALID and "1.5" in msg_vs,
          "a VSA_SELECT descriptor below the ABI 1.5 size is refused and the message names 1.5", f"rc={rc_vs} {msg_vs[:64]}")
    for label, kw in (("rows it does not use", {"rows": 8}),
                      ("head_dim it does not use", {"head_dim": 128}),
                      ("a nonzero Veda field it does not use", {"veda_tile_slots": 64}),
                      ("video tiles outside 1..cols", {"veda_video_tiles": 0})):
        rc_vs, msg_vs = op_check(vsa_select_desc(**kw))
        check(rc_vs == INVALID, f"VSA_SELECT with {label} is a malformed descriptor", f"rc={rc_vs} {msg_vs[:64]}")
    for label, kw in (("BF16 scores", {"dtype": BF16}),
                      ("F32 tables", {"aux_dtype": F32}),
                      ("more tiles than a call may cover", {"cols": VSA_SELECT_MAX_TILES + 1, "veda_video_tiles": 56})):
        rc_vs, msg_vs = op_check(vsa_select_desc(**kw))
        check(rc_vs == UNSUPPORTED,
              f"VSA_SELECT with {label} is UNSUPPORTED (well formed, not what its kernels compute)", f"rc={rc_vs} {msg_vs[:64]}")

    # CONVERT_ROWS (30, ABI 1.14): src (aux_dtype) to dst (dtype), F32 or BF16 each, with AFFINE the only flag.
    # heads, head_dim, eps, scalar and every field past them are 0.
    def convert_rows_desc(**overrides):
        d = op_desc(OP_CONVERT_ROWS, rows=64, cols=512, dtype=F32, aux=BF16)
        for field, value in overrides.items():
            setattr(d, field, value)
        return d

    served_or_declined(OP_CONVERT_ROWS, "CONVERT_ROWS", convert_rows_desc())
    rc_cr, msg_cr = op_check(convert_rows_desc(flags=CONVERT_AFFINE))
    check(rc_cr in (OK, UNSUPPORTED),
          "CONVERT_ROWS with AFFINE is served or UNSUPPORTED by name, never INVALID", f"rc={rc_cr} {msg_cr[:64]}")
    for label, kw in (("heads it does not use", {"heads": 2}),
                      ("eps it does not use", {"eps": 1e-6}),
                      ("a flag bit it does not define", {"flags": 1 << 1})):
        rc_cr, msg_cr = op_check(convert_rows_desc(**kw))
        check(rc_cr == INVALID, f"CONVERT_ROWS with {label} is a malformed descriptor", f"rc={rc_cr} {msg_cr[:64]}")
    for label, kw in (("an F16 source", {"aux_dtype": F16}), ("an I8 result", {"dtype": I8})):
        rc_cr, msg_cr = op_check(convert_rows_desc(**kw))
        check(rc_cr == UNSUPPORTED, f"CONVERT_ROWS with {label} is UNSUPPORTED (well formed, not what its kernels read or write)",
              f"rc={rc_cr} {msg_cr[:64]}")

    # DEQUANT_Q6_K (31, ABI 1.15, Z-182): the 210-byte blocks of 256 weights of a GGUF Q6_K weight (bytes, [rows, cols / 256 * 210])
    # to the dense weight in F32, BF16 or F16. cols is a whole number of blocks; aux_dtype, heads, head_dim, eps, scalar and flags
    # are 0. Any other result type is well formed and Unsupported (a GGUF weight decodes to nothing else).
    def dequant_q6k_desc(**overrides):
        d = op_desc(OP_DEQUANT_Q6_K, rows=64, cols=512, dtype=F32)
        for field, value in overrides.items():
            setattr(d, field, value)
        return d

    served_or_declined(OP_DEQUANT_Q6_K, "DEQUANT_Q6_K", dequant_q6k_desc())
    if api.abi_minor >= 15:
        for label, dt in (("BF16", BF16), ("F16", F16)):
            rc_q6, msg_q6 = op_check(dequant_q6k_desc(dtype=dt))
            check(rc_q6 in (OK, UNSUPPORTED),
                  f"DEQUANT_Q6_K into {label} is served or UNSUPPORTED by name, never INVALID", f"rc={rc_q6} {msg_q6[:64]}")
        rc_q6, msg_q6 = op_check(dequant_q6k_desc(cols=300))
        check(rc_q6 == INVALID and "256" in msg_q6,
              "DEQUANT_Q6_K with a width that is not a whole number of 256-column blocks is a malformed descriptor that names the block",
              f"rc={rc_q6} {msg_q6[:70]}")
        for label, kw in (("an aux type it does not read", {"aux_dtype": BF16}),
                          ("heads it does not use", {"heads": 2}),
                          ("eps it does not use", {"eps": 1e-6}),
                          ("a flag bit it does not define", {"flags": 1})):
            rc_q6, msg_q6 = op_check(dequant_q6k_desc(**kw))
            check(rc_q6 == INVALID, f"DEQUANT_Q6_K with {label} is a malformed descriptor", f"rc={rc_q6} {msg_q6[:64]}")
        for label, dt in (("an I8 result", I8), ("an I32 result", I32)):
            rc_q6, msg_q6 = op_check(dequant_q6k_desc(dtype=dt))
            check(rc_q6 == UNSUPPORTED,
                  f"DEQUANT_Q6_K with {label} is UNSUPPORTED (well formed, not what its kernels write)", f"rc={rc_q6} {msg_q6[:64]}")

    # DEQUANT_NVFP4 (32, ABI 1.18): packed E2M1 codes ([rows, cols / 2] bytes) and E4M3 block scales in swizzled tiles (bytes) to the dense weight
    # in F32, BF16 or F16, times the tensor scale (scalar). cols is a whole number of groups of 16; aux_dtype, heads, head_dim, eps and flags
    # are 0. Any other result type is well formed and Unsupported.
    def dequant_nvfp4_desc(**overrides):
        d = op_desc(OP_DEQUANT_NVFP4, rows=64, cols=512, dtype=F32, scalar=0.5)
        for field, value in overrides.items():
            setattr(d, field, value)
        return d

    served_or_declined(OP_DEQUANT_NVFP4, "DEQUANT_NVFP4", dequant_nvfp4_desc())
    if api.abi_minor >= 18:
        for label, dt in (("BF16", BF16), ("F16", F16)):
            rc_nv, msg_nv = op_check(dequant_nvfp4_desc(dtype=dt))
            check(rc_nv in (OK, UNSUPPORTED),
                  f"DEQUANT_NVFP4 into {label} is served or UNSUPPORTED by name, never INVALID", f"rc={rc_nv} {msg_nv[:64]}")
        rc_nv, msg_nv = op_check(dequant_nvfp4_desc(cols=300))
        check(rc_nv == INVALID and "16" in msg_nv,
              "DEQUANT_NVFP4 with a width that is not a whole number of groups of 16 is a malformed descriptor that names the group",
              f"rc={rc_nv} {msg_nv[:70]}")
        for label, kw in (("an aux type it does not read", {"aux_dtype": BF16}),
                          ("heads it does not use", {"heads": 2}),
                          ("eps it does not use", {"eps": 1e-6}),
                          ("a flag bit it does not define", {"flags": 1})):
            rc_nv, msg_nv = op_check(dequant_nvfp4_desc(**kw))
            check(rc_nv == INVALID, f"DEQUANT_NVFP4 with {label} is a malformed descriptor", f"rc={rc_nv} {msg_nv[:64]}")
        for label, dt in (("an I8 result", I8), ("an I32 result", I32)):
            rc_nv, msg_nv = op_check(dequant_nvfp4_desc(dtype=dt))
            check(rc_nv == UNSUPPORTED,
                  f"DEQUANT_NVFP4 with {label} is UNSUPPORTED (well formed, not what its kernels write)", f"rc={rc_nv} {msg_nv[:64]}")

    # QUANT_NVFP4 (33, ABI 1.19): an F32 or BF16 activation [rows, cols] (cols a whole number of groups of 16) to packed codes, swizzled block scales and
    # one float32 alpha (the tensor scale, scalar, folded in). GEMM_NVFP4 (34): rows = M, cols = K (a multiple of 64), heads = N (a multiple of 16), a
    # result in F32 or BF16. Every other field is 0; a request the kernels do not compute is well formed and Unsupported.
    def quant_nvfp4_desc(**overrides):
        d = op_desc(OP_QUANT_NVFP4, rows=64, cols=512, dtype=BF16, scalar=0.5)
        for field, value in overrides.items():
            setattr(d, field, value)
        return d

    def gemm_nvfp4_desc(**overrides):
        d = op_desc(OP_GEMM_NVFP4, rows=64, cols=512, heads=256, dtype=BF16)
        for field, value in overrides.items():
            setattr(d, field, value)
        return d

    served_or_declined(OP_QUANT_NVFP4, "QUANT_NVFP4", quant_nvfp4_desc())
    served_or_declined(OP_GEMM_NVFP4, "GEMM_NVFP4", gemm_nvfp4_desc())
    if api.abi_minor >= 19:
        rc_q, msg_q = op_check(quant_nvfp4_desc(cols=300))
        check(rc_q == INVALID and "16" in msg_q,
              "QUANT_NVFP4 with a width that is not a whole number of groups of 16 is a malformed descriptor that names the group",
              f"rc={rc_q} {msg_q[:70]}")
        for label, kw in (("an aux type it does not read", {"aux_dtype": BF16}), ("heads it does not use", {"heads": 2}),
                          ("an eps it does not use", {"eps": 1e-6}), ("a flag bit it does not define", {"flags": 1})):
            rc_q, msg_q = op_check(quant_nvfp4_desc(**kw))
            check(rc_q == INVALID, f"QUANT_NVFP4 with {label} is a malformed descriptor", f"rc={rc_q} {msg_q[:64]}")
        for label, dt in (("an F16 input", F16), ("an I8 input", I8)):
            rc_q, msg_q = op_check(quant_nvfp4_desc(dtype=dt))
            check(rc_q == UNSUPPORTED, f"QUANT_NVFP4 with {label} is UNSUPPORTED (well formed, not what its kernels read)", f"rc={rc_q} {msg_q[:64]}")
        rc_g, msg_g = op_check(gemm_nvfp4_desc(heads=0))
        check(rc_g == INVALID and "heads" in msg_g, "GEMM_NVFP4 without an output width is a malformed descriptor that names heads", f"rc={rc_g} {msg_g[:70]}")
        for label, kw in (("a K that is not a multiple of 64", {"cols": 80}), ("an N that is not a multiple of 16", {"heads": 24}),
                          ("an F16 result", {"dtype": F16})):
            rc_g, msg_g = op_check(gemm_nvfp4_desc(**kw))
            check(rc_g == UNSUPPORTED, f"GEMM_NVFP4 with {label} is UNSUPPORTED (well formed, not a shape the library takes)", f"rc={rc_g} {msg_g[:64]}")

    # DEQUANT_W4A8 (35, ABI 1.20): 4-bit indices ([rows, cols / 2] bytes), E4M3 group scales ([rows, cols / 16] bytes, row-major) and a float32
    # codebook of 16 entries to int8 rows ([rows, cols], I8, clamped to +-127). cols is a whole number of groups of 16; aux_dtype is F32 (the codebook),
    # scalar, heads, head_dim, eps and flags are 0. Any other result or codebook type is well formed and Unsupported.
    def dequant_w4a8_desc(**overrides):
        d = op_desc(OP_DEQUANT_W4A8, rows=64, cols=512, dtype=I8, aux=F32)
        for field, value in overrides.items():
            setattr(d, field, value)
        return d

    served_or_declined(OP_DEQUANT_W4A8, "DEQUANT_W4A8", dequant_w4a8_desc())
    if api.abi_minor >= 20:
        rc_w, msg_w = op_check(dequant_w4a8_desc(cols=300))
        check(rc_w == INVALID and "16" in msg_w,
              "DEQUANT_W4A8 with a width that is not a whole number of groups of 16 is a malformed descriptor that names the group",
              f"rc={rc_w} {msg_w[:70]}")
        for label, kw in (("a scalar it does not use", {"scalar": 0.5}), ("heads it does not use", {"heads": 2}),
                          ("an eps it does not use", {"eps": 1e-6}), ("a flag bit it does not define", {"flags": 1})):
            rc_w, msg_w = op_check(dequant_w4a8_desc(**kw))
            check(rc_w == INVALID, f"DEQUANT_W4A8 with {label} is a malformed descriptor", f"rc={rc_w} {msg_w[:64]}")
        for label, kw in (("an F32 result", {"dtype": F32}), ("a BF16 result", {"dtype": BF16}), ("a BF16 codebook", {"aux_dtype": BF16})):
            rc_w, msg_w = op_check(dequant_w4a8_desc(**kw))
            check(rc_w == UNSUPPORTED, f"DEQUANT_W4A8 with {label} is UNSUPPORTED (well formed, not what its kernels write or read)", f"rc={rc_w} {msg_w[:64]}")

    # The kind table itself. Nothing above 35 is assigned, and a kind the header has not assigned must be declined
    # by number rather than answered with a substituted operation.
    pinned = {8: 2, 9: 2, 10: 2, 17: 4, 18: 4, 19: 8, 20: 5, 21: 5, 22: 5, 23: 7, 24: 6,
              25: 9, 26: 9, 27: 11, 28: 12, 29: 13, 30: 14, 31: 15, 32: 18, 33: 19, 34: 19, 35: 20}
    check(OP_KINDS_SINCE == pinned,
          "the probe's kind -> minor table is the header's (nothing above 35 is assigned, 25/26 are 1.9 and not 1.11)",
          f"{sorted(OP_KINDS_SINCE.items())}")
    check(max(OP_KINDS_SINCE) == OP_MAX_ASSIGNED == 35,
          "the highest assigned kind is 35 (DEQUANT_W4A8) and the probe pins it", f"{max(OP_KINDS_SINCE)} / {OP_MAX_ASSIGNED}")
    rc_hi, msg_hi = op_check(op_desc(OP_MAX_ASSIGNED + 1, rows=1, cols=1))
    check(rc_hi == UNSUPPORTED and str(OP_MAX_ASSIGNED + 1) in msg_hi,
          f"a kind above the last assigned one ({OP_MAX_ASSIGNED + 1}) is UNSUPPORTED and the message names it, never a substituted operation",
          f"rc={rc_hi} {msg_hi[:70]}")

    if api.abi_minor >= 16:
        memory_counter_checks(api, api116, ctx)

    err = new_err()
    check(api.context_destroy(ctx, byref(err)) == OK, "context_destroy", err_text(err))
    static_attn_wiring_checks()
    return finish()


def memory_counter_checks(api, api116, ctx):
    """ABI 1.16 (Z-242): the plugin's own device-memory counters, on the mock, in both states.

    The mock holds no device memory, so by default it declines: describe leaves MEMORY_COUNTERS clear and context_memory
    answers UNSUPPORTED without writing a byte. Asked to count (ZETHUS_MOCK_MEMORY_COUNTERS=1, which the mock reads when
    the question is asked, not at load), the flag is set and the four numbers follow the buffers allocated through the
    table. Host-only: no card, no vendor library.
    """
    knob = "ZETHUS_MOCK_MEMORY_COUNTERS"
    saved = os.environ.get(knob)
    mib = 1 << 20

    class Wide(ctypes.Structure):
        """A caller whose struct is larger than the plugin knows: the 40 bytes it knows and 24 it must leave alone."""
        _fields_ = [("head", ContextMemory), ("tail", ctypes.c_uint8 * 24)]

    def flags_now():
        d = BackendDesc()
        d.struct_size = ctypes.sizeof(BackendDesc)
        rc = api.describe(byref(d), byref(new_err()))
        return rc, d.flags

    def sentinel(struct_size=CONTEXT_MEMORY_SIZE_1_16):
        m = ContextMemory()
        ctypes.memset(ctypes.addressof(m), 0xA5, ctypes.sizeof(m))
        m.struct_size = struct_size
        return m

    def ask(handle, out):
        e = new_err()
        rc = api116.context_memory(handle, None if out is None else byref(out), byref(e))
        return rc, e

    def read(label):
        m = sentinel()
        rc, e = ask(ctx, m)
        check(rc == OK, label, f"rc={rc} {err_text(e)[:70]}")
        return m

    try:
        if saved is None:
            rc, flags = flags_now()
            check(rc == OK and (flags & BACKEND_FLAG_MEMORY_COUNTERS) == 0,
                  "describe leaves MEMORY_COUNTERS clear: the mock holds no device memory to count", f"rc={rc} flags={flags}")
            m = sentinel()
            before = bytes(m)
            rc, e = ask(ctx, m)
            check(rc == UNSUPPORTED and bytes(m) == before,
                  "context_memory is UNSUPPORTED while the flag is clear, and the caller's struct is byte-identical afterwards",
                  f"rc={rc} {err_text(e)[:70]}")
        else:
            print(f"[skip] {knob}={saved!r} is set in this environment: the declining half of the 1.16 checks does not run")

        # The argument rules do not depend on the flag: a null out and a short struct are the caller's fault, a context
        # the plugin never made is an invalid handle, and none of them writes a byte.
        rc, e = ask(ctx, None)
        check(rc == INVALID, "context_memory with a null out is INVALID_ARGUMENT", f"rc={rc} {err_text(e)[:60]}")
        for size in (0, 4, 8, CONTEXT_MEMORY_SIZE_1_16 - 1):
            m = sentinel(size)
            before = bytes(m)
            rc, e = ask(ctx, m)
            check(rc == INVALID and bytes(m) == before,
                  f"context_memory with struct_size {size} (below 40) is INVALID_ARGUMENT and writes nothing", f"rc={rc} {err_text(e)[:60]}")
        m = sentinel()
        before = bytes(m)
        rc, e = ask(None, m)
        check(rc == INVALID_HANDLE and bytes(m) == before,
              "context_memory on a null context is INVALID_HANDLE and writes nothing", f"rc={rc} {err_text(e)[:60]}")

        os.environ[knob] = "1"
        rc, flags = flags_now()
        check(rc == OK and (flags & BACKEND_FLAG_MEMORY_COUNTERS) != 0 and (flags & BACKEND_FLAG_DEVICE) == 0,
              "asked to count, describe sets MEMORY_COUNTERS and leaves DEVICE (the mock is a host reference) alone",
              f"rc={rc} flags={flags}")
        start = read("context_memory answers OK when the flag is set")
        check(start.struct_size == CONTEXT_MEMORY_SIZE_1_16 and start.reserved == 0
              and start.peak_bytes >= start.live_bytes and start.frees <= start.allocations,
              "the answer keeps the caller's struct_size, zeroes reserved, and holds peak >= live and frees <= allocations",
              f"size={start.struct_size} reserved={start.reserved} live={start.live_bytes} peak={start.peak_bytes} "
              f"allocs={start.allocations} frees={start.frees}")

        handle = c_uint64()
        e = new_err()
        rc = api.buffer_alloc(ctx, mib, byref(handle), byref(e))
        check(rc == OK and handle.value, "buffer_alloc(1 MiB) with the counter on", f"rc={rc} {err_text(e)[:60]}")
        held = read("context_memory answers OK after an allocation")
        check(held.live_bytes == start.live_bytes + mib and held.allocations == start.allocations + 1
              and held.frees == start.frees and held.peak_bytes >= held.live_bytes,
              "one 1 MiB allocation adds 1 MiB live and one allocation, and no release",
              f"live {start.live_bytes} -> {held.live_bytes}, allocations {start.allocations} -> {held.allocations}, "
              f"peak {held.peak_bytes}")

        e = new_err()
        rc = api.buffer_free(ctx, handle.value, byref(e))
        check(rc == OK, "buffer_free of that buffer", f"rc={rc} {err_text(e)[:60]}")
        freed = read("context_memory answers OK after the release")
        check(freed.live_bytes == start.live_bytes and freed.frees == start.frees + 1
              and freed.allocations == held.allocations and freed.peak_bytes >= held.live_bytes,
              "the release returns the live bytes exactly, counts one free, and keeps the high-water mark",
              f"live {freed.live_bytes}, frees {start.frees} -> {freed.frees}, peak {freed.peak_bytes} (held {held.live_bytes})")

        wide = Wide()
        ctypes.memset(ctypes.addressof(wide), 0xA5, ctypes.sizeof(wide))
        wide.head.struct_size = ctypes.sizeof(Wide)
        tail_before = bytes(wide.tail)
        rc, e = ask(ctx, wide.head)  # the nested struct aliases the start of `wide`: the plugin is handed the address of all 64 bytes
        check(rc == OK and wide.head.struct_size == ctypes.sizeof(Wide) and bytes(wide.tail) == tail_before
              and wide.head.live_bytes == freed.live_bytes,
              "a struct larger than the plugin's 40 bytes is accepted: its own size stays, the tail past byte 40 is untouched",
              f"rc={rc} size={wide.head.struct_size} {err_text(e)[:60]}")
    finally:
        if saved is None:
            os.environ.pop(knob, None)
        else:
            os.environ[knob] = saved
    rc, flags = flags_now()
    if saved is None:
        check(rc == OK and (flags & BACKEND_FLAG_MEMORY_COUNTERS) == 0,
              "with the knob gone, the very next describe says the counter is off again (the flag is read at every question)",
              f"rc={rc} flags={flags}")
    rc, e = ask(ctx, sentinel())
    check(rc == (UNSUPPORTED if saved is None else OK),
          "context_memory follows the flag after the knob is restored", f"rc={rc} {err_text(e)[:60]}")


def static_attn_wiring_checks():
    """CPU-only source checks for the ABI 1.4 attention ops on the HIP backend.

    The probe loads only the mock plugin, because loading zethus_backend_hip.dll would open a GPU context and
    this probe is host-only. But the mock is a reference backend that implements no attention, so a passing
    mock proves the *kinds* are understood, not that the real plugin wires them. These checks close that gap
    statically: the HIP backend's op dispatch must name both kinds, and the entry kernels must exist, so a
    header bump without the corresponding wiring fails here rather than at the first leased run.
    """
    src_root = ROOT / "backend" / "app" / "kernels" / "src"
    dispatch = src_root / "zethus_ops_hip.cpp"
    entry = src_root / "zethus_attn_entry.hip"
    runner = src_root / "zethus_attn_hip.cpp"

    def read(path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    ops = read(dispatch)
    check(bool(ops) and "OpKind::FlashAttn" in ops and "OpKind::VedaSparseAttn" in ops,
          "the HIP backend's op dispatch names both ABI 1.4 attention kinds",
          f"{dispatch.name}: {'missing' if not ops else 'present'}")
    ent = read(entry)
    check(bool(ent) and "zethus_flash_fwd_bf16" in ent and "zethus_flash_v_transpose_bf16" in ent,
          "the flash attention entry kernels are declared extern \"C\" in their own code object",
          f"{entry.name}")
    check("zethus_veda_fwd_bf16" not in ent or 'extern "C" __global__' in ent,
          "the Veda entry kernels, where present, follow the same extern \"C\" convention", f"{entry.name}")
    runner_src = read(runner)
    check(bool(runner_src) and "FlashAttn" in runner_src,
          "the attention runner dispatches FlashAttn through the HIP context", f"{runner.name}")
    check('extern "C" __global__' in ent and "zethus_flash_fwd_bf16" in ent,
          "the flash forward kernel is declared extern \"C\" __global__, as the module launch requires",
          f"{entry.name}")


def finish():
    print(f"\n[{PASS} PASS / {FAIL} FAIL]")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
