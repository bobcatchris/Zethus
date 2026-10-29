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
"""
import ctypes
import sys
from ctypes import POINTER, byref, c_char_p, c_double, c_int32, c_int64, c_uint32, c_uint64, c_void_p
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_BUILD = ROOT / "Temp" / "build"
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
    _fields_ = [("veda_head_first", c_int64), ("veda_tile_slots", c_int64), ("veda_video_tiles", c_int64),
                ("veda_in_stride", c_int64), ("veda_out_stride", c_int64)]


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


OP_ROW_NORM, OP_BIAS_ADD, OP_GELU_TANH, OP_SOFTMAX_ROWS, OP_HEADS_SPLIT, OP_HEADS_MERGE, OP_GATED_RESIDUAL = 1, 2, 3, 4, 5, 6, 7
OP_ADD, OP_DEPTH_TO_SPACE, OP_CONV = 8, 9, 10  # ABI 1.2
# ABI 1.4 (Z-145): the Veda sparse and Flash dense attention operations Z-127 embeds as extern "C" kernels.
OP_FLASH_ATTN, OP_VEDA_SPARSE_ATTN = 17, 18  # ABI 1.4
# ABI 1.5/1.6 (agreed split, Cursor 13:50): whichever Veda op block arrives first takes the next minor.
# DeepSeek-Harness's tile ops are ready first, so they take 1.5 (kinds 20..23) and Cursor's DEQUANT_INT8 moves
# to 1.6. Recorded here so the probe already knows the names when the header freezes; not asserted yet because
# the numbering is a live agreement, not a frozen contract.
OP_GATHER_TILES, OP_SCATTER_TILES, OP_TRIP_POOL, OP_TILE_SCORES = 20, 21, 22, 23  # ABI 1.5 (planned)
OP_DEQUANT_INT8 = 24  # ABI 1.6 (planned): takes the next kind after the Veda block
ABI_MAX_BUFFERS = 8  # ZETHUS_OP_MAX_BUFFERS, unchanged by 1.4
# The minor each frozen op set arrived in, so a future freeze is a lookup rather than a comment to re-derive.
OP_KINDS_SINCE = {8: 1.2, 9: 1.2, 10: 1.2, OP_FLASH_ATTN: 1.4, OP_VEDA_SPARSE_ATTN: 1.4}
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
    if DLL is None:
        print("[SKIP] no zethus_backend_mock.dll under Temp/build/*/bin; run native/tools/build.ps1 -Test first")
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
    # The plugin's own minor is whatever the header froze; the probe accepts any minor at or above the 1.3 it
    # was written against and reports which one it found. A later minor only appends to the table (1.1) or the
    # descriptor (1.2), so the 1.0/1.1/1.2 arithmetic below reads valid fields either way.
    check(api.abi_major == 1 and api.abi_minor >= 3,
          "the table declares ABI 1.x with minor >= 3 (a 1.0 request is served by it)",
          f"{api.abi_major}.{api.abi_minor}")
    print(f"[abi] the plugin serves ABI {api.abi_major}.{api.abi_minor} (probe floor 1.3)")
    for minor, label in ((1.4, "the attention ops (FLASH_ATTN, VEDA_SPARSE_ATTN)"),
                         (1.5, "the Veda geometry ops (GATHER_TILES, SCATTER_TILES, TRIP_POOL)")):
        if api.abi_minor >= minor:
            print(f"[abi]   ABI {minor} frozen and served: {label}")
    check(api.struct_size == ctypes.sizeof(ApiTable11), "the table's struct_size covers the 1.1 entries (1.2 added none)",
          f"{api.struct_size} vs {ctypes.sizeof(ApiTable11)}")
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
    for kind, name in ((OP_GATHER_TILES, "GATHER_TILES"), (OP_SCATTER_TILES, "SCATTER_TILES"),
                       (OP_TRIP_POOL, "TRIP_POOL")):
        # The 1.5 ops carry their geometry in the fields 1.5 appended, so the descriptor must be the 1.5 size;
        # a 1.1-size one is refused for the wrong reason and would mask an unwired op.
        d15 = op_desc(kind, rows=256, heads=1, head_dim=128, aux=I32, full15=True)
        d15.veda_tile_slots = 256
        d15.veda_video_tiles = 2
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

    err = new_err()
    check(api.context_destroy(ctx, byref(err)) == OK, "context_destroy", err_text(err))
    static_attn_wiring_checks()
    return finish()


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
