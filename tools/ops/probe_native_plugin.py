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


class OpDesc(ctypes.Structure):
    """zethus_op_desc, ABI 1.1."""
    _fields_ = [("struct_size", c_uint32), ("flags", c_uint32), ("kind", c_int32), ("dtype", c_int32),
                ("aux_dtype", c_int32), ("reserved", c_int32),
                ("rows", c_int64), ("cols", c_int64), ("heads", c_int64), ("head_dim", c_int64),
                ("eps", c_double), ("scalar", c_double)]


# What 1.1 appends after gemm_run. A 1.0 host never reads past gemm_run, so ApiTable (1.0) stays valid on a 1.1 plugin.
TABLE_FIELDS_1_1 = TABLE_FIELDS + [
    ("op_check", ctypes.CFUNCTYPE(c_int32, POINTER(OpDesc), ERROR_FN)),
    ("op_run", ctypes.CFUNCTYPE(c_int32, c_void_p, POINTER(OpDesc), POINTER(BufferRef), c_uint32, ERROR_FN)),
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
NORM_RMS, NORM_WEIGHT = 1, 2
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
    # Every GEMM check below reads the table through the 1.0 layout: the minor bump only appended entries.
    api = ctypes.cast(table_ptr, POINTER(ApiTable)).contents
    api11 = ctypes.cast(table_ptr, POINTER(ApiTable11)).contents
    check(api.abi_major == 1 and api.abi_minor == 1, "the table declares ABI 1.1 (a 1.0 request is served by it)",
          f"{api.abi_major}.{api.abi_minor}")
    check(api.struct_size == ctypes.sizeof(ApiTable11), "the table's struct_size covers the 1.1 entries",
          f"{api.struct_size} vs {ctypes.sizeof(ApiTable11)}")
    check(bool(api11.op_check) and bool(api11.op_run), "op_check and op_run are present")

    err = new_err()
    bad = c_void_p()
    rc = get_api(2, 0, byref(bad), byref(err))
    check(rc == VERSION, "a different ABI major is refused with VERSION", f"rc={rc}")
    err = new_err()
    rc = get_api(1, 1, byref(bad), byref(err))
    check(rc == OK and bad.value == table_ptr.value, "a 1.1 request is served with the same table", f"rc={rc} {err_text(err)}")
    err = new_err()
    bad = c_void_p()
    rc = get_api(1, 2, byref(bad), byref(err))
    check(rc == VERSION and not bad.value, "a 1.2 request is refused with VERSION", f"rc={rc}")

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
    def op_desc(kind, rows=0, cols=0, heads=0, head_dim=0, flags=0, dtype=F32, aux=0, eps=0.0, scalar=0.0):
        d = OpDesc()
        d.struct_size = ctypes.sizeof(OpDesc)
        d.kind, d.flags, d.dtype, d.aux_dtype = kind, flags, dtype, aux
        d.rows, d.cols, d.heads, d.head_dim, d.eps, d.scalar = rows, cols, heads, head_dim, eps, scalar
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

    err = new_err()
    check(api.context_destroy(ctx, byref(err)) == OK, "context_destroy", err_text(err))
    return finish()


def finish():
    print(f"\n[{PASS} PASS / {FAIL} FAIL]")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
