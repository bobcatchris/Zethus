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


class ApiTable(ctypes.Structure):
    _fields_ = [("struct_size", c_uint32), ("abi_major", c_uint32), ("abi_minor", c_uint32),
                ("reserved", c_uint32)] + TABLE_FIELDS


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
    api = ctypes.cast(table_ptr, POINTER(ApiTable)).contents
    check(api.abi_major == 1 and api.abi_minor == 0, "the table declares ABI 1.0", f"{api.abi_major}.{api.abi_minor}")

    err = new_err()
    bad = c_void_p()
    rc = get_api(2, 0, byref(bad), byref(err))
    check(rc == VERSION, "a different ABI major is refused with VERSION", f"rc={rc}")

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

    err = new_err()
    check(api.context_destroy(ctx, byref(err)) == OK, "context_destroy", err_text(err))
    return finish()


def finish():
    print(f"\n[{PASS} PASS / {FAIL} FAIL]")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
