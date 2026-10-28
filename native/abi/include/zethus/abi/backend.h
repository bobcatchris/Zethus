/*
 * Zethus backend plugin ABI, version 1.0.
 *
 * A backend plugin is a shared library (zethus_backend_<name>.dll or libzethus_backend_<name>.so)
 * that exports exactly one symbol, zethus_backend_get_api. The host calls it with the ABI revision it
 * was built against and receives a table of function pointers.
 *
 * Rules every plugin and every host follows:
 *
 *   - Plain C. No C++ type, exception, RTTI object, allocator or STL container crosses this
 *     boundary, in either direction. The host and the plugin may use different compilers, different
 *     standard libraries and different CRTs.
 *   - Memory never changes owner. The caller owns every buffer it passes in (descriptors, error
 *     records, output structs). A plugin never returns a pointer the host must free, and keeps no
 *     pointer the host passed in once the call returns. The only pointer a plugin hands out is the
 *     function table from zethus_backend_get_api, which sits in static storage and stays valid for as
 *     long as the library stays loaded.
 *   - Every call returns a zethus_status. On a failure the callee fills the optional zethus_error record
 *     (bounded, caller owned, always NUL terminated) and leaves it untouched on success. A C++
 *     exception that reaches a plugin entry point is caught there and reported as
 *     ZETHUS_ERROR_INTERNAL; it never unwinds into the host.
 *   - Every struct that crosses the boundary starts with a uint32_t struct_size that the caller sets to
 *     sizeof() of the struct as it compiled it. Within one major version structs only grow at the end,
 *     so the callee accepts any struct_size >= the 1.0 size and ignores what it does not know.
 *   - Device memory is addressed by opaque 64-bit handles plus a byte offset, never by raw device
 *     pointers. The plugin validates the handle, the offset and the extent of every access.
 *   - A context (device, stream, vendor library handles) is single-threaded: calls on one context must
 *     be serialised by the caller. Different contexts may be used from different threads. The
 *     query functions that take no context are thread safe.
 *   - Work on a context is ordered on one stream. zethus_backend_api::buffer_download and
 *     zethus_backend_api::context_synchronize block until all earlier work on that context finished.
 *   - Creating a context is the first operation that may touch the vendor runtime (and so a GPU).
 *     zethus_backend_get_api, describe, the implementation queries and gemm_check never do.
 *
 * Revision rule: a change that keeps the layout of existing structs and the meaning of existing
 * functions bumps ZETHUS_ABI_VERSION_MINOR (new functions are appended to the table). Anything else bumps
 * ZETHUS_ABI_VERSION_MAJOR.
 */
#ifndef ZETHUS_ABI_BACKEND_H
#define ZETHUS_ABI_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZETHUS_ABI_VERSION_MAJOR 1u
#define ZETHUS_ABI_VERSION_MINOR 0u

#if defined(_WIN32)
#define ZETHUS_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define ZETHUS_EXPORT __attribute__((visibility("default")))
#else
#define ZETHUS_EXPORT
#endif

/* ------------------------------------------------------------------------------------------ status */

typedef int32_t zethus_status;

enum {
  ZETHUS_OK = 0,
  /* A descriptor, extent, offset or argument is malformed or inconsistent. */
  ZETHUS_ERROR_INVALID_ARGUMENT = 1,
  /* Well formed, but this backend or implementation does not do it. Never papered over with a fallback. */
  ZETHUS_ERROR_UNSUPPORTED = 2,
  ZETHUS_ERROR_OUT_OF_MEMORY = 3,
  /* The vendor runtime or library failed. zethus_error::vendor_api and vendor_code carry the details. */
  ZETHUS_ERROR_DEVICE = 4,
  /* The plugin does not implement the requested ABI revision. */
  ZETHUS_ERROR_VERSION = 5,
  /* A context or buffer handle is null, stale (already freed), or from another context. */
  ZETHUS_ERROR_INVALID_HANDLE = 6,
  ZETHUS_ERROR_CANCELLED = 7,
  /* A defect in the plugin, including a C++ exception caught at the boundary. */
  ZETHUS_ERROR_INTERNAL = 8,
  /* A named implementation does not exist. */
  ZETHUS_ERROR_NOT_FOUND = 9
};

#define ZETHUS_ERROR_MESSAGE_CAPACITY 256u
#define ZETHUS_VENDOR_API_CAPACITY 48u

typedef struct zethus_error {
  uint32_t struct_size;
  zethus_status status;
  /* The vendor's own code: hipError_t, rocblas_status, hipblasStatus_t, cudaError_t, cublasStatus_t. */
  int64_t vendor_code;
  /* The vendor entry point that failed, for example "rocblas_gemm_ex". Empty when not applicable. */
  char vendor_api[ZETHUS_VENDOR_API_CAPACITY];
  char message[ZETHUS_ERROR_MESSAGE_CAPACITY];
} zethus_error;

/* Prepares a record for use. Safe to call repeatedly. */
static inline void zethus_error_init(zethus_error* err) {
  size_t i;
  unsigned char* bytes = (unsigned char*)err;
  for (i = 0; i < sizeof(zethus_error); ++i) bytes[i] = 0;
  err->struct_size = (uint32_t)sizeof(zethus_error);
}

/* ------------------------------------------------------------------------------------------ dtypes */

/* Stable numeric codes. They are part of the ABI and of the host's tensor dtype enum. Never renumber. */
typedef int32_t zethus_dtype;

enum {
  ZETHUS_DTYPE_INVALID = 0,
  ZETHUS_DTYPE_F32 = 1,
  ZETHUS_DTYPE_F16 = 2,
  ZETHUS_DTYPE_BF16 = 3,
  ZETHUS_DTYPE_F64 = 4,
  ZETHUS_DTYPE_I8 = 5,
  ZETHUS_DTYPE_U8 = 6,
  ZETHUS_DTYPE_I16 = 7,
  ZETHUS_DTYPE_U16 = 8,
  ZETHUS_DTYPE_I32 = 9,
  ZETHUS_DTYPE_U32 = 10,
  ZETHUS_DTYPE_I64 = 11,
  ZETHUS_DTYPE_U64 = 12,
  ZETHUS_DTYPE_BOOL = 13,
  ZETHUS_DTYPE_F8_E4M3 = 14,
  ZETHUS_DTYPE_F8_E5M2 = 15
};

/* ------------------------------------------------------------------------------------------ handles */

typedef struct zethus_context zethus_context; /* opaque */
typedef uint64_t zethus_buffer;               /* opaque, 0 is never valid */

typedef struct zethus_buffer_ref {
  zethus_buffer buffer;
  uint64_t offset_bytes;
} zethus_buffer_ref;

/* ----------------------------------------------------------------------------------------- queries */

enum { ZETHUS_BACKEND_FLAG_DEVICE = 1u /* executes on an accelerator, not a host reference */ };

typedef struct zethus_backend_description {
  uint32_t struct_size;
  uint32_t flags;
  char name[32];             /* "hip", "cuda", "mock" */
  char vendor[32];           /* "amd", "nvidia", "reference" */
  char version[48];          /* the plugin's own version */
  char build_libraries[160]; /* vendor library versions the plugin was compiled against */
} zethus_backend_description;

#define ZETHUS_GEMM_MAX_COMBOS 16u

typedef struct zethus_gemm_type_combo {
  zethus_dtype a_type;
  zethus_dtype b_type;
  zethus_dtype c_type;
  zethus_dtype compute_type;
} zethus_gemm_type_combo;

enum { ZETHUS_GEMM_IMPL_FLAG_STRIDED_BATCH = 1u };

typedef struct zethus_gemm_impl_info {
  uint32_t struct_size;
  uint32_t flags;
  char name[48];    /* "rocblas_gemm_ex" */
  char library[48]; /* "rocblas" */
  uint32_t combo_count;
  uint32_t reserved;
  zethus_gemm_type_combo combos[ZETHUS_GEMM_MAX_COMBOS];
} zethus_gemm_impl_info;

typedef struct zethus_context_options {
  uint32_t struct_size;
  uint32_t flags; /* reserved, 0 */
  int32_t device_ordinal;
  int32_t reserved;
} zethus_context_options;

typedef struct zethus_context_info {
  uint32_t struct_size;
  uint32_t reserved;
  char device_name[128];
  char architecture[32];       /* "gfx1100", "sm_120", "host" */
  uint64_t total_memory_bytes;
  uint64_t free_memory_bytes;
  char runtime_version[32];    /* reported by the vendor runtime at run time */
  char library_versions[128];  /* reported by the vendor libraries at run time */
} zethus_context_info;

/* ------------------------------------------------------------------------------------------- GEMM */

/*
 * Row-major problem:  C[m x n] = alpha * op(A)[m x k] * op(B)[k x n] + beta * C
 *
 *   trans_a == 0: A is stored row-major as [m, k], lda >= k.
 *   trans_a == 1: A is stored row-major as [k, m], lda >= m, and op(A) is its transpose.
 *   trans_b == 0: B is stored row-major as [k, n], ldb >= n.
 *   trans_b == 1: B is stored row-major as [n, k], ldb >= k, and op(B) is its transpose.
 *   C is stored row-major as [m, n], ldc >= n.
 *
 * A linear layer y = x * W^T with W stored [out, in] is trans_a = 0, trans_b = 1, B = W.
 * With batch > 1 the members are stride_* elements apart (>= the extent of one member, so members
 * never overlap; C members may not overlap even when beta == 0). m, n, k and batch are all >= 1: a
 * zero-sized product is rejected, not guessed at. The plugin maps this to the vendor's
 * column-major interface by swapping the operands; the caller never sees that.
 *
 * alpha and beta are carried as doubles for every compute type. For an integer compute type they
 * must be integral and fit in int32. beta == 0 means C is write-only: its previous contents
 * (including NaN) are not read.
 */
enum {
  ZETHUS_TRANS_NONE = 0,
  ZETHUS_TRANS_TRANSPOSE = 1
};

typedef struct zethus_gemm_desc {
  uint32_t struct_size;
  uint32_t flags; /* reserved, 0 */
  int64_t m;
  int64_t n;
  int64_t k;
  int64_t batch;
  uint32_t trans_a;
  uint32_t trans_b;
  zethus_dtype a_type;
  zethus_dtype b_type;
  zethus_dtype c_type;
  zethus_dtype compute_type;
  int64_t lda;
  int64_t ldb;
  int64_t ldc;
  int64_t stride_a;
  int64_t stride_b;
  int64_t stride_c;
  double alpha;
  double beta;
  /*
   * Name of the implementation to run, from the backend's implementation list. NULL or "" selects the
   * first listed implementation that supports the problem. A named implementation that does not
   * support the problem fails with ZETHUS_ERROR_UNSUPPORTED; it is never replaced by another one.
   */
  const char* implementation;
} zethus_gemm_desc;

typedef struct zethus_gemm_report {
  uint32_t struct_size;
  uint32_t implementation_index;
  char implementation[48]; /* the implementation that actually ran */
} zethus_gemm_report;

/* ----------------------------------------------------------------------------------- function table */

typedef struct zethus_backend_api {
  uint32_t struct_size;
  uint32_t abi_major;
  uint32_t abi_minor; /* the revision this table implements; the host checks it against its own */
  uint32_t reserved;

  /* Static queries. No vendor runtime call, no device access, thread safe. */
  zethus_status (*describe)(zethus_backend_description* out, zethus_error* err);
  zethus_status (*gemm_implementation_count)(uint32_t* out_count, zethus_error* err);
  zethus_status (*gemm_implementation_info)(uint32_t index, zethus_gemm_impl_info* out, zethus_error* err);
  /* Validates the descriptor and reports whether some (or the named) implementation supports it.
     Checks everything that does not need device buffers: ZETHUS_OK, INVALID_ARGUMENT, UNSUPPORTED or
     NOT_FOUND. */
  zethus_status (*gemm_check)(const zethus_gemm_desc* desc, zethus_error* err);

  /* Contexts. context_create is the first call that may touch the vendor runtime. */
  zethus_status (*context_create)(const zethus_context_options* options, zethus_context** out, zethus_error* err);
  /* Frees every buffer still allocated on the context. Destroying a context twice is a handle error. */
  zethus_status (*context_destroy)(zethus_context* ctx, zethus_error* err);
  zethus_status (*context_info)(zethus_context* ctx, zethus_context_info* out, zethus_error* err);
  zethus_status (*context_synchronize)(zethus_context* ctx, zethus_error* err);

  /* Device buffers. A freed handle is never valid again, even if its storage is reused. */
  zethus_status (*buffer_alloc)(zethus_context* ctx, uint64_t size_bytes, zethus_buffer* out, zethus_error* err);
  zethus_status (*buffer_free)(zethus_context* ctx, zethus_buffer buffer, zethus_error* err);
  zethus_status (*buffer_upload)(zethus_context* ctx, zethus_buffer dst, uint64_t dst_offset_bytes,
                                 const void* src, uint64_t size_bytes, zethus_error* err);
  zethus_status (*buffer_download)(zethus_context* ctx, zethus_buffer src, uint64_t src_offset_bytes,
                                   void* dst, uint64_t size_bytes, zethus_error* err);

  /* Enqueues the product on the context's stream. Every extent is checked against the buffer sizes
     before the vendor library is called. report is optional. */
  zethus_status (*gemm_run)(zethus_context* ctx, const zethus_gemm_desc* desc, const zethus_buffer_ref* a,
                            const zethus_buffer_ref* b, const zethus_buffer_ref* c, zethus_gemm_report* report,
                            zethus_error* err);
} zethus_backend_api;

/*
 * The one symbol a plugin exports. abi_major must equal the plugin's major; abi_minor is the lowest
 * minor the host can work with and must not exceed the plugin's. On success *out points at a table in
 * static storage that stays valid while the library is loaded.
 */
typedef zethus_status (*zethus_backend_get_api_fn)(uint32_t abi_major, uint32_t abi_minor,
                                                   const zethus_backend_api** out, zethus_error* err);

#define ZETHUS_BACKEND_ENTRY_POINT "zethus_backend_get_api"

ZETHUS_EXPORT zethus_status zethus_backend_get_api(uint32_t abi_major, uint32_t abi_minor,
                                                   const zethus_backend_api** out, zethus_error* err);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ZETHUS_ABI_BACKEND_H */
