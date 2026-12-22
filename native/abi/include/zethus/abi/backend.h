/*
 * Zethus backend plugin ABI, version 1.24.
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
 *     (1.10 adds one thing outside that order: buffer_upload_async copies on a second stream, and the rules
 *     for it are in the block above the function table.)
 *   - Creating a context is the first operation that may touch the vendor runtime (and so a GPU).
 *     zethus_backend_get_api, describe, the implementation queries, gemm_check and op_check never do.
 *
 * Revision rule: a change that keeps the layout of existing structs and the meaning of existing
 * functions bumps ZETHUS_ABI_VERSION_MINOR (new functions are appended to the table). Anything else bumps
 * ZETHUS_ABI_VERSION_MAJOR.
 *
 * Revision history:
 *   1.0  contexts, buffers, GEMM.
 *   1.1  op_check and op_run: the element-wise and row-wise operations between the GEMMs of a transformer
 *        block (normalisation, bias, activation, softmax, head layout with RoPE, gated residual). New
 *        operations are new zethus_op_kind values and do not change the table again. Neither does a flag
 *        an operation gains later (SOFTMAX_ROWS OUTPUT_AUX): a backend that does not know it rejects the
 *        descriptor from op_check, which is how a host finds out what a plugin carries.
 *   1.2  What a convolutional decoder is made of: CONV (a cross-correlation over up to three spatial axes),
 *        DEPTH_TO_SPACE (the pixel shuffle of its upsampling blocks and of its last unpatchify), ADD, and the SILU
 *        flag of ROW_NORM. zethus_op_desc grew at its end by the geometry the two new shapes need; struct_size
 *        tells a backend whether the host sent those fields. The function table did not change.
 *   1.3  Six operations for the vocoder family of graphs: CONV_TRANSPOSE, SNAKE, CLAMP, MUL, SQRT and LOG. No layout
 *        moved.
 *   1.4  The two attention operations of the MiniMax H3 transformer: FLASH_ATTN (dense) and VEDA_SPARSE_ATTN (the keys
 *        of every query tile chosen by tables). zethus_op_desc grew at its end by the six fields their geometry needs
 *        (attn_batch ... attn_head_group); struct_size tells a backend whether the host sent them, and the 1.2
 *        geometry is still read by a descriptor that ends at ZETHUS_OP_DESC_SIZE_1_2. The function table did not
 *        change.
 *   1.5  The tile-order operations of the Veda module: GATHER_TILES and SCATTER_TILES (rows of the packed sequence
 *        moved into and out of tile order) and TRIP_POOL (the mean, maximum and minimum of every video tile). Only
 *        TRIP_POOL's sums are arithmetic. zethus_op_desc grew at its end by the five fields their geometry needs
 *        (veda_head_first ... veda_video_tiles); struct_size tells a backend whether the host sent them (they are
 *        read when it reaches ZETHUS_OP_DESC_SIZE_1_5), and a 1.4 descriptor is still read as it was. The function
 *        table did not change. (Kind 19 was left unassigned here; 1.8 took it.)
 *   1.6  DEQUANT_INT8, the decode of a quantized weight on the device: int8 values and one float32 scale per row become
 *        float32, bfloat16 or float16 weights in one operation, so a host streams a layer to the card as it lies in its
 *        checkpoint (a quarter of the bytes of float32, half of bfloat16) and never decodes it. It uses only the 1.1
 *        fields of zethus_op_desc, so the descriptor and the function table did not change.
 *   1.7  TILE_SCORES, the Veda predictor's scores on the device: the pooled features of the video tiles (what TRIP_POOL writes)
 *        and the layer's bf16 predictor weights (what DEQUANT_INT8 writes) become the score of every pair of tiles, the numbers
 *        the next sparse attention's selection is made from, so a host never computes them. It reads the 1.1 fields and
 *        veda_video_tiles of the 1.5 layout, so the descriptor and the function table did not change.
 *   1.8  SCATTER_GATED (kind 19), the return of FastH3 Omni's VSA attention to the packed rows: the fine attention output of
 *        a tile plus the coarse branch of that tile times the trained gate of the row, in one pass. It is SCATTER_TILES with
 *        the gate, reads the 1.5 fields as SCATTER_TILES does, and changes no layout and no table entry.
 *   1.9  The two ends of a W8A8 linear layer, the product the engine's int8 layers are made of: ROTATE_QUANT_INT8 (kind 25), the
 *        ConvRot rotation of an activation and its quantization to int8 with one scale per row, and DEQUANT_ACC (kind 26), the
 *        int32 accumulators of the int8 product scaled by the row's and the column's scale into the output type. The product between
 *        them is the GEMM of 1.0 over I8 x I8 -> I32, so a layer is never decoded to float weights: the int8 rows of the checkpoint
 *        stay as they are on the card. Both use the 1.1 fields of zethus_op_desc, so the descriptor and the function table did not
 *        change.
 *   1.10 Uploads that overlap the work on the stream, for a host that streams the weights of the next block of a model to the card
 *        while the current block computes: context_mark (a token for the work queued so far), buffer_upload_async (a copy on a
 *        second stream, ordered after a mark, whose source is read before the call returns) and context_fence_uploads (what is queued
 *        afterwards on the compute stream waits for the copies). Three entries appended to the function table. A backend with one
 *        stream satisfies the rules by making the copy at once, so the mock and any plugin built on the shared kit need no device code.
 *   1.11 HEAD_ROPE (kind 27), what a query or key head of the MiniMax H3 attention goes through after its projection: the RMS norm
 *        with a learned weight and the partial rotary embedding of its leading channels, in one pass over the tensor instead of the
 *        six the chain of ROW_NORM, GEMM against an exchange matrix, MUL, MUL and ADD takes. The roundings of that chain (every
 *        intermediate result in the type of the activations) are part of its definition, so a host that has the chain and one that has
 *        the operation get the same values. It uses the 1.1 fields of zethus_op_desc, so the descriptor and the function table did
 *        not change. A host that finds the kind Unsupported runs the chain.
 *   1.12 SWIGLU_ACC (kind 28), the activation of a gated feed-forward whose two halves are W8A8 products: the int32 sums of the gate
 *        and of the value rows are scaled (DEQUANT_ACC twice), the gate goes through SILU and the two are multiplied, in one pass over
 *        the two accumulators instead of the four the chain takes over matrices of the activation type. The roundings of the chain are
 *        part of its definition, as in 1.11. It uses the 1.1 fields of zethus_op_desc, so the descriptor and the function table did
 *        not change. A host that finds the kind Unsupported runs the chain.
 *   1.13 VSA_SELECT (kind 29), the tile selection of FastH3 Omni's VSA attention on the device: of the float32 tile scores the pooled means
 *        leave, the key tiles every video query tile keeps (the best `keep` of each region, ties to the lower tile), written into the
 *        selection table VEDA_SPARSE_ATTN reads. A host that has to select on its own downloads the scores of every chunk of heads,
 *        waits for the device to reach them, selects and uploads the table, so the card idles for all of it; with the operation the
 *        selection is queued like any other and the host never waits for it. It is a comparison and a copy, so every backend selects the
 *        same tiles for the same scores. It uses heads and cols of the 1.1 layout and veda_video_tiles of the 1.5 layout, so the
 *        descriptor and the function table did not change. A host that finds the kind Unsupported selects on the host.
 *   1.14 CONVERT_ROWS (kind 30), a matrix taken from one storage type to another (float32 and bfloat16), with an optional affine step per
 *        column on the way (x * factor + shift, two float32 operations): what a host does on its own processor for the rows that cross
 *        between the type of the activations and float32, by downloading them, converting them and uploading them again, while the
 *        card idles for all of it (the embeddings of the H3 transformer on their way into the residual stream, and the normalised rows
 *        of its head on their way into the float32 head with the modulation applied). With the operation the conversion is queued like
 *        any other and the host never waits for it. Every output element is one rounding of a value that is a function of its own
 *        element, so every backend returns the same bits. It uses the 1.1 fields of zethus_op_desc, so the descriptor and the function
 *        table did not change. A host that finds the kind Unsupported converts on its own.
 *   1.15 DEQUANT_Q6_K (kind 31), the decode of a GGUF Q6_K weight on the device: the 210-byte blocks of 256 weights
 *        (low nibbles, high bit pairs, sixteen int8 sub-block scales and one fp16 super-block scale) become the dense
 *        weight the GEMMs read, without the blocks ever being expanded on the host and uploaded. It is DEQUANT_INT8's
 *        sibling for the GGUF format: the product is formed in float32 exactly as ggml defines it ((d * sc) * (q - 32),
 *        no fused multiply-add) and rounded once to the output type, so every backend returns the same bits and a layer
 *        decoded on a device is the layer a host decode would have uploaded. It uses the 1.1 fields of zethus_op_desc,
 *        so the descriptor and the function table did not change. A host that finds the kind Unsupported decodes on
 *        its own (zethus/formats/gguf.hpp is that computation).
 *   1.16 context_memory, what a context holds on the device, counted by the plugin itself: the bytes live now, the most there have been
 *        at once, and how many allocations and releases it has made. A host that wants to know what a model or a plan really occupies
 *        otherwise has the sizes it asked for, taken on trust, or the free memory of the whole card, which counts every process. One
 *        entry appended to the function table and one bit on describe's flags (ZETHUS_BACKEND_FLAG_MEMORY_COUNTERS), so a host reads
 *        whether a backend counts without making a context. A backend that does not count answers ZETHUS_ERROR_UNSUPPORTED and
 *        writes nothing: a zero is never how it says so. The rules are in the block above the function table.
 *   1.17 FLASH_ATTN takes heads of 64 channels as well as 128 (the video VAE's: 32 heads of 64): head_dim 64, with the scale
 *        log2(e) / sqrt(64), and q, k, v and out as [rows, heads, 64] at the row stride. Nothing else about the operation changed (the
 *        same bf16 products, float32 sums, exp2 and one rounding of the output), and VEDA_SPARSE_ATTN stays on heads of 128. It uses the
 *        fields it always did, so the descriptor and the function table did not change. A backend that predates 1.17, or one whose
 *        kernels are written for 128 only, answers UNSUPPORTED to head_dim 64 as it always has (the descriptor is well formed), which a
 *        host reads as "run the unfused attention", never as a wrong result.
 *   1.18 DEQUANT_NVFP4 (kind 32), the decode of an NVFP4 weight on the device (ComfyUI's `comfy_quant` {"format": "nvfp4"}): two 4-bit E2M1
 *        codes to a byte, one E4M3 scale to every 16 values of a row stored in cuBLAS's swizzled 128 x 4 tiles, and the tensor's own scale
 *        in the descriptor's scalar, become the dense weight the GEMMs read, without the weight ever being expanded on the host and
 *        uploaded (a quarter of the bytes cross the bus). It is DEQUANT_Q6_K's sibling for the NVFP4 format: every product is formed in
 *        float32 in the order the specification gives and rounded once to the output type, so every backend returns the same bits and a
 *        layer decoded on a device is the layer a host decode would have uploaded. It uses the 1.1 fields of zethus_op_desc (rows, cols,
 *        dtype and scalar), so the descriptor and the function table did not change. A host that finds the kind Unsupported decodes on
 *        its own (zethus/formats/nvfp4.hpp is that computation).
 *   1.19 QUANT_NVFP4 (kind 33) and GEMM_NVFP4 (kind 34), the product of an NVFP4 layer on the card's 4-bit matrix units without the weight ever
 *        being decoded: QUANT_NVFP4 rounds an activation to NVFP4 (ComfyUI's quantize_nvfp4: a per-tensor scale from the largest magnitude,
 *        one E4M3 scale per 16 values in cuBLAS's swizzled tiles, E2M1 codes) and GEMM_NVFP4 multiplies two such operands (the activation and
 *        the layer's own codes and scales, as the checkpoint stores them), accumulating in float32 and applying one alpha, the product of the
 *        two tensor scales, which QUANT_NVFP4 leaves on the device. The two operations use the 1.1 fields of zethus_op_desc only (GEMM_NVFP4
 *        keeps its output width in `heads`), so the descriptor and the function table did not change. QUANT_NVFP4 is held to the bit like the
 *        decodes; GEMM_NVFP4 is not (the sums of a matrix unit differ from a host's in their order). A backend without the 4-bit units answers
 *        Unsupported to both, which a host reads as "decode the weight with DEQUANT_NVFP4 and use the GEMM": the result is the same product of
 *        the 4-bit weight with a bfloat16 activation instead of a 4-bit one.
 *   1.20 DEQUANT_W4A8 (kind 35), the decode of a W4A8 weight on the device (`comfy_quant` {"format": "asym_w4a8_int8"}): two 4-bit indices to a
 *        byte, the layer's own sixteen-entry codebook and one E4M3 scale to every 16 values of a row become the layer's int8 rows, the operand
 *        of the integer matrix units, without the rows ever being expanded on the host and uploaded (half the bytes of an int8 layer cross the
 *        bus). Every product is one float32 multiplication rounded once, to the nearest integer with ties to even, and clamped to +-127, so
 *        every backend returns the same bytes and a layer decoded on a device is the layer a host decode would have uploaded. What follows the
 *        decode is the W8A8 layer's own path (ROTATE_QUANT_INT8, the integer product and DEQUANT_ACC, the per-channel scale being the column
 *        scale). It uses the 1.1 fields of zethus_op_desc (rows, cols, dtype and aux_dtype), so the descriptor and the function table did not
 *        change. A host that finds the kind Unsupported decodes on its own (zethus/formats/w4a8.hpp is that computation).
 *   1.21 ROW_NORM L2_CLAMP, the Wan causal VAE's normalization: eps floors the L2 denominator, not an additive
 *        epsilon in the mean of squares. No descriptor layout or function table change. (Numbered 1.17 on the
 *        AMD line before the CUDA line's 1.17-1.20 above; renumbered in the merge, flag bit unchanged.)
 *   1.22 DIV_ROWS (kind 36), literal float32 per-column division, and FINITE_ROWS (kind 37), device row-finite
 *        metadata. No descriptor layout or function table change. (Numbered 1.18 with kinds 32/33 on the AMD
 *        line; renumbered in the merge because kinds 32-35 went to the NVFP4/W4A8 series above.)
 *   1.23 CONV REFLECT_AXIS0/1/2, the mirror-at-the-edge padding a VAE encoder's reflect pad asks for; refused
 *        together with the REPLICATE bit of the same axis. No descriptor layout or function table change.
 *        (Numbered 1.19 on the AMD line; renumbered in the merge, flag bits unchanged.)
 *   1.24 Q4_K_GEMV (kind 38), a fused device matvec over a GGUF Q4_K weight: the 144-byte blocks stay
 *        packed in device memory and are dequantized on the fly inside the dot product. This is the
 *        Prompt+ decoder's device path; a backend that predates 1.24 answers Unsupported and the host
 *        falls back to its scalar loop. No descriptor layout or function table change.
 *   1.25 Q6_K_GEMV (kind 39), the same fused device matvec over a GGUF Q6_K weight: the 210-byte blocks
 *        stay packed in device memory. This is the Prompt+ decoder's output head, which is Q6_K in the
 *        checkpoint even though the body is Q4_K. No descriptor layout or function table change.
 *   1.27 step graph (table entries, below): op_run calls between graph_begin and graph_end record
 *        instead of execute; graph_play submits the recorded run as one scheduling unit. This is the
 *        Prompt+ decoder's one-submission-per-step (§4.2). A backend without them answers Unsupported
 *        from graph_begin and the host runs the sequence directly.
 *
 *   1.26 Q4_K_GEMM (kind 40), Q6_K_GEMM (kind 41) and SILU_MUL (kind 42): the batch of the Prompt+
 *        decoder's device path. The GEMMs are the 1.24/1.25 matvecs over a batch of T activation
 *        vectors (the batch rides in the descriptor's heads field), so one prefill submits one op per
 *        projection instead of one per position; SILU_MUL is the MLP's elementwise gate. Kinds
 *        43-46 are the Prompt+ (Qwen3.5 GDN) decoder's fused stage kernels: GDN_CONV and GDN_HEADS
 *        run the recurrent layer's conv/norm/scan/norm-gate over T positions, ATTN_PREP and
 *        ATTN_CORE its QK-norm/RoPE/KV-append and causal attention. All F32 only, no descriptor
 *        layout or function table change.
 *   1.29 QWEN_ATTN_PREP gains the ZETHUS_QWEN_ATTN_MROPE flag: the Qwen3.5 text decoder's interleaved
 *        mrope (mrope_section [11, 11, 10]) for a prompt that carries an image, where a row's rope
 *        position is no longer its KV row. With the flag the pos buffer is F32 [2 + 3 * rows]: pos[0]
 *        is the call's first KV row (as without it) and every row's (t, h, w) rope position follows at
 *        pos[2 + 3 * t + 0..2]. No descriptor layout or function table change.
 */
#ifndef ZETHUS_ABI_BACKEND_H
#define ZETHUS_ABI_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZETHUS_ABI_VERSION_MAJOR 1u
#define ZETHUS_ABI_VERSION_MINOR 29u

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

enum {
  ZETHUS_BACKEND_FLAG_DEVICE = 1u,          /* executes on an accelerator, not a host reference */
  ZETHUS_BACKEND_FLAG_MEMORY_COUNTERS = 2u  /* ABI 1.16: context_memory answers with the plugin's own counters; clear, it is UNSUPPORTED */
};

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

/* ABI 1.16, written by context_memory (what the counters count, and what they do not, is in the block above the function table). A caller
   sets struct_size to at least ZETHUS_CONTEXT_MEMORY_SIZE_1_16; a later revision may append fields, and a callee writes only the ones it
   knows. */
#define ZETHUS_CONTEXT_MEMORY_SIZE_1_16 40u

typedef struct zethus_context_memory {
  uint32_t struct_size;
  uint32_t reserved;    /* written 0 */
  uint64_t live_bytes;  /* held now */
  uint64_t peak_bytes;  /* the most live_bytes has been since the context was created: never reset, never below live_bytes */
  uint64_t allocations; /* successful allocations since the context was created */
  uint64_t frees;       /* successful releases since the context was created */
} zethus_context_memory;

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

/* ------------------------------------------------------------------------------ operations (ABI 1.1) */

/*
 * The element-wise and row-wise operations that sit between the GEMMs of a transformer block. One
 * descriptor type and one run call; the descriptor names the operation. A backend that does not know a
 * kind, or a flag, dtype or extent combination, answers ZETHUS_ERROR_UNSUPPORTED from op_check and from
 * op_run, and never substitutes another operation. New operations are new kind values, so they do not
 * change the function table.
 *
 * Rules that hold for every operation:
 *   - Tensors are dense and row-major, with no padding between rows (the two attention operations of 1.4 say
 *     otherwise of their own tensors, below). Activation tensors (x, y, a) have
 *     the type `dtype` (the one exception is y of SOFTMAX_ROWS with OUTPUT_AUX, below). Vectors and
 *     tables (weight, scale, shift, bias, gate, cos, sin) have the type `aux_dtype`, which is 0
 *     (ZETHUS_DTYPE_INVALID) for an operation that takes none, and a valid dtype for one that does.
 *     Every operation accepts F32 and BF16 for both; F16 is optional.
 *   - Arithmetic is carried out in float32 whatever the storage types. Each output element is rounded
 *     once, to the type of the output, to nearest even. Row sums (mean of squares, the softmax
 *     denominator) are accumulated in float32 or wider; the order of accumulation is the backend's.
 *   - Buffers are passed to op_run in the order the operation lists them, as zethus_buffer_ref values;
 *     the count must match exactly. Every extent is checked against its buffer before the vendor
 *     runtime is asked to do anything.
 *   - The written buffer (y) may not overlap any other buffer of the call, except where an operation
 *     says y may be x. "May be x" means the same buffer at the same offset: the operation then runs in
 *     place. Any other overlap is rejected.
 *   - rows, cols, heads and head_dim are >= 1 where an operation uses them and 0 where it does not (eps and
 *     scalar are 0 where unused). A backend whose kernels index with 32 bits answers UNSUPPORTED for a tensor
 *     of more than 2^31 - 1 elements; it does not split the work behind the caller's back.
 *   - eps and scalar are finite. They are rounded to float32 before use.
 *
 * ROW_NORM       rows x cols. Buffers: x, y, then weight, scale and shift in that order, each present
 *                only when its flag is set. x and y are [rows, cols]; weight, scale, shift are [cols].
 *                  v = x
 *                  RMS:     v = v * (1 / sqrt(mean over the row of x^2 + eps)), eps >= 0
 *                  L2_CLAMP: v = (x / max(sqrt(sum over the row of x*x), eps)) * sqrt(cols)     (ABI 1.21)
 *                            eps > 0 after rounding to float32; mutually exclusive with RMS.
 *                            eps floors the denominator, not its square, and is never added. The quotient,
 *                            sqrt(cols) multiplication and WEIGHT multiplication round separately in float32.
 *                  WEIGHT:  v = v * weight[c]
 *                  SCALE:   v = v * scale[c], or v * (1 + scale[c]) with SCALE_PLUS_ONE
 *                  SHIFT:   v = v + shift[c]
 *                  SILU:    v = v * sigmoid(v)                                              (ABI 1.2)
 *                  y = v
 *                SCALE_PLUS_ONE without SCALE is rejected, and so is a descriptor with no flag at all
 *                (it would be a copy). y may be x.
 * BIAS_ADD       rows x cols. Buffers: x, y, bias. y = x + bias[c]. bias is [cols]. y may be x.
 * GELU_TANH      rows x cols. Buffers: x, y. y = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))). y may be x.
 * SOFTMAX_ROWS   rows x cols. Buffers: x, y. y[r,c] = exp(x[r,c] - m) / sum over c of exp(x[r,c] - m), with
 *                m the maximum of row r. y may be x. With OUTPUT_AUX the type of y is aux_dtype instead of
 *                dtype: the scores of an attention stay float32 and the probabilities leave in the type the next
 *                product reads, each rounded once. y may be x only when the two types are the same.
 * HEADS_SPLIT    rows = tokens T, heads H, head_dim D; cols is 0. Buffers: x, y, then cos and sin when
 *                ROPE_SPLIT is set (D even). x is [T, H*D], y is [H, T, D], cos and sin are [H, T, D/2].
 *                  y[h,t,i] = x[t, h*D + i]
 *                With ROPE_SPLIT, for i < D/2, a = x[t, h*D + i] and b = x[t, h*D + D/2 + i]:
 *                  y[h,t,i]       = a * cos[h,t,i] - b * sin[h,t,i]
 *                  y[h,t,i + D/2] = b * cos[h,t,i] + a * sin[h,t,i]
 *                y may not be x.
 * HEADS_MERGE    rows = tokens T, heads H, head_dim D; cols is 0. Buffers: x, y, then gate when GATE is
 *                set. x is [H, T, D], y is [T, H*D], gate is [T, H].
 *                  y[t, h*D + i] = x[h,t,i]                                    or, with GATE,
 *                  y[t, h*D + i] = x[h,t,i] * scalar * sigmoid(gate[t,h])
 *                y may not be x.
 * GATED_RESIDUAL rows x cols. Buffers: x, a, gate, y. x, a and y are [rows, cols]; gate is [cols].
 *                y = x + a * gate[c]. y may be x, and may not be a.
 *
 * ABI 1.2. The two operations below carry their geometry in the fields that 1.2 appended to zethus_op_desc
 * (extent, channels_in, channels_out, groups, kernel, stride, dilation, pad_before, pad_after); rows, cols, heads
 * and head_dim are 0 for them. A descriptor whose struct_size ends before those fields is rejected for them: a
 * host that does not send the geometry cannot ask for these operations. Axis 0 is the frames of a video (1 for
 * anything that has none), axis 1 the rows and axis 2 the columns; a one- or two-dimensional operation is the
 * same one with extent 1, kernel 1, stride 1 and no padding on the axes it does not use. Tensors are channels
 * last, one sample: [E0, E1, E2, C] row-major.
 *
 * ADD            rows x cols. Buffers: x, a, y. x, a and y are [rows, cols]. y = x + a. y may be x, and may not be a.
 * DEPTH_TO_SPACE The pixel shuffle of a decoder's upsampling blocks and of its last unpatchify. extent is the input's
 *                [E0, E1, E2], channels_out is C and stride is the block [S0, S1, S2] one input position expands to;
 *                channels_in is C * S0 * S1 * S2, the other geometry fields are 0. Buffers: x, y. x is [E0, E1, E2,
 *                channels_in]; y is [E0*S0 - d, E1*S1, E2*S2, C], where d is 1 with DROP_FIRST (the first slice of
 *                axis 0 of the result is dropped, as the video upsamplers do after doubling the frame count; E0*S0
 *                must then be at least 2) and 0 without. With t, h, w a position of x and a, b, g the offsets inside
 *                the block along axes 0, 1, 2:
 *                  y[t*S0 + a - d, h*S1 + b, w*S2 + g, c] = x[t, h, w, ((c*S0 + a)*S1 + b)*S2 + g]
 *                and with WIDTH_FIRST (the channel order of an unpatchify, the width offset before the height offset):
 *                  y[t*S0 + a - d, h*S1 + b, w*S2 + g, c] = x[t, h, w, ((c*S0 + a)*S2 + g)*S1 + b]
 *                Data movement only: every result is a value of the input, whatever the type. y may not be x.
 * CONV           A cross-correlation, in the sense of a deep-learning library's convolution. extent is the input's
 *                [E0, E1, E2], channels_in is Cin, channels_out is Cout, groups divides both, kernel [K0, K1, K2],
 *                stride, dilation (all >= 1), pad_before and pad_after (>= 0) per axis. Buffers: x, y, weight, then
 *                bias with BIAS. x is [E0, E1, E2, Cin]; weight is [Cout, K0, K1, K2, Cin / groups] with the input
 *                channels contiguous, and has the type aux_dtype like the bias [Cout]; y is [O0, O1, O2, Cout] with
 *                  O_a = (pad_before_a + E_a + pad_after_a - dilation_a * (K_a - 1) - 1) / stride_a + 1
 *                (integer division; every O_a must be at least 1). With p = (p0, p1, p2) an output position, k a tap, ci
 *                an input channel of the group of co (the group is co / (Cout / groups)):
 *                  y[p, co] = bias[co] + sum over k and ci of weight[co, k, ci] * xp[p_a * stride_a + k_a * dilation_a - pad_before_a, ..., ci]
 *                where xp is x extended past its edges along each axis: with zeros, with REPLICATE_AXIS<a> with the
 *                nearest element of that axis (a temporal convolution that repeats the first and the last frame, a
 *                spatial one that pads with zeros), or, from ABI 1.23, with REFLECT_AXIS<a> mirrored about that axis's
 *                edge (-1 reads 1, -2 reads 2, E reads E-2, E+1 reads E-3; a pad that reaches past the mirrored half is
 *                refused). REPLICATE and REFLECT are refused together on one axis. Products are float32 and so is the
 *                sum, or wider (the order of accumulation is the backend's); the bias joins the sum before the one
 *                rounding. y may overlap no other buffer.
 *
 * ABI 1.3. Six operations for the vocoder family of graphs (a transposed convolution, the Snake activation and the
 * pointwise steps of a mel spectrogram). CONV_TRANSPOSE carries its geometry in the 1.2 fields like CONV; the rest
 * are rows x cols operations. A backend that predates 1.3 answers Unsupported for all six, which the caller reads
 * as "this backend cannot run that graph", never as a wrong result.
 *
 * CONV_TRANSPOSE The transposed cross-correlation (a deep-learning library's ConvTranspose). extent is the input's
 *                [E0, E1, E2], channels_in is Cin, channels_out is Cout, groups divides both, kernel [K0, K1, K2],
 *                stride (the upsampling factor), dilation (all >= 1), and pad_before / pad_after are the amounts
 *                cropped from the two ends of the result (a symmetric library padding p is pad_before =
 *                pad_after = p on that axis). Buffers: x, y, weight, then bias with CONV_TRANSPOSE_BIAS. x is
 *                [E0, E1, E2, Cin]; weight is [Cin, K0, K1, K2, Cout / groups] with the output channels of a group
 *                contiguous, and has the type aux_dtype like the bias [Cout]; y is [O0, O1, O2, Cout] with
 *                  O_a = (E_a - 1) * stride_a + dilation_a * (K_a - 1) + 1 - pad_before_a - pad_after_a
 *                (every O_a must be at least 1). Every input position i and tap k lands on the output position
 *                p_a = i_a * stride_a + k_a * dilation_a - pad_before_a; in the gather form used here, an output
 *                position p and a tap k meet when (p_a + pad_before_a - k_a * dilation_a) is an exact multiple of
 *                stride_a (negative multiples included) whose quotient i_a names an input position:
 *                  y[p, co] = bias[co] + sum over such k and over ci of weight[ci, k, co - group * (Cout / groups)]
 *                             * x[i, ci]
 *                with ci ranging over the input channels of co's group (the group is co / (Cout / groups), as in
 *                CONV). With REPLICATE_AXIS<a>, a quotient outside the axis (on either side) reads its nearest
 *                edge element instead of contributing nothing: that is the composed form of a library that pads
 *                its input with repeated edges, scatters it and crops the result, which is how the anti-aliased
 *                resamplers of a vocoder are built. Products and the sum follow CONV's rule. y may overlap no
 *                other buffer.
 * SNAKE          rows x cols. Buffers: x, y, alpha, beta (the two vectors have the type aux_dtype, [cols]).
 *                  y[r, c] = x[r, c] + sin(alpha[c] * x[r, c])^2 * beta[c]
 *                The caller folds whatever parameterisation its checkpoint stores into alpha and beta (for the
 *                log-scale SnakeBeta of the vocoder: alpha = exp(a) and beta = 1 / (exp(b) + eps)), so the
 *                operation itself is this one formula. y may be x.
 * CLAMP          rows x cols. Buffers: x, y. eps is the lower bound and scalar the upper bound (both finite,
 *                eps <= scalar). y[r, c] = min(max(x[r, c], eps), scalar). A NaN input stays NaN. y may be x.
 * MUL            rows x cols. Buffers: x, a, y. y = x * a, element by element. y may be x, and may not be a.
 * SQRT           rows x cols. Buffers: x, y. y = sqrt(x); a negative input gives a NaN. y may be x.
 * LOG            rows x cols. Buffers: x, y. y = log(x), the natural logarithm; a zero input gives -infinity and
 *                a negative one a NaN. y may be x.
 *
 * ABI 1.4. The two attention operations of the MiniMax H3 transformer. They use rows, heads, head_dim and scalar, and
 * the fields that 1.4 appended to zethus_op_desc (attn_batch, attn_key_rows, attn_row_stride, attn_index_head_stride,
 * attn_index_query_stride, attn_head_group); cols and eps are 0, and so is every 1.2 geometry field. A descriptor whose
 * struct_size ends before the 1.4 fields is rejected for them: a host that does not send the geometry cannot ask for
 * these operations. A backend that predates 1.4 answers Unsupported for both, which the caller reads as "this backend
 * cannot run that graph", never as a wrong result. They are bf16 operations on heads of 128 (FLASH_ATTN also on heads of 64 since 1.17): any
 * other dtype or head_dim is answered with Unsupported (well formed, but not what the kernels are written for), not as an invalid descriptor.
 *
 * Two things differ from the operations above, and both are the point of them. First, rows of q, k, v and out are not
 * packed: attn_row_stride is the distance, in elements, between two consecutive rows of each of the four (0 means
 * heads * head_dim, which is the dense layout), and otherwise at least heads * head_dim, so a projection that leaves q,
 * k and v side by side in one wider row is read where it lies. A row holds the heads one after the other, 128 elements
 * each (head_dim each, 128 or, for FLASH_ATTN since 1.17, 64): element (row r, head h, channel d) of a tensor is at r * stride + h * head_dim + d. Second, `scalar` is not the scale
 * of the scores but the factor a raw q.k product is multiplied by before the base-2 exponential, log2(e) / sqrt(head_dim)
 * for an ordinary softmax attention (0.12751743082459868 for head_dim 128, which is LOG2E / 128 ** 0.5 as the reference
 * computes it in double); it is finite and above 0, and it is rounded to float32 once. The caller computes it, so that
 * every backend multiplies by the same float32 the reference does.
 *
 * Each operation takes a scratch buffer, vt_scratch: the transposed copy of v that its kernels read as an operand. It
 * belongs to the call (its contents on return are unspecified, it may not overlap any other buffer, and it is the
 * caller's to allocate so that the memory is accounted for where the weights and activations are).
 *
 * FLASH_ATTN     Dense attention over whole sequences. rows = Sq (the query rows of one sequence), attn_key_rows = Sk
 *                (its key and value rows), attn_batch = B (the sequences), heads = H, head_dim = 128, or 64 (ABI 1.17; the
 *                scale is then log2(e) / 8, and the rows of q, k, v and out are H heads of 64); all >= 1.
 *                attn_index_head_stride and attn_index_query_stride are 0 (it has no tables); attn_head_group is as below.
 *                aux_dtype is 0. Buffers: q, k, v, out, vt_scratch.
 *                  q, out       B sequences of Sq rows, sequence b starting at row b * Sq
 *                  k, v         B sequences of Sk rows, sequence b starting at row b * Sk
 *                  vt_scratch   [B, H, head_dim, Sk rounded up to a multiple of 64], bf16
 *                With s[i, j] = the sum over d of q[i, d] * k[j, d] (bf16 products, float32 sum), m[i] the maximum over j of
 *                scale * s[i, j], and p[i, j] = exp2(scale * s[i, j] - m[i]) / the sum over j of exp2(scale * s[i, j] - m[i]):
 *                  out[i, :] = the sum over j of p[i, j] * v[j, :]            (per sequence and head)
 *                Accumulation is float32. The order of accumulation, and the rounding of the probabilities to bf16 between
 *                the two products, are the backend's, so the result agrees with the exact one to bf16 resolution and is
 *                not bit-identical across backends (VEDA_SPARSE_ATTN is held to a reference's bits, below). out is
 *                rounded once, to nearest even, and may overlap no other buffer.
 *
 * VEDA_SPARSE_ATTN  Block-sparse self attention over tiles of 128 rows. The sequence is padded into whole tiles: rows = S, a
 *                multiple of 128 and so T = S / 128 tiles, and T is at most 256; heads = H, head_dim = 128; attn_batch and
 *                attn_key_rows are 0 (one sequence, whose keys are its own rows). The real rows of a tile are a prefix of
 *                it, and the caller has zeroed the rest of q, k and v there. aux_dtype is I32, the type of the three
 *                tables. Buffers: q, k, v, out, vt_scratch, index, count, valid.
 *                  q, k, v, out   [S, rows of H * 128 at the stride], bf16
 *                  vt_scratch     [H, 128, S], bf16
 *                  index          I32; row (h, t) starts at h * attn_index_head_stride + t * attn_index_query_stride and holds
 *                                 the key tiles that query tile t of head h keeps
 *                  count          I32 [H, T]: how many entries of that row are used
 *                  valid          I32 [T]: the real rows of every tile, 0 to 128
 *                The table's layout is given by two strides, in elements. Q = attn_index_query_stride (0 means T) is the
 *                distance between two rows of one head's table, G = attn_index_head_stride (0 means T * Q) the distance
 *                between two heads' tables, so 0 and 0 is the dense [H, T, T] table; any positive pair is read as given
 *                (an interleaved [T, H, T] table is G = T, Q = H * T). A row may be R = min(Q, T) entries long: count[h, t] is
 *                at most R, and index holds at least (H - 1) * G + (T - 1) * Q + R elements.
 *                attn_head_group, 0 or more, is how many heads a backend sweeps together to keep their tiles in cache (both
 *                operations take it); 0 leaves it to the backend, and no value changes the result.
 *                The entries of a used row are ascending, distinct key tiles in [0, T), none of them with valid 0.
 *                The keys of query tile t of head h are the first count[h, t] tiles of its row, and of each such tile k its
 *                first valid[k] rows (the rest of the tile is padding, masked as if its score were -infinity). The scores, the
 *                running maximum, the exp2 and the row sum are FLASH_ATTN's, taken over those keys only, in the order the row
 *                lists the tiles and 32 keys at a time. out[i, :] is rounded once, to nearest even.
 *                The rows of a tile past valid[t] are not defined by this operation and never read. An entry outside [0, T), or
 *                a count above R, never makes a backend read outside a buffer of the call: the result for that tile is
 *                unspecified.
 *                The arithmetic is not left to the backend. The tiles the next layer keeps are a discrete top-k of what this
 *                operation produced, so a result that differs in a last bit changes later selections, and a latent that
 *                has gone through fifty layers of them is no longer the reference's. The operation is therefore defined by
 *                backend/engine/models/minimax_h3/veda/sparse_bf16.py (bf16 operands into matrix-core dot products with
 *                float32 accumulation, the scale as one separately rounded float32 multiply, exp2, the bf16 probability
 *                matrix, acc / l with an IEEE division), and a DEVICE backend (ZETHUS_BACKEND_FLAG_DEVICE) answers with
 *                that reference's own bits on the same matrix hardware, or answers Unsupported: it is never approximated
 *                on a device. A device kernel built for it must not contract the scale multiply into a fused
 *                multiply-add (-ffp-contract=off). A host reference (a backend without that flag) follows the same
 *                structure and rounding points but cannot reproduce a matrix core's accumulation, which is not a
 *                correctly rounded sum, so it agrees with the reference to about 1e-4 relative L2 and is good for what
 *                the CPU tests and a parity run on the host need, not for bit identity. out may overlap no other buffer.
 *
 * ABI 1.5. The tile-order operations of the Veda module. VEDA_SPARSE_ATTN works on a copy of the packed sequence in which the
 * rows of every tile of 128 lie together; GATHER_TILES and SCATTER_TILES move the sequence into that order and back, and
 * TRIP_POOL pools the tiles the predictor scores. Of the three only TRIP_POOL's sums are arithmetic. They use rows, heads,
 * head_dim, dtype, aux_dtype and the fields that 1.5 appended to zethus_op_desc (veda_head_first, veda_tile_slots,
 * veda_row_stride, veda_out_stride, veda_video_tiles); cols, eps, scalar and flags are 0, and so is every 1.2 geometry field
 * and every 1.4 attention field. A descriptor whose struct_size ends before the 1.5 fields is rejected for them: a host that
 * does not send the geometry cannot ask for these operations. A backend that predates 1.5 answers Unsupported for all three,
 * which the caller reads as "this backend cannot run that graph", never as a wrong result. They are bf16 operations on heads
 * of 128 (dtype BF16, head_dim 128) over I32 tables (aux_dtype I32): any other dtype or head_dim is answered with
 * Unsupported, not as an invalid descriptor. The permutation is the caller's (zethus/veda/layout.hpp builds it); a backend
 * never builds one, and the operations are the same for every permutation.
 *
 * A packed row holds the heads one after the other, 128 elements each, and a call may cover only some of them: heads is how
 * many (H'), veda_head_first the first. The rows of the packed tensor are veda_row_stride elements apart (0 means heads *
 * head_dim, the dense layout, and then veda_head_first is 0; a call that covers a part of the heads gives the stride of the
 * whole row, which is at least (veda_head_first + heads) * head_dim), the rows of the tiled side veda_out_stride apart (0
 * means heads * head_dim, and otherwise at least that). veda_tile_slots is N, the rows of the tiled side: a whole number of
 * tiles, n_tiles * 128. Element (row r, head h, channel d) of a tensor at a stride is at r * stride + h * 128 + d.
 *
 * GATHER_TILES   Rows of a packed tensor copied into tile order, padding zeroed. rows = S, the packed rows (the bound of perm),
 *                heads = H', head_dim = 128, veda_tile_slots = N; veda_video_tiles is 0. Buffers: perm, x, out.
 *                  perm   I32 [N]; perm[i] is the packed row of slot i, or a negative value for a padding slot
 *                  x      bf16, S rows at veda_row_stride
 *                  out    bf16, N rows at veda_out_stride, of which H' * 128 elements are written
 *                For a slot i with perm[i] >= 0, head h < H' and channel d < 128:
 *                  out[i * veda_out_stride + h * 128 + d] = x[perm[i] * veda_row_stride + (veda_head_first + h) * 128 + d]
 *                and the H' * 128 elements of a padding slot are written as zeros. A perm entry that is not negative and not
 *                below rows never makes a backend read outside a buffer of the call: the result for that slot is unspecified.
 *                out may overlap no other buffer.
 *
 * SCATTER_TILES  The inverse, tile order back into packed order. Same descriptor fields as GATHER_TILES. Buffers: perm, tiled,
 *                out.
 *                  perm   I32 [N], as above
 *                  tiled  bf16, N rows at veda_out_stride, of which H' * 128 elements are read
 *                  out    bf16, rows + 1 rows at veda_row_stride: the packed tensor and one spare row
 *                For a slot i with perm[i] >= 0, head h < H' and channel d < 128:
 *                  out[perm[i] * veda_row_stride + (veda_head_first + h) * 128 + d] = tiled[i * veda_out_stride + h * 128 + d]
 *                A padding slot is written to the spare row, the row with index rows, so the caller allocates one row more than
 *                the packed sequence has and needs no mask; what the spare row holds on return is unspecified. The heads of out
 *                outside [veda_head_first, veda_head_first + H') are not touched. A permutation names a packed row at most once;
 *                which of two slots that name one is stored is unspecified. out may overlap no other buffer.
 *
 * TRIP_POOL      The mean, maximum and minimum over the real rows of every video tile, in float32. rows is 0 (the call is
 *                described by veda_tile_slots = N, the rows of the tiled side, and veda_video_tiles = V, the leading tiles to
 *                pool: the video tiles come first and the global tiles follow, so V * 128 <= N); heads = H', head_dim = 128;
 *                veda_head_first and veda_row_stride are 0. Buffers: tiles, valid, out.
 *                  tiles  bf16, N rows at veda_out_stride (the tiled side GATHER_TILES wrote), of which H' * 128 are read
 *                  valid  I32 [N / 128]: the real rows of every tile, 0 to 128 (they are the first rows of the tile)
 *                  out    F32 [H', V, 384]: head major, then tile, then 384 = mean (128) | maximum (128) | minimum (128)
 *                For head h and tile t < V the real rows are the first valid[t] of the tile. The maximum and the minimum are
 *                taken over those rows only, the mean is their float32 sum divided by valid[t], and a tile with valid[t] = 0
 *                writes zeros for all three. out may overlap no other buffer.
 *
 * ABI 1.6. The decode of a quantized weight. DEQUANT_INT8 uses rows, cols, dtype and aux_dtype, the fields of the 1.1 layout,
 * so a descriptor of any struct_size from ZETHUS_OP_DESC_SIZE_1_1 up carries it; heads, head_dim, eps, scalar and flags are 0,
 * and so is every 1.2, 1.4 and 1.5 field. A backend that predates 1.6 answers Unsupported ("not an operation this backend
 * knows"), which a host reads as "decode the weight on the host": the result is a float32 product and a rounding to the output
 * type, the same bits on every backend, so it does not matter where it is formed.
 *
 * DEQUANT_INT8   rows x cols. dtype is the type of the result and aux_dtype the type of the scales: dtype is F32, BF16 or F16 and
 *                aux_dtype is F32 (any other type is Unsupported: well formed, but not what the kernels are written for).
 *                Buffers: q, scale, out.
 *                  q      I8 [rows, cols], row-major: a quantized weight as a checkpoint stores it (the rows are the output features,
 *                         the columns the input features)
 *                  scale  F32 [rows]: one scale per row
 *                  out    dtype [rows, cols]
 *                  out[r, c] = float32(q[r, c]) * scale[r]
 *                The product is formed in float32 (one multiplication, rounded to nearest even) and stored as dtype (rounded again, to
 *                nearest even, when dtype is BF16 or F16). This is held to the bit, like the data movement operations and unlike the
 *                arithmetic ones above: every backend returns the same bytes for finite scales, so a layer decoded on a device is the
 *                layer a host decode would have uploaded. A call over some of the rows of a weight (q, scale and out offset by whole
 *                rows, rows the number of them) gives exactly the rows a call over all of them gives. For a scale that is not finite
 *                the bits of the result are the backend's. out may overlap no other buffer; q and scale are not written.
 *
 * ABI 1.7. The tile scores of the Veda predictor. VEDA_SPARSE_ATTN attends to the key tiles a selection table names, and the
 * selection is a top-k of these scores, so what they hold decides which tiles the next layer sees. TILE_SCORES reads the pooled
 * features TRIP_POOL wrote for the queries and for the keys, and the layer's predictor weights, and writes the score of every pair
 * of video tiles. It uses cols, heads, head_dim, dtype, scalar and, of the fields 1.5 appended to zethus_op_desc, veda_video_tiles
 * only; rows, eps, flags and aux_dtype are 0, and so are veda_head_first, veda_tile_slots, veda_row_stride and veda_out_stride,
 * every 1.2 geometry field and every 1.4 attention field. A descriptor whose struct_size ends before the 1.5 fields is rejected,
 * as for the tile-order operations. A backend that predates 1.7 answers Unsupported ("not an operation this backend knows"),
 * which a host reads as "compute the scores on the host" (zethus/veda/predictor.hpp is that computation).
 *
 * TILE_SCORES    heads = H' (the heads of this call), head_dim = 128, cols = 384 = 3 * head_dim (the width of a pooled feature),
 *                veda_video_tiles = N (the video tiles: the rows and the columns of a head's scores), and scalar = the rotation
 *                group, 64 or 0. dtype is F32, the type of the features and of the scores; aux_dtype is 0 (the weights are bf16).
 *                Any other dtype, head_dim, cols or scalar is Unsupported: well formed, but not what the kernels are written for.
 *                Buffers: features_q, features_k, wq, wk, scores.
 *                  features_q  F32 [H', N, 384]: the mean | maximum | minimum of the tiles of the queries, as TRIP_POOL writes them
 *                  features_k  F32 [H', N, 384]: the same for the keys
 *                  wq          BF16 [H', 128, 384]: the query projection of each head, one row per output channel; what DEQUANT_INT8
 *                              writes with a BF16 result over the int8 weights of a checkpoint
 *                  wk          BF16 [H', 128, 384]: the key projection
 *                  scores      F32 [H', N, N]: head major, then the query tile, then the key tile (the order the selection reads)
 *                For a head h and a feature row x of 384 (features_q[h, t] with wq[h], features_k[h, t] with wk[h]):
 *                  x16      = bf16(x)                       every feature rounded to nearest even
 *                  operand  = x16                           when scalar is 0
 *                  operand[g * 64 + j] = bf16( sum over i < 64 of x16[g * 64 + i] * R[i][j] )      when scalar is 64, g = 0 .. 5
 *                             the sum in float32; R is the checkpoint's group rotation, kron(kron(h4, h4), h4) / 8 with
 *                             h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] (Zethus's form, not the Sylvester matrix)
 *                  hat[o]   = float32(bf16( sum over c < 384 of operand[c] * w[o][c] )) + x[o]        o < 128
 *                             a bf16 matmul, then the pooled mean (the first 128 features) added back in float32
 *                  scores[h, i, j] = ( sum over d < 128 of q_hat[h, i][d] * k_hat[h, j][d] ) / sqrt(128)
 *                             q_hat from features_q and wq, k_hat from features_k and wk; the sum is float32 and sqrt(128) is
 *                             rounded to float32 before the division
 *                A tile with no real rows has features of 0, so its row and its column of scores are 0. The operation selects
 *                nothing: the budgets, tau and the top-k of a selection are the caller's (zethus/veda/selection.hpp).
 *                What is exact and what is not. The rotation is exact whatever the order of its sum: every entry of R is +-1/8 and
 *                every operand a bf16 value, so each product and the whole 64 term sum are representable in float32, and every
 *                backend produces the same bf16 operands. From the projection on the contract is a tolerance, not equality: the
 *                sums over 384 and over 128 terms are float32 in the backend's own order (the host reference adds in index order, a
 *                matrix core in blocks), so a last bit of a score may differ. What has to hold is the table the scores feed: a
 *                backend's scores are within 1e-4 relative L2 of the host reference's (at the scale of a checkpoint's features), and
 *                the selection made from them has the same counts and the same kept entries; the Veda layer golden measures both. A
 *                DEVICE backend that cannot meet that answers Unsupported. scores may overlap no other buffer.
 *
 * ABI 1.8. The gated scatter of FastH3 Omni's VSA attention. The engine's VSA (backend/engine/models/minimax_h3/vsa/attention.py)
 * attends every video query tile to the key tiles it keeps (VEDA_SPARSE_ATTN, over the tables of VSA's own selection), runs a coarse
 * branch beside it (the softmax of the pooled tile scores times the pooled values: one row of 128 channels for every tile and head),
 * and returns the two to the packed rows as one sum: the fine output of the row plus the coarse output of the row's tile times the
 * row's trained gate (vsa/preprocess.py, scatter_gated). SCATTER_GATED is that return: SCATTER_TILES with the gate in it. It reads
 * the descriptor fields SCATTER_TILES reads (rows, heads, head_dim, dtype, aux_dtype and the 1.5 fields veda_head_first,
 * veda_tile_slots, veda_row_stride, veda_out_stride); cols, eps, scalar, flags and veda_video_tiles are 0, and so is every 1.2
 * geometry field and every 1.4 attention field. A descriptor that ends before the 1.5 fields is rejected, as for the other tile-order
 * operations, and a backend that predates 1.8 answers Unsupported ("not an operation this backend knows"), which the caller reads as
 * "this backend cannot run VSA", never as a wrong result. bf16 over an I32 permutation and heads of 128, as the other tile-order
 * operations: any other dtype, aux_dtype or head_dim is Unsupported, not an invalid descriptor.
 *
 * SCATTER_GATED  rows = S, the packed rows (the bound of perm), heads = H', head_dim = 128, veda_tile_slots = N, a whole number of
 *                tiles of 128. Buffers: perm, tiled, coarse, gate, out.
 *                  perm    I32 [N]; perm[i] is the packed row of slot i, or a negative value for a padding slot
 *                  tiled   bf16, N rows at veda_out_stride, of which H' * 128 elements are read: the fine attention output, in tile order
 *                  coarse  F32 [H', N / 128, 128], head major, then the tile, then the channel: the coarse branch of every tile and head
 *                  gate    bf16, S rows at veda_row_stride, of which the heads veda_head_first .. veda_head_first + H' - 1 are read
 *                  out     bf16, rows + 1 rows at veda_row_stride (the packed tensor and one spare row), as SCATTER_TILES
 *                For a slot i with perm[i] >= 0, its tile t = i / 128, a head h < H', a channel d < 128, and r = perm[i]:
 *                  x = float32(tiled[i * veda_out_stride + h * 128 + d])                          (exact)
 *                  c = coarse[(h * (N / 128) + t) * 128 + d]
 *                  g = float32(gate[r * veda_row_stride + (veda_head_first + h) * 128 + d])      (exact)
 *                  out[r * veda_row_stride + (veda_head_first + h) * 128 + d] = bf16(fma(c, g, x))
 *                fma(c, g, x) is the fused multiply-add, c * g + x with one rounding to float32 (the product is not rounded first);
 *                that float32 is rounded once to bf16, to nearest even. A padding slot is written to the spare
 *                row, the row with index rows, so the caller allocates one row more than the packed sequence has and needs no mask;
 *                what the spare row holds on return is unspecified. The heads of out outside veda_head_first .. + H' - 1 are not
 *                touched. A permutation names a packed row at most once; which of two slots that name one is stored is unspecified.
 *                A perm entry that is not negative and not below rows never makes a backend read or write outside a buffer of the
 *                call: the result for that slot is unspecified. out may overlap no other buffer.
 *                The operation is held to the bit, like the other data movement operations and unlike the arithmetic ones above:
 *                one IEEE float32 fused multiply-add and one rounding per element, the same bytes on every backend. A device kernel
 *                must therefore use the fused instruction and not a multiply followed by an add.
 *
 * ABI 1.9. The two ends of a W8A8 linear layer. The engine's int8 layers (QLinearInt8ConvRot) never form a float weight: the weight stays
 * int8, stored already rotated by the ConvRot matrix, with one float32 scale per output feature; the activation is rotated by the same
 * matrix, quantized to int8 with one scale per row, and the product is an int8 matrix product with exact int32 accumulation whose
 * accumulators are scaled back, row scale and then column scale. The matrix product is the GEMM of 1.0 over I8 x I8 -> I32 (the
 * operands and the result are the types of the call, the compute type is I32; a backend that has such a GEMM implementation lists it,
 * and the sums are exact whatever the order). The two operations here are everything around it. Both use rows, cols, dtype, aux_dtype
 * and scalar of the 1.1 layout, so a descriptor of any struct_size from ZETHUS_OP_DESC_SIZE_1_1 up carries them; heads, head_dim, eps
 * and flags are 0, and so is every 1.2, 1.4 and 1.5 field. A backend that predates 1.9 answers Unsupported ("not an operation this
 * backend knows"), which a host reads as "keep the weights as float and rotate with a GEMM": the other way to form the same layer.
 *
 * ROTATE_QUANT_INT8  rows x cols. dtype is the type of x (BF16: any other is Unsupported, well formed but not what the kernels are
 *                written for), aux_dtype the type of the scale (F32, any other Unsupported) and scalar the ConvRot group: 256, or 0 for
 *                identity quantization since ABI 1.28 (any other value is Unsupported). With 256, cols must be a multiple of the group
 *                (InvalidArgument otherwise); with 0 every positive width is accepted. Buffers: x, q, scale.
 *                  x      dtype [rows, cols]
 *                  q      I8 [rows, cols]
 *                  scale  F32 [rows]
 *                The operation works on one row of x at a time, in three steps. Scalar 0 skips step 1 and reads the BF16 input values directly;
 *                steps 2 and 3 are identical for both scalar values.
 *                1. The rotation, applied to every group of 256 consecutive columns of the row on its own. With v the 256 values of a
 *                   group as float32 and R = kron(h4, h4, h4, h4) / 16, h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] (the
 *                   checkpoint's own rotation, Zethus's form and not the Sylvester matrix), r[j] = bf16( sum over i of v[i] * R[i][j] ).
 *                   The reference forms the sum with four radix-4 stages, the digit of the index in base 4 that a stage combines being
 *                   the first, second, third and fourth from the least significant. A stage takes the four values a, b, c, d that differ
 *                   in that digit (in the order of the digit) and writes, in float32,
 *                     p = a + b;  m = a - b;  u = c + d;  w = c - d;      a' = p + w;  b' = p - w;  c' = m + u;  d' = u - m
 *                   after the four stages every value is multiplied by 1/16 (exact) and rounded to bf16, to nearest even. A backend
 *                   that adds in this association gets the reference's bits.
 *                2. The scale. amax = max(max over c of |r[c]|, 1e-10), the maximum of the row's rotated values (every group of it) with
 *                   the floor of 1e-10 in float32, and scale = amax * (1 / 127): one float32 multiplication with 1 / 127 rounded to
 *                   float32. A row of zeros has the scale 1e-10 / 127 and quantizes to zeros.
 *                3. The quantization. q[c] = clamp(rint(r[c] * inv), -128, 127) with inv = 127 * (1 / amax) in float32 and rint the
 *                   rounding to nearest, ties to even.
 *                What is exact and what is not. The scale is the product above for the rotated values it is given, and r is the same bf16
 *                on every backend that adds in the reference's association (for bf16 inputs the float32 sums are exact in all but rare
 *                cases, so any association gives the same r in practice). 1 / amax is the correctly rounded float32 quotient in the
 *                reference and in the HIP plugin. A backend that forms it another way (a reciprocal instruction) can round the product
 *                r * inv of an element that lies within a few ulps of a half integer the other way; q of such an element then differs
 *                by one, about one element in ten thousand at the width of a trained model's rows. The engine's own kernel is such a
 *                case: it returns the reference's scale for every row and the reference's q for all but about one value in ten
 *                thousand, the others one step away, at elements whose scaled value is exactly k + 0.5 (a rotated value half of the
 *                row's maximum, for one), where only the arithmetic of that kernel decides. x and q may overlap no other buffer; scale is
 *                written for every row.
 *
 * DEQUANT_ACC    rows x cols. dtype is the type of the result (F32, BF16 or F16: a backend that does not store the type answers
 *                Unsupported), aux_dtype the type of the scales (F32, any other Unsupported); scalar and flags are 0. Buffers:
 *                acc, row_scale, col_scale, out.
 *                  acc        I32 [rows, cols]: the exact int32 product of an int8 activation and an int8 weight
 *                  row_scale  F32 [rows]: the activation's scale, what ROTATE_QUANT_INT8 wrote
 *                  col_scale  F32 [cols]: the weight's scale, one per output feature
 *                  out        dtype [rows, cols]
 *                  out[r, c] = ( float32(acc[r, c]) * row_scale[r] ) * col_scale[c]
 *                float32(acc) is the conversion to nearest even (exact for |acc| < 2^24), each of the two products is one float32
 *                multiplication in that order, and the result is stored as dtype (rounded again, to nearest even, when dtype is
 *                BF16 or F16). This is held to the bit, like DEQUANT_INT8: every backend returns the same bytes for finite scales.
 *                Every element depends on its own accumulator and its two scales, so a weight whose output features are split among
 *                several products (the three projections of a fused qkv layer) is scaled part by part: the GEMM of a part writes a
 *                [rows, part] accumulator, and the part's col_scale is the matching slice of the weight's scales (a buffer offset).
 *                out may overlap no other buffer; acc and the scales are not written.
 *
 * ABI 1.11. HEAD_ROPE uses the 1.1 fields of the descriptor (rows, cols, heads, head_dim, dtype, aux_dtype, eps, flags); the geometry
 * fields of 1.2, 1.4 and 1.5 are 0. The extents and the arithmetic follow.
 *
 * HEAD_ROPE      The head of a query or a key of the MiniMax H3 attention, normalised and rotated: rows = tokens T, heads H, head_dim D
 *                and cols = the rotated pairs P, with 1 <= P and 2 P <= D (a larger P is malformed). dtype is the type of x, y, cos and
 *                sin (F32 or BF16; anything else is Unsupported); with NORM aux_dtype is the type of weight (F32 or BF16), without it 0.
 *                eps is the norm's, >= 0, and 0 without NORM; scalar is 0. Buffers: x, y, then weight when NORM is set, then cos and
 *                sin. x and y are [T, H*D]; weight is [D], one weight for every head; cos and sin are [T, P], the angles of token t
 *                shared by all of its heads (in dtype, so the caller has rounded them once). Per token t and head h, with the row
 *                r = x[t, h*D .. h*D + D) taken as float32:
 *                  n[j] = r[j]                                                   without NORM, or with NORM
 *                  n[j] = rnd( (r[j] * inv) * weight[j] ),  inv = 1 / sqrt(mean over the row of r^2 + eps)
 *                and then, for i < P, with a = n[i], b = n[i + P], c = cos[t, i], s = sin[t, i], and the two halves of the exchange
 *                product e = 0 + (-b) and f = a + 0:
 *                  y[t, h*D + i]     = rnd( rnd(a * c) + rnd(e * s) )
 *                  y[t, h*D + i + P] = rnd( rnd(b * c) + rnd(f * s) )
 *                  y[t, h*D + j]     = n[j] + 0                                  for 2 P <= j < D
 *                rnd is the rounding to dtype, to nearest even, and the identity for F32. Unlike every other operation, then, the
 *                definition has rounding points inside it, the ones of the chain it replaces (ROW_NORM with RMS and WEIGHT, a GEMM of the
 *                rows against the exchange matrix of the rotation, MUL by the extended cos, MUL by the extended sin and ADD, each storing
 *                its result in dtype): a host that runs the chain and one that runs this operation should get the same values. That
 *                holds for the signs of zeros as well: the product with the exchange matrix is a sum that starts at +0, so e and f are +0
 *                where -b or a is a zero of either sign (which is why they are written 0 + (-b) and a + 0); the channels past the rotated
 *                ones are n[j] + 0, because the chain adds that product's +0, times the extended sin table's 0, to n[j] * 1, and that
 *                turns a -0 into +0; and the sum of two negative zeros is a negative zero, as in any IEEE addition. The operands are
 *                taken as finite: with a NaN or an infinity in x the chain's product with the exchange matrix spreads it over the whole
 *                head, which this operation does not. As in ROW_NORM, the order in which the squares are summed is the backend's, so two
 *                backends can differ in the last bit of the norm; a backend is expected to give the values of its own chain, which is
 *                what lets a host take either without changing a result. y may be x (the same range) and may overlap no other buffer.
 *
 * ABI 1.12. SWIGLU_ACC uses the 1.1 fields of the descriptor (rows, cols, dtype, aux_dtype); flags, scalar and the fields past them are 0.
 *
 * SWIGLU_ACC     rows x cols. The activation of a gated feed-forward (silu(gate) * value) on the int32 sums of its two W8A8 products: the two
 *                DEQUANT_ACC, the SILU of the gate and the product of the two, in one pass. dtype is the type of the result (F32 or BF16;
 *                anything else is Unsupported), aux_dtype the type of the scales (F32, any other Unsupported); flags and scalar are 0.
 *                Buffers: gate_acc, value_acc, row_scale, gate_scale, value_scale, out.
 *                  gate_acc     I32 [rows, cols]: the exact int32 product of the int8 activation and the gate's int8 rows
 *                  value_acc    I32 [rows, cols]: the same for the value's rows
 *                  row_scale    F32 [rows]: the activation's scale, what ROTATE_QUANT_INT8 wrote (both products read the same activation)
 *                  gate_scale   F32 [cols]: the scales of the gate's rows, one per output feature
 *                  value_scale  F32 [cols]: the scales of the value's rows
 *                  out          dtype [rows, cols]
 *                With rnd the rounding to dtype (to nearest even, the identity for F32):
 *                  g = rnd( (float32(gate_acc[r, c]) * row_scale[r]) * gate_scale[c] )              as DEQUANT_ACC
 *                  u = rnd( (float32(value_acc[r, c]) * row_scale[r]) * value_scale[c] )            as DEQUANT_ACC
 *                  s = rnd( g * sigmoid(g) )                                                       as ROW_NORM with SILU
 *                  out[r, c] = rnd( s * u )                                                        as MUL
 *                sigmoid(g) is 1 / (1 + exp(-g)) in float32, each step one float32 operation with nothing fused into it. The operation is
 *                the chain of the four it replaces with the roundings where that chain stored its results, so a host that runs the chain
 *                and one that runs this operation get the same values (held to the bit, on a backend, against its own chain). As for
 *                ROW_NORM's SILU the exponential is the backend's: two backends can differ in the last bit of it, and so of the result. The
 *                scales are taken as finite. A weight whose output features are split among several products (fc1: the gate and the value
 *                halves) passes the matching slices of the weight's scales as two buffers (offsets into one). out may overlap no other
 *                buffer; the accumulators and the scales are not written.
 *
 * ABI 1.13. VSA_SELECT reads heads and cols of the 1.1 fields, dtype and aux_dtype, and veda_video_tiles of the fields 1.5 appended to
 * zethus_op_desc; rows, head_dim, eps, scalar and flags are 0, and so are the other four Veda fields, every 1.2 geometry field and every 1.4
 * attention field. A descriptor whose struct_size ends before the 1.5 fields is rejected, as for the tile-order operations. A backend that
 * predates 1.13 answers Unsupported ("not an operation this backend knows"), which a host reads as "select on the host".
 *
 * VSA_SELECT     The key tiles each video query tile attends, chosen from the tile scores (FastH3 Omni's VSA attention keeps, for every video query
 *                tile and every region of the video, the `keep` key tiles of the region with the highest score), written into the selection table
 *                that VEDA_SPARSE_ATTN reads. heads = H' (the heads of this call), cols = N (the tiles: the rows and the columns of a head's
 *                scores), veda_video_tiles = V (the video tiles, the last V of the N, 1 <= V <= N; the first P = N - V are the prefix tiles,
 *                which every query attends and which are not selected). dtype is F32 (the scores) and aux_dtype I32 (the tables): any other type,
 *                and a call of more than ZETHUS_VSA_SELECT_MAX_TILES tiles, is Unsupported (well formed, not what the kernels are written for).
 *                Buffers: scores, regions, index.
 *                  scores   F32 [H', N, N]: head major, then the query tile, then the key tile (what the batched product of the pooled means leaves)
 *                  regions  I32 [ZETHUS_VSA_SELECT_MAX_REGIONS, 3]: up to eight regions of the video tiles, each (start, stop, keep): the key tiles
 *                           start .. stop - 1 and how many of them every video query tile keeps. An entry that is not a region (stop <= start,
 *                           start < P, stop > N or keep < 1) is skipped, so a caller with fewer regions leaves the others zero. A region is taken on
 *                           its own, so the table's meaning does not depend on the regions being disjoint or ascending (those of a layout are).
 *                  index    I32 [H', N, N]: row (h, q) lists, ascending, the key tiles query tile q of head h attends. The operation writes the
 *                           entries of the selection only (below); every other entry, the rows of the prefix tiles and the first P entries of a
 *                           video row (the prefix tiles themselves) included, is the caller's and is read by nobody here and written by nobody.
 *                For a head h < H' and a video query tile q (P <= q < N), with s = scores[h, q, 0 .. N - 1] and
 *                  key(t) = s[t], or -infinity where s[t] is a NaN
 *                  better(a, b) = key(a) > key(b), or key(a) == key(b) and a < b             (a strict total order: equal scores go to the lower tile)
 *                the valid regions are taken in the order of the table. Of the region (start, stop, keep), n = stop - start tiles, the
 *                min(keep, n) best tiles under better (all of them when keep >= n) are its selection. They are written ascending by tile number,
 *                one after the other regions' selections, at index[h, q, P + w], index[h, q, P + w + 1], ... where w is the number of tiles the
 *                regions before it selected. A tile whose position would be N or more is not written (a table whose regions keep more tiles than
 *                the video has is cut at the end of the row, not overrun). The operation is a comparison and a copy, so it is held to the bit:
 *                every backend selects the same tiles for the same scores. index may overlap no other buffer.
 *
 * ABI 1.14. CONVERT_ROWS uses rows, cols, dtype, aux_dtype and flags of the 1.1 fields; heads, head_dim, eps and scalar are 0, and so is every
 * field past them. A backend that predates 1.14 answers Unsupported ("not an operation this backend knows"), which a host reads as "convert
 * on the host".
 *
 * CONVERT_ROWS   rows x cols. A matrix taken from one storage type to another, with the option of an affine step per column on the way.
 *                dtype is the type of the result and aux_dtype the type of the source (F32 or BF16 each: any other type is Unsupported, well
 *                formed but not what the kernels are written for); flags is 0 or ZETHUS_CONVERT_AFFINE. Buffers: src, dst, then factor and
 *                shift when AFFINE is set.
 *                  src      aux_dtype [rows, cols]
 *                  dst      dtype [rows, cols]
 *                  factor   F32 [cols]      (AFFINE)
 *                  shift    F32 [cols]      (AFFINE)
 *                With x = float32(src[r, c]) (the widening of a BF16 is exact) and rnd the rounding to dtype (to nearest even, a NaN kept a NaN
 *                with its sign and its payload quieted, the identity for F32):
 *                  y = x                                    without AFFINE
 *                  y = (x * factor[c]) + shift[c]           with AFFINE: two float32 operations, each rounded, nothing fused into the other
 *                  dst[r, c] = rnd(y)
 *                Every element depends on its own source element and its own column's two numbers, so this is held to the bit: every backend
 *                returns the same bytes, whatever the order it visits the elements in. The one exception is the payload of a NaN that the
 *                affine step itself yields (a NaN in is a NaN out, its payload and sign are whatever the arithmetic of the processor makes
 *                of it); a conversion without AFFINE keeps every payload the type holds, quieted for BF16. A source and a result of the same
 *                type is a copy (with AFFINE, a modulation applied to it). dst may overlap no other buffer; src, factor and shift are not
 *                written.
 *
 * ABI 1.15. DEQUANT_Q6_K uses rows, cols and dtype of the 1.1 layout; aux_dtype, heads, head_dim, eps, scalar and flags
 * are 0, and so is every 1.2, 1.4 and 1.5 field. A backend that predates 1.15 answers Unsupported ("not an operation
 * this backend knows"), which a host reads as "decode the weight on the host": the result is the ggml product below
 * and a rounding to the output type, the same bits on every backend, so it does not matter where it is formed.
 *
 * DEQUANT_Q6_K   rows x cols, cols a multiple of 256. dtype is the type of the result: F32, BF16 or F16 (any other
 *                type is Unsupported: well formed, but not what the kernels are written for). Buffers: blocks, out.
 *                  blocks U8 [rows, (cols / 256) * 210], row-major: the Q6_K blocks of a GGUF weight as the file
 *                         stores them (the rows are the output features, the columns the input features). One block
 *                         holds 256 consecutive columns of one row: ql[128] (the low nibbles), qh[64] (the high bit
 *                         pairs), scales[16] (one int8 scale per 16 weights) and d (one fp16 scale per block).
 *                  out    dtype [rows, cols]
 *                For a weight at column c of a block, with q the 6-bit value its nibble and bit pair reconstruct
 *                (0..63), sc the int8 scale of its group of 16 and d the block's fp16 scale widened to float32:
 *                  out[r, c] = float32(d * float32(sc)) * float32(q - 32)
 *                Each product is formed in float32 (two multiplications, each rounded to nearest even; nothing is
 *                fused into a multiply-add) and stored as dtype (rounded again, to nearest even, when dtype is BF16
 *                or F16). This is held to the bit, like DEQUANT_INT8: every backend returns the same bytes for finite
 *                scales, so a layer decoded on a device is the layer a host decode would have uploaded. A call over
 *                some of the rows of a weight (blocks and out offset by whole rows, rows the number of them) gives
 *                exactly the rows a call over all of them gives. For a scale that is not finite the bits of the result
 *                are the backend's. out may overlap no other buffer; blocks is not written.
 *
 * ABI 1.24. Q4_K_GEMV uses rows, cols and dtype of the 1.1 layout; dtype is the type of the
 * vector and the result (F32 or BF16), aux_dtype, heads, head_dim, eps, scalar and flags are 0,
 * and so is every earlier field. Buffers: blocks, x, out.
 *   blocks U8 [rows, (cols / 256) * 144]: the Q4_K blocks of a GGUF weight, one 144-byte block per
 *          256 consecutive input columns of one output row, as the file stores them.
 *   x      dtype [cols], the input vector.
 *   out    dtype [rows], y[r] = sum_c dequant_q4_k(blocks[r, c]) * x[c], accumulated in float32
 *          and rounded once to dtype.
 * The Q4_K dequantization is the ggml product the host's dequantize_q4_k forms: for each of four
 * 64-weight super-blocks, d and dmin are fp16, each group of 32 weights takes a packed (scale, min)
 * pair, and w = d * sc * nibble - dmin * mn in float32 with no intermediate rounding. The bit-exact
 * requirement of DEQUANT_Q6_K does not apply: the accumulation order is the device's, and the host
 * fallback uses the same per-block dequantization. A backend that predates 1.24 answers Unsupported.
 *
 * ABI 1.25. Q6_K_GEMV is Q4_K_GEMV over the other GGUF block shape: rows, cols and dtype of the 1.1
 * layout, dtype the type of the vector and the result (F32 or BF16), every other field 0.
 * Buffers: blocks, x, out.
 *   blocks U8 [rows, (cols / 256) * 210]: the Q6_K blocks of a GGUF weight, one 210-byte block per
 *          256 consecutive input columns of one output row, as the file stores them.
 *   x      dtype [cols], the input vector.
 *   out    dtype [rows], y[r] = sum_c dequant_q6_k(blocks[r, c]) * x[c], accumulated in float32
 *          and rounded once to dtype.
 * The Q6_K dequantization is the ggml product the host's dequantize_q6_k forms: d is fp16 at byte 208,
 * 16 int8 scales at 192, and for a position in the block the low nibble of a ql byte and two bits of a
 * qh byte make q in [0, 64) with w = (d * sc) * (q - 32) in float32, nothing fused. As with Q4_K the
 * accumulation order is the device's, and a backend that predates 1.25 answers Unsupported.
 *
 * ABI 1.26. Q4_K_GEMM and Q6_K_GEMM are the 1.24/1.25 matvecs over a batch of vectors: rows (the
 * weight's output features), cols (K, a multiple of 256) and heads (the batch T) of the 1.1 layout;
 * dtype is F32 (any other is Unsupported: well formed, but not what the batch kernels are written
 * for); every other field 0. Buffers: blocks, x, out.
 *   blocks U8 [rows, (cols / 256) * 144] for Q4_K_GEMM and [rows, (cols / 256) * 210] for Q6_K_GEMM,
 *          the packed GGUF blocks as the file stores them (the same bytes the matvec kinds read).
 *   x      F32 [T, cols], row-major, one activation vector per position.
 *   out    F32 [T, rows], row-major, out[t, r] = sum_c dequant(blocks[r, c]) * x[t, c], each sum
 *          accumulated in float32.
 * The dequantization is the ggml product of the matvec kinds; the accumulation order is the device's,
 * so a batch of one agrees with the matvec within that order and not bit for bit. The batch exists so
 * one prefill of T positions submits one op per projection instead of T, the weight rows being read
 * once and staying cache-hot across the batch. A backend that predates 1.26 answers Unsupported.
 *
 * ABI 1.26. SILU_MUL rows x cols, dtype F32 (any other is Unsupported); every other field 0.
 * Buffers: a, b, out.
 *   a       F32 [rows, cols]   the gate branch
 *   b       F32 [rows, cols]   the up branch (out may alias a, never b)
 *   out     F32 [rows, cols]   with e = expf(-a[i]): out[i] = (a[i] * (1.0f / (1.0f + e))) * b[i]; the
 *                              reciprocal, both products, and the add are separate IEEE float32 rounds
 *                              (nothing fused), the bits of expf are the backend's own
 * This is the elementwise end of a SwiGLU MLP: the gate projection through silu times the up
 * projection, which the Prompt+ MLP stage needs after its two GEMMs. A backend that predates 1.26
 * answers Unsupported.
 *
 * ABI 1.26 (buffers refined at 1.27: the attention kinds read the first row's position from a device
 * buffer, not the descriptor, so one recorded step graph replays across positions). The four fused
 * kinds below are the Prompt+ decoder's (Qwen3.5 GDN geometry: 32 value
 * heads of head_dim 128, 16 key-query heads sharing 4 key heads of dim 128 in the recurrent layer,
 * 8192 qkv channels) per-layer stage math, run over T positions in one submission. Every operand is
 * F32 (any other dtype is Unsupported); the value heads are stored in the checkpoint's tiled order
 * [v0,v16,v1,v17,...], the grouped index h standing at tiled index th = (h % 2) * 16 + h / 2. The
 * arithmetic is the host stage's, held to float32 accumulation: the order is the device's.
 *
 * QWEN_GDN_CONV rows = T (positions), cols = 8192 (the qkv channels: q [0,2048), k [2048,4096), v
 *                [4096,8192)), head_dim = 128 (the l2 group), eps = the l2 epsilon; heads and scalar
 *                0. Buffers: qkv, conv_w, conv_state.
 *                  qkv        F32 [T, cols]   the raw attn_qkv projection, rewritten in place
 *                  conv_w     F32 [cols * 4]  the depthwise causal conv (kernel 4), channel-major
 *                  conv_state F32 [cols * 3]  the three previous inputs per channel, read and rewritten
 *                For channel c ascending over t: acc = sum_k conv_w[c*4+k] * x(t-3+k) with x(<0) the
 *                saved history, qkv[t][c] = silu(acc) = acc / (1 + expf(-acc)); the conv_state ends
 *                holding [x(T-3), x(T-2), x(T-1)]. After the conv, over the q and k regions only
 *                (c < 4096), each head_dim-wide row is divided by sqrt(sum of squares + eps), and the
 *                q rows are additionally scaled by 1 / sqrt(head_dim). v is conv+silu only.
 *
 * QWEN_GDN_HEADS rows = T, heads = 32 (value heads), head_dim = 128, eps = the gated-norm epsilon;
 *                cols and scalar 0. Buffers: qkv, z, a, b, ssm_params, ssn_w, rec, out.
 *                  qkv   F32 [T, 8192]  the conv'd qkv of GDN_CONV: q at kh*head_dim, k at 2048 + kh*head_dim,
 *                        v at 4096 + th*head_dim (v keeps the checkpoint's tiled head order)
 *                  z     F32 [T, heads * head_dim]   the raw attn_gate projection (tiled value heads)
 *                  a     F32 [T, heads]              the ssm_alpha rows
 *                  b     F32 [T, heads]              the ssm_beta rows
 *                  ssm_params F32 [2 * heads]        ssm_a at [0,32), ssm_dt.bias at [32,64), both tiled
 *                  ssn_w F32 [head_dim]              the gated-RMSNorm weight (the final scales the checkpoint stores)
 *                  rec   F32 [heads * head_dim * head_dim]  the state S[h][v][k], read and rewritten ONCE per call
 *                  out   F32 [T, heads * head_dim]   the gated result, written in TILED head order
 *                For head h (kh = h / 2), with g = expf(ssm_a[th] * softplus(a[t][th] + ssm_dt[th]))
 *                and beta = sigmoid(b[t][th]): over t ascending, S[h] *= g; mem_i = dot(S[h][i], k);
 *                S[h][i] += outer(k, beta * (v_i - mem_i))[i]; o_i = dot(S[h][i], q). Then the head row
 *                o is gated-normalized as x * rsqrt(mean(x^2) + eps) * ssn_w and multiplied elementwise
 *                by silu(z at tiled head th), and written at out[t][th * head_dim].
 *
 * QWEN_ATTN_PREP rows = T, heads = 16 (query heads), head_dim = 256, cols = the KV cache capacity
 *                (positions), eps = the QK-norm epsilon; scalar 0. Buffers: qg, k, v, qk_w, kcache,
 *                vcache, pos.
 *                  qg      F32 [T, 8192]  attn_q's output: per query head h, the head vector at h*512 and its
 *                                         gate at h*512+256; the head halves are rewritten in place
 *                  k       F32 [T, 4 * head_dim]  attn_k's output, rewritten in place
 *                  v       F32 [T, 4 * head_dim]  attn_v's output, read only
 *                  qk_w    F32 [2 * head_dim]     q_norm weight at [0,head_dim), k_norm weight at [head_dim,2*head_dim)
 *                  kcache  F32 [cols, 4, head_dim]  the KV arena, rows [p0, p0+T) written
 *                  vcache  F32 [cols, 4, head_dim]  the same
 *                  pos     F32 [1]                  the position of the call's FIRST row (the step
 *                                                   graph replays the same descriptor with a new value)
 *                With ZETHUS_QWEN_ATTN_MROPE (ABI 1.29) in flags, pos is F32 [2 + 3 * rows]: pos[0] is the call's first KV row
 *                (trunc, as above) and every row's 3D rope position (t, h, w) follows at pos[2 + 3 * t + 0..2]. Frequency pair
 *                i (0 <= i < head rot dim / 2) reads h when i % 3 == 1, w when i % 3 == 2 and t otherwise (interleaved mrope,
 *                mrope_section [11, 11, 10]); the KV rows are still pos[0] + t. Without the flag pos[0] is both the first KV
 *                row and every row's (linear) rope position, as before.
 *                For row t with pos = trunc(pos[0]) + t: each query head's 256-wide q half and each kv head's k row
 *                get RMSNorm x * rsqrt(mean(x^2) + eps) * w (the checkpoint stores the final scales, as GDN's
 *                gated norm does), then partial RoPE over the first 64 dims:
 *                for i < 32, freq = pos / 1e7^(2i/64) (float64 pow, float32 sin/cos), (a, b) = (x[i], x[i+32])
 *                -> (a*cos - b*sin, b*cos + a*sin). The gate half never moves. The normed-roped k row and the v
 *                row are appended to the arenas at row pos of key head h (query head h uses key head h / 4).
 *
 * QWEN_ATTN_CORE rows, heads, head_dim, cols, eps (unused, 0) and pos (the first row's position) as
 *                for ATTN_PREP. Buffers: qg, kcache, vcache, attn_out, pos.
 *                  attn_out F32 [T, heads * head_dim]  written
 *                For (t, query head h), kh = h / 4, pos = trunc(pos[0]) + t: score(t') = dot(q, kcache[t'][kh]) /
 *                sqrt(head_dim) for t' in [0, pos], softmax over those rows (exp of the difference from
 *                the maximum), o = sum prob(t') * vcache[t'][kh], and attn_out[t][h * head_dim + i] =
 *                o_i * sigmoid(qg[t][h * 512 + 256 + i]) (the output gate, never normed or roped).
 *                A position beyond the arena's cols is malformed.
 * ABI 1.26. F32_GEMM rows (N) x cols (K) with the batch T in heads; dtype F32 only; every other
 * field 0. Buffers: w, x, out.
 *   w     F32 [rows, cols]  the dense weight, row-major (a small F32/BF16 checkpoint tensor the
 *                           engine uploaded once, widened to float32)
 *   x     F32 [T, cols]
 *   out   F32 [T, rows]     out[t, r] = sum_c w[r, c] * x[t, c], float32 accumulation, order the
 *                           device's. The Prompt+ checkpoints keep ssm_alpha/ssm_beta (32 x 4096)
 *                           dense, so the fused GDN stage's gate vectors run here.
 * A backend that predates 1.26 answers Unsupported for these kinds.
 *
 * ABI 1.27, the step graph. graph_begin starts recording on the context's stream: from then until
 * graph_end, op_run calls on the context are recorded into the graph instead of executed (a call that
 * would fail executed fails the recording the same way). graph_end ends the recording and returns the
 * handle; graph_play submits the whole recorded run as one scheduling unit, ordered on the stream like
 * any operation; graph_destroy releases it. A replay uses the buffers and descriptor values recorded
 * - the arena contract: same buffers, same shapes, nothing host-visible needed between begin and end;
 * context_synchronize during a recording is refused. A context may hold several graphs, and destroying
 * the context destroys them. A backend without the entries answers Unsupported from graph_begin, which
 * a host reads as "run the sequence directly". The table appends after context_memory; a host not
 * asking 1.27 never reads it.
 *
 * ABI 1.18. DEQUANT_NVFP4 uses rows, cols, dtype and scalar of the 1.1 layout; aux_dtype, heads, head_dim, eps and flags are 0, and so is
 * every 1.2, 1.4 and 1.5 field. A backend that predates 1.18 answers Unsupported ("not an operation this backend knows"), which a host
 * reads as "decode the weight on the host": the result is the product below and a rounding to the output type, the same bits on every
 * backend, so it does not matter where it is formed.
 *
 * DEQUANT_NVFP4 rows x cols, cols a multiple of 16. dtype is the type of the result: F32, BF16 or F16 (any other type is Unsupported: well
 *                formed, but not what the kernels are written for). scalar is the tensor scale (the checkpoint's weight_scale_2), a float32.
 *                Buffers: packed, scales, out.
 *                  packed U8 [rows, cols / 2], row-major: the weight's E2M1 codes as the checkpoint stores them, two to a byte, the FIRST
 *                         value of a byte in its HIGH nibble. A code is a sign bit (bit 3) and three bits of magnitude indexing
 *                         {0, 0.5, 1, 1.5, 2, 3, 4, 6}; the code 8 (a negative zero in the format) is +0.
 *                  scales U8 [ceil(rows / 128) * ceil(cols / 64) * 512]: the E4M3 block scales (bias 7, subnormals below the first
 *                         exponent, a NaN at S.1111.111, no infinity) in cuBLAS's tiles, one tile per 128 rows by 4 groups (64 values),
 *                         512 bytes, the tiles in row-tile-major order. The scale of (row r, group g = c / 16) is the byte at
 *                           ((r / 128 * k_tiles + g / 4) * 32 + r % 32) * 16 + (r % 128 / 32) * 4 + g % 4,   k_tiles = ceil(cols / 64).
 *                  out    dtype [rows, cols]
 *                For a weight at (r, c), with code the 4-bit code of its nibble, s the E4M3 byte of its group widened to float32 and t the
 *                scalar:
 *                  out[r, c] = rnd(float32(float32(value(code) * s) * t))
 *                The first product is exact in float32 (a 3-bit magnitude over a 4-bit mantissa); the second is one float32 multiplication
 *                (to nearest even, nothing fused), and rnd stores it as dtype (rounded again, to nearest even, when dtype is BF16 or
 *                F16). This is held to the bit, like DEQUANT_INT8 and DEQUANT_Q6_K: every backend returns the same bytes for finite scales,
 *                so a layer decoded on a device is the layer a host decode would have uploaded. A call over some of the rows of a weight
 *                (packed and out offset by whole rows, rows the number of them) gives exactly the rows a call over all of them gives
 *                when the first row is a multiple of 128 and scales is offset by that many whole tile rows (ceil(cols / 64) * 512 bytes
 *                each); the scales of a call are always counted from its own first row, which then sits at the start of a tile row. For a
 *                scale that is not finite the bits of the result are the backend's. out may overlap no other buffer; packed and scales
 *                are not written.
 *
 * ABI 1.19. QUANT_NVFP4 uses rows, cols, dtype and scalar of the 1.1 layout, GEMM_NVFP4 rows, cols, heads and dtype; the other 1.1 fields
 * (aux_dtype, eps, flags, and heads and head_dim where a kind does not name them) are 0, and so is every 1.2, 1.4 and 1.5 field. A backend
 * that predates 1.19, or has no 4-bit matrix units, answers Unsupported to either kind ("not an operation this backend knows", or by name),
 * which a host reads as "form the weight with DEQUANT_NVFP4 and use the GEMM".
 *
 * QUANT_NVFP4 rows x cols, cols a multiple of 16. dtype is the type of the input: F32 or BF16 (any other type is Unsupported). scalar is the
 *                layer's tensor scale (the checkpoint's weight_scale_2), a float32. Buffers: in, packed, scales, alpha.
 *                  in     dtype [rows, cols]
 *                  packed U8 [rows, cols / 2], row-major, the first value of a byte in its HIGH nibble (DEQUANT_NVFP4's layout); written
 *                  scales U8 [ceil(rows / 128) * ceil(cols / 64) * 512], DEQUANT_NVFP4's tiles; written. The bytes of a tile that belong
 *                         to no row of the call or to no group of it (a tile's padding) are written 0.
 *                  alpha  F32 [1]; written. Its contents are the backend's scratch until the operation finishes, and alpha afterwards.
 *                The input is widened to float32 and quantized as ComfyUI's comfy_kitchen quantize_nvfp4 does it:
 *                  amax = the largest |in| of the whole tensor; t = amax / 2688 (float32, to nearest even; 2688 = 448 * 6), and t = 1
 *                  when amax is 0.
 *                  for each group of 16 values of a row, b = the largest |x| of the group; v = (b / 6) / t (two float32 divisions),
 *                  clamped to at most 448; the scale byte is the E4M3 value nearest to v, ties to the even code (the largest finite
 *                  value saturates, a v below half the smallest subnormal is 0); s = the byte's value widened to float32;
 *                  u = t * s (one float32 multiplication). A group with u == 0 has all its codes 0; otherwise each code is the E2M1 value
 *                  nearest to clamp(x / u, -6, 6) (one float32 division), ties to the even code: the magnitude index is the number
 *                  of the thresholds 0.25 (>), 0.75 (>=), 1.25 (>), 1.75 (>=), 2.5 (>), 3.5 (>=), 5 (>) the magnitude passes, with the sign
 *                  in bit 3 (a negative value that rounds to zero is code 8, not 0).
 *                  alpha[0] = t * scalar (one float32 multiplication).
 *                Held to the bit: every backend returns the same bytes for finite input. The tensor of a call is the tensor the scale is
 *                taken over, so a caller that splits one activation across calls gets one scale per call. A non-finite input leaves the
 *                bits of all outputs the backend's. in is not written; the outputs may overlap no other buffer.
 *
 * GEMM_NVFP4 rows x cols x heads, rows = M (the activation's rows), cols = K (its width and the layer's input width) and heads = N (the layer's
 *                output width); K a multiple of 64 and N a multiple of 16 (any other is Unsupported: well formed, but not a shape the
 *                library behind it takes). dtype is the type of the result: F32 or BF16. Buffers: x, x_scales, w, w_scales, alpha, out.
 *                  x        U8 [M, K / 2]       an activation as QUANT_NVFP4 wrote it
 *                  x_scales U8 [ceil(M / 128) * ceil(K / 64) * 512]
 *                  w        U8 [N, K / 2]       the layer's codes as the checkpoint stores them
 *                  w_scales U8 [ceil(N / 128) * ceil(K / 64) * 512]
 *                  alpha    F32 [1]             t_x * t_w, as QUANT_NVFP4 left it
 *                  out      dtype [M, N]        row-major; written
 *                With xv(m, k) = value(code) * s over x's and wv(n, k) over w's (a code's value and its E4M3 scale as in DEQUANT_NVFP4,
 *                no tensor scale):
 *                  out[m, n] = rnd(alpha * sum over k of xv(m, k) * wv(n, k))
 *                The products are exact in float32 and the sum is formed in float32 in an order the backend chooses (a matrix unit's), so a
 *                backend's result is within float32 summation error of the exact one before the one rounding to dtype, and it is not held
 *                to the bit. A call over some of the rows of a layer (w and w_scales offset by whole rows, N the number of them) gives the
 *                rows a call over all of them gives, up to that summation order, when the first row is a multiple of 128 and w_scales is
 *                offset by that many whole tile rows (ceil(K / 64) * 512 bytes each). out may overlap no other buffer; nothing else is written.
 *
 * ABI 1.20. DEQUANT_W4A8 uses rows, cols, dtype and aux_dtype of the 1.1 layout; scalar, heads, head_dim, eps and flags are 0, and so is every 1.2,
 * 1.4 and 1.5 field. A backend that predates 1.20 answers Unsupported ("not an operation this backend knows"), which a host reads as "decode the
 * rows on the host": the result is the definition below, the same bytes on every backend, so it does not matter where it is formed.
 *
 * DEQUANT_W4A8 rows x cols, cols a multiple of 16 (the group of the files that exist). dtype is the type of the result and is I8 (any other type
 * is Unsupported: well formed, but not what the kernels are written for); aux_dtype is the type of the codebook and is F32 (any other is
 *                Unsupported). Buffers: packed, scales, codebook, out.
 *                  packed   U8 [rows, cols / 2], row-major: the layer's 4-bit indices as the checkpoint stores them, two to a byte, the FIRST
 *                           value of a byte (the even column) in its LOW nibble (the opposite of DEQUANT_NVFP4's).
 *                  scales   U8 [rows, cols / 16]: the E4M3 group scales (bias 7, subnormals below the first exponent, a NaN at S.1111.111, no
 *                           infinity), row-major, one per 16 consecutive values of a row (no tiles: the checkpoint stores them plainly).
 *                  codebook F32 [16]: the value index i stands for.
 *                  out      I8 [rows, cols]
 *                For a weight at (r, c), with i the 4-bit index of its nibble and s the E4M3 byte of its group widened to float32:
 *                  p = float32(codebook[i] * s)                 one float32 multiplication, to nearest even, nothing fused
 *                  out[r, c] = 0                                if p is NaN
 *                            = clamp(rint(p), -127, 127)        otherwise, rint rounding to the nearest integer with ties to even; -128 is
 *                                                               never written, and an infinity saturates
 *                This is held to the bit, like DEQUANT_INT8 and DEQUANT_NVFP4: every backend returns the same bytes, so a layer decoded on a
 *                device is the layer a host decode would have uploaded. A call over some of the rows of a layer (packed, scales and out offset
 *                by whole rows, rows the number of them) gives exactly the rows a call over all of them gives. out may overlap no other
 *                buffer; packed, scales and codebook are not written. The layer's per-channel scale (`weight_s_channel`) is not part of the
 *                decode: it is the column scale of the DEQUANT_ACC that ends the layer's integer product.
 */
/*
 * ABI 1.22. Both operations use rows and cols of at least 1, dtype and aux_dtype of the existing 1.1 descriptor.
 * flags, eps, scalar, heads, head_dim, reserved and every unused geometry, attention and Veda field are 0.
 * Recognized but unsupported types are well formed and answer UNSUPPORTED; unknown dtype codes are malformed.
 * Buffer extents and the existing 32-bit element-index limit are checked before execution. No host fallback.
 *
 * DIV_ROWS      dtype F32, aux_dtype F32 only. Buffers in call order: x F32[rows,cols], y F32[rows,cols],
 *               divisor F32[cols]. y[r,c] = x[r,c] / divisor[c], one literal IEEE float32 division rounded to
 *               nearest even, including signed zero and subnormals. NOT multiplication by a reciprocal,
 *               reassociation, fast division or FMA. Finite results are bit-exact across host and device;
 *               zero and nonfinite operands follow IEEE (NaN payloads unspecified). Callers validate finite,
 *               nonzero divisors and may use FINITE_ROWS to check dynamic values. y may be exactly x, never
 *               divisor; partial overlap and every other output/input overlap are rejected.
 *
 * FINITE_ROWS   dtype F32, aux_dtype I32 only. Buffers: x F32[rows,cols], flags I32[rows]. Writes each entire
 *               row's flag once: 1 if every element is finite, 0 if any element is NaN or infinity. Signed
 *               zeros and subnormals are finite. Input unchanged; output overlaps no input. No initialization
 *               required, no atomics to the output and no full-activation download: callers may download this
 *               metadata after synchronization. Arbitrary positive widths, including 1 and 4096+, are supported.
 */
typedef int32_t zethus_op_kind;

enum {
  ZETHUS_OP_INVALID = 0,
  ZETHUS_OP_ROW_NORM = 1,
  ZETHUS_OP_BIAS_ADD = 2,
  ZETHUS_OP_GELU_TANH = 3,
  ZETHUS_OP_SOFTMAX_ROWS = 4,
  ZETHUS_OP_HEADS_SPLIT = 5,
  ZETHUS_OP_HEADS_MERGE = 6,
  ZETHUS_OP_GATED_RESIDUAL = 7,
  /* ABI 1.2 */
  ZETHUS_OP_ADD = 8,
  ZETHUS_OP_DEPTH_TO_SPACE = 9,
  ZETHUS_OP_CONV = 10,
  /* ABI 1.3 */
  ZETHUS_OP_CONV_TRANSPOSE = 11,
  ZETHUS_OP_SNAKE = 12,
  ZETHUS_OP_CLAMP = 13,
  ZETHUS_OP_MUL = 14,
  ZETHUS_OP_SQRT = 15,
  ZETHUS_OP_LOG = 16,
  /* ABI 1.4 */
  ZETHUS_OP_FLASH_ATTN = 17,
  ZETHUS_OP_VEDA_SPARSE_ATTN = 18,
  /* ABI 1.8 took kind 19, the hole between the two attention kinds and 1.5. */
  ZETHUS_OP_SCATTER_GATED = 19,
  /* ABI 1.5 */
  ZETHUS_OP_GATHER_TILES = 20,
  ZETHUS_OP_SCATTER_TILES = 21,
  ZETHUS_OP_TRIP_POOL = 22,
  /* ABI 1.7 took kind 23, which 1.6 left free for it (DEQUANT_INT8 was assigned first, as 24). */
  ZETHUS_OP_TILE_SCORES = 23,
  /* ABI 1.6 */
  ZETHUS_OP_DEQUANT_INT8 = 24,
  /* ABI 1.9 */
  ZETHUS_OP_ROTATE_QUANT_INT8 = 25,
  ZETHUS_OP_DEQUANT_ACC = 26,
  /* ABI 1.11 */
  ZETHUS_OP_HEAD_ROPE = 27,
  /* ABI 1.12 */
  ZETHUS_OP_SWIGLU_ACC = 28,
  /* ABI 1.13 */
  ZETHUS_OP_VSA_SELECT = 29,
  /* ABI 1.14 */
  ZETHUS_OP_CONVERT_ROWS = 30,
  /* ABI 1.15 */
  ZETHUS_OP_DEQUANT_Q6_K = 31,
  /* ABI 1.18 */
  /* ABI 1.18 */
  ZETHUS_OP_DEQUANT_NVFP4 = 32,
  /* ABI 1.19 */
  ZETHUS_OP_QUANT_NVFP4 = 33,
  ZETHUS_OP_GEMM_NVFP4 = 34,
  /* ABI 1.20 */
  ZETHUS_OP_DEQUANT_W4A8 = 35,
  /* ABI 1.22 (renumbered from 1.18: kinds 32/33 went to the NVFP4/W4A8 series) */
  ZETHUS_OP_DIV_ROWS = 36,
  ZETHUS_OP_FINITE_ROWS = 37,
  /* ABI 1.24 */
  ZETHUS_OP_Q4_K_GEMV = 38,
  /* ABI 1.25 */
  ZETHUS_OP_Q6_K_GEMV = 39,
  /* ABI 1.26 */
  ZETHUS_OP_Q4_K_GEMM = 40,
  ZETHUS_OP_Q6_K_GEMM = 41,
  ZETHUS_OP_SILU_MUL = 42,
  ZETHUS_OP_QWEN_GDN_CONV = 43,
  ZETHUS_OP_QWEN_GDN_HEADS = 44,
  ZETHUS_OP_QWEN_ATTN_PREP = 45,
  ZETHUS_OP_QWEN_ATTN_CORE = 46,
  ZETHUS_OP_F32_GEMM = 47,
  ZETHUS_OP_Q4_K_GEMV_SPLIT = 48,
  ZETHUS_OP_Q6_K_GEMV_SPLIT = 49
};

/* VSA_SELECT's limits: the regions its table holds and the tiles of one call (the sparse attention runs at most 512, so this is not the
   bound that matters in practice). */
#define ZETHUS_VSA_SELECT_MAX_REGIONS 8u
#define ZETHUS_VSA_SELECT_MAX_TILES 1024u

/* Flags. Their meaning belongs to the kind named in the prefix; a bit that kind does not define is rejected. */
enum {
  ZETHUS_ROWNORM_RMS = 1u << 0,
  ZETHUS_ROWNORM_WEIGHT = 1u << 1,
  ZETHUS_ROWNORM_SCALE = 1u << 2,
  ZETHUS_ROWNORM_SHIFT = 1u << 3,
  ZETHUS_ROWNORM_SCALE_PLUS_ONE = 1u << 4,
  ZETHUS_ROWNORM_SILU = 1u << 5, /* ABI 1.2 */
  ZETHUS_ROWNORM_L2_CLAMP = 1u << 6, /* ABI 1.21: eps is an L2 denominator floor, incompatible with RMS */
  ZETHUS_ROWNORM_LAYERNORM = 1u << 7, /* mean-subtracted LayerNorm: (x - mean) / sqrt(var + eps), incompatible with RMS/L2_CLAMP */
  ZETHUS_SOFTMAX_OUTPUT_AUX = 1u << 0,
  ZETHUS_HEADS_SPLIT_ROPE = 1u << 0,
  ZETHUS_HEADS_MERGE_GATE = 1u << 0,
  ZETHUS_HEADS_MERGE_GATE_CHANNEL = 1u << 1, /* per-(token, channel) sigmoid gate: y[e] *= scalar * sigmoid(gate[e]) */
  /* ABI 1.2 */
  ZETHUS_CONV_BIAS = 1u << 0,
  ZETHUS_CONV_REPLICATE_AXIS0 = 1u << 1,
  ZETHUS_CONV_REPLICATE_AXIS1 = 1u << 2,
  ZETHUS_CONV_REPLICATE_AXIS2 = 1u << 3,
  /* ABI 1.23: the mirror-at-the-edge padding a VAE encoder's reflect pad asks for; refused together with the
     REPLICATE bit of the same axis. */
  ZETHUS_CONV_REFLECT_AXIS0 = 1u << 4,
  ZETHUS_CONV_REFLECT_AXIS1 = 1u << 5,
  ZETHUS_CONV_REFLECT_AXIS2 = 1u << 6,
  ZETHUS_DEPTH_TO_SPACE_DROP_FIRST = 1u << 0,
  ZETHUS_DEPTH_TO_SPACE_WIDTH_FIRST = 1u << 1,
  /* ABI 1.3 */
  ZETHUS_CONV_TRANSPOSE_BIAS = 1u << 0,
  ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS0 = 1u << 1,
  ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS1 = 1u << 2,
  ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS2 = 1u << 3,
  /* ABI 1.11 */
  ZETHUS_HEAD_ROPE_NORM = 1u << 0,
  /* ABI 1.14 */
  ZETHUS_CONVERT_AFFINE = 1u << 0,
  /* ABI 1.29 */
  ZETHUS_QWEN_ATTN_MROPE = 1u << 0, /* QWEN_ATTN_PREP: pos is F32 [2 + 3 * rows], per-row (t, h, w); pair i reads h on i % 3 == 1, w on i % 3 == 2, t otherwise */
};

#define ZETHUS_OP_MAX_BUFFERS 8u

/* The size of the 1.1 layout of zethus_op_desc: up to and including scalar. The smallest struct_size a backend accepts. */
#define ZETHUS_OP_DESC_SIZE_1_1 72u
/* The 1.2 layout (CONV and DEPTH_TO_SPACE geometry, unchanged by 1.3), up to and including pad_after, the 1.4 layout, up to
   and including attn_head_group, and the 1.5 layout, up to and including veda_video_tiles. A descriptor carries a revision's
   fields when its struct_size reaches that revision's size; a backend asks this, never sizeof(zethus_op_desc), which grows with
   every revision. */
#define ZETHUS_OP_DESC_SIZE_1_2 240u
#define ZETHUS_OP_DESC_SIZE_1_4 288u
#define ZETHUS_OP_DESC_SIZE_1_5 328u

typedef struct zethus_op_desc {
  uint32_t struct_size;
  uint32_t flags;
  zethus_op_kind kind;
  zethus_dtype dtype;     /* activation tensors */
  zethus_dtype aux_dtype; /* vectors and tables; 0 when the operation takes none */
  int32_t reserved;       /* 0 */
  int64_t rows;
  int64_t cols;
  int64_t heads;
  int64_t head_dim;
  double eps;
  double scalar;
  /* ---- ABI 1.2: the geometry of CONV and DEPTH_TO_SPACE (their definitions say which field means what). A descriptor
     whose struct_size ends before these fields has them as 0, and a backend reads them only when struct_size covers
     them. Every other operation needs them to be 0. ---- */
  int64_t extent[3];     /* input extents of axes 0, 1, 2 */
  int64_t channels_in;
  int64_t channels_out;
  int64_t groups;
  int64_t kernel[3];
  int64_t stride[3];
  int64_t dilation[3];
  int64_t pad_before[3];
  int64_t pad_after[3];
  /* ---- ABI 1.4: the geometry of FLASH_ATTN and VEDA_SPARSE_ATTN (their definitions say which field means what). A descriptor
     whose struct_size ends before these fields has them as 0, and a backend reads them only when struct_size covers them.
     Every other operation needs them to be 0. ---- */
  int64_t attn_batch;              /* FLASH_ATTN: the sequences; VEDA_SPARSE_ATTN: 0 */
  int64_t attn_key_rows;           /* FLASH_ATTN: key and value rows of one sequence; VEDA_SPARSE_ATTN: 0 */
  int64_t attn_row_stride;         /* elements between two rows of q, k, v and out; 0 means heads * head_dim */
  int64_t attn_index_head_stride;  /* VEDA_SPARSE_ATTN: elements between two heads' selection tables; 0 means T * the query stride */
  int64_t attn_index_query_stride; /* VEDA_SPARSE_ATTN: elements between two rows of one head's table; 0 means T */
  int64_t attn_head_group;         /* heads swept together; 0 leaves it to the backend, and no value changes the result */
  /* ---- ABI 1.5: the geometry of GATHER_TILES, SCATTER_TILES and TRIP_POOL (their definitions say which field means what). A
     descriptor whose struct_size ends before these fields has them as 0, and a backend reads them only when struct_size covers
     them. Every other operation needs them to be 0, and so does each of the three for a field it does not use. TILE_SCORES (1.7)
     reads veda_video_tiles alone and needs the other four to be 0. ---- */
  int64_t veda_head_first;  /* GATHER_TILES, SCATTER_TILES: the first head of the packed tensor the call covers; 0 when it covers every head */
  int64_t veda_tile_slots;  /* the three: N, the rows of the tiled side (n_tiles * 128), and the entries of perm */
  int64_t veda_row_stride;  /* GATHER_TILES, SCATTER_TILES: elements between two rows of the packed tensor; 0 means heads * head_dim */
  int64_t veda_out_stride;  /* the three: elements between two rows of the tiled side; 0 means heads * head_dim */
  int64_t veda_video_tiles; /* TRIP_POOL: the leading tiles to pool (the video tiles; the global tiles follow); TILE_SCORES: the tiles scored */
} zethus_op_desc;

/*
 * ABI 1.10. Uploads that overlap the work on the stream. buffer_upload is ordered with everything else on the context's stream and does
 * not return before its copy is done, so a host that streams the weights of block n + 1 while block n computes pays the copy's time on
 * top of the compute's. The three functions at the end of the table separate the two: the copy runs on a stream of its own, and the host
 * says in terms of marks (the ABI does not show streams) how the copy is ordered against the compute.
 *
 * context_mark          Writes a token for all the work queued on the context so far (gemm_run, op_run, uploads) to *out_mark. A token
 *                       is not 0, and a later call returns a larger one. A plugin remembers the last 64 tokens at least; an older one is
 *                       still honoured (the copy it is passed to begins after at least what had been queued then) but, for the second
 *                       rule below, it counts as 0.
 *
 * buffer_upload_async   Queues the copy of size_bytes host bytes into dst at dst_offset_bytes and returns without waiting for it. The
 *                       source is read before the call returns (the plugin stages it in memory of its own), so the host reuses or frees
 *                       src at once and the plugin keeps no pointer to it. The copy begins after the work that had been queued when
 *                       after_mark was returned has finished; after_mark 0 asks for no wait. A token the context never returned is
 *                       InvalidArgument. Copies are ordered among themselves in the order of the calls. A copy of 0 bytes is accepted
 *                       and does nothing. The host does not learn when the copy is done: it calls context_fence_uploads, or
 *                       context_synchronize.
 *
 * context_fence_uploads Everything queued on the context's stream after this call starts after every copy queued before it. The call
 *                       does not wait on the host.
 *
 * Rules. A plugin checks them on every call and answers a violation with ZETHUS_ERROR_INVALID_ARGUMENT (the refused call queues
 * nothing). A backend with a single stream copies at once and so satisfies them trivially, but it refuses the same calls, so a host that
 * runs on one backend runs on every backend.
 *   - Use after upload. A buffer that is the destination of a buffer_upload_async no fence has covered (no context_fence_uploads and no
 *     context_synchronize since) is not read or written by gemm_run, op_run, buffer_upload or buffer_download.
 *   - Overwrite after use. A buffer that gemm_run, op_run or buffer_upload used after after_mark was returned (after the last
 *     context_synchronize or buffer_download, when after_mark is 0) is not the destination of buffer_upload_async: the copy could
 *     overtake the work that reads the buffer.
 *   - buffer_free of a buffer with a copy in flight waits for the copy, and context_destroy for every copy.
 *   - context_synchronize and buffer_download wait for the copy stream too: when they return nothing is in flight.
 * The memory a plugin stages sources in is its own and bounded (the HIP plugin uses a ring of pinned host memory of 64 MiB at most, and
 * the call waits for a free part of it when the copies in flight hold all of it), so a host with more bytes to move calls more often.
 */

/*
 * ABI 1.16. What a context holds on the device. context_memory writes the plugin's own bookkeeping to *out:
 *
 *   live_bytes   the device memory the plugin holds for the context now: the buffers behind its buffer_alloc handles that are not freed, and
 *                whatever the plugin allocates for itself and keeps between calls (a workspace it grows, a table), in the sizes it asked the
 *                vendor runtime for, not the rounded ones the runtime may reserve.
 *   peak_bytes   the most live_bytes has been since the context was created. It never decreases and is never below live_bytes.
 *   allocations  the successful allocations counted into live_bytes, since the context was created.
 *   frees        the successful releases, since the context was created (allocations - frees is the number of blocks held now).
 *
 * A failed allocation counts nothing. Not counted: the workspaces the vendor libraries make for themselves, memory a kernel allocates
 * outside the plugin's own allocation path, what the runtime reserves for the context, and host memory of any kind (the pinned ring that
 * buffer_upload_async stages in is host memory). The numbers say what the plugin placed on the device, not what the card holds in all: a
 * host that needs the card's total asks the driver, and a leak inside a vendor library stays invisible to them.
 *
 * The call reads the plugin's bookkeeping. It makes no vendor call and does not wait for queued work, so a host can ask between the rounds
 * of a run without touching the stream. Like every call on a context it is serialised by the caller.
 *
 * Honest in both directions. A plugin that counts sets ZETHUS_BACKEND_FLAG_MEMORY_COUNTERS in describe's flags and answers every
 * context_memory with ZETHUS_OK and the four fields written; a plugin that does not leaves the flag clear and answers
 * ZETHUS_ERROR_UNSUPPORTED, so a caller's own bytes in *out survive the call. A zero is never how a plugin says that it cannot count. A null
 * out or a struct_size below ZETHUS_CONTEXT_MEMORY_SIZE_1_16 is ZETHUS_ERROR_INVALID_ARGUMENT, a stale or foreign context
 * ZETHUS_ERROR_INVALID_HANDLE. Whatever the status, struct_size is the caller's and stays; on any status but ZETHUS_OK nothing else of *out is
 * touched. The shared kit (native/backends/common) also holds a counting plugin to what it can see: the counters are never below what the
 * host's own buffer calls put on the context, and a plugin whose numbers contradict each other (a peak below the live bytes, more releases
 * than allocations) is refused with ZETHUS_ERROR_INTERNAL, so a counter that counts nothing cannot pass for one that counts.
 */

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

  /* ---- ABI 1.1. A host that only needs 1.0 never reads past gemm_run. ---- */

  /* Validates the descriptor and reports whether this backend supports it, without buffers: ZETHUS_OK,
     INVALID_ARGUMENT or UNSUPPORTED. No vendor runtime call, no device access, thread safe. */
  zethus_status (*op_check)(const zethus_op_desc* desc, zethus_error* err);
  /* Enqueues the operation on the context's stream. `buffers` holds the buffer references the operation
     lists, in that order; buffer_count must equal their number. */
  zethus_status (*op_run)(zethus_context* ctx, const zethus_op_desc* desc, const zethus_buffer_ref* buffers,
                          uint32_t buffer_count, zethus_error* err);

  /* ---- ABI 1.10. A host that only needs 1.9 never reads past op_run. The rules are in the block above the table. ---- */

  zethus_status (*context_mark)(zethus_context* ctx, uint64_t* out_mark, zethus_error* err);
  zethus_status (*buffer_upload_async)(zethus_context* ctx, zethus_buffer dst, uint64_t dst_offset_bytes,
                                       const void* src, uint64_t size_bytes, uint64_t after_mark, zethus_error* err);
  zethus_status (*context_fence_uploads)(zethus_context* ctx, zethus_error* err);

  /* ---- ABI 1.16. A host that only needs 1.15 never reads past context_fence_uploads. The rules are in the block above the table. ---- */

  zethus_status (*context_memory)(zethus_context* ctx, zethus_context_memory* out, zethus_error* err);

  /* ---- ABI 1.27. The step graph: record a run of operations once, replay it as one submission. A host that
     only needs 1.26 never reads past context_memory. The rules are in the block below the table. ---- */

  zethus_status (*graph_begin)(zethus_context* ctx, zethus_error* err);
  zethus_status (*graph_end)(zethus_context* ctx, uint64_t* out_graph, zethus_error* err);
  zethus_status (*graph_play)(zethus_context* ctx, uint64_t graph, zethus_error* err);
  zethus_status (*graph_destroy)(zethus_context* ctx, uint64_t graph, zethus_error* err);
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
