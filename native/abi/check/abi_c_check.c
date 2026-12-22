/*
 * Compile-time check of the plugin ABI header: it must be valid C11, and the version 1.x layout is frozen.
 * The structs and table entries that 1.0 defined keep their offsets in every later 1.x (the new ones are appended);
 * the additions of each revision are pinned below the 1.0 block. If one of these assertions fails after an edit to backend.h,
 * the edit changed the ABI: bump ZETHUS_ABI_VERSION_MAJOR (or make the change append-only and bump the
 * minor) and update the numbers here deliberately.
 */
#include <zethus/abi/backend.h>

#define ZT_ABI_ASSERT(cond) _Static_assert(cond, #cond)

ZT_ABI_ASSERT(sizeof(void*) == 8);
ZT_ABI_ASSERT(ZETHUS_ABI_VERSION_MAJOR == 1u && ZETHUS_ABI_VERSION_MINOR == 29u);

ZT_ABI_ASSERT(sizeof(zethus_error) == 320);
ZT_ABI_ASSERT(offsetof(zethus_error, status) == 4);
ZT_ABI_ASSERT(offsetof(zethus_error, vendor_code) == 8);
ZT_ABI_ASSERT(offsetof(zethus_error, vendor_api) == 16);
ZT_ABI_ASSERT(offsetof(zethus_error, message) == 64);

ZT_ABI_ASSERT(sizeof(zethus_buffer_ref) == 16);
ZT_ABI_ASSERT(offsetof(zethus_buffer_ref, offset_bytes) == 8);

ZT_ABI_ASSERT(sizeof(zethus_backend_description) == 280);
ZT_ABI_ASSERT(offsetof(zethus_backend_description, name) == 8);
ZT_ABI_ASSERT(offsetof(zethus_backend_description, vendor) == 40);
ZT_ABI_ASSERT(offsetof(zethus_backend_description, version) == 72);
ZT_ABI_ASSERT(offsetof(zethus_backend_description, build_libraries) == 120);

ZT_ABI_ASSERT(sizeof(zethus_gemm_type_combo) == 16);
ZT_ABI_ASSERT(sizeof(zethus_gemm_impl_info) == 368);
ZT_ABI_ASSERT(offsetof(zethus_gemm_impl_info, name) == 8);
ZT_ABI_ASSERT(offsetof(zethus_gemm_impl_info, library) == 56);
ZT_ABI_ASSERT(offsetof(zethus_gemm_impl_info, combo_count) == 104);
ZT_ABI_ASSERT(offsetof(zethus_gemm_impl_info, combos) == 112);

ZT_ABI_ASSERT(sizeof(zethus_context_options) == 16);
ZT_ABI_ASSERT(sizeof(zethus_context_info) == 344);
ZT_ABI_ASSERT(offsetof(zethus_context_info, device_name) == 8);
ZT_ABI_ASSERT(offsetof(zethus_context_info, architecture) == 136);
ZT_ABI_ASSERT(offsetof(zethus_context_info, total_memory_bytes) == 168);
ZT_ABI_ASSERT(offsetof(zethus_context_info, free_memory_bytes) == 176);
ZT_ABI_ASSERT(offsetof(zethus_context_info, runtime_version) == 184);
ZT_ABI_ASSERT(offsetof(zethus_context_info, library_versions) == 216);

ZT_ABI_ASSERT(sizeof(zethus_gemm_desc) == 136);
ZT_ABI_ASSERT(offsetof(zethus_gemm_desc, m) == 8);
ZT_ABI_ASSERT(offsetof(zethus_gemm_desc, batch) == 32);
ZT_ABI_ASSERT(offsetof(zethus_gemm_desc, trans_a) == 40);
ZT_ABI_ASSERT(offsetof(zethus_gemm_desc, a_type) == 48);
ZT_ABI_ASSERT(offsetof(zethus_gemm_desc, compute_type) == 60);
ZT_ABI_ASSERT(offsetof(zethus_gemm_desc, lda) == 64);
ZT_ABI_ASSERT(offsetof(zethus_gemm_desc, stride_a) == 88);
ZT_ABI_ASSERT(offsetof(zethus_gemm_desc, alpha) == 112);
ZT_ABI_ASSERT(offsetof(zethus_gemm_desc, beta) == 120);
ZT_ABI_ASSERT(offsetof(zethus_gemm_desc, implementation) == 128);

ZT_ABI_ASSERT(sizeof(zethus_gemm_report) == 56);
ZT_ABI_ASSERT(offsetof(zethus_gemm_report, implementation) == 8);

ZT_ABI_ASSERT(offsetof(zethus_backend_api, describe) == 16);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, gemm_run) == 16 + 12 * 8); /* the last 1.0 entry */

/* ---- 1.1 additions ---- */
ZT_ABI_ASSERT(ZETHUS_OP_DESC_SIZE_1_1 == 72u);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, extent) == ZETHUS_OP_DESC_SIZE_1_1); /* 1.2 appended after scalar */
ZT_ABI_ASSERT(offsetof(zethus_op_desc, flags) == 4);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, kind) == 8);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, dtype) == 12);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, aux_dtype) == 16);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, reserved) == 20);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, rows) == 24);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, cols) == 32);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, heads) == 40);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, head_dim) == 48);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, eps) == 56);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, scalar) == 64);
ZT_ABI_ASSERT(ZETHUS_OP_MAX_BUFFERS == 8u);

/* ---- 1.2 additions: the geometry appended to zethus_op_desc, and the new kinds ---- */
ZT_ABI_ASSERT(ZETHUS_OP_DESC_SIZE_1_2 == 240u); /* the 1.2 layout ends here; the struct has grown since (see 1.4 below) */
ZT_ABI_ASSERT(offsetof(zethus_op_desc, pad_after) + 3 * sizeof(int64_t) == ZETHUS_OP_DESC_SIZE_1_2);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, extent) == 72);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, channels_in) == 96);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, channels_out) == 104);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, groups) == 112);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, kernel) == 120);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, stride) == 144);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, dilation) == 168);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, pad_before) == 192);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, pad_after) == 216);
ZT_ABI_ASSERT(ZETHUS_OP_GATED_RESIDUAL == 7 && ZETHUS_OP_ADD == 8 && ZETHUS_OP_DEPTH_TO_SPACE == 9 && ZETHUS_OP_CONV == 10);
ZT_ABI_ASSERT(ZETHUS_ROWNORM_SILU == (1u << 5));
ZT_ABI_ASSERT(offsetof(zethus_backend_api, op_check) == 16 + 13 * 8);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, op_run) == 16 + 14 * 8);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, op_run) + 8 == 16 + 15 * 8); /* the 1.1 table ends at op_run */

/* ---- 1.3 additions: six new kinds and the transposed convolution's flags; no layout moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_CONV_TRANSPOSE == 11 && ZETHUS_OP_SNAKE == 12 && ZETHUS_OP_CLAMP == 13 && ZETHUS_OP_MUL == 14 &&
              ZETHUS_OP_SQRT == 15 && ZETHUS_OP_LOG == 16);
ZT_ABI_ASSERT(ZETHUS_CONV_TRANSPOSE_BIAS == (1u << 0) && ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS2 == (1u << 3));

/* ---- 1.4 additions: the two attention kinds and the geometry appended to zethus_op_desc; no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_FLASH_ATTN == 17 && ZETHUS_OP_VEDA_SPARSE_ATTN == 18);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, attn_batch) == ZETHUS_OP_DESC_SIZE_1_2); /* appended after pad_after */
ZT_ABI_ASSERT(offsetof(zethus_op_desc, attn_key_rows) == 248);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, attn_row_stride) == 256);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, attn_index_head_stride) == 264);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, attn_index_query_stride) == 272);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, attn_head_group) == 280);
ZT_ABI_ASSERT(ZETHUS_OP_DESC_SIZE_1_4 == 288u); /* the 1.4 layout ends here; the struct has grown since (see 1.5 below) */
ZT_ABI_ASSERT(offsetof(zethus_op_desc, attn_head_group) + sizeof(int64_t) == ZETHUS_OP_DESC_SIZE_1_4);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, op_run) + 8 == 16 + 15 * 8); /* the 1.1 table ends at op_run */ /* the function table did not change */

/* ---- 1.5 additions: the three tile-order kinds (19 was left unassigned; 1.8 took it) and the Veda geometry appended to
   zethus_op_desc ---- */
ZT_ABI_ASSERT(ZETHUS_OP_GATHER_TILES == 20 && ZETHUS_OP_SCATTER_TILES == 21 && ZETHUS_OP_TRIP_POOL == 22);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, veda_head_first) == ZETHUS_OP_DESC_SIZE_1_4); /* appended after attn_head_group */
ZT_ABI_ASSERT(offsetof(zethus_op_desc, veda_tile_slots) == 296);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, veda_row_stride) == 304);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, veda_out_stride) == 312);
ZT_ABI_ASSERT(offsetof(zethus_op_desc, veda_video_tiles) == 320);
ZT_ABI_ASSERT(ZETHUS_OP_DESC_SIZE_1_5 == 328u && sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, op_run) + 8 == 16 + 15 * 8); /* the 1.1 table ends at op_run */ /* the function table did not change */

/* ---- 1.6 additions: DEQUANT_INT8 (23 was left for 1.7); no field, no layout and no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_DEQUANT_INT8 == 24 && ZETHUS_OP_TRIP_POOL + 1 == 23);
ZT_ABI_ASSERT(ZETHUS_DTYPE_I8 == 5); /* the operation's quantized operand */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, op_run) + 8 == 16 + 15 * 8); /* the 1.1 table ends at op_run */

/* ---- 1.7 additions: TILE_SCORES takes the kind 1.6 left free; it reads veda_video_tiles of the 1.5 layout, so no field, no
   layout and no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_TILE_SCORES == 23 && ZETHUS_OP_TILE_SCORES == ZETHUS_OP_TRIP_POOL + 1 &&
              ZETHUS_OP_TILE_SCORES + 1 == ZETHUS_OP_DEQUANT_INT8);
ZT_ABI_ASSERT(ZETHUS_DTYPE_F32 == 1 && ZETHUS_DTYPE_BF16 == 3); /* the features and the scores, and the weights */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, op_run) + 8 == 16 + 15 * 8); /* the 1.1 table ends at op_run */

/* ---- 1.8 additions: SCATTER_GATED takes kind 19, the hole between the attention kinds and the tile-order kinds; it reads the
   fields SCATTER_TILES reads, so no field, no layout and no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_SCATTER_GATED == 19 && ZETHUS_OP_SCATTER_GATED == ZETHUS_OP_VEDA_SPARSE_ATTN + 1 &&
              ZETHUS_OP_SCATTER_GATED + 1 == ZETHUS_OP_GATHER_TILES);
ZT_ABI_ASSERT(ZETHUS_DTYPE_F32 == 1 && ZETHUS_DTYPE_BF16 == 3 && ZETHUS_DTYPE_I32 == 9); /* the coarse branch, the tensors, the permutation */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, op_run) + 8 == 16 + 15 * 8); /* the 1.1 table ends at op_run */

/* ---- 1.9 additions: ROTATE_QUANT_INT8 and DEQUANT_ACC take the two kinds after DEQUANT_INT8; they read the 1.1 fields (rows,
   cols, dtype, aux_dtype, scalar), so no field, no layout and no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_ROTATE_QUANT_INT8 == 25 && ZETHUS_OP_ROTATE_QUANT_INT8 == ZETHUS_OP_DEQUANT_INT8 + 1 &&
              ZETHUS_OP_DEQUANT_ACC == 26 && ZETHUS_OP_DEQUANT_ACC == ZETHUS_OP_ROTATE_QUANT_INT8 + 1);
ZT_ABI_ASSERT(ZETHUS_DTYPE_I8 == 5 && ZETHUS_DTYPE_I32 == 9 && ZETHUS_DTYPE_F32 == 1 && ZETHUS_DTYPE_BF16 == 3); /* q, acc, the scales, x */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, op_run) + 8 == 16 + 15 * 8); /* the 1.1 table ends at op_run */

/* ---- 1.10 additions: three entries appended to the function table after op_run; no kind, field or layout moved ---- */
ZT_ABI_ASSERT(offsetof(zethus_backend_api, context_mark) == 16 + 15 * 8); /* the first entry past op_run */
ZT_ABI_ASSERT(offsetof(zethus_backend_api, buffer_upload_async) == 16 + 16 * 8);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, context_fence_uploads) == 16 + 17 * 8);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, context_fence_uploads) + 8 == 16 + 18 * 8); /* the table ends at context_fence_uploads until 1.16 */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);

/* ---- 1.11 additions: HEAD_ROPE takes the kind after DEQUANT_ACC and one flag; it reads the 1.1 fields (rows, cols, heads, head_dim,
   dtype, aux_dtype, eps, flags), so no field, no layout and no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_HEAD_ROPE == 27 && ZETHUS_OP_HEAD_ROPE == ZETHUS_OP_DEQUANT_ACC + 1);
ZT_ABI_ASSERT(ZETHUS_HEAD_ROPE_NORM == (1u << 0));
ZT_ABI_ASSERT(offsetof(zethus_backend_api, context_fence_uploads) + 8 == 16 + 18 * 8); /* the table ends at context_fence_uploads until 1.16 */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);

/* ---- 1.12 additions: SWIGLU_ACC takes the kind after HEAD_ROPE and no flag; it reads the 1.1 fields (rows, cols, dtype, aux_dtype), so no
   field, no layout and no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_SWIGLU_ACC == 28 && ZETHUS_OP_SWIGLU_ACC == ZETHUS_OP_HEAD_ROPE + 1);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, context_fence_uploads) + 8 == 16 + 18 * 8); /* the table ends at context_fence_uploads until 1.16 */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);

/* ---- 1.13 additions: VSA_SELECT takes the kind after SWIGLU_ACC and no flag; it reads heads, cols and veda_video_tiles, which exist since 1.5,
   so no field, no layout and no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_VSA_SELECT == 29 && ZETHUS_OP_VSA_SELECT == ZETHUS_OP_SWIGLU_ACC + 1);
ZT_ABI_ASSERT(ZETHUS_VSA_SELECT_MAX_REGIONS == 8u && ZETHUS_VSA_SELECT_MAX_TILES == 1024u);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, context_fence_uploads) + 8 == 16 + 18 * 8); /* the table ends at context_fence_uploads until 1.16 */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);

/* ---- 1.14 additions: CONVERT_ROWS takes the kind after VSA_SELECT and one flag; it reads the 1.1 fields (rows, cols, dtype, aux_dtype, flags), so
   no field, no layout and no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_CONVERT_ROWS == 30 && ZETHUS_OP_CONVERT_ROWS == ZETHUS_OP_VSA_SELECT + 1);
ZT_ABI_ASSERT(ZETHUS_CONVERT_AFFINE == (1u << 0));

/* ---- 1.15 additions: DEQUANT_Q6_K takes the kind after CONVERT_ROWS and no flag; it reads the 1.1 fields (rows, cols,
   dtype), so no field, no layout and no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_DEQUANT_Q6_K == 31 && ZETHUS_OP_DEQUANT_Q6_K == ZETHUS_OP_CONVERT_ROWS + 1);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, context_fence_uploads) + 8 == 16 + 18 * 8); /* the table ends at context_fence_uploads until 1.16 */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);

/* ---- 1.16 additions: context_memory is the one entry appended after context_fence_uploads, the description gains one flag bit, and the
   counters travel in a struct of their own; no kind, no descriptor field and no earlier entry moved ---- */
ZT_ABI_ASSERT(offsetof(zethus_backend_api, context_memory) == 16 + 18 * 8); /* the first entry past context_fence_uploads */
ZT_ABI_ASSERT(offsetof(zethus_backend_api, context_memory) + 8 == 16 + 19 * 8); /* the table grew only at its tail, at 1.27 */
ZT_ABI_ASSERT(ZETHUS_BACKEND_FLAG_DEVICE == 1u && ZETHUS_BACKEND_FLAG_MEMORY_COUNTERS == 2u); /* distinct bits of describe's flags */
ZT_ABI_ASSERT(ZETHUS_CONTEXT_MEMORY_SIZE_1_16 == 40u && sizeof(zethus_context_memory) == ZETHUS_CONTEXT_MEMORY_SIZE_1_16);
ZT_ABI_ASSERT(offsetof(zethus_context_memory, reserved) == 4);
ZT_ABI_ASSERT(offsetof(zethus_context_memory, live_bytes) == 8);
ZT_ABI_ASSERT(offsetof(zethus_context_memory, peak_bytes) == 16);
ZT_ABI_ASSERT(offsetof(zethus_context_memory, allocations) == 24);
ZT_ABI_ASSERT(offsetof(zethus_context_memory, frees) == 32);
ZT_ABI_ASSERT(sizeof(zethus_backend_description) == 280); /* describe did not grow: the flag lives in the bits it already had */

/* ---- 1.18 additions: DEQUANT_NVFP4 takes the kind after DEQUANT_Q6_K and no flag; it reads the 1.1 fields (rows, cols, dtype, scalar), so no
   field, no layout and no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_DEQUANT_NVFP4 == 32 && ZETHUS_OP_DEQUANT_NVFP4 == ZETHUS_OP_DEQUANT_Q6_K + 1);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, context_memory) + 8 == 16 + 19 * 8); /* the table grew only at its tail, at 1.27 */ /* the table did not grow */

/* ---- 1.19 additions: QUANT_NVFP4 and GEMM_NVFP4 take the two kinds after DEQUANT_NVFP4 and no flag; they read the 1.1 fields only (GEMM_NVFP4
   keeps its output width in heads), so no field, no layout and no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_QUANT_NVFP4 == 33 && ZETHUS_OP_QUANT_NVFP4 == ZETHUS_OP_DEQUANT_NVFP4 + 1);
ZT_ABI_ASSERT(ZETHUS_OP_GEMM_NVFP4 == 34 && ZETHUS_OP_GEMM_NVFP4 == ZETHUS_OP_QUANT_NVFP4 + 1);

/* ---- 1.20 additions: DEQUANT_W4A8 takes the kind after GEMM_NVFP4 and no flag; it reads the 1.1 fields (rows, cols, dtype, aux_dtype), so no field,
   no layout and no table entry moved ---- */
ZT_ABI_ASSERT(ZETHUS_OP_DEQUANT_W4A8 == 35 && ZETHUS_OP_DEQUANT_W4A8 == ZETHUS_OP_GEMM_NVFP4 + 1);

/* ---- 1.21 additions: ROW_NORM L2_CLAMP is one flag bit; no kind, field, layout or table change ---- */
ZT_ABI_ASSERT(ZETHUS_ROWNORM_L2_CLAMP == (1u << 6));
ZT_ABI_ASSERT(offsetof(zethus_backend_api, context_memory) + 8 == 16 + 19 * 8); /* the table grew only at its tail, at 1.27 */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);

/* ---- 1.22 additions: DIV_ROWS and FINITE_ROWS take the two kinds after DEQUANT_W4A8 (renumbered from 32/33, which the NVFP4/W4A8 series
   above took); no table append or layout change ---- */
ZT_ABI_ASSERT(ZETHUS_OP_DIV_ROWS == 36 && ZETHUS_OP_DIV_ROWS == ZETHUS_OP_DEQUANT_W4A8 + 1);
ZT_ABI_ASSERT(ZETHUS_OP_FINITE_ROWS == 37 && ZETHUS_OP_FINITE_ROWS == ZETHUS_OP_DIV_ROWS + 1);
ZT_ABI_ASSERT(ZETHUS_DTYPE_F32 == 1 && ZETHUS_DTYPE_I32 == 9);
ZT_ABI_ASSERT(offsetof(zethus_backend_api, context_memory) + 8 == 16 + 19 * 8); /* the table grew only at its tail, at 1.27 */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);

/* ---- 1.24 additions: Q4_K_GEMV is the kind after FINITE_ROWS; a fused device matvec over the 144-byte blocks of a GGUF Q4_K weight,
   so the block is 144 bytes wide and holds 256 weights. No table append or layout change ---- */
ZT_ABI_ASSERT(ZETHUS_OP_Q4_K_GEMV == 38 && ZETHUS_OP_Q4_K_GEMV == ZETHUS_OP_FINITE_ROWS + 1);
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);

/* ---- 1.25 additions: Q6_K_GEMV is the kind after Q4_K_GEMV; the same fused device matvec over the 210-byte blocks of a GGUF Q6_K
   weight (the Prompt+ output head). No table append or layout change ---- */
ZT_ABI_ASSERT(ZETHUS_OP_Q6_K_GEMV == 39 && ZETHUS_OP_Q6_K_GEMV == ZETHUS_OP_Q4_K_GEMV + 1);
ZT_ABI_ASSERT(sizeof(zethus_backend_api) == 16 + 23 * 8); /* ABI 1.27: four graph entries appended */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);

/* ---- 1.26 additions: Q4_K_GEMM / Q6_K_GEMM are the matvec kinds over a batch of vectors (the batch rides in heads, which the
   1.1 layout already carries) and SILU_MUL is the MLP gate. No table append or layout change ---- */
ZT_ABI_ASSERT(ZETHUS_OP_Q4_K_GEMM == 40 && ZETHUS_OP_Q6_K_GEMM == 41 && ZETHUS_OP_SILU_MUL == 42 &&
              ZETHUS_OP_Q4_K_GEMM == ZETHUS_OP_Q6_K_GEMV + 1);
ZT_ABI_ASSERT(ZETHUS_OP_QWEN_GDN_CONV == 43 && ZETHUS_OP_QWEN_GDN_HEADS == 44 && ZETHUS_OP_QWEN_ATTN_PREP == 45 &&
              ZETHUS_OP_QWEN_ATTN_CORE == 46 && ZETHUS_OP_F32_GEMM == 47 && ZETHUS_OP_QWEN_GDN_CONV == ZETHUS_OP_SILU_MUL + 1);
ZT_ABI_ASSERT(ZETHUS_OP_Q4_K_GEMV_SPLIT == 48 && ZETHUS_OP_Q6_K_GEMV_SPLIT == 49 && ZETHUS_OP_Q4_K_GEMV_SPLIT == ZETHUS_OP_F32_GEMM + 1);
ZT_ABI_ASSERT(sizeof(zethus_backend_api) == 16 + 23 * 8); /* ABI 1.27: four graph entries appended */
ZT_ABI_ASSERT(sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);

/* A C translation unit can also drive the error helper. */
int zethus_abi_c_check_error_init(void) {
  zethus_error err;
  zethus_error_init(&err);
  return (err.struct_size == sizeof err && err.message[0] == '\0' && err.status == ZETHUS_OK) ? 0 : 1;
}
