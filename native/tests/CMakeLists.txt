# In-tree test harness and every host test executable.
add_library(zethus_test_support STATIC support/zt_main.cpp)
target_include_directories(zethus_test_support PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/support")
target_link_libraries(zethus_test_support PUBLIC zethus_runtime)
zethus_target_defaults(zethus_test_support)

zethus_add_test(runtime_test
    SOURCES runtime/runtime_test.cpp
    LIBS zethus_runtime)

zethus_add_test(formats_test
    SOURCES formats/formats_test.cpp
    LIBS zethus_formats)

zethus_add_test(w4a8_test
    SOURCES formats/w4a8_test.cpp
    LIBS zethus_formats)

# The NVFP4 host decode (Z-834): the E2M1 table, the E4M3 scale byte, the cuBLAS scale swizzle, the nibble order, the
# three output types, the split of rows, the refusals and a quantize/decode round trip, every expected value computed by
# hand from the format's definition (no golden fixture is in the tree and no Eros checkpoint is here to cut one from).
# Host code only, no HIP, no GPU, no checkpoint.
zethus_add_test(nvfp4_test
    SOURCES formats/nvfp4_test.cpp
    LIBS zethus_formats)

# The W4A8 DEVICE decode's CPU half (Z-823): the reference in zethus/hip/w4a8_reference.hpp against the host decoder on
# every golden case, plus the three bit-exactness traps (low nibble first, ties-to-even, a NaN scale zeroing its group).
# Host code only, no HIP, no GPU: the device case of this file is registered under ZETHUS_ENABLE_HIP in the HIP
# backends' CMakeLists.txt, where the kernel's code object and the plugin exist.
zethus_add_test(hip_w4a8_test
    SOURCES backends/hip_w4a8_test.cpp
    LIBS zethus_formats)

# The GGUF reader and the ggml-exact Q6_K dequantizer: synthetic files, a hostile-header corpus, a
# per-position oracle written independently of the production loop, and the real uncensored
# checkpoint when it is present (skipped without it). Host code only.
zethus_add_test(gguf_test
    SOURCES formats/gguf_test.cpp
    LIBS zethus_formats
    LABELS real-files
    SKIPPABLE
    TIMEOUT 900)

zethus_add_test(models_test
    SOURCES models/models_test.cpp
    LIBS zethus_models)

# Per-family host tests are drop-in fragments under families/*.cmake (Z-835), included at the foot of this file.

# What a core claims for a family (models/qualification.hpp): the file format and its refusals, the binding to
# the backend the evidence was earned on, the directory loader, and the repository's own claims checked against
# the manifests they name and the receipts they cite.
# The LoRA adapter math (Z-174): PEFT's factor and update against the same arithmetic in double, on bf16, int8 and fp8
# bases, and the two write-back forms. Host code only.
zethus_add_test(lora_math_test
    SOURCES models/lora_math_test.cpp
    LIBS zethus_lora)

# The committed fixture QA's probes pin to, recomputed against the library that emitted it: the artifact cannot drift from
# the code without this test failing.
zethus_add_test(lora_fixture_test
    SOURCES models/lora_fixture_test.cpp
    LIBS zethus_lora zethus_formats zethus_models)

# Z-179: the two representations of one adapter - the LTX path's `LowRankFactors` with its per-module factor, and
# `zethus::lora::Adapter` with alpha/strength - held to each other and to a double referee over the raw factors, including
# the translation a file with no `.alpha` needs (alpha = rank, not 1, or a 384-rank LoRA is applied at 1/384). Host only.
zethus_add_test(ltx25_lora_factor_parity_test
    SOURCES models/ltx25_lora_factor_parity_test.cpp
    LIBS zethus_lora zethus_formats zethus_ltx25)

# The FP8 (W8A16) weight path (Z-830): the E4M3/E5M2 decode against an independent ldexp oracle on every byte,
# the comfy_quant format parser, a synthetic sulphur-style layer read to float32 and stored as F32/BF16/F16
# (byte-identical to decode-then-encode), every refusal, and one real sulphur layer when the checkpoint is
# present (skipped without it). Host code only: no HIP, no GPU.
zethus_add_test(ltx25_fp8_weights_test
    SOURCES models/ltx25_fp8_weights_test.cpp
    LIBS zethus_ltx25 zethus_formats
    LABELS real-files
    SKIPPABLE
    TIMEOUT 600)

zethus_add_test(w4a8_reader_test
    SOURCES core/w4a8_reader_test.cpp
    LIBS zethus_ltx25 zethus_formats
    LABELS real-files
    SKIPPABLE
    TIMEOUT 600)

zethus_add_test(qualification_test
    SOURCES models/qualification_test.cpp
    LIBS zethus_models)

# What a family declares about the adapters it can take (models/adapters.hpp, Z-175): the file format and its refusals,
# the judgement of one adapter and of a stack against a declaration, the directory loader, and the repository's own
# declarations checked against the manifests they name and the limits the gateway enforces. Host code only.
zethus_add_test(adapters_test
    SOURCES models/adapters_test.cpp
    LIBS zethus_models)

# What an adapter file holds, read from its safetensors header (models/adapter_file.hpp, Z-179): the two factor spellings, dotted and
# flattened module names, a rank that differs from module to module, the alpha tensors, and each way a file stops being a plain
# low-rank adapter. The files are written by the test. Host code only.
zethus_add_test(adapter_file_test
    SOURCES models/adapter_file_test.cpp
    LIBS zethus_models)

# The same reader over the adapter files of the library itself (<checkpoints>/loras, never committed): headers and a few scalar tensors
# only. Reported as skipped without the files.
zethus_add_test(adapter_library_test
    SOURCES models/adapter_library_test.cpp
    LIBS zethus_models
    LABELS real-files
    SKIPPABLE
    TIMEOUT 600)

# Which modules of a family an adapter addresses and whether the shapes agree (models/adapter_binding.hpp, Z-179): the reference loader's
# decisions on hand-made module lists and on a checkpoint header the test writes. Host code only.
zethus_add_test(adapter_binding_test
    SOURCES models/adapter_binding_test.cpp
    LIBS zethus_models)

# The adapters of one job opened against a family (models/adapter_stack.hpp, Z-179 item 4): files the test writes with real factor bytes, bound
# against a miniature transformer header, the views and factors the model is handed, a stack of two on one layer, strength 0, the text path left
# out, and each refusal by adapter and module. Host code only.
zethus_add_test(adapter_stack_test
    SOURCES models/adapter_stack_test.cpp
    LIBS zethus_models)

# The "backends" command loads the plugins built beside the program, so the mock plugin must exist first.
zethus_add_test(cli_test
    SOURCES core/cli_test.cpp
    LIBS zethus_cli
    DEPENDS zethus_backend_mock)

# Z-810: the core's last word. A process that ends through std::terminate or abort() says why on stderr and ends with its own exit status (cli::install_terminate_report): the cases run this program again as a child with the handler
# installed, once with an exception thrown on a thread that nothing catches and once with an abort on a thread, and read what the child wrote and the status it ended with. CPU only: no engine, no backend, no plugin.
zethus_add_test(terminate_report_test
    SOURCES core/terminate_report_test.cpp
    LIBS zethus_cli)

# Z-350: the sliced process wait, with a seeded child - an exit on the first check, an exit after a few, a wedge that a cancel ends between
# slices, a wedge that ends at the limit, and the old unbounded shape still returning on an exit. CPU only, no process started.
zethus_add_test(process_wait_test
    SOURCES core/process_wait_test.cpp
    LIBS zethus_ltx25)

# ---- the gateway <-> core protocol ---------------------------------------------------------------
# Wire codec and messages, against the gateway's own golden frames. Portable: the same test runs on every
# platform and under every sanitizer.
zethus_add_test(ipc_wire_test
    SOURCES core/ipc_wire_test.cpp
    LIBS zethus_ipc)

# One channel over one in-memory stream: framing, the refusal rules, send ordering. Portable.
zethus_add_test(ipc_channel_test
    SOURCES core/ipc_channel_test.cpp
    LIBS zethus_ipc)

# The job engine, driven directly. It runs the mock backend plugin that is built beside the program.
zethus_add_test(ipc_engine_test
    SOURCES core/ipc_engine_test.cpp
    LIBS zethus_ipc
    DEPENDS zethus_backend_mock)

# The two lines a family job writes to the core's log (ipc/trace.hpp, Z-267 and Z-268): how its exit was spent and what the plugin held on the
# device, against the grammar a reader of the log parses. Host code only, no backend.
zethus_add_test(ipc_trace_test
    SOURCES core/ipc_trace_test.cpp
    LIBS zethus_ipc)

# The operating system's account of the process's GPU memory (ipc/os_gpu_memory.hpp): the conversion on every platform, and on a machine with an adapter the
# reader's answer for a process that has put nothing on the card. No device is created.
zethus_add_test(os_gpu_memory_test
    SOURCES core/os_gpu_memory_test.cpp
    LIBS zethus_ipc)

# A job's adapters on the LTX 2.5 route (ipc/adapters.hpp, Z-179 item 4): the provider the pipeline reads them through, the layers the model applies
# adapters to, what is refused before anything is loaded, and the receipt's account of each adapter. A miniature transformer and adapter files with
# real factor bytes are written by the test (support/adapter_fixture.hpp). Host code only.
zethus_add_test(ipc_adapters_test
    SOURCES core/ipc_adapters_test.cpp
    LIBS zethus_ipc)

# The LTX pipeline plan (Z-111) against the family manifest and the sampler's compiled schedules:
# the composition as data, refused on any drift. No backend needed.
zethus_add_test(ltx25_pipeline_plan_test
    SOURCES core/ltx25_pipeline_plan_test.cpp
    LIBS zethus_ltx25 zethus_models)

# The Z-820 O4 tier ceiling: pure arithmetic, judged on the CPU (the pipeline applies it where the device is queried).
zethus_add_test(vram_tier_test
    SOURCES core/vram_tier_test.cpp
    LIBS zethus_ltx25)

# The pipeline runner (Z-111) on the mock plugin with synthetic weights: the staged-text contract,
# the position formulas, the noise source, and one whole tiny run (text head, both sampler stages,
# the upsample between them, both decoders, the vocoder, the ffmpeg mux). No checkpoint.
zethus_add_test(ltx25_pipeline_test
    SOURCES core/ltx25_pipeline_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock
    TIMEOUT 600)

zethus_add_test(wan22_checkpoint_test
    SOURCES models/wan22_checkpoint_test.cpp
    LIBS zethus_models
    LABELS real-files
    SKIPPABLE
    TIMEOUT 300)

zethus_add_test(wan22_vae_checkpoint_test
    SOURCES models/wan22_vae_checkpoint_test.cpp
    LIBS zethus_models
    LABELS real-files
    SKIPPABLE
    TIMEOUT 300)

# The uncensored family end to end on the device: the real GGUF transformer and companions through
# the pipeline runner twice, byte-identical stage latents the gate. Skipped without the files or a
# HIP plugin; run under the GPU lease. Registered on host-only builds too (the skip is runtime, not
# registration), so the dependency on the plugin exists only where the plugin does.
set(Z153_UNCENSORED_DEPS zethus_ltx25 zethus_models)
if(TARGET zethus_backend_hip)
  list(APPEND Z153_UNCENSORED_DEPS zethus_backend_hip)
endif()
zethus_add_test(ltx25_uncensored_pipeline_test
    SOURCES core/ltx25_uncensored_pipeline_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS ${Z153_UNCENSORED_DEPS}
    GPU
    LABELS real-files
    SKIPPABLE
    TIMEOUT 1800)

# The engine's failure paths: the mock's fault injectors are listed only when ZETHUS_MOCK_FAULTS=1, which that
# test program sets before anything loads the plugin, so it is a program of its own.
zethus_add_test(ipc_engine_fault_test
    SOURCES core/ipc_engine_fault_test.cpp
    LIBS zethus_ipc
    DEPENDS zethus_backend_mock)

# The threads the core starts for itself when one of them ends in an exception: the pipe listener's (through the accept callback it calls)
# and a session's (through the log sink it calls). Before the catch exists a failing case ends the process, so it is a program of its own, run
# one case per process. CPU only, the mock backend.
zethus_add_test(ipc_thread_throw_test
    SOURCES core/ipc_thread_throw_test.cpp
    LIBS zethus_ipc
    DEPENDS zethus_backend_mock)

# A session the server could not start (Server::accept, then the std::thread that runs it): the entry must leave the list, the client's stream must be
# closed and the place freed. It needs ServerOptions::session_start_seam (written with the fix), so before the fix this target does NOT compile: it lands
# together with the seam and not before. A program of its own so that ipc_thread_throw_test keeps building. CPU only, the mock backend.
zethus_add_test(ipc_session_start_seam_test
    SOURCES core/ipc_session_start_seam_test.cpp
    LIBS zethus_ipc
    DEPENDS zethus_backend_mock)

# Sessions, pairing, ordering, back-pressure and abuse, over in-memory streams: every rule of the session layer
# on every platform and under every sanitizer.
zethus_add_test(ipc_server_test
    SOURCES core/ipc_server_test.cpp
    LIBS zethus_ipc
    DEPENDS zethus_backend_mock)

# The transport and `zethus-core serve`. The names and the command line run everywhere; on Windows the real
# named pipes carry the whole core end to end.
zethus_add_test(ipc_pipe_test
    SOURCES core/ipc_pipe_test.cpp
    LIBS zethus_ipc zethus_cli
    DEPENDS zethus_backend_mock
    TIMEOUT 120)

# Z-839 Step 1a: the native Qwen 9B text encoder / prompt enhancer refuses with Errc::Unsupported until real
# inference lands (no PRNG embeddings, no hash tokens, no canned prompt text). Host code only.
zethus_add_test(qwen9b_text_test
    SOURCES core/qwen9b_text_test.cpp
    LIBS zethus_qwen9b)

# Z-839 Step 4: the unified Qwen3-VL backbone (4B/8B/32B + MRoPE + NVFP4). Host code only.
zethus_add_test(qwen_vl_test
    SOURCES core/qwen_vl_test.cpp
    LIBS zethus_qwen_vl)

zethus_add_test(ph3_parity_test
    SOURCES core/ph3_parity_test.cpp
    LIBS zethus_h3 zethus_tokenizers
    LABELS real-files
    SKIPPABLE
    TIMEOUT 900)

# Z-839 Step 5: H3VideoVae, H3AudioVae, and native video muxing. Host code only.
zethus_add_test(h3_vae_test
    SOURCES core/h3_vae_test.cpp
    LIBS zethus_h3 zethus_backend_host
    DEPENDS zethus_backend_mock
    TIMEOUT 120)

# Z-839 Step 1b: the native tokenizer. Pure-host unit cases (ByteLevel map, both Qwen Split regex variants,
# the BPE merge loop, the loader's refusals) always run; hf_parity holds every token ID bit-for-bit against
# the committed golden (tests/data/tokenizer_parity.json, from tools/ops/gen_tokenizer_parity.py) on the real
# tokenizer.json files under ckpts/. Skipped without the files. Host code only, no GPU.
zethus_add_test(tokenizer_test
    SOURCES core/tokenizer_test.cpp
    LIBS zethus_tokenizers
    LABELS real-files
    SKIPPABLE
    TIMEOUT 300)

# Z-839 Step 1c.1: the native outward spatial-outpainting placement. Pure-host unit cases (the no-op
# rules, the legacy shrink path vs the outward expand path, the probe's A1 geometry) always run; parity
# holds every field of every case bit-for-bit against the committed golden (tests/data/outpaint_parity.json,
# from tools/ops/gen_outpaint_parity.py over engine_bridge._outpaint_placement). The golden is committed,
# so this always runs. Host code only (zethus_media), no GPU, a second to run.
zethus_add_test(outpaint_test
    SOURCES core/outpaint_test.cpp
    LIBS zethus_media zethus_formats
    TIMEOUT 120)

# The bit-exact media geometry (Z-841 Step 1c.2 increment 1): the eight EXIF orientation transforms and
# the Qwen2.1 32px grid dimension arithmetic, held pixel-for-pixel and integer-for-integer against the
# committed golden (tests/data/media_geometry_parity.json, from tools/ops/gen_media_geometry_parity.py
# over PIL ImageOps.exif_transpose and engine_bridge._qwen21_ref_image). Host code only, no GPU.
zethus_add_test(media_geometry_test
    SOURCES core/media_geometry_test.cpp
    LIBS zethus_media zethus_formats
    TIMEOUT 120)

# Native media codecs, EXIF tag extraction, resizing, and outpaint canvas (Z-841 Step 1c.2 increment 2):
# PNG/JPEG/WebP decode & encode, EXIF 1-8 orientation, data-URL/base64, grid snap, CHW float32, and
# tolerance-gated parity against tests/data/media_image_parity.json. Host code only, no GPU.
zethus_add_test(media_image_test
    SOURCES core/media_image_test.cpp
    LIBS zethus_media zethus_formats
    TIMEOUT 120)

# ---- backend plugins ----------------------------------------------------------------------------
# The plugin-side kit on its own: status mapping, bounded error records, handle tables, descriptor rules.
zethus_add_test(backend_kit_test
    SOURCES backends/backend_kit_test.cpp
    LIBS zethus_backend_kit)

# TILE_SCORES (ABI 1.7), the Veda predictor's scores as an operation: the descriptor rules, the buffer list, and the host reference held to
# the predictor over decoded weights and to the definition written again. CPU only, no plugin, no lease.
zethus_add_test(tile_scores_test
    SOURCES backends/tile_scores_test.cpp
    LIBS zethus_backend_kit)

# SCATTER_GATED (ABI 1.8), the gated return of FastH3 Omni's VSA attention to the packed rows: the descriptor rules, the buffer list, and the
# host reference held to the definition written again (one fused multiply-add, one rounding), to SCATTER_TILES, and to the layout it names.
# CPU only, no plugin, no lease.
zethus_add_test(scatter_gated_test
    SOURCES backends/scatter_gated_test.cpp
    LIBS zethus_backend_kit)

# ROTATE_QUANT_INT8 and DEQUANT_ACC (ABI 1.9), the two ends of FastH3 Omni's W8A8 linear layer (the engine's int8 path: rotate and quantize
# the activations, an exact int32 product, a dequantizing epilogue): the descriptor rules, the buffer lists, and the host reference held to
# the matrix the header names, to the definition written again, and to the engine's own kernels' outputs (tests/data/h3_w8a8_golden).
# CPU only, no plugin, no lease.
zethus_add_test(w8a8_ops_test
    SOURCES backends/w8a8_ops_test.cpp
    LIBS zethus_backend_kit)

# HEAD_ROPE (ABI 1.11), the norm and the partial rotation of a FastH3 query or key head in one pass: the descriptor rules, the buffer list, the
# host reference held to the definition of the header written again and, bit for bit (the signs of zeros included), to the chain it replaces run
# operation by operation on the host reference (ROW_NORM, the exchange product through the host GEMM, MUL, MUL, ADD). CPU only, no plugin, no
# lease.
zethus_add_test(head_rope_test
    SOURCES backends/head_rope_test.cpp
    LIBS zethus_backend_kit)

# SWIGLU_ACC (ABI 1.12), the SwiGLU of a FastH3 feed-forward as one operation over the two int32 products of fc1: the descriptor rules, the buffer
# list, the host reference held to the definition of the header written again and, bit for bit (the signs of zeros included), to the chain it
# replaces run operation by operation on the host reference (DEQUANT_ACC, DEQUANT_ACC, ROW_NORM with SILU, MUL). CPU only, no plugin, no lease.
zethus_add_test(swiglu_acc_test
    SOURCES backends/swiglu_acc_test.cpp
    LIBS zethus_backend_kit)

# VSA_SELECT (ABI 1.13), the tile selection of FastH3 Omni's VSA attention as one operation over the float32 tile scores: the descriptor rules, the
# buffer list, and the host reference held to the definition of the header written again as a different algorithm (counting the tiles that beat each
# one where the reference sorts), over scores with ties, NaNs, infinities and zeros of both signs and over tables of every shape the layouts and the
# edge cases make. CPU only, no plugin, no lease.
zethus_add_test(vsa_select_test
    SOURCES backends/vsa_select_test.cpp
    LIBS zethus_backend_kit)

# CONVERT_ROWS (ABI 1.14), the conversion of a matrix between float32 and bfloat16 with an optional per-column affine step, as one operation: the
# descriptor rules, the buffer list, and the host reference held to the definition of the header written again as a different algorithm (the bf16
# rounding by value, the affine step in double), for every pair of types with and without the step, over ordinary values and over the ones that give a
# conversion trouble (zeros, infinities, NaNs of both signs, denormals, the ties of the rounding), and the affine step held to two roundings, not a
# fused multiply-add. CPU only, no plugin, no lease.
zethus_add_test(convert_rows_test
    SOURCES backends/convert_rows_test.cpp
    LIBS zethus_backend_kit)

# The host reference's thread pool (parallel_pieces, behind CONV and CONV_TRANSPOSE) when a piece throws: a std::bad_alloc injected into one
# piece's scratch vector (a replacement operator new in this executable only, no change in a product file) must reach the caller of
# host_op_run and leave the process usable, not end it in std::terminate. CPU only, no plugin, no lease.
zethus_add_test(host_ops_parallel_throw_test
    SOURCES backends/host_ops_parallel_throw_test.cpp
    LIBS zethus_backend_kit)

# DEQUANT_Q6_K (ABI 1.15), the decode of a GGUF Q6_K weight: the descriptor rules, the buffer list, and the host reference
# held to the ggml definition written again per output position, over whole rows and over a run of rows. CPU only, no
# plugin, no lease.
zethus_add_test(dequant_q6_k_test
    SOURCES backends/dequant_q6_k_test.cpp
    LIBS zethus_backend_kit)

# The conformance suite against the host-only mock plugin, on every build and every machine.
zethus_add_test(mock_backend_test
    SOURCES backends/mock_backend_test.cpp
    LIBS zethus_backend_host zethus_formats
    DEPENDS zethus_backend_mock)

# The mock with its fault injectors listed: device errors, C++ exceptions and bad_alloc must cross the
# C boundary as statuses. A separate binary because the plugin reads its switch once.
zethus_add_test(mock_fault_test
    SOURCES backends/mock_fault_test.cpp
    LIBS zethus_backend_host zethus_formats
    DEPENDS zethus_backend_mock)

# Z-242: does a chain of tile-order runs give its buffers back? Host side, through the mock plugin, on the host wrapper's
# own allocation counters - the high-water mark settles and the live total returns to baseline, or the chain leaks.
zethus_add_test(veda_chain_memory_test
    SOURCES backends/veda_chain_memory_test.cpp
    LIBS zethus_backend_kit zethus_backend_host zethus_formats
    DEPENDS zethus_backend_mock
    TIMEOUT 300)

if(ZETHUS_ENABLE_HIP)
  zethus_add_test(wan22_hip_block_test
      SOURCES models/wan22_device_block_test.cpp
      LIBS zethus_wan22_block
      DEPENDS zethus_backend_hip
      GPU)
  target_compile_definitions(wan22_hip_block_test PRIVATE ZETHUS_WAN22_HIP_BLOCK=1)

  zethus_add_test(wan22_hip_model_test
      SOURCES models/wan22_device_model_test.cpp
      LIBS zethus_wan22_block
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 300)
  target_compile_definitions(wan22_hip_model_test PRIVATE ZETHUS_WAN22_HIP_MODEL=1)

  zethus_add_test(wan22_hip_transformer_test
      SOURCES models/wan22_transformer_test.cpp
      LIBS zethus_wan22_block
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 600)
  target_compile_definitions(wan22_hip_transformer_test PRIVATE ZETHUS_WAN22_HIP_TRANSFORMER=1)

  zethus_add_test(wan22_hip_vae_test
      SOURCES models/wan22_device_vae_test.cpp
      LIBS zethus_wan22_block
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 600)
  target_compile_definitions(wan22_hip_vae_test PRIVATE ZETHUS_WAN22_HIP_VAE=1)

  zethus_add_test(wan22_hip_pipeline_test
      SOURCES core/wan22_pipeline_test.cpp
      LIBS zethus_wan22_block
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 600)
  target_compile_definitions(wan22_hip_pipeline_test PRIVATE ZETHUS_WAN22_HIP_PIPELINE=1)

  # Z-832: the full 14B qualification leg - the real checkpoints, the legacy baseline geometry,
  # the Profile 4 ceiling, the muxed video and the cancel law. Skips without the files or lease.
  zethus_add_test(wan22_hip_real_pipeline_test
      SOURCES core/wan22_pipeline_real_test.cpp
      LIBS zethus_wan22_block
      DEPENDS zethus_backend_hip
      GPU
      LABELS real-files
      TIMEOUT 1800)
  target_compile_definitions(wan22_hip_real_pipeline_test PRIVATE ZETHUS_WAN22_HIP_REAL=1)

  # Z-279 (plan A.3 H-3): what a bank block's decode costs on this card with nothing else running - the traffic-only
  # component of H-1's `d`, so a larger measured figure names contention rather than the kernel. A benchmark: skipped
  # unless ZETHUS_DECODE_BENCH=1, like the flash and VSA benches.
  zethus_add_test(hip_decode_bench_test
      SOURCES backends/hip_decode_bench_test.cpp
      LIBS zethus_backend_host zethus_formats zethus_backend_kit
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 600)

  # Z-242's device half (ABI 1.16): the HIP plugin's own counter, held to the conformance cases the mock runs and then to a
  # chain of tile-order runs whose device live total returns to where it started with the peak settling. Skipped when the
  # plugin predates the counter, so it stays honest on a build without the HIP half.
  zethus_add_test(hip_memory_counter_test
      SOURCES backends/hip_memory_counter_test.cpp
      LIBS zethus_backend_host zethus_formats zethus_backend_kit
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      TIMEOUT 300)

  # What the AMD plugin answers without a GPU: its description, its implementation list, the static half
  # of the conformance suite. Pins the vendor search path at an empty directory, so it cannot reach a GPU.
  zethus_add_test(hip_static_test
      SOURCES backends/hip_static_test.cpp
      LIBS zethus_backend_host zethus_formats
      DEPENDS zethus_backend_hip)

  # The plugin's compiled operation kernels, read as files (ELF, target, entry points). No GPU and no vendor library.
  get_property(_zethus_hip_ops_images GLOBAL PROPERTY ZETHUS_HIP_OPS_IMAGES)
  zethus_add_test(hip_image_test
      SOURCES backends/hip_image_test.cpp
      DEPENDS zethus_backend_hip)
  target_compile_definitions(hip_image_test PRIVATE ZETHUS_HIP_OPS_IMAGES="${_zethus_hip_ops_images}")

  # The device half, on the real GPU. Skipped (exit 77) unless the lease-gated runner holds the lease.
  zethus_add_test(hip_gpu_test
      SOURCES backends/hip_gpu_test.cpp
      LIBS zethus_backend_host zethus_formats
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)

  # ROTATE_QUANT_INT8 and DEQUANT_ACC on the card (ABI 1.9), held to the host reference, to the engine's own quantizer and Argon epilogue
  # (tests/data/h3_w8a8_golden.safetensors, and Temp/golden/h3_w8a8_big.safetensors when the probe wrote it), and the int8 product between
  # them; prints what each costs at the baseline job's 20,904 rows. Skipped (exit 77) unless the lease-gated runner holds the lease.
  zethus_add_test(hip_w8a8_test
      SOURCES backends/hip_w8a8_test.cpp
      LIBS zethus_backend_host zethus_backend_kit zethus_formats
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)

  # ROW_NORM on the card, held to the 256-thread kernel's arithmetic to the bit (the reduction tree written again on the host): every width
  # from 1 to 5376 columns, the flag sets the engine uses, both storage types, in place and from one buffer to another. The plugin has more than
  # one kernel for the operation (a wave a row for the narrow rows, a block a row for the others); this is what says they are the same
  # operation. Prints what the q/k norm and the modulation norm cost at a FastH3 step's shapes. Skipped (exit 77) unless the lease-gated runner
  # holds the lease.
  zethus_add_test(hip_row_norm_test
      SOURCES backends/hip_row_norm_test.cpp
      LIBS zethus_backend_host
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)

  # HEAD_ROPE (ABI 1.11) on the card, held to the chain it replaces (ROW_NORM, the exchange GEMM, MUL, MUL, ADD) run on the same card: every
  # word the same, for the head widths the model and the plugin's limits make interesting, both storage types, with and without the norm, in
  # place and not, at odd addresses, with zeros of both signs among the values. Prints what the operation and each step of the chain cost at a
  # FastH3 step's shape. Skipped (exit 77) unless the lease-gated runner holds the lease.
  zethus_add_test(hip_head_rope_test
      SOURCES backends/hip_head_rope_test.cpp
      LIBS zethus_backend_host
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)

  # SWIGLU_ACC (ABI 1.12) on the card, held to the chain it replaces (DEQUANT_ACC, DEQUANT_ACC, ROW_NORM with SILU, MUL) run on the same card:
  # every word the same, for widths that take the four-columns-a-thread path and ones that do not, both storage types, in buffers at odd
  # addresses, with zeros of both signs and extreme sums among the values. Prints what the operation and each step of the chain cost at a FastH3
  # step's shape. Skipped (exit 77) unless the lease-gated runner holds the lease.
  zethus_add_test(hip_swiglu_acc_test
      SOURCES backends/hip_swiglu_acc_test.cpp
      LIBS zethus_backend_host
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)

  # VSA_SELECT (ABI 1.13) on the card, held to the host reference to the word: every layout the host test holds the reference to the definition with
  # (regions that keep one tile, all of them or more than there are, entries that are not regions, overlapping regions, a table that keeps more than the
  # video has) over scores with ties, NaNs of both signs, infinities and zeros of both signs, the tile counts and head counts of a FastH3 job and of the
  # most tiles the kernel holds, tensors at odd offsets with guard bytes around them, and calls in a row with different region tables. Prints what the
  # operation costs at a FastH3 step's shape. Skipped (exit 77) unless the lease-gated runner holds the lease.
  zethus_add_test(hip_vsa_select_test
      SOURCES backends/hip_vsa_select_test.cpp
      LIBS zethus_backend_host zethus_backend_kit zethus_formats
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)

  # CONVERT_ROWS (ABI 1.14) on the card, held to the definition the host test holds the reference to (the same inputs, the same words): every pair of
  # storage types with and without the affine step, widths a thread takes four at a time and ones it does not, tensors at odd offsets with guard bytes
  # around them, zeros of both signs, infinities, NaNs, denormals and the ties of the rounding among the values, and the case where a fused
  # multiply-add would give another answer than the two operations. Prints what the operation costs at the two shapes a FastH3 step converts (the
  # embeddings into the residual stream, the head's rows into float32). Skipped (exit 77) unless the lease-gated runner holds the lease.
  zethus_add_test(hip_convert_rows_test
      SOURCES backends/hip_convert_rows_test.cpp
      LIBS zethus_backend_host zethus_formats
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)

  # DIV_ROWS and FINITE_ROWS (ABI 1.18) on the card, held to the definition to the bit: literal float32 division (not reciprocal
  # multiplication) and per-row finite flags, every width from 1 to 4097 columns, in-place and out-of-place, zeros of both signs,
  # denormals, infinities and NaNs, guard bytes at odd offsets. Skipped (exit 77) unless the lease-gated runner holds the lease.
  zethus_add_test(hip_sampler_ops_test
      SOURCES backends/hip_sampler_ops_test.cpp
      LIBS zethus_backend_host
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)

  # DEQUANT_Q6_K (ABI 1.15) on the card, held to the host reference (formats/gguf's dequantizer) to the bit: block, layer and
  # LTX-layer shapes in F32 and BF16, tensors at odd offsets with guard bytes, the F16 result refused as Unsupported, and what
  # decoding an LTX layer's width costs. Skipped (exit 77) unless the lease-gated runner holds the lease.
  zethus_add_test(hip_dequant_q6_k_test
      SOURCES backends/hip_dequant_q6_k_test.cpp
      LIBS zethus_backend_host zethus_formats
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)

  # What the bf16 GEMM reaches at the LTX 2.5 block's shapes (312 and 1,248 tokens) and what one
  # block of Q6_K weights costs to upload: a table, no assertions. Skipped (exit 77) unless the
  # lease-gated runner holds the lease.
  zethus_add_test(hip_ltx_gemm_bench_test
      SOURCES backends/hip_ltx_gemm_bench_test.cpp
      LIBS zethus_backend_host zethus_formats
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)

  # buffer_upload_async, context_mark and context_fence_uploads (ABI 1.10) on the card, what only a real second stream can break: the copy waits for
  # the int8 products the mark stands for (every product of the chain is the old weights' to the bit), the pinned staging ring turns over with every
  # byte arriving, and a copy and a chain of products queued together overlap (the numbers are printed). Skipped (exit 77) unless the lease-gated
  # runner holds the lease.
  zethus_add_test(hip_async_upload_test
      SOURCES backends/hip_async_upload_test.cpp
      LIBS zethus_backend_host zethus_backend_kit
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)

  # Large copies in both directions: exact around the splitting boundaries, and the soak whose shared GPU memory the runner's
  # memory timeline judges (the 256 MiB floor). Skipped (exit 77) unless the lease-gated runner holds the lease.
  zethus_add_test(hip_transfer_test
      SOURCES backends/hip_transfer_test.cpp
      LIBS zethus_backend_host
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)

  # One real block of the checkpoint on the GPU, every stage against the engine's golden tensors. Skipped without the
  # lease, and without the checkpoint or the goldens.
  zethus_add_test(ltx25_block_hip_test
      SOURCES models/ltx25_block_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 1800)

  # One real MiniMax-H3 DiT block of the checkpoint on the GPU (Z-126), every stage against the engine's golden tensors
  # with the dense attention and with the plugin's fused FLASH_ATTN, plus one timing case at a realistic length. Skipped
  # without the lease, and without the checkpoint or the goldens.
  zethus_add_test(h3_block_hip_test
      SOURCES models/h3_block_hip_test.cpp
      LIBS zethus_h3 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 3600)

  # The whole MiniMax-H3 model call of the checkpoint on the GPU (Z-126): fifty streamed blocks and everything around them against the
  # engine's golden tensors in float32 and bfloat16 (dense and fused attention), plus a step-time case at the 832x480, 22-frame size.
  # Skipped without the lease, and without the checkpoint or the golden.
  zethus_add_test(h3_transformer_hip_test
      SOURCES models/h3_transformer_hip_test.cpp
      LIBS zethus_h3 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 7200)

  # The Veda sparse attention (Z-126) on the card: the layer of h3_veda_test's synthetic bundle through the plugin's TILE_SCORES,
  # GATHER_TILES, TRIP_POOL, VEDA_SPARSE_ATTN and SCATTER_TILES (heads that do not start at the first, chunks of one head, the scores on
  # the host), against the host reference's answer to the same job and the float64 oracle. The same source as h3_veda_test with
  # ZETHUS_H3_VEDA_HIP set. Skipped without the lease; needs no checkpoint.
  zethus_add_test(h3_veda_hip_test
      SOURCES core/h3_veda_test.cpp
      LIBS zethus_h3_veda
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      TIMEOUT 900)
  target_compile_definitions(h3_veda_hip_test PRIVATE ZETHUS_H3_VEDA_HIP=1)

  # Z-179: the unmerged adapter branch on the card (t = x A^T, then dst += factor * (t B^T) with beta = 1) against
  # `zethus::lora::branch()` on the host, plus a factor of zero leaving the finished product bit-identical. No checkpoint,
  # no model: buffers and factors only. Skipped without the lease, like the other HIP cases.
  zethus_add_test(hip_lora_branch_test
      SOURCES backends/hip_lora_branch_test.cpp
      LIBS zethus_ltx25 zethus_lora zethus_backend_host
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 300)

  # The whole video transformer of the checkpoint on the GPU: the blocks and the head each given the engine's own input, and
  # the free-running chain, against the engine's golden tensors. Skipped without the lease, and without the checkpoint or the
  # golden file.
  zethus_add_test(ltx25_transformer_hip_test
      SOURCES models/ltx25_transformer_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 3600)

  # The distilled sampler around the real transformer on the GPU, all eight steps of stage one, every step against the
  # engine's own chain (float32 and bfloat16). Skipped without the lease, and without the checkpoint or the golden file.
  zethus_add_test(ltx25_sampler_hip_test
      SOURCES models/ltx25_sampler_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 3600)

  # Passes with held tokens (one timestep per run of tokens) and the second pass on the GPU, three cases, every step against the
  # engine's own chain (float32 teacher-forced and free-running, bfloat16), plus the masked forward block by block. Skipped
  # without the lease, and without the checkpoint or the golden files.
  zethus_add_test(ltx25_pass_hip_test
      SOURCES models/ltx25_pass_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 7200)

  # The audio stream on its own on the GPU: its blocks and head each given the engine's own input, its forward and its eight-step
  # stage-one chain against the engine's own tensors (float32 and bfloat16). Skipped without the lease, and without the
  # checkpoint or the golden files.
  zethus_add_test(ltx25_audio_hip_test
      SOURCES models/ltx25_audio_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 3600)

  # The JOINT forward (video and audio streams with the audio/video cross attention, 48 blocks of both, both heads) on the GPU:
  # every block given the engine's own two streams, both heads, the free-running forward in float32 and bfloat16, all against the
  # engine's own tensors. Skipped without the lease, and without the checkpoint or the golden file.
  zethus_add_test(ltx25_joint_hip_test
      SOURCES models/ltx25_joint_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 3600)

  # The JOINT sampler chain on the GPU: all eight steps of stage one with both streams denoised together around the joint forward,
  # every step against the engine's own states of both streams (float32 teacher-forced and free-running, bfloat16). Skipped
  # without the lease, and without the checkpoint or the golden file.
  zethus_add_test(ltx25_joint_chain_hip_test
      SOURCES models/ltx25_joint_chain_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 7200)

  # The JOINT second pass on the GPU: stage two's three plain Euler steps over the larger video grid, both streams denoised together
  # around the joint forward, every step against the engine's own states of both streams (float32 teacher-forced and free-running,
  # bfloat16). Skipped without the lease, and without the checkpoint or the golden file.
  zethus_add_test(ltx25_joint_second_pass_hip_test
      SOURCES models/ltx25_joint_second_pass_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 7200)

  # The joint forward on the GPU with the real weights, the model holding its blocks the two ways (a block made for each use and freed after it,
  # every layer decoded on the host; one resident block that each use writes over, the int8 layers decoded on the device): the velocities must be
  # the same bits, and the test prints what a forward costs each way. Skipped without the lease, and without the checkpoint.
  zethus_add_test(ltx25_joint_stream_hip_test
      SOURCES models/ltx25_joint_stream_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 3600)

  # Low-rank adapters on the card (Z-179 item 4, the device arm). The synthetic block suite of ltx25_adapter_test and the adapter cases of
  # ltx25_joint_test (the filter "adapters": the model with adapters on each kind of layer against the same model merged, and every way the model holds
  # its blocks giving the same bits, which on this plugin means the factors really queued on the copy stream and swapped at the activation) run
  # on the AMD plugin with the same tolerances. Skipped without the lease; they need no checkpoint.
  zethus_add_test(ltx25_adapter_hip_test
      SOURCES models/ltx25_adapter_test.cpp
      LIBS zethus_ltx25
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      TIMEOUT 900)
  target_compile_definitions(ltx25_adapter_hip_test PRIVATE ZETHUS_ADAPTER_TEST_HIP=1)

  zethus_add_test(ltx25_joint_adapter_hip_test
      SOURCES models/ltx25_joint_test.cpp
      LIBS zethus_ltx25
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      ARGS adapters
      TIMEOUT 900)
  target_compile_definitions(ltx25_joint_adapter_hip_test PRIVATE ZETHUS_JOINT_TEST_HIP=1)

  # The official adapters through a real block on the card: ltx25_adapter_real_test's cases on the AMD plugin. Skipped without the lease, the
  # checkpoint, the goldens or the adapter files.
  zethus_add_test(ltx25_adapter_real_hip_test
      SOURCES models/ltx25_adapter_real_test.cpp
      LIBS zethus_ltx25 zethus_models zethus_ipc zethus_lora
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 1800)
  target_compile_definitions(ltx25_adapter_real_hip_test PRIVATE ZETHUS_ADAPTER_REAL_HIP=1)

  # The joint forward of the real checkpoint with the official adapters on the card: every way the model holds its blocks gives the same bits with
  # the factors riding along (made anew, resident, streamed ahead, host-fed), an adapter at strength 0 is the model with none, and a stack of the two
  # official adapters. At most one model is alive at a time, so the sampled peak of device memory is one model's. Skipped without the lease, the
  # checkpoint or the adapter files.
  zethus_add_test(ltx25_adapter_stream_hip_test
      SOURCES models/ltx25_adapter_stream_hip_test.cpp
      LIBS zethus_ltx25 zethus_models zethus_ipc
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 3600)

  # The text conditioning head on the GPU: the 188160-wide feature projection of each stream and its eight-block embeddings connector
  # (int8 ConvRot layers), every stage against the engine's own tensors (float32 projection, float32 teacher-forced blocks and
  # free-running chain, bfloat16 projection and chain, and the bfloat16 head from hidden states to context). Skipped without the lease,
  # and without the files or the golden file.
  zethus_add_test(ltx25_connector_hip_test
      SOURCES models/ltx25_connector_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 3600)

  # The same head from hidden states to context, a prompt of the pipeline's size, with what it costs (the pipeline's "text_encode" phase) and the
  # bytes compared between the ways of holding the weights. Skipped without the lease, and without the files.
  zethus_add_test(ltx25_text_head_hip_test
      SOURCES models/ltx25_text_head_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 3600)

  # The video decoder (Z-092) with the real checkpoint on the HIP plugin, every one of its 13 steps against the engine's own golden:
  # float32 teacher-forced and free-running, and the bfloat16 production path. Skipped without the lease, the file or the golden.
  zethus_add_test(ltx25_video_vae_hip_test
      SOURCES models/ltx25_video_vae_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 7200)

  # The audio decoder (Z-092) with the real checkpoint on the HIP plugin, every one of its 16 steps against the engine's own golden:
  # float32 teacher-forced and free-running, and the bfloat16 production path. Skipped without the lease, the file or the golden.
  zethus_add_test(ltx25_audio_vae_hip_test
      SOURCES models/ltx25_audio_vae_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 3600)

  # The vocoder (Z-093) with the real checkpoint on the HIP plugin, against the engine's own golden: the float32 run
  # and the bfloat16 production path. Skipped without the lease, the file or the golden.
  zethus_add_test(ltx25_vocoder_hip_test
      SOURCES models/ltx25_vocoder_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 3600)

  # The latent upscalers (Z-109) with the real checkpoints on the HIP plugin, against the engine's own goldens: both
  # upscalers in float32 and the bfloat16 production path. Skipped without the lease, the files or the goldens.
  zethus_add_test(ltx25_upscaler_hip_test
      SOURCES models/ltx25_upscaler_hip_test.cpp
      LIBS zethus_ltx25 zethus_models
      DEPENDS zethus_backend_hip zethus_backend_mock
      GPU
      LABELS real-files
      SKIPPABLE
      TIMEOUT 3600)
endif()

if(ZETHUS_ENABLE_CUDA)
  # The NVIDIA plugin's static surface. With NVIDIA's headers it also checks the clean NOT_FOUND for a machine
  # without a runtime; against the in-tree stub headers (no toolkit) it checks that the plugin refuses to
  # create a context and says why. Either way the vendor search path is pinned at an empty directory.
  zethus_add_test(cuda_static_test
      SOURCES backends/cuda_static_test.cpp
      LIBS zethus_backend_host zethus_formats
      DEPENDS zethus_backend_cuda)
  if(ZETHUS_CUDA_USE_STUB_HEADERS)
    target_compile_definitions(cuda_static_test PRIVATE ZETHUS_CUDA_STUB_HEADERS=1)
  endif()

  # The device half needs a real toolkit and an NVIDIA GPU; skipped (exit 77) without the lease. It is built
  # in the stub configuration too so its source is compiled on every build, but it can only pass against a
  # plugin that was built with NVIDIA's headers (the stub plugin refuses to create a context).
  zethus_add_test(cuda_gpu_test
      SOURCES backends/cuda_gpu_test.cpp
      LIBS zethus_backend_host zethus_formats
      DEPENDS zethus_backend_cuda
      GPU
      TIMEOUT 900)
endif()

# ---- the LTX 2.5 block ---------------------------------------------------------------------------
# The weight reader, the ConvRot rules and the block graph on the mock plugin with synthetic weights, against a float64
# block written in the test. No checkpoint needed.
zethus_add_test(ltx25_block_test
    SOURCES models/ltx25_block_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# Low-rank adapters beside a block's layers (Z-179 item 4): the branch y = W x + factor * B (A x) on the mock plugin against the same block with the
# adapters merged into its weights in double (ConvRot and plain layers, float32 and bfloat16, stacks, reload and rank changes, every refusal), and the
# weight sources that ask for each layer's adapters by the checkpoint's own module name. No checkpoint, no GPU.
zethus_add_test(ltx25_adapter_test
    SOURCES models/ltx25_adapter_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# The same branch at the model's own sizes (Z-179 item 4): block 0 of the real checkpoint on the engine's golden inputs with the official distilled and
# control LoRAs from the library's store, each layer's added branch against the definition in double, the reference against zethus::lora::branch, an
# adapter at strength 0 against the plain block, and the bfloat16 block against float32. Skipped without the checkpoint, the goldens or the files.
# The same source as ltx25_adapter_real_hip_test with ZETHUS_ADAPTER_REAL_HIP set.
zethus_add_test(ltx25_adapter_real_test
    SOURCES models/ltx25_adapter_real_test.cpp
    LIBS zethus_ltx25 zethus_models zethus_ipc zethus_lora
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 1800)

# Q6_K layers through a block (StageOps' BlockQuant refill and standby) against the host decode of the same blocks.
zethus_add_test(ltx25_blockquant_test
    SOURCES models/ltx25_blockquant_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# Where a stage's resident Q6_K cache puts its entries (Z-299): the pure packer on the 22B model's three stages' entry sequences, 48 blocks through
# one resident block, against the newest-slab rule Z-267 shipped; no device, no checkpoint.
zethus_add_test(ltx25_q6k_pack_test
    SOURCES models/ltx25_q6k_pack_test.cpp
    LIBS zethus_ltx25)

zethus_add_test(ltx25_q6k_reserve_test
    SOURCES models/ltx25_q6k_reserve_test.cpp
    LIBS zethus_ltx25)

# The tiling choice a decode too large for one pass takes (Z-319): the four pairs Z-318 refuses are admitted by a tiling whose every tile
# passes the plan's own limit, the pairs that run whole stay whole, and the peak bound is the second predicate. Pure arithmetic, no device.
zethus_add_test(ltx25_tiled_decode_test
    SOURCES models/ltx25_tiled_decode_test.cpp
    LIBS zethus_ltx25)

# The resident bank's pool (Z-315) and the host wrapper's arena views under it, on the mock backend: a view holds its own bytes and no transfer leaves it,
# the arena goes with the last hold on it, the first slot is not packed and the plan packs the slots after it (never past the reserve, a smaller arena
# where the device is too full for the one asked for). No checkpoint, no GPU.
zethus_add_test(ltx25_bank_pool_test
    SOURCES models/ltx25_bank_pool_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# The GGUF block source (GgufBlockSource) on a synthetic GGUF the test writes: a Q6_K layer decoded, encoded and as the
# blocks the file stores, a float layer, the vectors, the audio prefix and the refusals. No checkpoint, no GPU.
zethus_add_test(gguf_weights_test
    SOURCES models/gguf_weights_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# The text conditioning head on the mock plugin with synthetic weights, against a float64 head written in the test: the per-token
# RMS normalisation of the hidden states, the feature projection (float32 and bfloat16), the left-padded mask and the registers that
# replace the padding, the eight-block embeddings connector stage by stage (plain and ConvRot layers, float32 and bfloat16, teacher
# forcing), every refusal, and the checkpoint readers on files written in the test. No checkpoint.
zethus_add_test(ltx25_text_test
    SOURCES models/ltx25_text_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# The video decoder (Z-092) on the mock plugin with synthetic weights: the plan of the 22B model, the checkpoint reader, a small
# decoder stage by stage in float32 and bfloat16 against a float64 reference written in the test (convolution with the frame axis
# replicated, PixelNorm + SiLU, the residual block, both pixel shuffles, the unpatchify), a step on its own against the chain, reuse
# over extents, and every refusal. No checkpoint.
zethus_add_test(ltx25_video_vae_test
    SOURCES models/ltx25_video_vae_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# The audio decoder (Z-092) on the mock plugin with synthetic weights: the plan of the 22B model, the checkpoint reader for 2D weights,
# a small decoder stage by stage in float32 and bfloat16 against a float64 reference written in the test (the causal convolution,
# PixelNorm + SiLU, the residual block with and without its 1x1 shortcut, the nearest-neighbour upsample that drops its first row, the
# crop or zero pad to the target), the token layout of the un-normalise step, a step on its own against the chain, reuse over clip
# lengths, and every refusal. No checkpoint.
zethus_add_test(ltx25_audio_vae_test
    SOURCES models/ltx25_audio_vae_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# The vocoder (Z-093) on the mock plugin with synthetic weights: the family dimensions, small BigVGAN generators with the
# bandwidth extension against a float64 reference written in the test (transposed convolutions, the anti-aliased snake
# activations, the causal STFT and log-mel, the hann resampler), reuse over lengths, the checkpoint reader and the refusals.
zethus_add_test(ltx25_vocoder_test
    SOURCES models/ltx25_vocoder_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# The latent upscalers (Z-109) on the mock plugin with synthetic weights: the family dimensions, small spatial and
# temporal upscalers against a float64 reference written in the test (3D convolutions, GroupNorm by way of the grouped
# full-grid reduction, both pixel shuffles), reuse over grids, the checkpoint reader and the refusals.
zethus_add_test(ltx25_upscaler_test
    SOURCES models/ltx25_upscaler_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# The weight loaders' blocks (Z-267, B3) on the mock plugin with synthetic tensors: the permute of a row block, the copy to the device in blocks, the read of a
# convolution in blocks and the asks between them, against the same done whole and against a loop written the long way, for every block from one element up.
zethus_add_test(ltx25_weight_load_test
    SOURCES models/ltx25_weight_load_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# The cut of a convolution into pieces (Z-267, B3: cut_conv in the decoders' kit) on the arithmetic alone and against a convolution written out the long way on
# the host: the pieces tile the output, each reads the rows its taps reach and the padding it still needs, and a piece computed by itself from its slice of the
# input is the whole's rows bit for bit; the calls that are left whole. No plugin.
zethus_add_test(ltx25_vae_kit_test
    SOURCES models/ltx25_vae_kit_test.cpp
    LIBS zethus_ltx25)

# The conditioning formulas (timestep sinusoid, RoPE tables) and the whole model runner on the mock plugin with synthetic
# weights: float64 definitions for every part outside the blocks, the blocks composed by hand for the chain. No checkpoint.
zethus_add_test(ltx25_model_test
    SOURCES models/ltx25_model_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# The audio/video cross attention and the joint forward of the two streams on the mock plugin with synthetic weights: the cross
# phase against a float64 version written in the test, the closed-gate identity with the single-stream blocks, each stream's own
# conditioning, the committed golden summary's agreement with the code. No checkpoint.
zethus_add_test(ltx25_joint_test
    SOURCES models/ltx25_joint_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# The run-ahead pacer of the LTX joint model (Z-267, core/run_ahead.hpp) against a simulated device and clock: how often a pass drains the device, that the
# longest a cancel flag can go unread stays inside the target once the cost of a unit is known, the cost kept by the shape of a pass and relearned when it
# changes, a pass with no bound never drained, a drain's error. Host code only.
zethus_add_test(run_ahead_test
    SOURCES core/run_ahead_test.cpp
    LIBS zethus_backend_host)

# The hold a caller can take on a context's operations (Z-267 B3: OpGate, Context::op) and the gate the convolutional components install on it
# (core/paced_ops.hpp) on the mock plugin and a clock the test owns: the cost model operation by operation, what Context::op does with a gate (the order of
# its calls, a refusal queueing nothing, an error after the operation, a failed operation, putting back what was found), what PacedOps asks and where, the
# Cancelled it makes, how many pieces it wants an operation cut into, and a whole pass against a clock that advances a millisecond an operation.
zethus_add_test(paced_ops_test
    SOURCES core/paced_ops_test.cpp
    LIBS zethus_backend_host
    DEPENDS zethus_backend_mock)

# The poll gauge by itself (core/poll_gauge.hpp) with callbacks the test owns: inert without ZETHUS_POLL_GAUGE, a file written over by each job that ends, a
# directory that gives each job a file of its own numbered in the order the jobs began (Z-267: a cell's four legs run through one core), what the file says of
# the asks, the longest stretch and where a cancel was seen, and that the gauge asks nothing of its own. Host code only.
zethus_add_test(poll_gauge_test
    SOURCES core/poll_gauge_test.cpp
    LIBS zethus_backend_host zethus_formats)

# ---- the MiniMax H3 transformer (Z-126) -----------------------------------------------------------
# The packed sequence of an FL2VA job (positions, tags, row timesteps, segments, RoPE angles, patches and the audio packing) against
# what the engine's own packing code produced for ten jobs (native/tests/data/h3_layout_golden.json): the float64 positions bit for bit.
# No checkpoint, no backend.
zethus_add_test(h3_layout_test
    SOURCES models/h3_layout_test.cpp
    LIBS zethus_h3)

# The tile layout of FastH3's VSA attention (Z-148): the permutation of the packed rows into 64- or 128-row tiles, the real rows of every
# tile and block, the regions and their keep budgets, the refusals, and the layouts of the first/last-frame jobs, against what the
# engine's vsa/tiling.py produced (native/tests/data/vsa_layout_golden.json). No checkpoint, no backend.
zethus_add_test(vsa_layout_test
    SOURCES models/vsa_layout_test.cpp
    LIBS zethus_h3)

# The PDD arithmetic of FastH3 (Z-148 stage B): the fine time grid, the plans that fuse the output heads for a sampler step, the sigma
# schedule scaled to the grid's last noise level (grid_max_t 0.999) and the initial noise scaled with it, and the fused head, against what
# the engine's pdd.py and pipeline.py produced (native/tests/data/h3_pdd_golden.json). No checkpoint, no backend.
zethus_add_test(h3_pdd_test
    SOURCES models/h3_pdd_test.cpp
    LIBS zethus_h3)

# FastH3's transformer mode (Z-148 stage B): the AdaLN curves (no time embedder; the interpolated table and every AdaLN a host float32
# Linear of it) and the PDD heads fused by the step's plan, on the mock plugin, against the tensors of the engine's own MiniMaxH3Model.forward
# for a small model of that shape: two sampler steps, every stage, float32 and bfloat16, the empty plan, step independence and the refusals
# (native/tools/h3_fasth3_golden.py; native/tests/data/h3_fasth3_tiny_*). No checkpoint, no GPU.
zethus_add_test(h3_fasth3_golden_test
    SOURCES models/h3_fasth3_golden_test.cpp
    LIBS zethus_h3
    DEPENDS zethus_backend_mock)

# One H3 block with synthetic weights on the mock plugin, against a float64 block written in the test: every stage in float32 and
# bfloat16, the partial RoPE, the Segments of the AdaLN rows, the score budget, the fused attention against the dense one, reuse over
# lengths and every refusal. No checkpoint.
zethus_add_test(h3_block_test
    SOURCES models/h3_block_test.cpp
    LIBS zethus_h3
    DEPENDS zethus_backend_mock)

# The same block with W8A8 linear layers (Z-148, ABI 1.9): synthetic int8 layers of ConvRot group 256 on the mock plugin, the rotate-quantize /
# int8 product / dequantize chain against the W8A16 float32 block stage by stage, the choice between the two (source, group, activation, the
# option and ZETHUS_H3_LINEAR), the product in chunks of rows, the scratch over other lengths, and the reload of int8 rows with its refusals;
# and the weight streaming that overlaps the compute (ABI 1.10): a chain of blocks prefetched behind each other's runs against the reloaded
# chain, the refusals of a forgotten mark, and the transformer doing it on a FastH3-shaped synthetic model (steps bit for bit, the fallbacks,
# a cancel at every point).
zethus_add_test(h3_w8a8_block_test
    SOURCES models/h3_w8a8_block_test.cpp
    LIBS zethus_h3
    DEPENDS zethus_backend_mock)

# The whole H3 model call with synthetic weights on the mock plugin, against a float64 definition of it written in the test: the time
# embedder, the patch projections, the condition projection and token refiner, the packed sequence, a streamed chain of blocks and the
# final layer, tensor by tensor in float32 and bfloat16; job and step lifecycle, the attention seam, the cancel hook and the refusals.
zethus_add_test(h3_transformer_test
    SOURCES models/h3_transformer_test.cpp
    LIBS zethus_h3
    DEPENDS zethus_backend_mock)

# The MiniMax H3 pipeline (Z-146) on the mock plugin with the synthetic model: the sampler (flow schedules, Euler update, keyframe mix, Veda
# tau) against the engine's own float32 arithmetic (native/tests/data/h3_sampler_golden.json), the staged-file reader and each of its
# refusals, a whole sampled run against a float64 sampler built on the float64 definition of the model call, the job held to the request it
# came from, the sparse attention seam and a cancel at every poll. No checkpoint.
zethus_add_test(h3_pipeline_test
    SOURCES core/h3_pipeline_test.cpp
    LIBS zethus_h3 zethus_models
    DEPENDS zethus_backend_mock)

# The cancel matrix (Z-373): for each stage of a native LTX 2.5 job and a native H3 job, where the core asks whether the job was cancelled and what a yes at the
# first, the middle and the last ask of each place does; the stages with no ask inside them are declared rows. A structure net on the mock, not a clock
# of anything (msg-206 re-scope). No checkpoint, no GPU, no ffmpeg.
zethus_add_test(cancel_matrix_test
    SOURCES core/cancel_matrix_test.cpp
    LIBS zethus_ltx25 zethus_h3 zethus_models
    DEPENDS zethus_backend_mock
    TIMEOUT 600)

# Z-384: the sliding window partition, the seam blend and the seam metric (Studio Parity Gap 5 of 5).
# Pure arithmetic over synthetic lattents: the partition formula the contract probe pins, the single-pass
# invariance, Z-319's rel_l2 instrument on anchored and hard-cut seams, the raised-cosine blend. No
# checkpoint, no GPU, no ffmpeg. The end-to-end shape runs in ltx25_pipeline_test.
zethus_add_test(sliding_window_test
    SOURCES core/sliding_window_test.cpp
    LIBS zethus_ltx25
    TIMEOUT 120)
# The cancel matrix's export rows (Z-373 gap a): the four places of the export phase and the mux's wait, counted from the streams' sizes, no ffmpeg (a program that cannot be started, and a two-second script for the wait).
zethus_add_test(cancel_matrix_export_test
    SOURCES core/cancel_matrix_export_test.cpp
    LIBS zethus_ltx25 zethus_h3 zethus_models
    DEPENDS zethus_backend_mock
    TIMEOUT 900)

# The Veda sparse attention of the H3 transformer (Z-126) on the mock plugin with a small synthetic predictor bundle: the bundle's
# format and each way it can be wrong, the projections decoded as DEQUANT_INT8 does, one layer against a float64 oracle (dense with every
# tile kept, the kept tiles only under a budget, heads of a group not neighbours), the chunking, the route of the scores and a second job
# not changing a bit, and every refusal. No checkpoint, no GPU.
zethus_add_test(h3_veda_test
    SOURCES core/h3_veda_test.cpp
    LIBS zethus_h3_veda
    DEPENDS zethus_backend_mock)

# FastH3's VSA attention (Z-148) on the mock plugin: the host selection against an ordering written again (best tiles per region, ascending
# after the prefix, ties to the lower tile, every thread count), one layer against a float64 oracle that shares no code with the provider
# (every tile kept is dense attention plus the gated coarse branch; a budget attends the kept tiles only), chunks of one head, a repeated
# layer and a second job leaving the bits alone, and every refusal. No checkpoint, no GPU.
zethus_add_test(h3_vsa_test
    SOURCES core/h3_vsa_test.cpp
    LIBS zethus_h3_vsa
    DEPENDS zethus_backend_mock)

# The same module behind the pipeline's sparse seam (Z-148): a small gated model of 128-channel heads, the junction between the block and the
# provider (a zero gate with every tile kept is flash; the gate and a budget each move the answer), the run as a pure function with the
# module's report on the result, the gate layer streamed for the VSA run and no other, and the choice of attention by name and by `auto`.
zethus_add_test(h3_vsa_pipeline_test
    SOURCES core/h3_vsa_pipeline_test.cpp
    LIBS zethus_h3_vsa zethus_models
    DEPENDS zethus_backend_mock)

# One block of the real FL2VA checkpoint on the host reference, every stage against the engine's golden tensors
# (native/tools/h3_block_golden.py writes them under Temp/golden/). Skipped without the checkpoint or the goldens.
zethus_add_test(h3_block_golden_test
    SOURCES models/h3_block_golden_test.cpp
    LIBS zethus_h3 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 3600)

# The whole MiniMax-H3 model call of the real FL2VA checkpoint on the host reference, every tensor of it against the engine's own
# MiniMaxH3Model.forward (native/tools/h3_transformer_golden.py writes it under Temp/golden/): float32 with the limits widened by the
# measured noise sensitivity of the chain, and bfloat16 by the engine's own bfloat16 error. Skipped without the checkpoint or the golden.
#
# Z-321: one case per process. Both cases used to run in one process under a single 3600 s entry, and the second (bfloat16) reached
# the machine's RAM line before it could finish - twice, at about 31 GB working set - so it had never been seen to pass or fail. The
# two entries below run the same binary with a case filter each, bounded at 1800 s, so each verdict stands alone and neither case pays
# for the other's memory.
zethus_add_test(h3_transformer_golden_f32_test
    SOURCES models/h3_transformer_golden_test.cpp
    LIBS zethus_h3 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    ARGS float32
    TIMEOUT 1800)

zethus_add_test(h3_transformer_golden_bf16_test
    SOURCES models/h3_transformer_golden_test.cpp
    LIBS zethus_h3 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    ARGS bfloat16
    TIMEOUT 1800)

# FastH3 Omni's real checkpoint through the native readers (Z-148): its metadata against the code, the manifest and the VSA module's defaults,
# every tensor the transformer reads by name, dtype and shape (all 50 blocks, the AdaLN curve table, the stacked PDD heads), and the streaming
# block with the VSA gate layer made from the real int8 rows on the mock backend. Skipped without the checkpoint.
zethus_add_test(h3_fasth3_real_test
    SOURCES models/h3_fasth3_real_test.cpp
    LIBS zethus_h3 zethus_h3_vsa zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 3600)

# The distilled sampler without a checkpoint: its schedules, its arithmetic and its loop against the engine's own loop (a
# committed golden of seeded tensors, bit-identical expected) and against float64 definitions. See the file's header.
zethus_add_test(ltx25_sampler_test
    SOURCES models/ltx25_sampler_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# The joint audio/video sampler without a checkpoint: its arithmetic against the engine's own two-state loop (a committed golden of
# seeded tensors, bit-identical expected), the loop's order of work (both velocities from the states entering a step, the noise of
# the video stream and then of the audio stream) and its refusals. See the file's header.
zethus_add_test(ltx25_joint_sampler_test
    SOURCES models/ltx25_joint_sampler_test.cpp
    LIBS zethus_ltx25
    DEPENDS zethus_backend_mock)

# One block of the real checkpoint on the host reference, every stage against the engine's golden tensors
# (native/tools/ltx_block_golden.py writes them under Temp/golden/). Skipped without the checkpoint or the goldens.
zethus_add_test(ltx25_block_golden_test
    SOURCES models/ltx25_block_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 1800)

# The whole forward of the real checkpoint on the host reference, every stage against the engine's golden tensors
# (native/tools/ltx_transformer_golden.py writes them under Temp/golden/). Skipped without the checkpoint or the golden.
zethus_add_test(ltx25_transformer_golden_test
    SOURCES models/ltx25_transformer_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 1800)

# The distilled sampler around the real transformer on the host reference, every step against the engine's own chain
# (native/tools/ltx_sampler_golden.py writes the golden under Temp/golden/): its arithmetic given the engine's velocities, and
# the eight steps of the free-running chain (about five minutes; ZETHUS_SAMPLER_STEPS=<n> runs only the first n). Skipped
# without the files.
zethus_add_test(ltx25_sampler_golden_test
    SOURCES models/ltx25_sampler_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 3600)

# Passes with held tokens (one timestep per run of tokens) and the second pass on the host reference, against the chains of the
# engine's own code (native/tools/ltx_pass_golden.py writes one golden per case under Temp/golden/): the arithmetic given the
# engine's velocities, the masked forward block by block, and the free-running float32 chain of each case (the whole binary takes
# the better part of an hour; ZETHUS_SAMPLER_STEPS=<n> runs only the first n steps of each chain). Skipped without the files.
zethus_add_test(ltx25_pass_golden_test
    SOURCES models/ltx25_pass_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 7200)

# The audio stream on its own (48 blocks of width 2048 on a one-axis RoPE) on the host reference, against the engine's own audio
# modules (native/tools/ltx_audio_golden.py writes the goldens under Temp/golden/): every block given the engine's input, the
# head, the forward in float32 and bfloat16, the sampler's arithmetic, and the eight-step chain teacher-forced, free-running and in
# bfloat16 (ZETHUS_SAMPLER_STEPS=<n> runs only the first n steps of each chain). Skipped without the checkpoint or the goldens.
zethus_add_test(ltx25_audio_golden_test
    SOURCES models/ltx25_audio_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 7200)

# The JOINT forward (the video and the audio stream with the audio/video cross attention between them, 48 blocks of both, both
# heads) on the host reference, against the engine's own audio/video model (native/tools/ltx_joint_golden.py writes the golden
# under Temp/golden/): every block given the engine's two streams with all eight of its tensors judged, both heads, the forward in
# float32 (within the chain's own measured sensitivity) and in bfloat16. ZETHUS_JOINT_GOLDEN_LAYERS=<n> runs the n-block smoke
# golden instead. Skipped without the checkpoint or the golden.
zethus_add_test(ltx25_joint_golden_test
    SOURCES models/ltx25_joint_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 7200)

# The JOINT sampler chain on the host reference: stage one's eight steps with both streams denoised together around the joint
# forward, judged after every step against the engine's own states of both streams (native/tools/ltx_joint_chain_golden.py
# writes the golden under Temp/golden/): the sampler's arithmetic given the engine's velocities and noise, and the chain in float32
# (teacher-forced and free-running) and in bfloat16 (ZETHUS_SAMPLER_STEPS=<n> runs only the first n steps of each chain).
# Skipped without the checkpoint or the golden.
zethus_add_test(ltx25_joint_chain_golden_test
    SOURCES models/ltx25_joint_chain_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 7200)

# The JOINT second pass on the host reference: stage two's three plain Euler steps over a 256-token video grid (the stage-one result
# enlarged 2x, a labelled synthetic stand-in for the spatial upsampler) with both streams denoised together around the joint forward,
# judged after every step against the engine's own states of both streams (native/tools/ltx_joint_pass_golden.py writes the golden under
# Temp/golden/, from the stage-one golden of the chain test): the noised starting states, the sampler's arithmetic given the engine's
# velocities, and the pass in float32 (teacher-forced and free-running) and in bfloat16. Skipped without the checkpoint or the golden.
zethus_add_test(ltx25_joint_second_pass_golden_test
    SOURCES models/ltx25_joint_second_pass_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 7200)

# The text conditioning head with the real files (the bfloat16 feature projection, the two int8 ConvRot embeddings connectors) on the
# host reference backend, judged against the engine's own feature extractor and connectors (native/tools/ltx_connector_golden.py writes
# the golden under Temp/golden/): the per-token normalisation, both projections (float32 and bfloat16), each connector block run alone
# from the engine's input, the free-running chain in float32 and in bfloat16, and the head from hidden states to context. Skipped
# without the files or the golden.
zethus_add_test(ltx25_connector_golden_test
    SOURCES models/ltx25_connector_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 7200)

# The video decoder (Z-092) with the real checkpoint on the host reference, against the golden tensors of the engine's own decoder:
# the 13 steps float32 teacher-forced, the float32 decode, the bfloat16 decode. Slow (the host reference is a plain loop over about
# 49 billion multiply-adds per pass), so the matrix scripts leave it out. Skipped without the file or the golden.
zethus_add_test(ltx25_video_vae_golden_test
    SOURCES models/ltx25_video_vae_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 7200)

# Z-319's halo on the card: the video decoder with the real checkpoint, the tiled decode against the whole decode on the same latents (float32 on a small
# picture, bfloat16 at 481 frames at the four pairs' sizes) and 721 frames decoded in tiles only. It loads the HIP plugin at run time from
# ZETHUS_HIP_PLUGIN_DIR (default: this build's bin), so it builds in any preset and needs no plugin built beside it; with no lease it exits 77 (skipped,
# never passed). Run it through the lease-holding session script, not by hand.
zethus_add_test(ltx25_video_vae_card_probe
    SOURCES models/ltx25_video_vae_card_probe.cpp
    LIBS zethus_ltx25 zethus_models
    GPU
    LABELS real-files
    SKIPPABLE
    TIMEOUT 14400)

# The audio decoder (Z-092) with the real checkpoint on the host reference, against the golden tensors of the engine's own decoder:
# the 16 steps float32 teacher-forced, the float32 decode, the bfloat16 decode. About 7 billion multiply-adds per pass: the three
# cases take about two seconds together. Skipped without the file or the golden.
zethus_add_test(ltx25_audio_vae_golden_test
    SOURCES models/ltx25_audio_vae_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 3600)

# The vocoder (Z-093) with the real checkpoint on the host reference, against the golden tensors of the engine's own
# VocoderWithBWE: the base waveform and the 48 kHz waveform in float32, then the bfloat16 production path. Skipped
# without the file or the golden.
zethus_add_test(ltx25_vocoder_golden_test
    SOURCES models/ltx25_vocoder_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 3600)

# The latent upscalers (Z-109) with the real checkpoints on the host reference, against the golden tensors of the
# engine's own LatentUpsampler: the spatial and the temporal upscaler in float32, then the bfloat16 production path.
# Skipped without the files or the goldens.
zethus_add_test(ltx25_upscaler_golden_test
    SOURCES models/ltx25_upscaler_golden_test.cpp
    LIBS zethus_ltx25 zethus_models
    DEPENDS zethus_backend_mock
    LABELS real-files
    SKIPPABLE
    TIMEOUT 3600)

# Needs the real checkpoints under ckpts/ (or ZETHUS_CKPTS_DIR); reported as skipped without them.
zethus_add_test(models_real_test
    SOURCES models/models_real_test.cpp
    LIBS zethus_models
    LABELS real-files
    SKIPPABLE
    TIMEOUT 900)

# ---- per-family host test fragments (Z-835) ------------------------------------------------------
# A new family adds families/<family>.cmake (a zethus_add_test call, SOURCES relative to native/tests/) instead of
# editing the central list, so lanes stop colliding here. include() keeps this dir as CMAKE_CURRENT_SOURCE_DIR;
# CONFIGURE_DEPENDS re-globs on a new fragment. The heterogeneous suite above stays central.
file(GLOB ZETHUS_FAMILY_TEST_FRAGMENTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/families/*.cmake")
foreach(_zethus_family_fragment IN LISTS ZETHUS_FAMILY_TEST_FRAGMENTS)
  include("${_zethus_family_fragment}")
endforeach()
