# zethus-core: the host side of the native backend.
#
#   zethus_backend_host  loads backend plugins and calls them through the C ABI (no vendor header)
#   zethus_ltx25         the LTX 2.5 video transformer through the plugin ABI: the checkpoint weight reader
#                        (ConvRot int8 decode), one block's graph (GEMMs and the ABI 1.1 operations), the
#                        conditioning formulas (timestep sinusoid, RoPE tables), the whole forward and the
#                        distilled sampler around it (schedules, denoised estimate, Euler and ancestral steps),
#                        for the video stream and for the joint audio/video pass (one forward, two states)
#   zethus_h3            the MiniMax H3 transformer through the plugin ABI (Z-126): the packed sequence of a job
#                        (layout, row timesteps, RoPE angles, patches), one block's graph, and the whole model call
#                        (patch projections, time embedder, token refiner, the streamed blocks, the final layer), on
#                        the LTX stage operations and weight reader; and the first/last-frame job as one run (Z-146):
#                        the staged inputs read and checked, the shifted flow schedules, the Euler loop, the two latents out
#   zethus_h3_veda       the Veda sparse attention of that transformer (Z-126): the predictor bundle, the per-job tile layouts, and the
#                        gather / pool / score / select / sparse attention / scatter sequence of one layer
#   zethus_ipc           the gateway <-> core protocol: the wire codec, the message set, the framed channel,
#                        the job engine, the server and the named-pipe transport
#   zethus_h3_vae_cli    the video VAE's decode as a command, and zethus-h3-vae-decode, the program that fronts it
#   zethus_cli           the command-line front end (static, so the tests can drive it)
#   zethus-core          the executable
find_package(Threads REQUIRED)

add_library(zethus_backend_host STATIC src/backend_host.cpp)
target_include_directories(zethus_backend_host PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_backend_host PUBLIC zethus_runtime zethus_abi)
zethus_target_defaults(zethus_backend_host)

add_library(zethus_ltx25 STATIC
    src/ltx25_weights.cpp
    src/ltx25_stage_ops.cpp
    src/ltx25_branch.cpp
    src/ltx25_adapters.cpp
    src/ltx25_dense.cpp
    src/ltx25_block.cpp
    src/ltx25_conditioning.cpp
    src/ltx25_text.cpp
    src/ltx25_gemma.cpp
    src/ltx25_vae_kit.cpp
    src/ltx25_video_vae.cpp
    src/ltx25_video_encoder.cpp
    src/ltx25_picture_stage.cpp
    src/ltx25_audio_vae.cpp
    src/ltx25_vocoder.cpp
    src/ltx25_upscaler.cpp
    src/ltx25_model.cpp
    src/ltx25_joint.cpp
    src/ltx25_joint_model.cpp
    src/ltx25_sampler.cpp
    src/ltx25_joint_sampler.cpp
    src/ltx25_pipeline.cpp
    src/gemma_text.cpp
    src/process_wait.cpp)
target_include_directories(zethus_ltx25 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_ltx25 PUBLIC zethus_backend_host zethus_formats zethus_runtime zethus_tokenizers)
zethus_target_defaults(zethus_ltx25)

add_library(zethus_wan22_block STATIC
    src/wan22_block.cpp
    src/wan22_model.cpp
    src/wan22_weights.cpp
    src/wan22_transformer.cpp
    src/wan22_vae.cpp
    src/wan22_vae_encoder.cpp
    src/wan22_text.cpp
    src/wan22_device_sampler.cpp
    src/wan22_noise.cpp
    src/wan22_pipeline.cpp)
target_include_directories(zethus_wan22_block PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_wan22_block PUBLIC zethus_ltx25 zethus_models)
zethus_target_defaults(zethus_wan22_block)

# zethus_lora: the host-side LoRA adapter arithmetic (Z-174). It touches no device and no plugin - a base tensor,
# an adapter's two factors, and the PEFT update - so it is its own small library and the models' tests link it.
add_library(zethus_lora STATIC src/lora_adapter.cpp)
target_include_directories(zethus_lora PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_lora PUBLIC zethus_runtime)
zethus_target_defaults(zethus_lora)

# zethus_h3: the MiniMax H3 transformer through the plugin ABI. It is built on the LTX stage operations (one implementation of each
# device operation the transformers share, in zethus_ltx25's private src/), and reads its weights with the same ConvRot decoder.
add_library(zethus_h3 STATIC
    src/h3_layout.cpp
    src/vsa_layout.cpp
    src/h3_pdd.cpp
    src/h3_block.cpp
    src/h3_text.cpp
    src/h3_vision.cpp
    src/h3_audio_vae.cpp
    src/h3_transformer.cpp
    src/h3_pipeline.cpp
    src/h3_vae.cpp
    src/ph3_text.cpp
    src/ph3_vae.cpp
    src/ph3_pipeline.cpp)
target_include_directories(zethus_h3 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(zethus_h3 PUBLIC zethus_ltx25 zethus_backend_host zethus_formats zethus_runtime zethus_tokenizers zethus_qwen_vl
                                       zethus_media)
zethus_target_defaults(zethus_h3)

# zethus_h3_vae_plan: the geometry of the MiniMax H3 video VAE's decode, host only: the tile layout of a window and how its tiles are stitched,
# the latent windows of a clip and how consecutive ones are cross-faded, the ViT decoder's RoPE angles and the qkv row regrouping. It is the
# part of the decode that decides where every output pixel comes from, held against the engine's own run before any of it runs on a card.
add_library(zethus_h3_vae_plan STATIC src/h3_video_vae_plan.cpp src/h3_torch_rng.cpp)
target_include_directories(zethus_h3_vae_plan PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_h3_vae_plan PUBLIC zethus_runtime)
zethus_target_defaults(zethus_h3_vae_plan)

# zethus_h3_vae: the MiniMax H3 video VAE's ViT decoder on the core. Its weights as the H3 block takes them (the fused qkv rows regrouped, the
# embedder with the post_quant_conv and the latents' denormalization folded in), and the decode on top of them: the tiles of every window through the
# blocks layer by layer, the head, the stitching and the cross-fade, and the 8-bit conversion. It also holds the encoder's twin and the picture stage built on it
# (h3_pictures.hpp: a job's first and last pictures into latents, the prompt's states with the vision tower and the noise tape, with no Python process).
add_library(zethus_h3_vae STATIC src/h3_video_vae_weights.cpp src/h3_video_vae_decoder.cpp src/h3_video_vae_encoder.cpp src/h3_pictures.cpp)
target_include_directories(zethus_h3_vae PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(zethus_h3_vae PUBLIC zethus_h3 zethus_h3_vae_plan zethus_formats zethus_runtime)
zethus_target_defaults(zethus_h3_vae)

# zethus_h3_vae_cli, zethus-h3-vae-decode: the video VAE's decode as a command (a staged video latent in, the clip's frames out as raw RGB24, a JSON report).
# A hybrid H3 job that opts in runs it in place of the worker's video VAE; the library is static so the tests can drive the same code. It also holds the whole
# clip decode of a job on the core (h3_clip_decode.hpp: the video VAE and the audio VAE over the two latents the denoise leaves, to a frames file and a waveform file).
add_library(zethus_h3_vae_cli STATIC src/h3_vae_cli.cpp src/h3_clip_decode.cpp)
target_include_directories(zethus_h3_vae_cli PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_h3_vae_cli PUBLIC zethus_h3_vae zethus_h3 zethus_backend_host zethus_formats zethus_runtime)
zethus_target_defaults(zethus_h3_vae_cli)

add_executable(zethus-h3-vae-decode src/h3_vae_main.cpp)
target_link_libraries(zethus-h3-vae-decode PRIVATE zethus_h3_vae_cli)
zethus_target_defaults(zethus-h3-vae-decode)

# zethus_h3_veda: the Veda sparse attention behind the H3 transformer's attention seam (Z-126). It drives the device operations of ABI 1.4 to 1.7
# through the plugin and takes the module's host half (tile layout, plans, predictor, selection) from the backend kit, which carries it
# until native/veda/ exists.
add_library(zethus_h3_veda STATIC src/h3_veda.cpp)
target_include_directories(zethus_h3_veda PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(zethus_h3_veda PUBLIC zethus_h3 zethus_backend_kit zethus_backend_host zethus_formats zethus_runtime)
zethus_target_defaults(zethus_h3_veda)

# zethus_h3_vsa: FastH3 Omni's VSA attention behind the same seam (Z-148). The device operations of ABI 1.4 to 1.8 and two float32 products
# carry the layer; the tile selection is host code of its own (threaded), so it needs the transformer's tile layout and nothing of Veda's.
add_library(zethus_h3_vsa STATIC src/h3_vsa.cpp)
target_include_directories(zethus_h3_vsa PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(zethus_h3_vsa PUBLIC zethus_h3 zethus_backend_host zethus_formats zethus_runtime Threads::Threads)
zethus_target_defaults(zethus_h3_vsa)

add_library(zethus_dit2d STATIC src/dit2d_pipeline.cpp src/dit2d_weights.cpp src/dit2d_block.cpp src/dit2d_krea_block.cpp src/dit2d_k2_dit.cpp src/dit2d_qwen21_block.cpp src/dit2d_qwen21_dit.cpp src/dit2d_qwen_vae.cpp)
target_include_directories(zethus_dit2d PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_dit2d PUBLIC zethus_h3 zethus_h3_vae_plan zethus_wan22_block zethus_models zethus_media zethus_runtime)
if(WIN32)
  target_link_libraries(zethus_dit2d PUBLIC dxgi)  # WDDM local video memory budget (dit2d_pipeline.cpp)
endif()
zethus_target_defaults(zethus_dit2d)

add_library(zethus_qwen9b STATIC src/qwen9b_text.cpp src/qwen35_vision.cpp)
target_include_directories(zethus_qwen9b PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_qwen9b PUBLIC zethus_backend_host zethus_formats zethus_tokenizers zethus_runtime zethus_media)
zethus_target_defaults(zethus_qwen9b)

add_library(zethus_qwen_vl STATIC src/qwen_vl.cpp)
target_include_directories(zethus_qwen_vl PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_qwen_vl PUBLIC zethus_backend_host zethus_formats zethus_runtime)
zethus_target_defaults(zethus_qwen_vl)

add_library(zethus_mosr STATIC src/mosr_upscaler.cpp)
target_include_directories(zethus_mosr PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_mosr PUBLIC zethus_ltx25 zethus_backend_host zethus_formats zethus_media zethus_runtime Threads::Threads)
zethus_target_defaults(zethus_mosr)

add_library(zethus_ipc STATIC
    src/ipc_wire.cpp
    src/ipc_messages.cpp
    src/ipc_channel.cpp
    src/ipc_adapters.cpp
    src/ipc_engine.cpp
    src/ipc_trace.cpp
    src/ipc/dit2d_receipt.cpp
    src/ipc/copy_receipt.cpp
    src/os_gpu_memory.cpp
    src/ipc_server.cpp)
# The transport is the one platform-specific part: named pipes on Windows, unix-domain sockets on POSIX (Linux, macOS),
# a stub that says so on anything else. Every rule of the protocol above it is portable and is tested on every
# platform against in-memory streams; the byte transports are tested against the same pipe contract.
# The same split holds for the operating system's account of the process's GPU memory (os_gpu_memory.hpp): DXGI's
# per-process accounting on Windows, no reader elsewhere (the shared-GPU-memory figure it reports does not exist off
# Windows).
if(WIN32)
  target_sources(zethus_ipc PRIVATE src/ipc_pipe_win32.cpp src/os_gpu_memory_win32.cpp)
  target_link_libraries(zethus_ipc PUBLIC dxgi)
elseif(UNIX)
  target_sources(zethus_ipc PRIVATE src/ipc_pipe_posix.cpp src/os_gpu_memory_stub.cpp)
else()
  target_sources(zethus_ipc PRIVATE src/ipc_pipe_stub.cpp src/os_gpu_memory_stub.cpp)
endif()
target_include_directories(zethus_ipc PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_ipc PUBLIC zethus_backend_host zethus_ltx25 zethus_wan22_block zethus_h3 zethus_h3_vae_cli zethus_h3_veda zethus_h3_vsa zethus_dit2d zethus_qwen9b zethus_qwen_vl zethus_mosr zethus_models zethus_formats
                                        zethus_tokenizers zethus_media zethus_runtime zethus_build_info Threads::Threads)
zethus_target_defaults(zethus_ipc)

add_library(zethus_cli STATIC src/cli.cpp)
target_include_directories(zethus_cli PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_cli PUBLIC zethus_models zethus_backend_host zethus_build_info zethus_ipc)
zethus_target_defaults(zethus_cli)

add_executable(zethus-core src/main.cpp)
target_link_libraries(zethus-core PRIVATE zethus_cli)
zethus_target_defaults(zethus-core)
