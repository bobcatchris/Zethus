// One LTX 2.5 video-stream transformer block, executed through the backend plugin ABI.
//
// The block is the engine's BasicAVTransformerBlock with the audio stream and the audio/video cross
// attention left out, and the text cross-attention with its own AdaLN. The sequence has one timestep, or
// one per run of consecutive tokens (a pass with image conditioning gives held tokens a different timestep
// from free ones, hence a different AdaLN output: see BlockInputs). In the order it runs (x is the video
// stream, T tokens of `dim`; ctx the text context):
//
//   n1  = rms_norm(x) * (1 + scale_msa) + shift_msa
//   q,k,v = Linear(n1);  q,k = rms_norm over all heads, with a learned weight;  q,k get split RoPE
//   core1 = softmax(q k^T / sqrt(head_dim)) v, each head scaled by 2 * sigmoid(Linear(n1))
//   x1  = x + Linear(core1) * gate_msa
//   n2  = rms_norm(x1) * (1 + scale_q) + shift_q;   ctx' = ctx * (1 + scale_kv) + shift_kv
//   core2 = the same attention with q from n2, k and v from ctx', no RoPE, gated the same way
//   x2  = x1 + Linear(core2) * gate_q
//   nf  = rms_norm(x2) * (1 + scale_mlp) + shift_mlp
//   out = x2 + Linear(gelu_tanh(Linear(nf))) * gate_mlp
//
// Every Linear of the quantized checkpoint rotates its input with the orthonormal Hadamard matrix of its
// ConvRot group before the product (see ltx25_weights.hpp). The modulation vectors are the block's
// scale_shift_table rows plus the AdaLN's output for the sequence (for each run), added on the host in float32.
// The three modulated norms and the three gated residuals are applied run by run, on the run's rows of the
// stream, with the run's vectors; everything else is per token and does not see the runs.
//
// Everything that is not a table lookup or a host-side vector add goes through the plugin: the products
// as GEMM calls (rotation, projections, attention scores and values) and the rest as ABI 1.1 operations,
// so the same graph runs on the host reference backend and on a device. Vectors and tables stay float32
// whatever the activation type; the activation type (F32 or BF16) is also the weight type on the device.
//
// The attention score matrix [heads, query rows, key tokens] is built in pieces of query rows so it never
// holds more than BlockOptions::score_budget_elements; the pieces are independent rows, so the result is
// bit-identical whatever the budget. The scores are float32 whatever the activation type: they are never
// rounded to bfloat16, the softmax runs on them and only the probabilities it produces are stored in the
// activation type for the product with the values (a narrow activation type costs the probabilities as a
// second buffer of the same element count). A layer with a bias stores its product in the activation type
// after the bias has been summed in, so the sum is rounded once. That is the dense form of the attention; on an
// NVIDIA device whose plugin has the fused FLASH_ATTN operation at the head width, bfloat16 activations run the
// fused form (BlockOptions::attention_kernel), which holds no score matrix at all.
//
// Not thread safe. The context must outlive the block.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// Whether the LTX stages take the fast form when the choice is Auto, on a device whose plugin reports `architecture` (host::DeviceInfo::architecture): an NVIDIA
// device (sm_<major><minor>) and the Radeon RX 9070 XT (gfx1201, since M1-021 and M1-022), and no other, so that the numerics another backend was qualified with
// (W8A16, the decoded weights', and the dense attention) change only when that backend is asked for the fast form by name. The fast form is two choices that were
// judged together on each of these devices: the linears (see architecture_takes_w8a8_by_default) and the attention (BlockOptions::AttentionKernel Auto).
bool architecture_takes_fast_ltx_by_default(std::string_view architecture) noexcept;

// Whether the LTX stages' linears (BlockOptions::int8_linear) run W8A8 when neither the option nor ZETHUS_LTX_LINEAR names the form, on a device whose plugin
// reports `architecture`: the devices of architecture_takes_fast_ltx_by_default, so that the numerics another backend was qualified with (W8A16, the decoded
// weights') change only when that backend is asked for W8A8. A stage that cannot run it (an activation type other than bfloat16, a backend without the int8
// operations or GEMM) takes W8A16 quietly under Auto; only an explicit W8A8 is an error there.
bool architecture_takes_w8a8_by_default(std::string_view architecture) noexcept;

// The linears of the LTX stages that this process has put on the device so far, by the form they were first held in: as the checkpoint's own int8 rows (what W8A8 runs
// on), or decoded to the activation type (W8A16, and any layer of a W8A8 stage whose source or backend could not take it as rows). The job engine reads the difference
// across a job and says it in the job's result, so that a receipt names the form its clip was made in (and a W8A8 session can be told from a W8A16 one by what the
// job did, not by what the environment says); the direct-drive harness prints the same. A count is a record, nothing reads it to decide anything.
struct StageLayerCounts {
  std::uint64_t int8_rows{0};
  std::uint64_t decoded{0};
};
StageLayerCounts stage_layer_counts() noexcept;

namespace detail {
struct BlockAccess;  // the one way into a block's implementation, for the code that composes blocks (ltx25_joint.cpp)
}

// The most runs of consecutive tokens with one timestep that a block (and the model around it) takes. A pass with more is
// refused as unsupported rather than approximated: every run costs six more operation launches per block.
inline constexpr std::uint32_t kMaxModulationRuns = 16;

struct BlockOptions {
  // Z-278 / Z-820 (O3): Optional streamed block byte reduction ('off' or 'w4').
  // W4 halves video dense stream weights crossing PCIe (~205 MB/block vs ~410 MB) and dequantizes on-device.
  enum class StreamByteReduction : std::uint8_t { Off, W4 };
  StreamByteReduction stream_byte_reduction{StreamByteReduction::Off};

  // Upper bound on the elements of the attention score matrix held at once (heads * query rows * key
  // tokens), each held as 4 bytes of score plus, for a narrow activation type, the probability in that type.
  // At least one query row is always processed, so a budget below one row is a budget of one row.
  std::uint64_t score_budget_elements{std::uint64_t{1} << 26};

  // ---- Z-403 / Z-482: desktop-aware Q6_K cache reserve scaled by stage-2 geometry -------------------
  // Sizing curve anchored at 12,896 tokens (241 frames):
  //   12,896 tokens (241 frames)  20,900.1 MB core dedicated   completed, 24.1 MB over the 20,876 MB cap
  //   19,136 tokens (361 frames)  22,619.2 MB core dedicated   guard cancelled, 1,743.2 MB over the cap
  //   25,376 tokens (481 frames)  24,643.7 MB core dedicated   guard cancelled, 3,767.7 MB over the cap
  //
  // Per Z-482 refit analysis (Temp/ds/z482_reserve_refit.md), hipMemGetInfo() reports device-wide raw
  // free VRAM without discounting Windows DWM / desktop allocations (2.5 - 3.4 GB). In the desktop-blind
  // formula (desktop_bytes == 0), the reserve covers only the token growth (4,955.9 MiB at 19,136 tokens),
  // causing an 884.0 MB shortfall and guard cancellation.
  // The desktop-aware formula incorporates the measured desktop footprint (or ZETHUS_DESKTOP_MB),
  // preventing the supply overstatement and absorbing both desktop and stage-2 demand growth.
  static constexpr double kStage2PeakBaseMb = 16980.81;
  static constexpr double kStage2PeakMbPerToken = 0.299968;
  static constexpr std::uint32_t kReserveBaseTokens = 12896;
  static constexpr std::uint64_t kBaseReserveBytes = 3ull << 30;  // 3,221,225,472 B (3 GiB floor)
  static constexpr std::uint64_t kReserveBytesPerToken = 316566;  // 0.301899 MB/token

  // Expected stage-2 token count of the job. 0 keeps the fixed reserve floor.
  std::uint32_t stage2_tokens{0};
  // Z-482: Desktop dedicated VRAM footprint in bytes.
  std::uint64_t desktop_bytes{0};
  // Explicit reserve override in bytes (0 means compute from stage2_tokens and desktop_bytes).
  std::uint64_t q6k_cache_reserve_bytes{0};
  // A named budget for the resident cache (the job's resident_budget_mb, the gateway's SETTINGS knob): when nonzero
  // the cache fills to exactly this many bytes, instead of what was free less q6k_cache_reserve_bytes. ZETHUS_Q6K_CACHE_MB
  // (the diagnostic) still beats it.
  std::uint64_t q6k_cache_budget_bytes{0};

  static constexpr double predicted_core_peak_mb(std::uint32_t tokens) noexcept {
    return kStage2PeakBaseMb + static_cast<double>(tokens) * kStage2PeakMbPerToken;
  }

  // Z-482: Desktop-aware reserve calculation. Returns base reserve (3 GiB floor + token growth)
  // plus the desktop VRAM footprint. When desktop_bytes == 0, returns the desktop-blind figure.
  static constexpr std::uint64_t cache_reserve_for_tokens(std::uint32_t tokens, std::uint64_t desktop_bytes = 0) noexcept {
    const std::uint64_t base = (tokens <= kReserveBaseTokens)
        ? kBaseReserveBytes
        : kBaseReserveBytes + static_cast<std::uint64_t>(tokens - kReserveBaseTokens) * kReserveBytesPerToken;
    return base + desktop_bytes;
  }

  // How the attention itself, softmax(q k^T / sqrt(head_dim)) v over every head, is computed in the LTX stages (the video block, the audio/video
  // cross attention and the text connectors). Dense: the scores of a piece of query rows as a batched GEMM, a softmax over them, and the product with
  // the values; any activation type, and the form that can report the probabilities. Flash: the fused FLASH_ATTN operation (ABI 1.4) over the head-major
  // q, k and v the stage already holds, as one batch of sequences (one per head): one launch per attention and no score matrix in device memory (the
  // pieces and `score_budget_elements` do not apply). It needs bfloat16 activations, heads of 128 channels (64 on a backend that takes them) and a
  // backend that takes the operation at this head width (a probe at the stage's first attention says). Auto is Flash where all of that holds, the device
  // is one of architecture_takes_fast_ltx_by_default (an NVIDIA one, whose architecture is sm_<major><minor>, or the Radeon RX 9070 XT, gfx1201) and the call
  // captures no stages (a capture reads the probabilities), and Dense everywhere else (and on those devices for a stage whose head width the backend does not
  // take, quietly): another backend's qualified numerics are the dense form's, and it gets the fused one only by being asked. Flash insists (a stage that cannot run it
  // fails at its first attention, naming why). When this is Auto the environment variable ZETHUS_LTX_ATTENTION ("dense" or "flash") decides, a diagnostic knob and
  // not a setting; "flash_if_able" is Auto on any device with the fused form wherever the backend takes it at the stage's head width and the dense form
  // where it does not (where "flash" fails). The two forms agree to bfloat16 resolution and not to the bit: the fused kernel rounds each block's probabilities to bfloat16 before
  // they are divided by their sum, the dense form rounds the divided ones.
  enum class AttentionKernel : std::uint8_t { Auto, Dense, Flash };
  AttentionKernel attention_kernel{AttentionKernel::Auto};
  // GEMM implementation by name, from the backend's list; empty takes the backend's first that fits.
  std::string gemm_implementation;
  // Where a streaming block's int8 weights are decoded when it is reloaded (H3Block::reload, Ltx25Block::reload): on the device with ABI 1.6's DEQUANT_INT8
  // when the source and the backend allow it, or on the host as before. Auto is the device with a fall back to the host per layer;
  // Device makes a layer the device cannot decode an error; Host never uses the device. When this is Auto the environment variable
  // ZETHUS_WEIGHT_DECODE ("host" or "device") decides, a diagnostic knob and not a setting. The bytes on the device do not depend on the choice.
  enum class WeightDecode : std::uint8_t { Auto, Host, Device };
  WeightDecode weight_decode{WeightDecode::Auto};
  // How an H3 block runs its int8 ConvRot layers (ABI 1.9). W8A16 is the reference path: the layer's weights are decoded to the activation
  // type, the ConvRot rotation is a GEMM, and the product is a bfloat16 (or float32) GEMM. W8A8 is what the engine's own int8 layers do on a
  // gfx1100 card: the weights stay int8 on the device (a quarter of the bytes of float32, half of bfloat16, so a streamed block moves half
  // the data), the activation is rotated and quantized to int8 by ROTATE_QUANT_INT8, the product is an int8 GEMM with exact int32 sums, and
  // DEQUANT_ACC scales it back to the activation type. Auto takes W8A8 for bfloat16 activations when the source can supply the quantized
  // rows (BlockWeightSource::linear_quantized), the layer has no bias (or int8_bias is set) and a ConvRot group of 256, and the backend has both operations and an
  // I8 x I8 -> I32 GEMM (it asks with a probe at create); anything else runs W8A16. W8A8 insists on it (create fails when it cannot). When
  // this is Auto the environment variable ZETHUS_H3_LINEAR ("w8a8" or "w8a16") decides, a diagnostic knob and not a setting.
  //
  // The same option runs the LTX stages' int8 ConvRot layers (the video and audio blocks, the audio/video cross attention), with two differences. Auto is
  // W8A8 there on an NVIDIA device or the Radeon RX 9070 XT (architecture_takes_w8a8_by_default: the plugin's architecture is sm_<major><minor> or gfx1201) when the
  // stage can run it, and W8A16, the reference path whose numerics every other backend was qualified with, everywhere else and wherever the stage cannot (activations other than
  // bfloat16, no int8 operations); either form can be asked for by name (this option, or the variable ZETHUS_LTX_LINEAR, "w8a8" or "w8a16"), and an explicit
  // W8A8 that cannot be done is an error; and every LTX layer has a bias, which is added to the dequantized rows after DEQUANT_ACC (a second rounding in
  // bfloat16, where the W8A16 product rounds once). A layer the checkpoint does not store as int8 rows with ConvRot group 256 (the gates) is held as it
  // always was. A W8A8 layer keeps the checkpoint's int8 rows and their scales on the device, so a streamed or banked block is swapped in, not decoded
  // (ZETHUS_WEIGHT_DECODE does not apply to it). The products are cut into chunks of ZETHUS_LTX_INT8_CHUNK_ROWS rows (1024 unless the variable says
  // otherwise, 0 is one chunk), a diagnostic knob that bounds the int32 sums' scratch.
  enum class Int8Linear : std::uint8_t { Auto, W8A16, W8A8 };
  Int8Linear int8_linear{Int8Linear::Auto};
  // Whether a layer with a bias may run W8A8 (the H3 block's: the LTX block runs its layers as they are): the bias (float32, on the device) is added to the
  // dequantized rows after DEQUANT_ACC, so the activation type is rounded twice where a W8A16 product rounds once, and fc1 takes the unfused SwiGLU
  // (SWIGLU_ACC has no place for a bias). Off, a layer with a bias runs W8A16 whatever int8_linear says, as every block did before the video VAE's
  // layers (all of which have one); the DiT's have none, so this changes nothing for them. A layer with a bias is reloaded in place, never streamed ahead.
  bool int8_bias{false};
  // GEMM implementation of the int8 products by name; empty tries "hipblas_gemm_ex" and "rocblas_gemm_ex" (the two that run int8 into int32
  // on the card, 104 to 128 and 102 to 123 TOPS at FastH3's shapes) and then the backend's first that fits. When it is empty the
  // environment variable ZETHUS_H3_INT8_GEMM names one.
  std::string int8_gemm_implementation;
  // How an H3 block's four norm vectors (Norm1, Norm2, QNorm, KNorm; float32 whatever the activation type) go up (h3_block.hpp says what each
  // way is: VectorLayout, H3Block::VectorStats). Separate: four buffers of their own and four uploads, as every block always has. Packed: one
  // allocation per weight set (the working set, the standby set, each resident set), the four as views of it at aligned offsets, and one upload
  // of the whole range per reload - one driver submission where there were four. The bytes on the device are the same and no kernel changes.
  // Separate is the default: the verified path, and every block in the tree is made with it but one. Auto leaves it to the environment
  // variable ZETHUS_VECTOR_PACK ("packed" opts in; anything else is separate), a diagnostic knob and not a setting: it is the Krea 2 DiT's
  // for a job without adapters (dit2d_k2_dit's krea_vector_upload) and no other block's - until a device receipt has shown the packed range
  // is the separate buffers bit for bit and one physical copy.
  enum class VectorUpload : std::uint8_t { Separate, Auto, Packed };
  VectorUpload vector_upload{VectorUpload::Separate};
  // How an H3 block normalises and rotates its q and k (ABI 1.11). The reference is the chain of the engine's own graph, kept as separate
  // operations: a weighted RMS norm over every head, a product with the exchange matrix, two products with the expanded cos and sin tables and
  // a sum (five passes over q, and five over k, each of them a round trip through memory). HEAD_ROPE does all of it in one pass over each
  // tensor and rounds where the chain rounds, so the results are the same bits. Auto uses it when the backend has the operation for this
  // activation type and head width (it asks with a probe at create) and the run does not capture stages (the capture reads the tensor between
  // the norm and the rotation); Off keeps the chain; On insists (create fails when the backend cannot). When this is Auto the environment
  // variable ZETHUS_H3_HEAD_ROPE ("off" or "on") decides, a diagnostic knob and not a setting.
  enum class HeadRope : std::uint8_t { Auto, Off, On };
  HeadRope head_rope{HeadRope::Auto};

  // The SwiGLU of the H3 feed-forward as one operation over the two int32 products of fc1 (ABI 1.12, W8A8 layers only). The chain is a
  // DEQUANT_ACC for the gate half and one for the value half (each writing the activations to memory), a SiLU over the gate and a product of
  // the two (each reading and writing them once more): four passes over [tokens, ffn] activations plus the int32 sums. SWIGLU_ACC reads both
  // sums and writes the activated product once, rounding to the activation type where each of those stored its result, so the results are
  // the same bits. It needs the sums of both halves at once (a second int32 scratch the size of the first). Auto uses it when fc1 runs W8A8,
  // the backend has the operation (a probe at create asks) and the run does not capture stages (the capture reads the two halves and the
  // activation between them); Off keeps the chain; On insists (create fails when the backend cannot). When this is Auto the environment
  // variable ZETHUS_H3_SWIGLU_ACC ("off" or "on") decides, a diagnostic knob and not a setting.
  enum class SwigluAcc : std::uint8_t { Auto, Off, On };
  SwigluAcc swiglu_acc{SwigluAcc::Auto};

  // How an H3 block multiplies a layer its checkpoint stores as NVFP4 (ABI 1.19). Dequant: DEQUANT_NVFP4 forms the 16-bit weight on the device (ABI 1.18) and the
  // product is the GEMM of the activation type, 4-bit weights against 16-bit activations. Fp4: the layer stays as it is stored, packed E2M1 codes and block
  // scales, and the product runs on the card's 4-bit matrix units: QUANT_NVFP4 rounds the activation to the same format once per layer input, GEMM_NVFP4 forms
  // the product (ComfyUI's own recipe for these files). A layer that cannot run that way (a bias, a width the units do not take, a backend without them) is
  // multiplied as in Dequant, layer by layer. Fp4 insists (create fails when the backend has no 4-bit units); Auto takes it where the backend has them and the
  // environment variable ZETHUS_NVFP4_COMPUTE ("fp4" or "dequant") does not say otherwise, a diagnostic knob and not a setting.
  enum class Nvfp4Compute : std::uint8_t { Auto, Dequant, Fp4 };
  Nvfp4Compute nvfp4_compute{Nvfp4Compute::Auto};

  // How the LTX joint model (Ltx25JointModel) holds a block between its uses. Resident: the model keeps one joint block, made with the first
  // block of its first forward, and every later block's weights are written into that block's device buffers (Ltx25JointBlock::reload): a
  // forward streams its 48 blocks through one set of weights and one set of scratch buffers (nothing is allocated or freed per block, and the
  // constant matrices are built once), and each layer goes up as the checkpoint stores it, int8 rows and scales, which is half the bytes of
  // bfloat16, and is decoded on the device (weight_decode). Recreate: each block is made when it is needed and freed after it has run, every
  // layer decoded on the host, the way the first native route was verified. The weights a block runs with are the same bytes either way, so
  // the velocities are the same bits and the tests hold that. Auto is Resident; when it is Auto the environment variable ZETHUS_LTX_STREAM
  // ("recreate" or "resident") decides, a diagnostic knob and not a setting.
  enum class Residency : std::uint8_t { Auto, Resident, Recreate };
  Residency residency{Residency::Auto};

  // Whether a resident joint model streams the next block's weights to the device while the block before it computes (ABI 1.10; the
  // plugin's copy stream, its staging ring, context_mark and context_fence_uploads: what the H3 transformer's block streaming is built on), and
  // keeps the two streams on the device from one block to the next. The reload path writes a block's weights into the buffers the block before
  // used, so its blocks wait for their weights, 1.7 s of a forward that takes 1.3 s to compute; here the weights of block i + 1 are on their way
  // in a standby set (+0.4 GB of the card's memory) while block i runs, and are formed into the block's weight buffers (DEQUANT_INT8) between
  // the two. The weights, and so the velocities, are the same bits. Auto is On where the backend can decode int8 layers on the device and the
  // run does not capture stages; Off keeps the reload path; On makes a backend that cannot an error. When it is Auto the environment variable
  // ZETHUS_LTX_PIPELINE ("off" or "on") decides, a diagnostic knob and not a setting.
  enum class StreamAhead : std::uint8_t { Auto, Off, On };
  StreamAhead stream_ahead{StreamAhead::Auto};

  // How many blocks ahead of the one being loaded the LTX joint model tells its weight source about (JointModelWeightSource::will_need_block), so
  // that the source's helper threads read the pages of the memory-mapped checkpoint before the model gets to them. A job maps the checkpoint
  // afresh: with every page in the system's cache and none in the new mapping, the first touch of each 4 KiB page is a fault the reading thread
  // waits out, and 23 GB of blocks are six million of them (6 s of the first forward, 1.6 s of a forward once the pages are in). 0 turns the
  // hints off; ZETHUS_LTX_PREFAULT ("0", or the number of helper threads) is the diagnostic switch. The reads return the same bytes either way.
  std::uint32_t prefault_blocks{8};

  // The resident bank of the LTX joint model (Z-188, Ltx25JointBlock's bank): the bytes of device memory the model may spend on keeping the standby
  // sets of its first blocks between the forwards of a job, so that those blocks are not streamed over the link again in every forward (a streamed
  // block costs 20 ms of link time and computes in 2 to 6). 0, the default, keeps no bank: every forward streams every block. The bank is filled by
  // the first forward that streams, block after block while the block before computes, and stops growing at the budget, at the device's free memory
  // less `resident_bank_headroom_bytes`, or at an allocation that fails: a bank that stops there is a smaller bank, never an error. It is given back
  // by Ltx25JointModel::release_bank (the pipeline does it before the decode, which needs the card). The weights a block runs with are the same
  // bytes whether it came from the bank or the link, so the velocities are the same bits and the tests hold that.
  std::uint64_t resident_bank_bytes{0};
  // What the bank leaves free on the device: the working buffers of the passes still to come (the second stage's are the larger), the upscaler and
  // whatever else the job allocates while the bank stands. 8 GiB until the card's measure of the job's own peak replaces it.
  std::uint64_t resident_bank_headroom_bytes{std::uint64_t{8} << 30};

  // How far a forward of the LTX joint model may run ahead of the device, in milliseconds of the device's work, so that a cancel is read within about that much
  // of it (run_ahead.hpp). The blocks of a streamed pass are queued without waiting for the device, which leaves the host a whole pass ahead (a second of
  // work) and a cancel that arrives meanwhile unread until the device has drained: 172 ms on the first LTX cancel leg that measured it (Z-267), where the law
  // (CONFORMANCE.md section 7) gives the whole cancel 250 ms. With a bound the host drains the device every few blocks, as many as fit the bound (learned from
  // the drains themselves, by the shape of the pass), and asks again. 0 turns the bound off; a negative value, the default, is Auto: 30 ms, unless the
  // environment variable ZETHUS_LTX_RUN_AHEAD_MS (a number of milliseconds, 0 to turn the bound off) says otherwise, a diagnostic knob and not a setting.
  // The bound applies to a forward that has a cancel to ask and is never put on one that has not. A drain costs the device one launch bubble, a few hundred
  // microseconds, about one percent of a block at the default; the weights, and so the velocities, are the same bits.
  double run_ahead_ms{-1.0};

  // ABI 1.4's FLASH_ATTN in the attention of a StageOps block (the LTX blocks, and Wan 2.2's through its own stage_options): the fused
  // dense kernel in place of the dense composition (heads split, the score GEMMs, the softmax, the merge). The operation is bf16 on heads
  // of 128 and agrees with the composition to bf16 resolution - the accumulation order is the backend's (zethus/abi/backend.h 1.4) - so
  // false, the default, is the qualified composition and a block created with true insists: when the activation is not bf16, the head width
  // is not 128, the run captures stages (a capture reads the probability matrix the kernel does not produce) or the backend answers
  // Unsupported (probe_flash_attn asks at create), create fails and nothing runs.
  bool flash_attn{false};
};

struct BlockInputs {
  std::uint32_t tokens{0};          // T
  std::uint32_t context_tokens{0};  // S
  std::span<const float> x;         // [T, dim]
  std::span<const float> context;   // [S, context_dim]
  // The AdaLN output (shift, scale, gate for attention, FFN, cross-attention), 9 * dim values for each run of tokens: run r's at
  // r * 9 * dim. With one run (the default) that is the sequence's, [9 * dim].
  std::span<const float> mod;
  std::span<const float> prompt_mod;  // [2 * dim]: the prompt AdaLN output (shift, scale of the context), at the pass's sigma
  std::span<const float> cos;       // [heads, T, head_dim / 2]
  std::span<const float> sin;       // [heads, T, head_dim / 2]
  // The tokens of each run, in order: consecutive tokens that share one timestep. They add up to `tokens`, none is empty and
  // there are at most kMaxModulationRuns of them. Empty: one run of all the tokens.
  std::span<const std::uint32_t> run_rows;

  // For a block that runs right after another one on the same device, the way the joint model's streaming forward runs its blocks: what the block
  // before it left in this block's buffers, which then are not uploaded again (and the span that names them is not read). The first block of a
  // forward has none of them. A run that finds its buffers replaced since (another size of sequence) is refused rather than run on what is there.
  bool x_on_device{false};        // the stream itself: the block before's output (Ltx25Block::run never sets it, the joint block's queue() does)
  bool context_on_device{false};  // the text context, the same for every block of a forward
  bool tables_on_device{false};   // the RoPE tables `cos` and `sin`, the same for every block of a forward

  // The uploads a run still makes (the modulation vectors, and the stream, the context and the tables where they are not on the device) are queued on
  // the copy stream (ABI 1.10) instead of being waited for one by one, each held back until the work `uploads_after_mark` stands for has run (a
  // context_mark taken after the work that reads the buffers they replace; 0: nothing has used them since the context was last synchronized), and
  // the compute stream waits for them on the device (context_fence_uploads) before the work that reads them: the host is not held by the run, and
  // the copies that stream the next block's weights are not held behind its waits. The bytes uploaded are the same. The joint block's queue()
  // is what sets it; the two streams of a joint block take the same value.
  bool async_uploads{false};
  std::uint64_t uploads_after_mark{0};
};

// An intermediate tensor, float32, laid out the way the engine's own block reports it: [T, width] for the
// token-major ones, [heads, T, key tokens] for the attention probabilities.
struct BlockStage {
  std::string name;
  std::vector<float> values;
};

struct BlockResult {
  std::vector<float> x;             // the block's output, [T, dim]
  std::vector<BlockStage> stages;   // in execution order; empty unless they were asked for
  double seconds{0.0};              // wall time of the run, uploads and downloads included
};

// Where the layers of a block's reloads were decoded: on the device (ABI 1.6's DEQUANT_INT8, from the int8 rows and scales the source's
// linear_quantized supplies) or on the host (linear_encoded, then the bytes go up as they are). The bytes on the device are the same either way.
struct WeightDecodeCounts {
  std::uint64_t device_layers{0};
  std::uint64_t host_layers{0};
  // NVFP4 layers kept as codes for the 4-bit product (BlockOptions::nvfp4_compute): nothing was decoded for them on the host or on the device. Each is counted
  // in device_layers as well (it had no host decode), so this is the part of that count that needed no DEQUANT_NVFP4 either.
  std::uint64_t fp4_layers{0};
};

class Ltx25Block {
 public:
  // Uploads the block's weights (one layer at a time from `weights`) and builds its constant matrices.
  // `activation` is F32 or BF16.
  static Result<Ltx25Block> create(host::Context& context, const BlockDims& dims, DType activation, BlockWeightSource& weights,
                                   BlockOptions options = {});

  Ltx25Block(Ltx25Block&&) noexcept;
  Ltx25Block& operator=(Ltx25Block&&) noexcept;
  Ltx25Block(const Ltx25Block&) = delete;
  Ltx25Block& operator=(const Ltx25Block&) = delete;
  ~Ltx25Block();

  const BlockDims& dims() const noexcept;
  DType activation() const noexcept;

  // Replaces the weights of this block with another block's, in place: the device buffers are the ones create made, so a forward streams its
  // blocks through one set of buffers and one set of scratch. Same checks as create (shapes, storage, whether a layer has a bias, the ConvRot
  // group of each layer: a layer that changes any of them is refused); on a failure part of the new weights may already be in place, and the
  // block must be reloaded before it runs again. The context is synchronized first, because the new bytes must not overtake queued work that
  // reads the old ones. An int8 layer goes up as the checkpoint stores it and is decoded on the device (BlockOptions::weight_decode), the
  // same bytes the host decode of create uploads; a layer the source or the backend cannot decode there is decoded on the host.
  Status reload(BlockWeightSource& weights);

  // Where the layers of the reloads so far were decoded (WeightDecodeCounts). ZETHUS_WEIGHT_DECODE=host asks for the host and =device makes a
  // layer that cannot be decoded there an error (diagnostics: the bytes on the device are the same either way).
  WeightDecodeCounts weight_decode_counts() const noexcept;

  // Runs the block on one sequence. With capture_stages the intermediate tensors come back too (each costs
  // a synchronize and a download, so this is for tests and bring-up).
  Result<BlockResult> run(const BlockInputs& inputs, bool capture_stages = false);

 private:
  friend struct detail::BlockAccess;
  struct Impl;
  explicit Ltx25Block(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::ltx25
