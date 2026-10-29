// The WHOLE MiniMax H3 model call of the REAL FL2VA checkpoint on the GPU: the HIP plugin (its GEMMs, its operation kernels and its fused
// attention) running every stage of the call - patch projections, time embedder, condition projection, token refiner, fifty streamed
// blocks, final layer - judged tensor by tensor against the golden the engine's own MiniMaxH3Model.forward produced
// (native/tools/h3_transformer_golden.py writes it under Temp/golden/; it is never committed).
//
// This is the device half of the transformer's validation. The host half (h3_transformer_golden_test) pins the call's graph on the host
// reference; what can still be wrong here is the device: a kernel, a GEMM layout, a buffer offset, the reload of one block's buffers
// for the next, an operation the plugin answers Unsupported. The comparison is the same code (h3_transformer_golden.hpp) with the same
// stated rules:
//
//   float32  every stage that does not depend on the chain within 2e-5 relative L2 error and 1e-4 of the stage's peak; every chain stage
//            within the same limits widened by 3 times the noise sensitivity the engine measured for that tensor;
//   bfloat16 every tensor within three times the engine's own bfloat16 error for it (floor 2e-3), with the attention either the dense
//            definition or the plugin's fused FLASH_ATTN (ABI 1.4), which is what the real run uses.
//
// The last case is not a comparison: it runs a realistic job (the packed length of the 832x480, 22-frame job, the real checkpoint, bfloat16,
// fused attention, the dense attention pattern - Veda's sparsity is not in it) for a few steps and reports what one step costs, split
// into the decode and upload of the blocks and the device's compute, because that is the number the native path is judged by.
//
// This binary creates a HIP context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest reports
// it skipped, never passed. Run it through native/tools/run_gpu_gemm_check.ps1 -Test h3_transformer_hip_test, which takes the lease,
// exports the variable, samples the process' GPU memory and releases the lease afterwards. A case without the checkpoint or the golden
// file is skipped the same way.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "h3_transformer_golden.hpp"

namespace {

zethus::host::Context hip_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

void run_case(zethus::DType activation, h3t_golden::Mode mode, zethus::h3::Attention attention) {
  // The checkpoint and the golden are checked first, so a machine without them skips before it touches the device.
  (void)h3_golden::need_checkpoint();
  { const h3t_golden::File present; }
  zethus::host::Context ctx = hip_context();
  h3t_golden::verify(ctx, activation, mode, attention);
}

// A deterministic stream of values in (-1, 1): the timing case needs inputs, not meaningful ones.
class Stream {
 public:
  float next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::uint32_t bits = static_cast<std::uint32_t>(state_ >> 40);  // 24 bits
    return static_cast<float>(bits) / 8388608.0F - 1.0F;
  }
  std::vector<float> fill(std::size_t count, float scale) {
    std::vector<float> out(count);
    for (float& v : out) v = scale * next();
    return out;
  }

 private:
  std::uint64_t state_ = 0x9E3779B97F4A7C15ULL;
};

}  // namespace

ZT_TEST(h3_transformer_hip, the_whole_call_in_float32_with_dense_attention) {
  run_case(zethus::DType::F32, h3t_golden::Mode::F32, zethus::h3::Attention::Dense);
}

ZT_TEST(h3_transformer_hip, the_whole_call_in_bfloat16_with_dense_attention) {
  run_case(zethus::DType::BF16, h3t_golden::Mode::Bf16, zethus::h3::Attention::Dense);
}

ZT_TEST(h3_transformer_hip, the_whole_call_in_bfloat16_with_the_fused_attention) {
  run_case(zethus::DType::BF16, h3t_golden::Mode::Bf16, zethus::h3::Attention::Flash);
}

// A realistic job: the latent grid of an 832x480, 22-frame video (7 latent frames of 15 x 26 rows), two keyframes, 256 text tokens, 42
// audio latents - 3850 rows - on the real checkpoint in bfloat16 with the fused attention. The values are synthetic; the cost is not.
ZT_TEST(h3_transformer_hip, step_timing_flash_at_the_832x480_22_frame_size) {
  (void)h3_golden::need_checkpoint();
  const std::filesystem::path checkpoint_path = h3_golden::need_checkpoint();
  zethus::host::Context ctx = hip_context();
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);

  constexpr std::uint32_t kText = 256, kFrames = 7, kHeight = 30, kWidth = 52, kAudio = 42, kKeyframes = 2;
  zethus::h3::LayoutSpec spec;
  spec.text_tags.assign(kText, zethus::h3::kModalityText);
  spec.latent_frames = kFrames;
  spec.latent_height = kHeight;
  spec.latent_width = kWidth;
  spec.audio_latents = kAudio;
  spec.keyframes = {zethus::h3::Keyframe{zethus::h3::Anchor::First, 1, 0, std::nullopt}, zethus::h3::Keyframe{zethus::h3::Anchor::Last, 1, 0, std::nullopt}};
  spec.video_time_scale = 1.0;

  const std::uint32_t rows_per_frame = (kHeight / zethus::h3::kPatchHeight) * (kWidth / zethus::h3::kPatchWidth);
  Stream stream;
  const std::vector<float> text = stream.fill(static_cast<std::size_t>(kText) * 5120, 1.0F);
  const std::vector<float> condition = stream.fill(static_cast<std::size_t>(kKeyframes) * rows_per_frame * zethus::h3::kVideoTokenWidth, 1.0F);
  const std::vector<float> video = stream.fill(static_cast<std::size_t>(zethus::h3::kVideoLatentChannels) * kFrames * kHeight * kWidth, 1.0F);
  const std::vector<float> audio = stream.fill(static_cast<std::size_t>(zethus::h3::kAudioLatentChannels) * 2 * kAudio, 1.0F);

  zethus::h3::CheckpointTransformerWeights weights(checkpoint.value());
  const zethus::h3::TransformerDims dims;
  zethus::h3::TransformerOptions options;
  options.attention = zethus::h3::Attention::Flash;
  auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::h3::H3Transformer> transformer = zethus::h3::H3Transformer::create(ctx, dims, zethus::DType::BF16, weights, options);
  ZT_REQUIRE_OK(transformer);
  const double create_seconds = h3t_golden::seconds_since(t0);

  zethus::h3::JobInputs job;
  job.layout = spec;
  job.text_states = text;
  job.condition_rows = condition;
  t0 = std::chrono::steady_clock::now();
  ZT_REQUIRE_OK(transformer.value().begin_job(job));
  const double job_seconds = h3t_golden::seconds_since(t0);
  const std::uint32_t tokens = transformer.value().layout().tokens;

  zethus::h3::StepInputs step;
  step.video = video;
  step.audio = audio;
  step.sigma_video = 0.8F;
  step.sigma_audio = 0.7F;

  constexpr int kSteps = 3;
  std::printf("h3 transformer, %u rows, bf16, FLASH attention, real checkpoint (create %.2f s, job %.2f s):\n", tokens, create_seconds, job_seconds);
  double steady_total = 0.0;
  double best = 1e30;
  for (int i = 0; i < kSteps; ++i) {
    zethus::Result<zethus::h3::StepOutputs> out = transformer.value().forward(step);
    ZT_REQUIRE_OK(out);
    const zethus::h3::StepTimings& t = out.value().timings;
    std::printf("  step %d: %.2f s  (embed %.2f, decode+upload %.2f, device wait %.2f, head %.2f)\n", i, t.total_s, t.embed_s, t.decode_s, t.compute_s, t.head_s);
    if (i > 0) {
      steady_total += t.total_s;
      best = std::min(best, t.total_s);
    }
    bool finite = out.value().video.size() == video.size() && out.value().audio.size() == audio.size();
    for (std::size_t k = 0; k < out.value().video.size(); k += 211) finite = finite && std::isfinite(out.value().video[k]);
    for (std::size_t k = 0; k < out.value().audio.size(); k += 13) finite = finite && std::isfinite(out.value().audio[k]);
    ZT_CHECK(finite);
  }
  std::printf("  => steady %.2f s per step (best %.2f s); the Phase 3 gate: dense-flash ceiling 10.54 s, converged target 7.47 s\n",
              steady_total / (kSteps - 1), best);
}
