// The core's own MiniMax H3 text encoder (h3_text.hpp: the Qwen3-VL language model cut after layer 50, NVFP4 layers with AWQ factors, no final norm) on the GPU
// with the REAL checkpoint (qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors), run on a real prompt's token ids and judged against what the engine's own encoder made
// for the same prompt: a golden file (native/tools/h3_text_golden.py writes Temp/golden/h3_text_<name>.safetensors from the worker's text cache entry; they are never
// committed): `ids` (int32) and the engine's `hidden_states` (bfloat16, [tokens, 5120]).
//
// Inputs (a case without them is skipped before the device is touched):
//   the checkpoint and its config.json    encoders/Qwen3-VL-32B-Instruct/ under ZETHUS_CKPTS_DIR
//   the golden                            ZETHUS_TEST_H3_TEXT_GOLDEN (a path), else Temp/golden/h3_text_beach.safetensors
//   ZETHUS_TEST_H3_TEXT_BOUND             the largest relative L2 distance of the decoded-weight run's states from the engine's that passes
//   ZETHUS_TEST_H3_TEXT_FP4_BOUND         the same for the 4-bit product's states
//
// What it asserts: the run is finite and repeatable (a second run on a fresh encoder gives the same bits: nothing depends on what ran before); the decoded-weight
// states and the 4-bit states are inside their bounds of the engine's (the two are different bfloat16 implementations of one 50-layer model: their distance is
// that noise); the decoded and 4-bit runs differ; and, because the model has huge channels (the engine's peak is 1.5e4 against values of a few units) and the
// distance between two bfloat16 runs says little alone, the core's own float32 run is the reference both bfloat16 pipelines are measured from: the core's bfloat16
// run must be no farther from it than 1.5 times the engine's states are, in the whole array and in the worst row; the 4-bit run no farther than 2 times in the whole
// array, and its worst row under 0.5.
// It prints where the time goes (the layers' weights read and uploaded, the layers run, the whole run).
//
// Measured on the RTX 5070 Ti (2026-11-07, the 20-token beach prompt, 50 layers, bfloat16): the core's decoded-weight states are 2.5e-3 from the engine's (worst row 0.13),
// the 4-bit product's 7.5e-3 (worst row 0.25); from the core's float32 run the engine's states are 1.30e-2 (worst row 5.9e-2), the core's bfloat16 run 1.29e-2 (7.1e-2),
// the core's 4-bit run 1.50e-2 (worst row 0.31). A run takes 1.15 s with the file in the page cache (all of it reading and uploading the layers), 6.6 s the first time it is read from disk.
//
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest reports it skipped, never passed.
//
// The same source is built a second time as hip_h3_text_test (ZETHUS_H3_TEST_HIP) with the AMD plugin for the context: the decoded-weight runs and the stage's seam are the
// same cases; the 4-bit product is not run there, because the AMD plugin has no 4-bit tensor-core operation (GEMM_NVFP4, QUANT_NVFP4), so the decoded-weight run is the
// card's route. That binary takes the lease of native/tools/run_gpu_check_amd.py.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_text.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/h3.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using zethus::DType;
using zethus::strf;
using Clock = std::chrono::steady_clock;
using namespace zethus::h3;

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

// How much noisier than the engine's own bfloat16 run (both measured from the core's float32 run) the core's bfloat16 run may be, in the whole array and in its worst row.
// The engine's states were made by torch on the NVIDIA card, through cuBLAS, so the CUDA core shares most of its rounding decisions (1.0 whole, 1.2 worst row); a pipeline on
// another card rounds independently of it, and the worst row of twenty, a low-norm row where the huge channels' rounding shows most, is a single draw: the RX 9070 XT's core is
// 1.28 times the engine's in the whole array and 1.58 times in the worst row (row 10, 9.4e-2 against 5.9e-2) while its GEMM is shown to round to nearest even
// (hip_bf16_rounding_test: 99.97 percent of the outputs equal the exact value's nearest-even bfloat16, mean signed error 2e-7). So the worst row may be twice the engine's there.
#if defined(ZETHUS_H3_TEST_HIP)
#define ZETHUS_H3_TEST_PLUGIN "hip"
// The AMD plugin has no 4-bit tensor-core product: the decoded-weight run is its route.
constexpr bool kFp4Product = false;
constexpr double kWholeNoiseFactor = 1.5;
constexpr double kWorstRowNoiseFactor = 2.0;
#else
#define ZETHUS_H3_TEST_PLUGIN "cuda"
constexpr bool kFp4Product = true;
constexpr double kWholeNoiseFactor = 1.5;
constexpr double kWorstRowNoiseFactor = 1.5;
#endif

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, ZETHUS_H3_TEST_PLUGIN));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

std::filesystem::path need_text_encoder() {
  const std::filesystem::path root = zethus::models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const zethus::models::h3::FileSpec& f : zethus::models::h3::fl2va_files()) {
    if (f.id != "text_encoder") continue;
    if (const auto found = zethus::models::locate_checkpoint(root, f.path)) return *found;
    ZT_SKIP("'" + std::string(f.path) + "' is not under " + zethus::path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
  }
  zt::fatal(__FILE__, __LINE__, "the family has no text_encoder component");
}

std::filesystem::path need_golden() {
  const char* named = std::getenv("ZETHUS_TEST_H3_TEXT_GOLDEN");
  std::filesystem::path path;
  if (named != nullptr && *named != '\0') {
    path = named;
  } else {
    const char* dir = std::getenv("ZETHUS_GOLDEN_DIR");
    path = (dir != nullptr && *dir != '\0' ? std::filesystem::path(dir) : std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "Temp" / "golden") / "h3_text_beach.safetensors";
  }
  if (!std::filesystem::is_regular_file(path)) {
    ZT_SKIP("the golden file " + zethus::path_to_utf8(path) + " is absent (run native/tools/h3_text_golden.py)");
  }
  return path;
}

double env_double(const char* name, double fallback) {
  const char* text = std::getenv(name);
  if (text == nullptr || *text == '\0') return fallback;
  char* end = nullptr;
  const double value = std::strtod(text, &end);
  if (end == text || *end != '\0' || !(value > 0.0)) zt::fatal(__FILE__, __LINE__, std::string(name) + " must be a positive number");
  return value;
}

struct Distance {
  double rel_l2{0.0};
  double max_abs{0.0};
  double peak{0.0};
};

Distance distance(const float* got, const float* want, std::size_t count) {
  double diff = 0.0, norm = 0.0, worst = 0.0, peak = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double e = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    diff += e * e;
    norm += static_cast<double>(want[i]) * static_cast<double>(want[i]);
    worst = std::max(worst, std::fabs(e));
    peak = std::max(peak, std::fabs(static_cast<double>(want[i])));
  }
  Distance d;
  d.rel_l2 = norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
  d.max_abs = worst;
  d.peak = peak;
  return d;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

struct Golden {
  std::vector<std::int32_t> ids;
  std::vector<float> states;  // [tokens, hidden]
};

Golden read_golden(const std::filesystem::path& path, std::uint32_t hidden) {
  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  const zethus::TensorInfo* ids = file.value().index().find("ids");
  const zethus::TensorInfo* states = file.value().index().find("hidden_states");
  ZT_REQUIRE(ids != nullptr && states != nullptr);
  ZT_REQUIRE(ids->dtype == DType::I32 && states->dtype == DType::BF16 && states->rank == 2);
  ZT_REQUIRE_EQ(states->dims[1], static_cast<std::uint64_t>(hidden));
  ZT_REQUIRE_EQ(states->dims[0], ids->element_count);
  Golden g;
  g.ids.resize(static_cast<std::size_t>(ids->element_count));
  ZT_REQUIRE_OK(file.value().copy_tensor_range(*ids, 0, std::as_writable_bytes(std::span(g.ids))));
  std::vector<std::uint16_t> bits(static_cast<std::size_t>(states->element_count));
  ZT_REQUIRE_OK(file.value().copy_tensor_range(*states, 0, std::as_writable_bytes(std::span(bits))));
  g.states.resize(bits.size());
  for (std::size_t i = 0; i < bits.size(); ++i) g.states[i] = zethus::bf16_to_f32(bits[i]);
  return g;
}

struct Made {
  TextResult result;
  zethus::ltx25::WeightDecodeCounts counts;
  double create_seconds{0.0};
  double total_seconds{0.0};
};

// One run on a fresh encoder, the way the job would make it: the encoder's memory is given back before it returns.
Made encode(zethus::host::Context& ctx, const TextDims& dims, const zethus::SafetensorsFile& file, std::span<const std::int32_t> ids,
            zethus::ltx25::BlockOptions::Nvfp4Compute compute, DType activation = DType::BF16) {
  const auto began = Clock::now();
  CheckpointTextSource source(file);
  zethus::ltx25::BlockOptions options;
  options.nvfp4_compute = compute;
  zethus::Result<H3TextEncoder> encoder = H3TextEncoder::create(ctx, dims, activation, source, options);
  ZT_REQUIRE_OK(encoder);
  Made made;
  made.create_seconds = seconds_since(began);
  TextInputs in;
  in.ids = ids;
  zethus::Result<TextResult> result = encoder.value().run(in);
  ZT_REQUIRE_OK(result);
  made.result = std::move(result).value();
  made.counts = encoder.value().weight_decode_counts();
  ZT_REQUIRE_OK(encoder.value().release());
  made.total_seconds = seconds_since(began);
  return made;
}

void judge(const char* label, const Made& made, const Golden& golden, std::uint32_t hidden, double bound) {
  const std::size_t tokens = golden.ids.size();
  ZT_REQUIRE_EQ(made.result.states.size(), golden.states.size());
  std::size_t not_finite = 0;
  for (float v : made.result.states) {
    if (!std::isfinite(v)) ++not_finite;
  }
  ZT_CHECK_EQ(not_finite, std::size_t{0});
  const Distance whole = distance(made.result.states.data(), golden.states.data(), golden.states.size());
  std::printf("  %s: %.3f s whole | made %.3f s | layers: read and uploaded %.3f s, run %.3f s | the run itself %.3f s | %llu layers (%llu as codes)\n", label,
              made.total_seconds, made.create_seconds, made.result.layer_load_seconds, made.result.layer_run_seconds, made.result.seconds,
              static_cast<unsigned long long>(made.counts.device_layers), static_cast<unsigned long long>(made.counts.fp4_layers));
  std::printf("    against the engine's states: all %zu values rel L2 %.4e, max abs %.4e, engine peak %.4e (bound %.3f)\n", golden.states.size(), whole.rel_l2,
              whole.max_abs, whole.peak, bound);
  if (!(whole.rel_l2 <= bound)) {
    zt::record_failure(__FILE__, __LINE__, strf("%s: the states are %.4e from the engine's in relative L2, over the bound %.3f", label, whole.rel_l2, bound));
  }
  double worst = 0.0;
  std::size_t worst_row = 0;
  for (std::size_t t = 0; t < tokens; ++t) {
    const Distance d = distance(made.result.states.data() + t * hidden, golden.states.data() + t * hidden, hidden);
    if (d.rel_l2 > worst) {
      worst = d.rel_l2;
      worst_row = t;
    }
  }
  std::printf("    worst row: %zu (rel L2 %.4e)\n", worst_row, worst);
}

}  // namespace

ZT_TEST(cuda_h3_text, the_real_encoder_runs_a_real_prompt_repeatably_and_stays_within_the_engines_noise) {
  const std::filesystem::path checkpoint = need_text_encoder();
  const std::filesystem::path golden_path = need_golden();
  const double bound = env_double("ZETHUS_TEST_H3_TEXT_BOUND", 0.01);
  const double fp4_bound = env_double("ZETHUS_TEST_H3_TEXT_FP4_BOUND", 0.03);

  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(checkpoint);
  ZT_REQUIRE_OK(file);
  zethus::Result<TextDims> dims = read_text_dims(checkpoint.parent_path() / "config.json", file.value());
  ZT_REQUIRE_OK(dims);
  const Golden golden = read_golden(golden_path, dims->hidden);
  zethus::host::Context ctx = cuda_context();
  std::printf("H3 text encoder, bfloat16, real checkpoint %s, %zu prompt tokens, %u layers\n", zethus::path_to_utf8(checkpoint).c_str(), golden.ids.size(),
              dims->layers);

  using Compute = zethus::ltx25::BlockOptions::Nvfp4Compute;
  const Made first = encode(ctx, dims.value(), file.value(), golden.ids, Compute::Dequant);
  judge("decoded weights, first run (cold file)", first, golden, dims->hidden, bound);
  const Made second = encode(ctx, dims.value(), file.value(), golden.ids, Compute::Dequant);
  judge("decoded weights, second run (warm file)", second, golden, dims->hidden, bound);
  ZT_CHECK(same_bits(first.result.states, second.result.states));  // the same bits on a fresh encoder
  ZT_CHECK_EQ(first.counts.fp4_layers, std::uint64_t{0});
  ZT_CHECK_EQ(first.counts.device_layers, static_cast<std::uint64_t>(dims->layers) * kTextLinearCount);

  Made fp4;
  if (kFp4Product) {
    fp4 = encode(ctx, dims.value(), file.value(), golden.ids, Compute::Fp4);
    judge("4-bit product", fp4, golden, dims->hidden, fp4_bound);
    ZT_CHECK_EQ(fp4.counts.fp4_layers, static_cast<std::uint64_t>(dims->layers) * kTextLinearCount);
    ZT_CHECK(!same_bits(fp4.result.states, first.result.states));
    const Distance between = distance(fp4.result.states.data(), first.result.states.data(), first.result.states.size());
    std::printf("  4-bit product against the decoded run: rel L2 %.4e\n", between.rel_l2);
  } else {
    std::printf("  4-bit product: not run on this plugin (it has no GEMM_NVFP4 or QUANT_NVFP4); the decoded-weight run is its route\n");
  }

  // Who is nearer the truth. The engine and the core are two bfloat16 pipelines of one model, and the model has huge channels (the engine's peak is 1.5e4 while
  // most values are a few units), so their distance says little alone. The core's own float32 run is the model without the roundings (the stage operations
  // are held to the float64 definition in h3_text_test): the engine's distance from it and the core's bfloat16 run's distance from it are the two noises.
  const Made exact = encode(ctx, dims.value(), file.value(), golden.ids, Compute::Dequant, DType::F32);
  const std::size_t count = golden.states.size();
  const Distance engine_to_exact = distance(golden.states.data(), exact.result.states.data(), count);
  const Distance core_to_exact = distance(first.result.states.data(), exact.result.states.data(), count);
  const Distance fp4_to_exact = kFp4Product ? distance(fp4.result.states.data(), exact.result.states.data(), count) : Distance{};
  std::printf("  the core's float32 run (%.3f s whole):\n    the engine's states are %.4e from it, the core's bfloat16 run %.4e", exact.total_seconds, engine_to_exact.rel_l2,
              core_to_exact.rel_l2);
  if (kFp4Product) std::printf(", the core's 4-bit run %.4e", fp4_to_exact.rel_l2);
  std::printf("\n");
  double worst_engine = 0.0, worst_core = 0.0;
  const std::uint32_t hidden = dims->hidden;
  for (std::size_t t = 0; t < golden.ids.size(); ++t) {
    worst_engine = std::max(worst_engine, distance(golden.states.data() + t * hidden, exact.result.states.data() + t * hidden, hidden).rel_l2);
    worst_core = std::max(worst_core, distance(first.result.states.data() + t * hidden, exact.result.states.data() + t * hidden, hidden).rel_l2);
  }
  double worst_fp4 = 0.0;
  if (kFp4Product) {
    for (std::size_t t = 0; t < golden.ids.size(); ++t) {
      worst_fp4 = std::max(worst_fp4, distance(fp4.result.states.data() + t * hidden, exact.result.states.data() + t * hidden, hidden).rel_l2);
    }
  }
  std::printf("    worst row: the engine's %.4e, the core's bfloat16 %.4e", worst_engine, worst_core);
  if (kFp4Product) std::printf(", the core's 4-bit %.4e", worst_fp4);
  std::printf("\n");
  // the core is no noisier than the engine, and the 4-bit product costs little accuracy
  ZT_CHECK(core_to_exact.rel_l2 <= kWholeNoiseFactor * engine_to_exact.rel_l2);
  ZT_CHECK(worst_core <= kWorstRowNoiseFactor * worst_engine);
  if (kFp4Product) ZT_CHECK(fp4_to_exact.rel_l2 <= 2.0 * engine_to_exact.rel_l2);
  // the worst row of the 4-bit run is noisier than the whole (one low-norm row takes the rounding of four-bit activations hardest: 0.31 against the engine's 0.06 on
  // the beach prompt) and the product is opt-in for that reason; a row whose direction was lost would be near 1, so 0.5 still catches a wrong run
  if (kFp4Product) ZT_CHECK(worst_fp4 <= 0.5);
}

// The route's seam: what a job on the core runs is encode_text_from_ids. It must give the states a direct run on a fresh encoder gives (the same bits: the same
// layers in the same order on the same card), say where its weights were decoded, and give the card back so the transformer that follows finds it as it was; a stop is
// a cancellation and not a failure.
ZT_TEST(cuda_h3_text, the_stage_for_a_job_gives_the_states_of_a_direct_run_and_a_stop_is_a_cancellation) {
  const std::filesystem::path checkpoint = need_text_encoder();
  const std::filesystem::path golden_path = need_golden();
  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(checkpoint);
  ZT_REQUIRE_OK(file);
  zethus::Result<TextDims> dims = read_text_dims(checkpoint.parent_path() / "config.json", file.value());
  ZT_REQUIRE_OK(dims);
  const Golden golden = read_golden(golden_path, dims->hidden);
  zethus::host::Context ctx = cuda_context();

  using Compute = zethus::ltx25::BlockOptions::Nvfp4Compute;
  const Made direct = encode(ctx, dims.value(), file.value(), golden.ids, Compute::Dequant);
  const zethus::Result<EncodedPrompt> staged = encode_text_from_ids(ctx, checkpoint, golden.ids);
  ZT_REQUIRE_OK(staged);
  std::printf("  the stage for a job: %.3f s whole (the run itself %.3f s), %llu layers on the card (%llu as codes)\n", staged->seconds, staged->run.seconds,
              static_cast<unsigned long long>(staged->decoded.device_layers), static_cast<unsigned long long>(staged->decoded.fp4_layers));
  ZT_CHECK(same_bits(staged->run.states, direct.result.states));
  ZT_CHECK_EQ(staged->decoded.fp4_layers, std::uint64_t{0});
  ZT_CHECK_EQ(staged->decoded.device_layers, static_cast<std::uint64_t>(dims->layers) * kTextLinearCount);

  // asked to stop before its first layer, it stops by name and the card is as free as before: a run straight after gives the same bits
  int asked = 0;
  const zethus::Result<EncodedPrompt> stopped = encode_text_from_ids(ctx, checkpoint, golden.ids, [&asked] { ++asked; return true; });
  ZT_CHECK(!stopped.ok());
  if (!stopped.ok()) ZT_CHECK(stopped.error().code == zethus::Errc::Cancelled);
  ZT_CHECK(asked >= 1);
  const zethus::Result<EncodedPrompt> after = encode_text_from_ids(ctx, checkpoint, golden.ids);
  ZT_REQUIRE_OK(after);
  ZT_CHECK(same_bits(after->run.states, direct.result.states));
}
