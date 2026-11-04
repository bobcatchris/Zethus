// The LTX 2.5 Gemma 4 text encoder on the GPU with the REAL checkpoint (the 12.9 GB int8 ConvRot file), run on a real prompt's token ids the way the
// core's text stage runs it (ipc_engine.cpp: encode_core_text), and judged against what the engine's own encoder staged for the same prompt: the
// worker's text cache entry (a text_hidden_states.safetensors of the real prompt's rows, which the gateway keeps under Temp/ipc_text_cache).
//
// Inputs (a case without them is skipped before the device is touched):
//   the checkpoint      encoders/gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors under ZETHUS_CKPTS_DIR
//   ZETHUS_TEST_GEMMA_IDS     the prompt's token ids, comma separated ("2,236776,..."): <bos> and the prompt's tokens, as gemma_tokens.py makes them
//   ZETHUS_TEST_GEMMA_STATES  the engine's staged states of the same prompt (optional: without it the case only runs, times and checks itself)
//   ZETHUS_TEST_GEMMA_BOUND   the largest relative L2 distance of the core's hidden states from the engine's that passes (default 0.10; the
//                             two are different bfloat16 implementations of one model, and their distance is that noise, see below)
//
// What it asserts, in order of strength:
//   * the run is repeatable: two runs on one encoder's weights give the same bits (nothing depends on what ran before);
//   * every hidden state is finite, there are 49 of them for every prompt row, and the states the staged form takes are the run's own;
//   * against the engine's states: the distance of the whole array, and of each of the 49 states, in relative L2, is inside the bound. The bound is
//     the noise of two bfloat16 pipelines of one 48-layer model, which the tiny-model test (ltx25_gemma_test) measured at about 2e-2 against the
//     float32 model for the core and for the engine alike. Measured with the real checkpoint on the RTX 5070 Ti (2026-11-04, the baseline's three
//     prompts of 21 to 30 tokens: golden retriever, paper boat, red bicycle): all values 5.0e-3 to 7.9e-3, the final state 3.3e-3 to 4.2e-3, the worst
//     single state 6.2e-2 (states 8 to 11 are the worst: their values are small, peak 15, so the same rounding is a larger share). The default
//     bound 0.10 is 1.6 times the worst state seen; a state beyond it is a defect (a wrong layer, a wrong rope), not noise.
//
// It prints where the time goes (the layers' weights read and uploaded, the layers run, the whole stage), which is the cost the core's text stage adds
// to a job with a new prompt in place of the worker's encode. Measured on the same card: 1.1 s with the checkpoint in the page cache (0.84 s of it
// reading and uploading the layers, 0.06 s running them), 4.4 s the first time the file is read from the disk; the card holds +1.26 GB while it runs.
//
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest reports it
// skipped, never passed.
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
#include "zethus/core/ltx25_gemma.hpp"
#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using zethus::DType;
using zethus::strf;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

std::filesystem::path need_component(const char* id) {
  const std::filesystem::path root = zethus::models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const zethus::models::ltx25::FileSpec& f : zethus::models::ltx25::distilled_files()) {
    if (f.id != id) continue;
    if (const auto found = zethus::models::locate_checkpoint(root, f.path)) return *found;
    ZT_SKIP("'" + std::string(f.path) + "' is not under " + zethus::path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
  }
  zt::fatal(__FILE__, __LINE__, std::string("the family has no component '") + id + "'");
}

std::vector<std::int32_t> ids_from_environment() {
  const char* text = std::getenv("ZETHUS_TEST_GEMMA_IDS");
  if (text == nullptr || *text == '\0') ZT_SKIP("ZETHUS_TEST_GEMMA_IDS is not set (the prompt's token ids, comma separated)");
  std::vector<std::int32_t> ids;
  const char* p = text;
  while (*p != '\0') {
    char* end = nullptr;
    const long value = std::strtol(p, &end, 10);
    if (end == p) zt::fatal(__FILE__, __LINE__, std::string("ZETHUS_TEST_GEMMA_IDS is not a list of integers near '") + p + "'");
    ids.push_back(static_cast<std::int32_t>(value));
    p = end;
    while (*p == ',' || *p == ' ') ++p;
  }
  if (ids.empty() || ids.size() > zethus::ltx25::kGemmaMaxTokens) zt::fatal(__FILE__, __LINE__, "ZETHUS_TEST_GEMMA_IDS holds no ids or more than a window");
  return ids;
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

// One run of the core's text stage, as encode_core_text does it, on a fresh encoder; the encoder's memory is given back before this returns.
zethus::ltx25::GemmaResult encode(zethus::host::Context& ctx, const std::filesystem::path& checkpoint, const std::vector<std::int32_t>& ids, double* made_seconds) {
  const auto begun = Clock::now();
  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(checkpoint);
  ZT_REQUIRE_OK(file);
  zethus::Result<zethus::ltx25::GemmaDims> dims = zethus::ltx25::read_gemma_dims(file.value());
  ZT_REQUIRE_OK(dims);
  zethus::ltx25::CheckpointGemmaSource source(file.value());
  zethus::Result<zethus::ltx25::Ltx25Gemma> encoder = zethus::ltx25::Ltx25Gemma::create(ctx, dims.value(), DType::BF16, source);
  ZT_REQUIRE_OK(encoder);
  if (made_seconds != nullptr) *made_seconds = seconds_since(begun);
  zethus::ltx25::GemmaInputs in;
  in.ids = ids;
  in.window = zethus::ltx25::kGemmaMaxTokens;
  zethus::Result<zethus::ltx25::GemmaResult> out = encoder.value().run(in);
  ZT_REQUIRE_OK(out);
  zethus::Status given_back = encoder.value().release();
  ZT_REQUIRE_OK(given_back);
  return std::move(out).value();
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

}  // namespace

ZT_TEST(cuda_ltx25_gemma_real, the_real_encoder_runs_a_real_prompt_repeatably_and_stays_within_the_engines_noise) {
  const std::filesystem::path checkpoint = need_component("text_encoder");
  const std::vector<std::int32_t> ids = ids_from_environment();
  const char* states_path = std::getenv("ZETHUS_TEST_GEMMA_STATES");
  const double bound = env_double("ZETHUS_TEST_GEMMA_BOUND", 0.10);
  zethus::host::Context ctx = cuda_context();

  std::printf("LTX 2.5 Gemma 4 encoder, bfloat16, real checkpoint %s, %zu prompt tokens\n", zethus::path_to_utf8(checkpoint).c_str(), ids.size());
  double made = 0.0;
  const auto first_began = Clock::now();
  const zethus::ltx25::GemmaResult first = encode(ctx, checkpoint, ids, &made);
  const double first_total = seconds_since(first_began);
  std::printf("  first run (cold file, fresh encoder): %.3f s whole | made %.3f s | layers: read and uploaded %.3f s, run %.3f s | the run itself %.3f s\n", first_total,
              made, first.layer_load_seconds, first.layer_run_seconds, first.seconds);
  const auto second_began = Clock::now();
  const zethus::ltx25::GemmaResult second = encode(ctx, checkpoint, ids, &made);
  const double second_total = seconds_since(second_began);
  std::printf("  second run (warm file, fresh encoder): %.3f s whole | made %.3f s | layers: read and uploaded %.3f s, run %.3f s | the run itself %.3f s\n",
              second_total, made, second.layer_load_seconds, second.layer_run_seconds, second.seconds);

  const std::size_t expected = static_cast<std::size_t>(ids.size()) * zethus::ltx25::kTextSourceDim * zethus::ltx25::kTextLayers;
  ZT_CHECK_EQ(first.tokens, static_cast<std::uint32_t>(ids.size()));
  ZT_REQUIRE_EQ(first.states.size(), expected);
  std::size_t not_finite = 0;
  for (const float v : first.states) {
    if (!std::isfinite(v)) ++not_finite;
  }
  ZT_CHECK_EQ(not_finite, std::size_t{0});
  ZT_CHECK(same_bits(first.states, second.states));  // the same bits on a second encoder: nothing depends on what ran before

  // the canonical form the transformer's text head reads
  zethus::Result<zethus::ltx25::StagedText> mine = zethus::ltx25::staged_text_from_states(first.states, first.tokens);
  ZT_REQUIRE_OK(mine);
  std::printf("  staged form: %u fixed rows, %u real, abs_max %.3f\n", mine.value().tokens, mine.value().real_tokens, static_cast<double>(mine.value().abs_max));

  if (states_path == nullptr || *states_path == '\0') {
    std::printf("  (ZETHUS_TEST_GEMMA_STATES is not set: no comparison with the engine's states)\n");
    return;
  }
  zethus::Result<zethus::ltx25::StagedText> reference = zethus::ltx25::read_staged_text(states_path);
  ZT_REQUIRE_OK(reference);
  ZT_CHECK_EQ(reference.value().real_tokens, mine.value().real_tokens);
  ZT_REQUIRE_EQ(reference.value().hidden.size(), mine.value().hidden.size());
  ZT_CHECK(reference.value().mask == mine.value().mask);

  const std::uint32_t hidden = zethus::ltx25::kTextSourceDim, layers = zethus::ltx25::kTextLayers, fixed = mine.value().tokens;
  const std::size_t first_row = static_cast<std::size_t>(fixed - mine.value().real_tokens);
  const float* got = mine.value().hidden.data() + first_row * hidden * layers;
  const float* want = reference.value().hidden.data() + first_row * hidden * layers;
  const std::size_t real_values = static_cast<std::size_t>(mine.value().real_tokens) * hidden * layers;

  // the padding rows are zero in both
  const std::size_t pad_values = first_row * hidden * layers;
  std::size_t pad_nonzero = 0;
  for (std::size_t i = 0; i < pad_values; ++i) {
    if (mine.value().hidden[i] != 0.0F || reference.value().hidden[i] != 0.0F) ++pad_nonzero;
  }
  ZT_CHECK_EQ(pad_nonzero, std::size_t{0});

  const Distance whole = distance(got, want, real_values);
  std::printf("  against the engine's states: all %zu values rel L2 %.4e, max abs %.4e, engine peak %.4e (bound %.3f)\n", real_values, whole.rel_l2, whole.max_abs,
              whole.peak, bound);
  if (!(whole.rel_l2 <= bound)) zt::record_failure(__FILE__, __LINE__, strf("the hidden states are %.4e from the engine's in relative L2, over the bound %.3f", whole.rel_l2, bound));

  // per state (the layer index is the fastest axis): the 49 hidden states of the prompt's rows
  double worst = 0.0;
  std::uint32_t worst_state = 0;
  std::vector<float> a(static_cast<std::size_t>(mine.value().real_tokens) * hidden), b(a.size());
  for (std::uint32_t s = 0; s < layers; ++s) {
    for (std::size_t i = 0; i < a.size(); ++i) {
      a[i] = got[i * layers + s];
      b[i] = want[i * layers + s];
    }
    const Distance d = distance(a.data(), b.data(), a.size());
    if (d.rel_l2 > worst) {
      worst = d.rel_l2;
      worst_state = s;
    }
    if (s % 8 == 0 || s + 1 == layers) {
      std::printf("    state %2u: rel L2 %.4e, max abs %.4e, peak %.4e\n", s, d.rel_l2, d.max_abs, d.peak);
    }
    if (!(d.rel_l2 <= bound)) zt::record_failure(__FILE__, __LINE__, strf("state %u is %.4e from the engine's in relative L2, over the bound %.3f", s, d.rel_l2, bound));
  }
  std::printf("  worst state: %u (rel L2 %.4e)\n", worst_state, worst);
}
