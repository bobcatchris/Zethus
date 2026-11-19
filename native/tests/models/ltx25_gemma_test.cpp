// The LTX 2.5 text encoder's Gemma 4 model (ltx25_gemma.hpp) on the host reference backend (the mock plugin), against the tensors of the engine's own
// Gemma4UnifiedTextModel for a small model of the same shape: native/tools/gemma_text_golden.py builds the files and commits them (the weights under
// the checkpoint's own tensor names, int8 ConvRot layers included, and the engine's float32 and bfloat16 outputs for one prompt, stage by stage:
// native/tests/data/gemma4_tiny_*). The tiny model has what the real one has and the other tests of the core have not met: sliding and full layers
// (the full one has a wider head, ONE key/value head and no value projection), grouped-query attention, the "proportional" partial RoPE, a sliding
// window narrower than the prompt, a layer scalar, a weightless value norm and the embedding scale. No checkpoint, no GPU.
//
// The rules are the block goldens' (ltx25_golden.hpp), written down before any native number was looked at:
//
//   float32 run against the engine's float32 tensors, every stage:        relative L2 <= 2e-5 and largest absolute error <= 1e-4 * the stage's peak
//   bfloat16 run against the same float32 tensors, every stage:           relative L2 <= max(3 * the engine's own bfloat16-vs-float32 error of that
//                                                                         stage, 2e-3)
//
// What else is pinned: the prompt's window (a prompt run alone at the positions it has in the padded window is the padded prompt's real rows: the
// same prompt in a window of its own length gives the same states), causality (the first rows of a prompt are the rows of the shorter prompt),
// that a run is repeatable and does not depend on what the encoder ran before, that the int8 layers decoded on the device or on the host give the same
// bits, and every refusal of the configuration reader and of the run.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_gemma.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

namespace {

constexpr double kStrictRelL2 = 2e-5;
constexpr double kStrictMaxAbsOfPeak = 1e-4;
constexpr double kBf16Multiple = 3.0;
constexpr double kBf16Floor = 2e-3;

constexpr std::array<const char*, 7> kStages = {"q_proj", "k_proj", "attn", "attn_n", "mlp", "mlp_n", "out"};

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

std::filesystem::path data_file(const char* name) { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / name; }

// The committed files: the weights, the engine's tensors and the summary that records the engine's own bfloat16-vs-float32 error of every stage.
class Tiny {
 public:
  Tiny() {
    Result<SafetensorsFile> weights = SafetensorsFile::open(data_file("gemma4_tiny_weights.safetensors"));
    ZT_REQUIRE_OK(weights);
    weights_.emplace(std::move(weights).value());
    Result<SafetensorsFile> golden = SafetensorsFile::open(data_file("gemma4_tiny_golden.safetensors"));
    ZT_REQUIRE_OK(golden);
    golden_.emplace(std::move(golden).value());
    std::ifstream in(data_file("gemma4_tiny_golden.json"), std::ios::binary);
    ZT_REQUIRE(in.good());
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    Result<json::Value> parsed = json::parse(text);
    ZT_REQUIRE_OK(parsed);
    summary_ = std::move(parsed).value();
    const json::Value* schema = summary_.find("schema");
    ZT_REQUIRE(schema != nullptr && schema->is_string());
    ZT_REQUIRE_EQ(schema->as_string(), std::string("zethus.native.gemma_text_golden/1"));
  }

  const SafetensorsFile& weights() const { return *weights_; }

  std::vector<float> f32(const std::string& name) const {
    const TensorInfo& info = need(name);
    if (info.dtype != DType::F32) zt::fatal(__FILE__, __LINE__, "golden tensor '" + name + "' is not float32");
    std::vector<float> out(static_cast<std::size_t>(info.element_count));
    std::memcpy(out.data(), bytes(info).data(), out.size() * sizeof(float));
    return out;
  }

  std::vector<std::int32_t> i32(const std::string& name) const {
    const TensorInfo& info = need(name);
    if (info.dtype != DType::I32) zt::fatal(__FILE__, __LINE__, "golden tensor '" + name + "' is not int32");
    std::vector<std::int32_t> out(static_cast<std::size_t>(info.element_count));
    std::memcpy(out.data(), bytes(info).data(), out.size() * sizeof(std::int32_t));
    return out;
  }

  // The window the engine padded the prompt to.
  std::uint32_t window() const {
    const json::Value* window = summary_.find("window");
    ZT_REQUIRE(window != nullptr && window->is_number());
    return static_cast<std::uint32_t>(window->as_number().u64);
  }

  // The engine's own bfloat16-vs-float32 relative error of a stage ("L3.attn", "state4", "states").
  double noise_floor(const std::string& stage) const {
    const json::Value* floors = summary_.find("noise_floor_bf16_vs_f32");
    ZT_REQUIRE(floors != nullptr && floors->is_object());
    const json::Value* entry = floors->find(stage);
    if (entry == nullptr) zt::fatal(__FILE__, __LINE__, "the summary has no noise floor for '" + stage + "'");
    const json::Value* rel = entry->find("rel_l2");
    ZT_REQUIRE(rel != nullptr && rel->is_number());
    return rel->as_number().f64;
  }

 private:
  const TensorInfo& need(const std::string& name) const {
    const TensorInfo* info = golden_->index().find(name);
    if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the golden file has no tensor '" + name + "'");
    return *info;
  }
  std::span<const std::byte> bytes(const TensorInfo& info) const {
    Result<std::span<const std::byte>> data = golden_->tensor_bytes(info);
    ZT_REQUIRE_OK(data);
    return data.value();
  }

  std::optional<SafetensorsFile> weights_;
  std::optional<SafetensorsFile> golden_;
  json::Value summary_;
};

const Tiny& tiny() {
  static const Tiny files;
  return files;
}

struct Distance {
  double rel_l2{0.0};
  double max_abs{0.0};
  double peak{0.0};
};

Distance distance(std::span<const float> got, std::span<const float> want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double diff = 0.0, norm = 0.0, worst = 0.0, peak = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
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

// ZETHUS_GEMMA_TEST_VERBOSE=1 prints how far each comparison is from its reference (how much room the bounds leave).
void report_distance(const std::string& what, const Distance& d) {
  if (std::getenv("ZETHUS_GEMMA_TEST_VERBOSE") == nullptr) return;
  std::fprintf(stderr, "    [measured] %-58s rel_l2 %.3e  max_abs %.3e  peak %.3e\n", what.c_str(), d.rel_l2, d.max_abs, d.peak);
}

void check_strict(const std::string& what, std::span<const float> got, std::span<const float> want) {
  if (got.size() != want.size()) {
    zt::record_failure(__FILE__, __LINE__, strf("%s has %zu values, expected %zu", what.c_str(), got.size(), want.size()));
    return;
  }
  const Distance d = distance(got, want);
  report_distance(what, d);
  if (!(d.rel_l2 <= kStrictRelL2)) zt::record_failure(__FILE__, __LINE__, strf("%s: relative L2 error %.3e exceeds %.3e", what.c_str(), d.rel_l2, kStrictRelL2));
  if (!(d.max_abs <= kStrictMaxAbsOfPeak * d.peak)) {
    zt::record_failure(__FILE__, __LINE__,
                       strf("%s: largest absolute error %.3e exceeds %.1e of the peak %.3e", what.c_str(), d.max_abs, kStrictMaxAbsOfPeak, d.peak));
  }
}

void check_within(const std::string& what, std::span<const float> got, std::span<const float> want, double bound) {
  if (got.size() != want.size()) {
    zt::record_failure(__FILE__, __LINE__, strf("%s has %zu values, expected %zu", what.c_str(), got.size(), want.size()));
    return;
  }
  const Distance d = distance(got, want);
  report_distance(what, d);
  if (!(d.rel_l2 <= bound)) zt::record_failure(__FILE__, __LINE__, strf("%s: relative L2 error %.3e exceeds %.3e", what.c_str(), d.rel_l2, bound));
}

// State `s` of every token of a [tokens, hidden, states] array, as [tokens, hidden].
std::vector<float> state_of(std::span<const float> states, std::uint32_t tokens, std::uint32_t hidden, std::uint32_t count, std::uint32_t s) {
  ZT_REQUIRE_EQ(states.size(), static_cast<std::size_t>(tokens) * hidden * count);
  std::vector<float> out(static_cast<std::size_t>(tokens) * hidden);
  for (std::size_t t = 0; t < tokens; ++t) {
    for (std::size_t c = 0; c < hidden; ++c) out[t * hidden + c] = states[(t * hidden + c) * count + s];
  }
  return out;
}

const std::vector<float>& stage_of(const GemmaResult& r, const std::string& name) {
  for (const BlockStage& s : r.stages) {
    if (s.name == name) return s.values;
  }
  zt::fatal(__FILE__, __LINE__, "the run has no stage '" + name + "'");
}

GemmaDims tiny_dims() {
  Result<GemmaDims> dims = read_gemma_dims(tiny().weights());
  ZT_REQUIRE_OK(dims);
  return std::move(dims).value();
}

// One run of the committed model for `ids` on a fresh encoder.
GemmaResult run_tiny(DType activation, std::span<const std::int32_t> ids, std::uint32_t window, bool capture, const BlockOptions& options = {}) {
  host::Context ctx = mock_context();
  CheckpointGemmaSource source(tiny().weights());
  Result<Ltx25Gemma> encoder = Ltx25Gemma::create(ctx, tiny_dims(), activation, source, options);
  ZT_REQUIRE_OK(encoder);
  GemmaInputs in;
  in.ids = ids;
  in.window = window;
  Result<GemmaResult> out = encoder.value().run(in, capture);
  ZT_REQUIRE_OK(out);
  return std::move(out).value();
}

// "The same bits": the two arrays hold the same bytes.
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

void check_same_bits(const std::string& what, const std::vector<float>& got, const std::vector<float>& want) {
  if (!same_bits(got, want)) zt::record_failure(__FILE__, __LINE__, what + ": not the same bits");
}

// Hides the int8 rows of the checkpoint: a source that has decoded values only, as a source that is not a checkpoint has.
class DecodedOnlySource final : public GemmaWeightSource {
 public:
  explicit DecodedOnlySource(GemmaWeightSource& inner) : inner_(inner) {}
  Result<EncodedLinear> linear_encoded(std::uint32_t layer, GemmaLinear slot, DType storage) override { return inner_.linear_encoded(layer, slot, storage); }
  Result<std::vector<float>> vector(std::uint32_t layer, GemmaVector slot) override { return inner_.vector(layer, slot); }
  Result<float> layer_scalar(std::uint32_t layer) override { return inner_.layer_scalar(layer); }
  Result<std::vector<float>> final_norm() override { return inner_.final_norm(); }
  Result<std::vector<float>> embedding_rows(std::span<const std::int32_t> ids) override { return inner_.embedding_rows(ids); }

 private:
  GemmaWeightSource& inner_;
};

// The text of the committed model's configuration with one piece replaced; the piece must be there.
std::string config_with(const std::string& from, const std::string& to) {
  const std::string* text = tiny().weights().index().find_metadata("gemma_config");
  ZT_REQUIRE(text != nullptr);
  std::string out = *text;
  const std::size_t at = out.find(from);
  if (at == std::string::npos) zt::fatal(__FILE__, __LINE__, "the committed configuration has no '" + from + "'");
  out.replace(at, from.size(), to);
  return out;
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------------ the configuration

ZT_TEST(ltx25_gemma, the_configuration_is_read_from_the_checkpoints_metadata) {
  const GemmaDims d = tiny_dims();
  ZT_CHECK_EQ(d.vocab, 96U);
  ZT_CHECK_EQ(d.hidden, 64U);
  ZT_CHECK_EQ(d.ffn, 128U);
  ZT_CHECK_EQ(d.layers, 6U);
  ZT_CHECK_EQ(d.heads, 4U);
  ZT_CHECK_EQ(d.head_dim, 16U);
  ZT_CHECK_EQ(d.kv_heads, 2U);
  ZT_CHECK_EQ(d.global_head_dim, 32U);
  ZT_CHECK_EQ(d.global_kv_heads, 1U);
  ZT_CHECK(d.keys_are_values);
  ZT_CHECK_EQ(d.sliding_window, 8U);
  ZT_CHECK_EQ(d.states(), 7U);
  ZT_CHECK_NEAR(d.norm_eps, 1e-6, 1e-12);
  ZT_CHECK_NEAR(d.sliding_theta, 10000.0, 0.0);
  ZT_CHECK_NEAR(d.full_theta, 1000000.0, 0.0);
  ZT_CHECK_NEAR(d.full_rotary_fraction, 0.25, 0.0);
  ZT_REQUIRE_EQ(d.full.size(), 6U);
  for (std::uint32_t i = 0; i < d.layers; ++i) {
    ZT_CHECK_EQ(d.is_full(i), i == 5);
    ZT_CHECK_EQ(d.layer_head_dim(i), i == 5 ? 32U : 16U);
    ZT_CHECK_EQ(d.layer_kv_heads(i), i == 5 ? 1U : 2U);
    ZT_CHECK_EQ(d.layer_has_values(i), i != 5);
  }
}

ZT_TEST(ltx25_gemma, the_models_own_defaults_stand_where_the_configuration_is_silent) {
  // layer kinds left out: every sixth layer is a full one; the key/value heads of the full layers left out: those of the sliding layers
  const std::string minimal =
      R"({"text_config": {"vocab_size": 10, "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 12, "num_attention_heads": 4,)"
      R"( "num_key_value_heads": 2, "head_dim": 4, "global_head_dim": 8}})";
  Result<GemmaDims> parsed = parse_gemma_config(minimal);
  ZT_REQUIRE_OK(parsed);
  const GemmaDims& d = parsed.value();
  ZT_CHECK_EQ(d.global_kv_heads, 2U);
  ZT_CHECK_EQ(d.sliding_window, 1024U);
  ZT_REQUIRE_EQ(d.full.size(), 12U);
  for (std::uint32_t i = 0; i < 12; ++i) ZT_CHECK_EQ(d.is_full(i), i == 5 || i == 11);
}

ZT_TEST(ltx25_gemma, the_configuration_refuses_what_it_does_not_implement_by_name) {
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"use_bidirectional_attention\": \"vision\"", "\"use_bidirectional_attention\": \"all\"")),
                   Errc::Unsupported, "use_bidirectional_attention");
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"hidden_activation\": \"gelu_pytorch_tanh\"", "\"hidden_activation\": \"silu\"")), Errc::Unsupported,
                   "hidden_activation");
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"attention_bias\": false", "\"attention_bias\": true")), Errc::Unsupported, "attention_bias");
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"pad_token_id\": 0", "\"pad_token_id\": 0, \"hidden_size_per_layer_input\": 256")), Errc::Unsupported,
                   "hidden_size_per_layer_input");
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"pad_token_id\": 0", "\"pad_token_id\": 0, \"num_kv_shared_layers\": 2")), Errc::Unsupported,
                   "num_kv_shared_layers");
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"pad_token_id\": 0", "\"pad_token_id\": 0, \"enable_moe_block\": true")), Errc::Unsupported,
                   "enable_moe_block");
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"pad_token_id\": 0", "\"pad_token_id\": 0, \"use_double_wide_mlp\": true")), Errc::Unsupported,
                   "use_double_wide_mlp");
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"rope_type\": \"proportional\"", "\"rope_type\": \"yarn\"")), Errc::Unsupported, "rope_type");
  // "proportional" is the full layers' form only
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("{\"rope_type\": \"default\", \"rope_theta\": 10000.0}", "{\"rope_type\": \"proportional\", \"rope_theta\": 10000.0}")),
                   Errc::Unsupported, "rope_type");
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"rope_theta\": 10000.0", "\"rope_theta\": 10000.0, \"factor\": 8.0")), Errc::Unsupported, "factor");
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"layer_types\": [\"sliding_attention\"", "\"layer_types\": [\"linear_attention\"")), Errc::Unsupported,
                   "layer type");
}

ZT_TEST(ltx25_gemma, the_configuration_refuses_what_is_malformed) {
  ZT_CHECK_ERR(parse_gemma_config("not json"), Errc::Corrupt);
  ZT_CHECK_ERR(parse_gemma_config("[1, 2]"), Errc::Corrupt);
  ZT_CHECK_ERR(parse_gemma_config("{\"text_config\": 7}"), Errc::Corrupt);
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"hidden_size\": 64, ", "")), Errc::Corrupt, "hidden_size");
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"hidden_size\": 64", "\"hidden_size\": \"64\"")), Errc::Corrupt, "hidden_size");
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"num_hidden_layers\": 6", "\"num_hidden_layers\": -6")), Errc::Corrupt, "num_hidden_layers");
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"sliding_window\": 8", "\"sliding_window\": 8.5")), Errc::Corrupt, "sliding_window");
  // five kinds for six layers
  ZT_CHECK_ERR_MSG(parse_gemma_config(config_with("\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"sliding_attention\"",
                                                  "\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"sliding_attention\"")),
                   Errc::Corrupt, "layer_types");
  // dimensions that cannot make a model
  ZT_CHECK_ERR(parse_gemma_config(config_with("\"head_dim\": 16", "\"head_dim\": 15")), Errc::InvalidArgument);
  ZT_CHECK_ERR(parse_gemma_config(config_with("\"num_key_value_heads\": 2", "\"num_key_value_heads\": 3")), Errc::InvalidArgument);
  ZT_CHECK_ERR(parse_gemma_config(config_with("\"vocab_size\": 96", "\"vocab_size\": 0")), Errc::InvalidArgument);
  ZT_CHECK_ERR(parse_gemma_config(config_with("\"rope_theta\": 1000000.0", "\"rope_theta\": 1.0")), Errc::InvalidArgument);
}

// ----------------------------------------------------------------------------------------------------------------------------- the model

ZT_TEST(ltx25_gemma, the_float32_encoder_matches_the_engines_float32_model_stage_by_stage) {
  const Tiny& files = tiny();
  const std::vector<std::int32_t> ids = files.i32("input_ids");
  const GemmaDims d = tiny_dims();
  const GemmaResult r = run_tiny(DType::F32, ids, files.window(), true);
  ZT_REQUIRE_EQ(r.tokens, static_cast<std::uint32_t>(ids.size()));

  const std::uint32_t n = r.tokens;
  for (std::uint32_t s = 0; s < d.states(); ++s) {
    check_strict(strf("state %u", s), state_of(r.states, n, d.hidden, d.states(), s), state_of(files.f32("f32.states"), n, d.hidden, d.states(), s));
  }
  for (std::uint32_t layer = 0; layer < d.layers; ++layer) {
    for (const char* stage : kStages) {
      const std::string name = strf("L%u.%s", layer, stage);
      check_strict(name, stage_of(r, name), files.f32("f32." + name));
    }
  }
}

ZT_TEST(ltx25_gemma, the_bfloat16_encoder_stays_within_the_noise_of_the_engines_own_bfloat16_model) {
  const Tiny& files = tiny();
  const std::vector<std::int32_t> ids = files.i32("input_ids");
  const GemmaDims d = tiny_dims();
  const GemmaResult r = run_tiny(DType::BF16, ids, files.window(), true);
  const std::uint32_t n = r.tokens;

  const auto bound = [&](const std::string& stage) { return std::max(kBf16Multiple * files.noise_floor(stage), kBf16Floor); };
  for (std::uint32_t s = 0; s < d.states(); ++s) {
    const std::string stage = strf("state%u", s);
    check_within(stage + " against the float32 engine", state_of(r.states, n, d.hidden, d.states(), s),
                 state_of(files.f32("f32.states"), n, d.hidden, d.states(), s), bound(stage));
  }
  for (std::uint32_t layer = 0; layer < d.layers; ++layer) {
    for (const char* stage : kStages) {
      const std::string name = strf("L%u.%s", layer, stage);
      check_within(name + " against the float32 engine", stage_of(r, name), files.f32("f32." + name), bound(name));
    }
  }
  check_within("all states against the float32 engine", r.states, files.f32("f32.states"), bound("states"));
  // and the engine's own bfloat16 run is one more sample of the same noise: the two bfloat16 runs differ by no more than twice the allowance
  check_within("all states against the bfloat16 engine", r.states, files.f32("bf16.states"), 2.0 * bound("states"));
}

ZT_TEST(ltx25_gemma, a_prompt_in_a_window_of_its_own_length_is_the_prompt_in_the_padded_window) {
  const Tiny& files = tiny();
  const std::vector<std::int32_t> ids = files.i32("input_ids");
  const GemmaResult padded = run_tiny(DType::F32, ids, files.window(), false);
  const GemmaResult alone = run_tiny(DType::F32, ids, static_cast<std::uint32_t>(ids.size()), false);
  // RoPE only sees differences of positions, so where the prompt sits in the window changes nothing but the rounding of the angles
  check_strict("the prompt in a window of its own length", alone.states, padded.states);
}

ZT_TEST(ltx25_gemma, the_rows_of_a_prompt_are_the_rows_of_its_prefix) {
  // causal attention: what a token sees is its own past, whatever follows
  const Tiny& files = tiny();
  const std::vector<std::int32_t> ids = files.i32("input_ids");
  const GemmaDims d = tiny_dims();
  const GemmaResult full = run_tiny(DType::F32, ids, files.window(), false);
  for (const std::uint32_t keep : {1U, 2U, 7U, 9U, 10U}) {
    const GemmaResult prefix = run_tiny(DType::F32, std::span<const std::int32_t>(ids).first(keep), files.window(), false);
    const std::size_t width = static_cast<std::size_t>(d.hidden) * d.states();
    const std::vector<float> head(full.states.begin(), full.states.begin() + static_cast<std::ptrdiff_t>(keep * width));
    check_strict(strf("the first %u rows of the prompt", keep), prefix.states, head);
  }
}

ZT_TEST(ltx25_gemma, a_run_is_repeatable_and_does_not_depend_on_what_the_encoder_ran_before) {
  const Tiny& files = tiny();
  const std::vector<std::int32_t> ids = files.i32("input_ids");
  const std::span<const std::int32_t> shorter = std::span<const std::int32_t>(ids).first(6);
  for (const DType activation : {DType::F32, DType::BF16}) {
    const std::string what = dtype_name(activation);
    host::Context ctx = mock_context();
    CheckpointGemmaSource source(files.weights());
    Result<Ltx25Gemma> encoder = Ltx25Gemma::create(ctx, tiny_dims(), activation, source);
    ZT_REQUIRE_OK(encoder);
    const auto run = [&](std::span<const std::int32_t> prompt, std::uint32_t window) {
      GemmaInputs in;
      in.ids = prompt;
      in.window = window;
      Result<GemmaResult> out = encoder.value().run(in, false);
      ZT_REQUIRE_OK(out);
      return std::move(out).value();
    };
    const GemmaResult first = run(ids, files.window());
    const GemmaResult other = run(shorter, files.window());   // other length: the scratch and the tables are made again
    const GemmaResult again = run(ids, files.window());
    check_same_bits(what + ": the same prompt again", again.states, first.states);
    ZT_CHECK_EQ(other.tokens, 6U);
    // after a release the resident sets and the scratch are made again, and the run is the same
    ZT_REQUIRE_OK(encoder.value().release());
    const GemmaResult released = run(ids, files.window());
    check_same_bits(what + ": after a release", released.states, first.states);
    // a fresh encoder is the same encoder
    const GemmaResult fresh = run_tiny(activation, ids, files.window(), false);
    check_same_bits(what + ": a fresh encoder", fresh.states, first.states);
  }
}

ZT_TEST(ltx25_gemma, int8_layers_decoded_on_the_device_are_the_layers_decoded_on_the_host) {
  using Decode = BlockOptions::WeightDecode;
  const Tiny& files = tiny();
  const std::vector<std::int32_t> ids = files.i32("input_ids");
  // 5 sliding layers of seven linear layers and one full layer of six (it has no value projection)
  constexpr std::uint64_t kLinears = 5 * 7 + 1 * 6;
  for (const DType activation : {DType::F32, DType::BF16}) {
    const std::string what = dtype_name(activation);
    BlockOptions on_device, on_host;
    on_device.weight_decode = Decode::Auto;
    on_host.weight_decode = Decode::Host;

    host::Context ctx = mock_context();
    CheckpointGemmaSource device_source(files.weights()), host_source(files.weights()), plain_checkpoint(files.weights());
    DecodedOnlySource decoded_only(plain_checkpoint);
    Result<Ltx25Gemma> device = Ltx25Gemma::create(ctx, tiny_dims(), activation, device_source, on_device);
    Result<Ltx25Gemma> host = Ltx25Gemma::create(ctx, tiny_dims(), activation, host_source, on_host);
    Result<Ltx25Gemma> plain = Ltx25Gemma::create(ctx, tiny_dims(), activation, decoded_only, on_device);
    ZT_REQUIRE_OK(device);
    ZT_REQUIRE_OK(host);
    ZT_REQUIRE_OK(plain);
    GemmaInputs in;
    in.ids = ids;
    in.window = files.window();
    Result<GemmaResult> a = device.value().run(in, true);
    Result<GemmaResult> b = host.value().run(in, true);
    Result<GemmaResult> c = plain.value().run(in, true);
    ZT_REQUIRE_OK(a);
    ZT_REQUIRE_OK(b);
    ZT_REQUIRE_OK(c);
    check_same_bits(what + ": the states of the host decode", b.value().states, a.value().states);
    check_same_bits(what + ": the states of a source of decoded values", c.value().states, a.value().states);
    ZT_REQUIRE_EQ(a.value().stages.size(), b.value().stages.size());
    for (std::size_t i = 0; i < a.value().stages.size(); ++i) {
      check_same_bits(what + ": stage " + a.value().stages[i].name + " of the host decode", b.value().stages[i].values, a.value().stages[i].values);
    }
    ZT_CHECK_EQ(device.value().weight_decode_counts().device_layers, kLinears);
    ZT_CHECK_EQ(device.value().weight_decode_counts().host_layers, 0U);
    ZT_CHECK_EQ(host.value().weight_decode_counts().device_layers, 0U);
    ZT_CHECK_EQ(host.value().weight_decode_counts().host_layers, kLinears);
    ZT_CHECK_EQ(plain.value().weight_decode_counts().device_layers, 0U);
    ZT_CHECK_EQ(plain.value().weight_decode_counts().host_layers, kLinears);
  }
}

ZT_TEST(ltx25_gemma, only_the_layers_asked_for_are_captured) {
  const Tiny& files = tiny();
  const std::vector<std::int32_t> ids = files.i32("input_ids");
  host::Context ctx = mock_context();
  CheckpointGemmaSource source(files.weights());
  Result<Ltx25Gemma> encoder = Ltx25Gemma::create(ctx, tiny_dims(), DType::F32, source);
  ZT_REQUIRE_OK(encoder);
  GemmaInputs in;
  in.ids = ids;
  in.window = files.window();
  const std::array<std::uint32_t, 2> wanted = {3, 5};
  Result<GemmaResult> r = encoder.value().run(in, true, wanted);
  ZT_REQUIRE_OK(r);
  std::map<std::string, int> seen;
  for (const BlockStage& s : r.value().stages) ++seen[s.name];
  for (const char* stage : kStages) {
    ZT_CHECK_EQ(seen[strf("L3.%s", stage)], 1);
    ZT_CHECK_EQ(seen[strf("L5.%s", stage)], 1);
    ZT_CHECK_EQ(seen[strf("L0.%s", stage)], 0);
    ZT_CHECK_EQ(seen[strf("L4.%s", stage)], 0);
  }
  // no capture at all: states only
  Result<GemmaResult> bare = encoder.value().run(in, false);
  ZT_REQUIRE_OK(bare);
  ZT_CHECK(bare.value().stages.empty());
  check_same_bits("the states of a run without capture", bare.value().states, r.value().states);
}

// A job's cancel reaches the encoder between layers: the run stops with Errc::Cancelled, names the layer it had not begun, and the encoder
// (its resident sets and scratch included) gives the same states afterwards as it did before.
ZT_TEST(ltx25_gemma, a_cancel_stops_the_run_between_layers_and_the_encoder_runs_again) {
  const Tiny& files = tiny();
  const std::vector<std::int32_t> ids = files.i32("input_ids");
  host::Context ctx = mock_context();
  CheckpointGemmaSource source(files.weights());
  Result<Ltx25Gemma> encoder = Ltx25Gemma::create(ctx, tiny_dims(), DType::F32, source);
  ZT_REQUIRE_OK(encoder);
  GemmaInputs in;
  in.ids = ids;
  in.window = files.window();
  Result<GemmaResult> before = encoder.value().run(in, false);
  ZT_REQUIRE_OK(before);

  int asked = 0;
  in.cancelled = [&asked] { return ++asked == 4; };  // the fourth question, before the fourth layer, says stop
  ZT_CHECK_ERR_MSG(encoder.value().run(in, false), Errc::Cancelled, "cancelled before layer 4 of 6");
  ZT_CHECK_EQ(asked, 4);

  asked = 0;
  in.cancelled = [&asked] { ++asked; return false; };  // never: asked once per layer
  Result<GemmaResult> after = encoder.value().run(in, false);
  ZT_REQUIRE_OK(after);
  ZT_CHECK_EQ(asked, 6);
  check_same_bits("the states after a cancelled run", after.value().states, before.value().states);
  // already cancelled when the run begins: nothing runs
  in.cancelled = [] { return true; };
  ZT_CHECK_ERR_MSG(encoder.value().run(in, false), Errc::Cancelled, "cancelled before layer 1 of 6");
}

// ------------------------------------------------------------------------------------------------------------------------------ refusals

ZT_TEST(ltx25_gemma, the_run_refuses_what_is_not_a_prompt) {
  const Tiny& files = tiny();
  const std::vector<std::int32_t> ids = files.i32("input_ids");
  host::Context ctx = mock_context();
  CheckpointGemmaSource source(files.weights());
  Result<Ltx25Gemma> encoder = Ltx25Gemma::create(ctx, tiny_dims(), DType::F32, source);
  ZT_REQUIRE_OK(encoder);

  GemmaInputs in;
  in.window = files.window();
  ZT_CHECK_ERR_MSG(encoder.value().run(in, false), Errc::InvalidArgument, "0 tokens");  // no tokens
  const std::vector<std::int32_t> too_many(kGemmaMaxTokens + 1, 1);
  in.ids = too_many;
  in.window = kGemmaMaxTokens;
  ZT_CHECK_ERR_MSG(encoder.value().run(in, false), Errc::InvalidArgument, "1 to 1024");
  in.ids = ids;
  in.window = static_cast<std::uint32_t>(ids.size()) - 1;  // a window shorter than the prompt
  ZT_CHECK_ERR_MSG(encoder.value().run(in, false), Errc::InvalidArgument, "window");
  in.window = kGemmaMaxTokens + 1;
  ZT_CHECK_ERR_MSG(encoder.value().run(in, false), Errc::InvalidArgument, "window");
  std::vector<std::int32_t> bad = ids;
  bad[3] = 96;  // the vocabulary has 96 tokens
  in.ids = bad;
  in.window = files.window();
  ZT_CHECK_ERR_MSG(encoder.value().run(in, false), Errc::InvalidArgument, "vocabulary");
  bad[3] = -1;
  in.ids = bad;
  ZT_CHECK_ERR_MSG(encoder.value().run(in, false), Errc::InvalidArgument, "vocabulary");
  // and the encoder still runs after its refusals
  in.ids = ids;
  ZT_CHECK_OK(encoder.value().run(in, false));
}

ZT_TEST(ltx25_gemma, the_encoder_refuses_what_it_cannot_run) {
  const Tiny& files = tiny();
  host::Context ctx = mock_context();
  CheckpointGemmaSource source(files.weights());
  ZT_CHECK_ERR_MSG(Ltx25Gemma::create(ctx, tiny_dims(), DType::F16, source), Errc::Unsupported, "F32 or BF16");
  GemmaDims zero = tiny_dims();
  zero.hidden = 0;
  ZT_CHECK_ERR(Ltx25Gemma::create(ctx, zero, DType::F32, source), Errc::InvalidArgument);
  GemmaDims kinds = tiny_dims();
  kinds.full.pop_back();
  ZT_CHECK_ERR_MSG(Ltx25Gemma::create(ctx, kinds, DType::F32, source), Errc::InvalidArgument, "layer kinds");
  GemmaDims odd = tiny_dims();
  odd.global_head_dim = 31;
  ZT_CHECK_ERR_MSG(Ltx25Gemma::create(ctx, odd, DType::F32, source), Errc::InvalidArgument, "even");
  GemmaDims groups = tiny_dims();
  groups.kv_heads = 3;
  ZT_CHECK_ERR_MSG(Ltx25Gemma::create(ctx, groups, DType::F32, source), Errc::InvalidArgument, "multiple");

  // dimensions that do not match the checkpoint are named by the layer that disagrees, and nothing of the run is kept
  GemmaDims wide = tiny_dims();
  wide.ffn = 256;
  Result<Ltx25Gemma> mismatch = Ltx25Gemma::create(ctx, wide, DType::F32, source);
  ZT_REQUIRE_OK(mismatch);
  GemmaInputs in;
  const std::vector<std::int32_t> ids = files.i32("input_ids");
  in.ids = ids;
  in.window = files.window();
  ZT_CHECK_ERR_MSG(mismatch.value().run(in, false), Errc::InvalidArgument, "mlp.");
}
