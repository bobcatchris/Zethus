// The official LTX adapters through a real block (Z-179 item 4, the device arm): block 0 of the distilled checkpoint on the engine's own golden
// inputs, the 384-rank distilled LoRA and the 64-rank union control LoRA from the library's store, and the branch y = W x + factor * B (A x) that the
// block adds beside each of its twelve linear layers held to the arithmetic written again here. The synthetic block suite (ltx25_adapter_test) shows
// the branch is the merged layer at small sizes with made-up factors; this is the same at the model's own sizes (4096 wide, a feed-forward of 16384,
// ranks of 384, 64 and, on the attention gates, 32) with the factors a user would load, which is where a transposed factor, a wrong scale or a GEMM
// that is only right for tidy shapes would show.
//
// The rules are written down before any native number is looked at.
//
//   per layer, float32   The block is run twice on the golden inputs: as it is, and with the adapters on one group of layers, a group whose layers'
//                        inputs the group's own adapters do not touch (the four projections of an attention read the block's normalised x; its
//                        output layer reads the attended heads; each feed-forward layer is a group). What the adapters added to a layer's output
//                        is the output of the adapted run minus the output of the plain one. It is held to the branch formed in double from the
//                        factors the provider hands the block, summed over the stack, on the layer's input as the plain run captured it:
//                            ||added - branch|| <= 2e-5 ||branch|| + 2e-6 ||the layer's output||
//                        (the first term is float32's own on the branch; the second is the rounding of the layer's output, which the subtraction
//                        leaves in the difference). The branch must also be at least 1e-5 of the output, so that a branch dropped altogether cannot
//                        pass for a small one.
//   the reference        The double branch is held to zethus::lora::branch (alpha = rank, strength = the factor: the translation an adapter with no
//                        alpha needs) on rows spread over the golden's own stages, 2e-5 of its norm, adapter by adapter, and the factors the
//                        provider hands out are the strength itself for these files, which fold their alpha in. This case needs no backend.
//   strength 0           An adapter opened at strength 0 leaves every stage of the block as the plain block made it, bit for bit.
//   bfloat16             The whole block with every adapter on, against the same block in float32 with every adapter on, stage by stage: no worse
//                        than 3 times the plain block's own bfloat16-vs-float32 distance at that stage (2e-3 at least). This is the type the
//                        production forward runs in, with the branch's down product kept in bfloat16 and the sum rounded once.
//
// Built a second time with ZETHUS_ADAPTER_REAL_HIP (ltx25_adapter_real_hip_test) the same cases run on the AMD plugin under the GPU lease. Every
// case skips itself, and the binary then exits 77, without the checkpoint, the goldens (native/tools/ltx_block_golden.py) or the two adapter files.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "adapter_store.hpp"
#include "ltx25_golden.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/ipc/adapters.hpp"
#include "zethus/core/ltx25_adapters.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/lora_adapter.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

namespace {

#ifdef ZETHUS_ADAPTER_REAL_HIP
constexpr const char* kPluginName = "hip";
#else
constexpr const char* kPluginName = "mock";
#endif

constexpr std::uint32_t kBlock = 0;
constexpr const char* kFamily = "ltx25_distilled";

// The rules above, as numbers.
constexpr double kBranchRelative = 2e-5;
constexpr double kOutputRelative = 2e-6;
constexpr double kVisible = 1e-5;
constexpr double kReferenceRelative = 2e-5;
constexpr double kBf16Multiple = 3.0;
constexpr double kBf16Floor = 2e-3;

host::Context plugin_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, kPluginName));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

using Stages = std::map<std::string, std::vector<float>>;

// ---------------------------------------------------------------------------------------------------- the layers

// A linear layer of the block, with the stage that is its input and the one that is its output. The feed-forward's output layer reads the GELU of
// the stage `h1`, which the block does not capture, so it is formed here from `h1` (in double, rounded once). The cross attention's key and value
// layers read the text context's rows, the others the stream's.
struct LayerSpec {
  LinearSlot slot;
  const char* input;
  const char* output;
  bool gelu_input;
  bool on_context;
};

constexpr LayerSpec kLayers[] = {
    {LinearSlot::Attn1Q, "n1", "q_proj1", false, false},      {LinearSlot::Attn1K, "n1", "k_proj1", false, false},
    {LinearSlot::Attn1V, "n1", "v_proj1", false, false},      {LinearSlot::Attn1Gate, "n1", "gate_logits1", false, false},
    {LinearSlot::Attn1Out, "core1", "a1", false, false},      {LinearSlot::Attn2Q, "n2", "q_proj2", false, false},
    {LinearSlot::Attn2K, "ctx_mod", "k_proj2", false, true},  {LinearSlot::Attn2V, "ctx_mod", "v_proj2", false, true},
    {LinearSlot::Attn2Gate, "n2", "gate_logits2", false, false}, {LinearSlot::Attn2Out, "core2", "a2", false, false},
    {LinearSlot::FfIn, "nf", "h1", false, false},             {LinearSlot::FfOut, "h1", "f", true, false},
};
constexpr std::size_t kLayerCount = sizeof(kLayers) / sizeof(kLayers[0]);

// The layers adapted together in one run. A layer's input must be what the plain run's was, so no group holds a layer that reads what another of
// its layers writes.
struct Group {
  const char* name;
  std::vector<std::size_t> layers;  // indices into kLayers
};

const std::vector<Group>& groups() {
  static const std::vector<Group> list = {
      {"the self-attention projections", {0, 1, 2, 3}}, {"the self-attention output layer", {4}}, {"the cross-attention projections", {5, 6, 7, 8}},
      {"the cross-attention output layer", {9}},        {"the feed-forward input layer", {10}},   {"the feed-forward output layer", {11}},
  };
  return list;
}

std::string module_of(const LayerSpec& layer) { return block_layer_module(kBlock, Stream::Video, layer.slot); }

// The module's name without the block's prefix, for the log.
std::string local_name(const LayerSpec& layer) { return module_of(layer).substr(strf("transformer_blocks.%u.", kBlock).size()); }

std::size_t rows_of(const LayerSpec& layer) { return layer.on_context ? golden::kContext : golden::kTokens; }

double gelu_tanh(double x) { return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); }

// What the layer was given, from the stage tensors of a run.
std::vector<float> layer_input(const Stages& stages, const LayerSpec& layer) {
  const auto found = stages.find(layer.input);
  if (found == stages.end()) zt::fatal(__FILE__, __LINE__, std::string("the run has no stage '") + layer.input + "'");
  std::vector<float> x = found->second;
  if (layer.gelu_input) {
    for (float& v : x) v = static_cast<float>(gelu_tanh(static_cast<double>(v)));
  }
  return x;
}

// ------------------------------------------------------------------------------------------------- the adapters

// The adapters of a job, opened the way the engine opens them (the family's transformer header, every module checked against the layers the model
// applies adapters to), over files of the library's store.
struct Job {
  const char* file;
  double strength;
};

std::unique_ptr<ipc::StackAdapterProvider> open_stack(const std::vector<Job>& jobs) {
  std::vector<ipc::LoraSpec> loras;
  for (const Job& job : jobs) {
    ipc::LoraSpec spec;
    const std::filesystem::path file = zt::adapters::need(job.file);
    spec.name = path_to_utf8(file.stem());
    spec.strength = job.strength;
    spec.path = path_to_utf8(file);
    loras.push_back(std::move(spec));
  }
  Result<std::unique_ptr<ipc::StackAdapterProvider>> opened =
      ipc::open_job_adapters(kFamily, models::checkpoint_root(ZETHUS_REPO_ROOT_DIR), loras, nullptr);
  ZT_REQUIRE_OK(opened);
  return std::move(opened).value();
}

// The same adapters on some of the layers only.
class Only final : public AdapterProvider {
 public:
  Only(const AdapterProvider& inner, const std::vector<std::string>& modules) : inner_(inner), modules_(modules.begin(), modules.end()) {}
  std::vector<LowRankFactors> layers(std::string_view module) const override {
    if (modules_.find(module) == modules_.end()) return {};
    return inner_.layers(module);
  }

 private:
  const AdapterProvider& inner_;
  std::set<std::string, std::less<>> modules_;
};

// The factors as float32, from the bytes the adapter file holds.
std::vector<float> widen(std::span<const std::byte> bytes, DType storage) {
  std::vector<float> out;
  if (storage == DType::F32) {
    out.resize(bytes.size() / sizeof(float));
    std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float));
  } else if (storage == DType::BF16 || storage == DType::F16) {
    out.resize(bytes.size() / sizeof(std::uint16_t));
    for (std::size_t i = 0; i < out.size(); ++i) {
      std::uint16_t half = 0;
      std::memcpy(&half, bytes.data() + i * sizeof(half), sizeof(half));
      out[i] = storage == DType::BF16 ? bf16_to_f32(half) : f16_to_f32(half);
    }
  } else {
    zt::fatal(__FILE__, __LINE__, "an adapter's factors are stored as float32, bfloat16 or float16");
  }
  return out;
}

// factor * B (A x) for one adapter, in double, over `rows` activations of the layer's input: [rows, out]. The definition, written again with
// nothing shared with the code under test.
std::vector<double> branch_of(const LowRankFactors& f, std::span<const float> x, std::size_t rows) {
  const std::vector<float> a = widen(f.a, f.storage);
  const std::vector<float> b = widen(f.b, f.storage);
  ZT_REQUIRE_EQ(a.size(), static_cast<std::size_t>(f.rank) * f.in_features);
  ZT_REQUIRE_EQ(b.size(), static_cast<std::size_t>(f.out_features) * f.rank);
  ZT_REQUIRE_EQ(x.size(), rows * f.in_features);
  std::vector<double> y(rows * f.out_features, 0.0);
  std::vector<double> down(f.rank, 0.0);
  for (std::size_t t = 0; t < rows; ++t) {
    const float* row = x.data() + t * f.in_features;
    for (std::uint32_t r = 0; r < f.rank; ++r) {
      const float* a_row = a.data() + static_cast<std::size_t>(r) * f.in_features;
      double sum = 0.0;
      for (std::uint32_t c = 0; c < f.in_features; ++c) sum += static_cast<double>(a_row[c]) * static_cast<double>(row[c]);
      down[r] = sum;
    }
    double* target = y.data() + t * f.out_features;
    for (std::uint32_t o = 0; o < f.out_features; ++o) {
      const float* b_row = b.data() + static_cast<std::size_t>(o) * f.rank;
      double sum = 0.0;
      for (std::uint32_t r = 0; r < f.rank; ++r) sum += static_cast<double>(b_row[r]) * down[r];
      target[o] = f.factor * sum;
    }
  }
  return y;
}

// The whole stack's branch on the layer's input.
std::vector<double> stack_branch(const std::vector<LowRankFactors>& stack, std::span<const float> x, std::size_t rows) {
  std::vector<double> total;
  for (const LowRankFactors& f : stack) {
    const std::vector<double> one = branch_of(f, x, rows);
    if (total.empty()) total.assign(one.size(), 0.0);
    ZT_REQUIRE_EQ(one.size(), total.size());
    for (std::size_t i = 0; i < one.size(); ++i) total[i] += one[i];
  }
  return total;
}

// ----------------------------------------------------------------------------------------------------- the block

// The golden's inputs for the block and a way to run the block with a weight source of the caller's choosing.
class Rig {
 public:
  Rig() : gold_(kBlock) {
    const std::filesystem::path path = golden::need_checkpoint();
    Result<SafetensorsFile> opened = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(opened);
    checkpoint_.emplace(std::move(opened).value());
    x_ = gold_.get("x");
    context_ = gold_.get("context");
    mod_ = gold_.get("mod");
    prompt_mod_ = gold_.get("prompt_mod");
    cos_ = gold_.get("cos");
    sin_ = gold_.get("sin");
  }

  const golden::GoldenFile& gold() const { return gold_; }

  // Every stage of one run, by name. `adapters` null runs the block as the checkpoint has it.
  Stages run(host::Context& ctx, DType activation, const AdapterProvider* adapters, const char* what) const {
    std::unique_ptr<BlockWeightSource> source = std::make_unique<CheckpointBlockSource>(*checkpoint_, kBlock);
    if (adapters != nullptr) source = std::make_unique<AdaptedBlockSource>(std::move(source), *adapters, kBlock, Stream::Video);
    const BlockDims dims{};  // the 22B model's
    const auto begun = std::chrono::steady_clock::now();
    Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, activation, *source);
    ZT_REQUIRE_OK(block);
    const double load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count();

    BlockInputs inputs;
    inputs.tokens = golden::kTokens;
    inputs.context_tokens = golden::kContext;
    inputs.x = x_;
    inputs.context = context_;
    inputs.mod = mod_;
    inputs.prompt_mod = prompt_mod_;
    inputs.cos = cos_;
    inputs.sin = sin_;
    Result<BlockResult> ran = block.value().run(inputs, true);
    ZT_REQUIRE_OK(ran);
    ZT_REQUIRE_EQ(ran.value().stages.size(), std::size(golden::kStages));
    std::printf("  [%s, %s] load %.2f s, run %.2f s\n", what, activation == DType::F32 ? "float32" : "bfloat16", load_seconds, ran.value().seconds);
    Stages out;
    for (BlockStage& stage : ran.value().stages) out[stage.name] = std::move(stage.values);
    return out;
  }

 private:
  golden::GoldenFile gold_;
  std::optional<SafetensorsFile> checkpoint_;
  std::vector<float> x_, context_, mod_, prompt_mod_, cos_, sin_;
};

// The block as the checkpoint has it, in float32: the baseline of the cases that need it, made once per process.
const Stages& plain_float32(host::Context& ctx, const Rig& rig) {
  static std::optional<Stages> cache;
  if (!cache) cache = rig.run(ctx, DType::F32, nullptr, "plain");
  return *cache;
}

double relative_l2(const std::vector<float>& got, const std::vector<float>& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    diff += e * e;
    norm += static_cast<double>(want[i]) * static_cast<double>(want[i]);
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// The layer's stack from the provider, which must not be empty: the official distilled adapter addresses every linear layer of the block.
std::vector<LowRankFactors> stack_of(const AdapterProvider& provider, const LayerSpec& layer) {
  std::vector<LowRankFactors> stack = provider.layers(module_of(layer));
  if (stack.empty()) zt::record_failure(__FILE__, __LINE__, module_of(layer) + " has no adapter, though the official distilled adapter addresses every layer of a block");
  return stack;
}

}  // namespace

// ------------------------------------------------------------------------------------------------------- cases

#ifndef ZETHUS_ADAPTER_REAL_HIP
// The reference the cases below hold the device to is the definition above, in double. It is held here to zethus::lora::branch, the host
// arithmetic of the same branch written by someone else, on the real files and rows spread over the engine's own stages: so what the device is
// held to is also what the LoRA library applies.
ZT_TEST(ltx25_adapter_real, the_reference_branch_is_the_one_zethus_lora_applies_on_the_official_files) {
  const golden::GoldenFile gold(kBlock);
  const std::unique_ptr<ipc::StackAdapterProvider> provider = open_stack({{zt::adapters::kLtxDistilledLora, 1.0}, {zt::adapters::kLtxControlLora, 0.5}});
  // rows spread over the stream and across the tile edges a GEMM has
  const std::size_t picked[] = {0, 7, 8, 15, 31, 32, 47, 63};
  Stages golden_stages;
  for (const LayerSpec& layer : kLayers) golden_stages[layer.input] = gold.get(layer.input);

  std::printf("the official adapters' branch against zethus::lora::branch, block %u:\n", kBlock);
  for (const LayerSpec& layer : kLayers) {
    const std::vector<LowRankFactors> stack = stack_of(*provider, layer);
    const std::vector<float> input = layer_input(golden_stages, layer);
    const std::size_t rows = rows_of(layer);
    std::vector<float> chosen;
    std::size_t count = 0;
    for (const std::size_t row : picked) {
      if (row >= rows) continue;
      const std::size_t width = input.size() / rows;
      chosen.insert(chosen.end(), input.begin() + static_cast<std::ptrdiff_t>(row * width), input.begin() + static_cast<std::ptrdiff_t>((row + 1) * width));
      ++count;
    }
    ZT_REQUIRE(count > 0);

    for (std::size_t i = 0; i < stack.size(); ++i) {
      const LowRankFactors& f = stack[i];
      // the official files fold their alpha into the factors: the factor is the job's strength, 1 for the distilled adapter and 0.5 for the control's
      ZT_CHECK_EQ(f.factor, i == 0 ? 1.0 : 0.5);
      const std::vector<double> mine = branch_of(f, chosen, count);

      lora::Adapter adapter;
      adapter.rank = f.rank;
      adapter.alpha = static_cast<double>(f.rank);  // an adapter with no alpha: alpha = rank, so that the factor is the strength
      adapter.strength = f.factor;
      adapter.a.rows = f.rank;
      adapter.a.cols = f.in_features;
      adapter.a.values = widen(f.a, f.storage);
      adapter.b.rows = f.out_features;
      adapter.b.cols = f.rank;
      adapter.b.values = widen(f.b, f.storage);
      lora::Matrix zero;  // the branch alone: the base is zero
      zero.rows = f.out_features;
      zero.cols = f.in_features;
      zero.values.assign(static_cast<std::size_t>(zero.rows) * static_cast<std::size_t>(zero.cols), 0.0F);
      Result<std::vector<float>> theirs = lora::branch(zero, adapter, chosen.data(), static_cast<std::int64_t>(count));
      ZT_REQUIRE_OK(theirs);
      ZT_REQUIRE_EQ(theirs.value().size(), mine.size());

      double diff = 0.0, norm = 0.0;
      for (std::size_t k = 0; k < mine.size(); ++k) {
        const double e = static_cast<double>(theirs.value()[k]) - mine[k];
        diff += e * e;
        norm += mine[k] * mine[k];
      }
      const double relative = norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
      const bool ok = relative <= kReferenceRelative && norm > 0.0;
      std::printf("  %-22s adapter %zu rank %3u  factor %.2f  zethus::lora vs the double branch %.2e %s\n", local_name(layer).c_str(), i + 1,
                  f.rank, f.factor, relative, ok ? "ok" : "FAIL");
      if (!ok) {
        zt::record_failure(__FILE__, __LINE__, strf("%s adapter %zu: zethus::lora::branch differs from the double branch by %.3e (bound %.1e, branch norm %.3e)",
                                                    module_of(layer).c_str(), i + 1, relative, kReferenceRelative, std::sqrt(norm)));
      }
    }
  }
}
#endif

ZT_TEST(ltx25_adapter_real, each_layer_of_a_real_block_gets_the_branch_the_official_adapters_define) {
  const Rig rig;
  const std::unique_ptr<ipc::StackAdapterProvider> provider = open_stack({{zt::adapters::kLtxDistilledLora, 1.0}, {zt::adapters::kLtxControlLora, 0.5}});
  host::Context ctx = plugin_context();
  const Stages& plain = plain_float32(ctx, rig);

  std::printf("what the official adapters add to each layer of block %u, float32 (the distilled adapter at 1, the control adapter at 0.5):\n", kBlock);
  for (const Group& group : groups()) {
    std::vector<std::string> modules;
    for (const std::size_t index : group.layers) modules.push_back(module_of(kLayers[index]));
    const Only only(*provider, modules);
    std::printf(" %s\n", group.name);
    const Stages adapted = rig.run(ctx, DType::F32, &only, group.name);

    for (const std::size_t index : group.layers) {
      const LayerSpec& layer = kLayers[index];
      const std::vector<LowRankFactors> stack = stack_of(*provider, layer);
      if (stack.empty()) continue;

      // the premise of the group: the layer was given what the plain block gave it
      const double input_moved = relative_l2(adapted.at(layer.input), plain.at(layer.input));
      ZT_CHECK(input_moved < 1e-6);

      const std::vector<float>& before = plain.at(layer.output);
      const std::vector<float>& after = adapted.at(layer.output);
      ZT_REQUIRE_EQ(before.size(), after.size());
      const std::vector<float> input = layer_input(plain, layer);
      const std::vector<double> want = stack_branch(stack, input, rows_of(layer));
      ZT_REQUIRE_EQ(want.size(), before.size());

      double branch2 = 0.0, error2 = 0.0, output2 = 0.0;
      for (std::size_t i = 0; i < want.size(); ++i) {
        const double added = static_cast<double>(after[i]) - static_cast<double>(before[i]);
        error2 += (added - want[i]) * (added - want[i]);
        branch2 += want[i] * want[i];
        output2 += static_cast<double>(before[i]) * static_cast<double>(before[i]);
      }
      const double branch_norm = std::sqrt(branch2), error_norm = std::sqrt(error2), output_norm = std::sqrt(output2);
      const double bound = kBranchRelative * branch_norm + kOutputRelative * output_norm;
      const bool visible = branch_norm >= kVisible * output_norm;
      const bool ok = error_norm <= bound && visible;
      std::printf("  %-22s %zu adapter%s (rank %u%s)  branch/output %.3e  error/branch %.3e  error/bound %.3f %s\n",
                  local_name(layer).c_str(), stack.size(), stack.size() == 1 ? "" : "s", stack[0].rank,
                  stack.size() > 1 ? strf(" + %u", stack[1].rank).c_str() : "", output_norm > 0.0 ? branch_norm / output_norm : 0.0,
                  branch_norm > 0.0 ? error_norm / branch_norm : 0.0, bound > 0.0 ? error_norm / bound : 0.0, ok ? "ok" : "FAIL");
      if (!ok) {
        zt::record_failure(__FILE__, __LINE__,
                           strf("%s: the branch the block added differs from the reference by %.3e (bound %.3e); the reference branch is %.3e of the output (must be at least %.0e)",
                                module_of(layer).c_str(), error_norm, bound, output_norm > 0.0 ? branch_norm / output_norm : 0.0, kVisible));
      }
    }
  }
}

ZT_TEST(ltx25_adapter_real, an_adapter_at_strength_zero_leaves_every_stage_of_the_block_as_it_was) {
  const Rig rig;
  const std::unique_ptr<ipc::StackAdapterProvider> provider = open_stack({{zt::adapters::kLtxDistilledLora, 0.0}});
  ZT_REQUIRE_EQ(provider->stack().outcomes().size(), std::size_t{1});
  ZT_CHECK(provider->stack().outcomes()[0].zero_strength);
  ZT_CHECK(provider->layers(module_of(kLayers[0])).empty());  // opened, checked, and not handed to a layer
  host::Context ctx = plugin_context();
  const Stages& plain = plain_float32(ctx, rig);
  const Stages adapted = rig.run(ctx, DType::F32, provider.get(), "strength 0");
  ZT_REQUIRE_EQ(adapted.size(), plain.size());
  for (const char* name : golden::kStages) {
    ZT_CHECK(same_bits(adapted.at(name), plain.at(name)));
  }
}

ZT_TEST(ltx25_adapter_real, the_block_in_bfloat16_with_every_adapter_stays_within_its_own_noise_of_float32) {
  const Rig rig;
  const std::unique_ptr<ipc::StackAdapterProvider> provider = open_stack({{zt::adapters::kLtxDistilledLora, 1.0}, {zt::adapters::kLtxControlLora, 0.5}});
  host::Context ctx = plugin_context();
  const Stages& plain32 = plain_float32(ctx, rig);
  const Stages adapted32 = rig.run(ctx, DType::F32, provider.get(), "every adapter");
  const Stages plain16 = rig.run(ctx, DType::BF16, nullptr, "plain");
  const Stages adapted16 = rig.run(ctx, DType::BF16, provider.get(), "every adapter");

  // the adapters change the block, in both types: a branch that was dropped would leave these at zero (float32) or at the rounding noise (bfloat16)
  const double effect32 = relative_l2(adapted32.at("out"), plain32.at("out"));
  const double effect16 = relative_l2(adapted16.at("out"), plain16.at("out"));
  std::printf("what every adapter does to the block's output: float32 %.3e, bfloat16 %.3e\n", effect32, effect16);
  ZT_CHECK(effect32 > kVisible);
  ZT_CHECK(effect16 > kVisible);

  std::printf("bfloat16 against float32, stage by stage (the plain block's own distance, the adapted block's, the bound):\n");
  for (const char* name : golden::kStages) {
    const double noise = relative_l2(plain16.at(name), plain32.at(name));
    const double got = relative_l2(adapted16.at(name), adapted32.at(name));
    const double bound = std::max(kBf16Multiple * noise, kBf16Floor);
    const bool ok = got <= bound;
    std::printf("  %-13s %.3e  %.3e  %.3e %s\n", name, noise, got, bound, ok ? "ok" : "FAIL");
    if (!ok) {
      zt::record_failure(__FILE__, __LINE__, strf("stage %s: the adapted block in bfloat16 is %.3e from float32 (bound %.3e, the plain block's own %.3e)", name, got, bound, noise));
    }
  }
}
