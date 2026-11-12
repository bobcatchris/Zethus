#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../formats/fixtures.hpp"
#include "zethus/models/wan22_checkpoint.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace wan = zethus::models::wan22;
using fixtures::Tensor;

namespace {

wan::ModelConfig small_config(std::uint32_t dim = 128) {
  wan::ModelConfig config;
  config.block = {dim, 17, dim / 128, 1e-6f};
  config.frequency_dim = 8;
  config.text_dim = 8;
  config.text_tokens = 3;
  config.blocks = 2;
  return config;
}

std::size_t elements(const Tensor& t) {
  std::size_t n = 1;
  for (auto d : t.shape) n *= static_cast<std::size_t>(d);
  return n;
}

void store(Tensor& t, std::size_t i, float value) {
  if (t.dtype == DType::F32) {
    std::memcpy(t.data.data() + 4 * i, &value, sizeof value);
  } else {
    const auto bits = f32_to_bf16(value);
    t.data[2 * i] = static_cast<std::uint8_t>(bits);
    t.data[2 * i + 1] = static_cast<std::uint8_t>(bits >> 8);
  }
}

// Independent widening/rounding oracle, not the conversion routines used by the loader.
float plain_value(const Tensor& t, std::size_t i) {
  if (t.dtype == DType::F32) {
    float value;
    std::memcpy(&value, t.data.data() + 4 * i, sizeof value);
    return value;
  }
  const std::uint32_t bits = static_cast<std::uint32_t>(t.data[2 * i]) |
                             (static_cast<std::uint32_t>(t.data[2 * i + 1]) << 8);
  return std::bit_cast<float>(bits << 16);
}

float round_bf16(float value) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return std::bit_cast<float>(bits & 0xffff0000u);
}

Tensor plain(std::string name, DType dtype, std::vector<std::uint64_t> shape, std::uint32_t seed) {
  Tensor t{std::move(name), dtype, std::move(shape), {}};
  t.data.resize(elements(t) * dtype_size(dtype));
  for (std::size_t i = 0; i < elements(t); ++i) {
    // F32 terms are deliberately not BF16-exact, while BF16 retains its own encoded precision.
    const float value = static_cast<float>(static_cast<int>((i * 19 + seed * 13) % 257) - 128) * 0.03125f +
                        static_cast<float>(seed) * 0.00037f;
    store(t, i, value);
  }
  return t;
}

void add_plain_linear(std::vector<Tensor>& tensors, const std::string& stem, DType dtype,
                      std::vector<std::uint64_t> shape, std::uint32_t seed) {
  const auto out = shape[0];
  tensors.push_back(plain(stem + ".weight", dtype, std::move(shape), seed));
  tensors.push_back(plain(stem + ".bias", dtype, {out}, seed + 1));
}

std::vector<Tensor> globals(const wan::ModelConfig& config) {
  const auto d = config.block.dim;
  std::vector<Tensor> tensors;
  add_plain_linear(tensors, "patch_embedding", DType::F32, {d, 36, 1, 2, 2}, 1);
  add_plain_linear(tensors, "text_embedding.0", DType::BF16, {d, config.text_dim}, 3);
  add_plain_linear(tensors, "text_embedding.2", DType::BF16, {d, d}, 5);
  add_plain_linear(tensors, "time_embedding.0", DType::F32, {d, config.frequency_dim}, 7);
  add_plain_linear(tensors, "time_embedding.2", DType::F32, {d, d}, 9);
  add_plain_linear(tensors, "time_projection.1", DType::F32, {6 * d, d}, 11);
  add_plain_linear(tensors, "head.head", DType::F32, {64, d}, 13);
  tensors.push_back(plain("head.modulation", DType::F32, {1, 2, d}, 15));
  return tensors;
}

constexpr const char* linear_suffixes[] = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                                          "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2"};

std::vector<Tensor> block(std::uint32_t index, const wan::BlockConfig& config) {
  const std::string prefix = "blocks." + std::to_string(index) + ".";
  std::vector<Tensor> tensors;
  std::uint32_t seed = index * 97 + 3;
  for (std::size_t layer = 0; layer < 10; ++layer) {
    const auto out = layer == 8 ? config.ffn_dim : config.dim;
    const auto in = layer == 9 ? config.ffn_dim : config.dim;
    const auto stem = prefix + linear_suffixes[layer];
    Tensor data{stem + ".weight._data", DType::I8, {out, in}, {}};
    data.data.resize(static_cast<std::size_t>(out) * in);
    for (std::size_t i = 0; i < data.data.size(); ++i) {
      const int q = static_cast<int>((i * 37 + seed * 11) % 255) - 128;
      data.data[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
    }
    tensors.push_back(std::move(data));
    auto scales = plain(stem + ".weight._scale", DType::BF16, {out, 1}, seed);
    for (std::uint32_t row = 0; row < out; ++row) {
      // Non-power-of-two scales, both signs. Many integer products need a second precision boundary.
      const float scale = (1.0f + static_cast<float>((row + seed) % 31 + 1) / 128.0f) *
                          (row % 2 == 0 ? 0.0625f : -0.0625f);
      store(scales, row, scale);
    }
    tensors.push_back(std::move(scales));
    tensors.push_back(plain(stem + ".bias", DType::BF16, {out}, seed + 1));
    auto input_scale = plain(stem + ".input_scale", DType::BF16, {}, seed);
    store(input_scale, 0, 11.5f);
    tensors.push_back(std::move(input_scale));
    auto output_scale = plain(stem + ".output_scale", DType::BF16, {}, seed);
    store(output_scale, 0, 0.0234375f);
    tensors.push_back(std::move(output_scale));
    seed += 7;
  }
  for (const char* suffix : {"self_attn.norm_q", "self_attn.norm_k", "cross_attn.norm_q", "cross_attn.norm_k"}) {
    tensors.push_back(plain(prefix + suffix + ".weight", DType::BF16, {config.dim}, seed++));
  }
  tensors.push_back(plain(prefix + "norm3.weight", DType::F32, {config.dim}, seed++));
  tensors.push_back(plain(prefix + "norm3.bias", DType::F32, {config.dim}, seed++));
  tensors.push_back(plain(prefix + "modulation", DType::BF16, {1, 6, config.dim}, seed));
  return tensors;
}

const Tensor& named(const std::vector<Tensor>& tensors, const std::string& name) {
  const auto it = std::find_if(tensors.begin(), tensors.end(), [&](const Tensor& t) { return t.name == name; });
  ZT_REQUIRE(it != tensors.end());
  return *it;
}

SafetensorsFile open_set(const std::vector<Tensor>& tensors) {
  static std::uint32_t serial = 0;
  const auto path = zt::scratch_dir() / ("wan22_checkpoint_" + std::to_string(++serial) + ".safetensors");
  zt::write_file(path, fixtures::build_file(tensors));
  auto file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  return std::move(file).value();
}

void check_plain(const std::vector<float>& values, const Tensor& tensor) {
  ZT_REQUIRE_EQ(values.size(), elements(tensor));
  for (std::size_t i = 0; i < values.size(); ++i) ZT_CHECK_EQ(values[i], plain_value(tensor, i));
}

void check_linear(const wan::LinearWeights& weights, const std::vector<Tensor>& tensors,
                  const std::string& stem, std::uint32_t out, std::uint32_t in, bool quantized) {
  ZT_CHECK_EQ(weights.out, out);
  ZT_CHECK_EQ(weights.in, in);
  ZT_REQUIRE_EQ(weights.weight.size(), static_cast<std::size_t>(out) * in);
  check_plain(weights.bias, named(tensors, stem + ".bias"));
  if (!quantized) {
    check_plain(weights.weight, named(tensors, stem + ".weight"));
    return;
  }
  const auto& data = named(tensors, stem + ".weight._data");
  const auto& scale = named(tensors, stem + ".weight._scale");
  bool rounding_observed = false;
  for (std::size_t i = 0; i < weights.weight.size(); ++i) {
    const int q = data.data[i] < 128 ? data.data[i] : static_cast<int>(data.data[i]) - 256;
    const float product = static_cast<float>(q) * plain_value(scale, i / in);
    const float rounded = round_bf16(product);
    ZT_CHECK_EQ(weights.weight[i], rounded);
    rounding_observed = rounding_observed || rounded != product;
  }
  ZT_CHECK(rounding_observed);
}

void check_block(const wan::BlockWeights& weights, const std::vector<Tensor>& tensors,
                 std::uint32_t index, const wan::BlockConfig& config) {
  const std::string prefix = "blocks." + std::to_string(index) + ".";
  const wan::LinearWeights* linears[] = {&weights.self_q, &weights.self_k, &weights.self_v, &weights.self_o,
                                        &weights.cross_q, &weights.cross_k, &weights.cross_v, &weights.cross_o,
                                        &weights.ffn_up, &weights.ffn_down};
  for (std::size_t i = 0; i < 10; ++i) {
    check_linear(*linears[i], tensors, prefix + linear_suffixes[i], i == 8 ? config.ffn_dim : config.dim,
                 i == 9 ? config.ffn_dim : config.dim, true);
  }
  const wan::NormWeights* norms[] = {&weights.self_norm_q, &weights.self_norm_k, &weights.cross_norm_q, &weights.cross_norm_k};
  const char* names[] = {"self_attn.norm_q", "self_attn.norm_k", "cross_attn.norm_q", "cross_attn.norm_k"};
  for (std::size_t i = 0; i < 4; ++i) {
    check_plain(norms[i]->weight, named(tensors, prefix + names[i] + ".weight"));
    ZT_CHECK(norms[i]->bias.empty());
  }
  check_plain(weights.norm3.weight, named(tensors, prefix + "norm3.weight"));
  check_plain(weights.norm3.bias, named(tensors, prefix + "norm3.bias"));
  check_plain(weights.modulation, named(tensors, prefix + "modulation"));
}

}  // namespace

ZT_TEST(wan22_checkpoint, all_global_bindings_keep_plain_precision_and_exact_geometry) {
  for (const auto dim : {128u, 256u}) {
    const auto config = small_config(dim);
    const auto tensors = globals(config);
    auto file = open_set(tensors);  // no block tensor exists
    auto weights = wan::load_model_weights(file, config);
    ZT_REQUIRE_OK(weights);
    check_linear(weights->patch, tensors, "patch_embedding", dim, 144, false);
    check_linear(weights->text_in, tensors, "text_embedding.0", dim, 8, false);
    check_linear(weights->text_out, tensors, "text_embedding.2", dim, dim, false);
    check_linear(weights->time_in, tensors, "time_embedding.0", dim, 8, false);
    check_linear(weights->time_out, tensors, "time_embedding.2", dim, dim, false);
    check_linear(weights->time_projection, tensors, "time_projection.1", 6 * dim, dim, false);
    check_linear(weights->head, tensors, "head.head", 64, dim, false);
    check_plain(weights->head_modulation, named(tensors, "head.modulation"));
    const float f32 = plain_value(named(tensors, "time_embedding.0.weight"), 0);
    ZT_CHECK(f32 != round_bf16(f32));
    ZT_CHECK_EQ(weights->time_in.weight[0], f32);
  }
}

ZT_TEST(wan22_checkpoint, conv_flatten_and_head_patch_major_channel_fastest) {
  const auto config = small_config();
  const auto tensors = globals(config);
  auto file = open_set(tensors);
  auto weights = wan::load_model_weights(file, config);
  ZT_REQUIRE_OK(weights);
  const wan::ModelGrid grid{1, 2, 2};
  // One impulse for every conv input column; verifies channel/dy/dx against the checkpoint layout.
  for (std::uint32_t channel = 0; channel < 36; ++channel) {
    for (std::uint32_t dy = 0; dy < 2; ++dy) {
      for (std::uint32_t dx = 0; dx < 2; ++dx) {
        const auto column = channel * 4 + dy * 2 + dx;
        std::vector<float> input(144, 0);
        input[column] = 1;
        auto output = wan::patch_embedding(grid, weights->patch, input);
        ZT_REQUIRE_OK(output);
        for (std::uint32_t row = 0; row < config.block.dim; ++row) {
          ZT_CHECK_EQ((*output)[row], plain_value(named(tensors, "patch_embedding.weight"), row * 144 + column) +
                                      plain_value(named(tensors, "patch_embedding.bias"), row));
        }
      }
    }
  }
  std::vector<float> hidden(config.block.dim, 0), patches(64);
  hidden[7] = 1;
  wan::linear(hidden.data(), weights->head.weight.data(), weights->head.bias.data(), 1, config.block.dim, 64, patches.data());
  auto output = wan::unpatchify(grid, patches);
  ZT_REQUIRE_OK(output);
  for (std::uint32_t channel = 0; channel < 16; ++channel) {
    for (std::uint32_t patch = 0; patch < 4; ++patch) {
      const auto row = patch * 16 + channel;
      ZT_CHECK_EQ((*output)[channel * 4 + patch], plain_value(named(tensors, "head.head.weight"), row * config.block.dim + 7) +
                                                plain_value(named(tensors, "head.head.bias"), row));
    }
  }
}

ZT_TEST(wan22_checkpoint, one_block_at_a_time_all_bindings_round_once_and_ignore_activation_scales) {
  const auto config = small_config(256).block;
  auto tensors = block(0, config);
  auto second = block(39, config);
  tensors.insert(tensors.end(), second.begin(), second.end());
  // Deliberately malformed quanto pair in an unrequested block. An inventory would reject it.
  tensors.push_back(fixtures::make_tensor("blocks.17.self_attn.q.weight._data", DType::U8, {1}, 1));
  std::reverse(tensors.begin(), tensors.end());  // names, not file order, determine every binding
  auto file = open_set(tensors);
  auto first = wan::load_block_weights(file, 0, config);
  ZT_REQUIRE_OK(first);
  check_block(*first, tensors, 0, config);
  auto last = wan::load_block_weights(file, 39, config);
  ZT_REQUIRE_OK(last);
  check_block(*last, tensors, 39, config);
  ZT_CHECK(first->self_q.weight != last->self_q.weight);
  ZT_CHECK_ERR_MSG(wan::load_block_weights(file, 1, config), Errc::NotFound, "blocks.1.self_attn.q.weight._data");
  // Reusing the mapping works and results do not alias each other or the mapping.
  auto again = wan::load_block_weights(file, 0, config);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(again->self_q.weight == first->self_q.weight);
  first->self_q.weight[0] += 100;
  ZT_CHECK(again->self_q.weight[0] != first->self_q.weight[0]);
}

ZT_TEST(wan22_checkpoint, every_required_tensor_missing_shape_and_dtype_named_in_header_preflight) {
  const auto config = small_config();
  for (bool is_block : {false, true}) {
    auto file = open_set(is_block ? block(0, config.block) : globals(config));
    const auto original = file.index();
    for (std::size_t i = 0; i < original.tensors.size(); ++i) {
      const auto& t = original.tensors[i];
      auto missing = original;
      missing.by_name.erase(t.name);
      const auto validate = [&](const SafetensorsIndex& index) {
        return is_block ? wan::validate_block_checkpoint(index, 0, config.block) : wan::validate_model_checkpoint(index, config);
      };
      ZT_CHECK_ERR_MSG(validate(missing), Errc::NotFound, t.name);
      auto shape = original;
      ++shape.tensors[i].rank;
      shape.tensors[i].dims[t.rank] = 1;  // same count, wrong rank (scalar [] must not become [1])
      ZT_CHECK_ERR_MSG(validate(shape), Errc::InvalidArgument, t.name);
      auto dtype = original;
      dtype.tensors[i].dtype = t.dtype == DType::F32 ? DType::I32 : t.dtype == DType::BF16 ? DType::F16 : DType::U8;
      ZT_CHECK_ERR_MSG(validate(dtype), Errc::Unsupported, t.name);
    }
    // Same rank, same element count, swapped dimensions must still be rejected exactly.
    auto transposed = original;
    const std::string name = is_block ? "blocks.0.ffn.0.weight._data" : "text_embedding.0.weight";
    auto& info = transposed.tensors[transposed.by_name.at(name)];
    std::swap(info.dims[0], info.dims[1]);
    const auto status = is_block ? wan::validate_block_checkpoint(transposed, 0, config.block) : wan::validate_model_checkpoint(transposed, config);
    ZT_CHECK_ERR_MSG(status, Errc::InvalidArgument, name);
  }
}

ZT_TEST(wan22_checkpoint, entire_scope_validated_before_payload_reads_and_no_plain_fallback) {
  const auto config = small_config();
  auto tensors = globals(config);
  tensors.back().shape = {2, config.block.dim};  // late error: same elements, wrong exact shape
  auto file = open_set(tensors);
  file.close();  // early tensor reads would instead report the closed mapping
  ZT_CHECK_ERR_MSG(wan::load_model_weights(file, config), Errc::InvalidArgument, "head.modulation");
  auto bt = block(0, config.block);
  bt.back().shape = {6, config.block.dim};
  auto bf = open_set(bt);
  bf.close();
  ZT_CHECK_ERR_MSG(wan::load_block_weights(bf, 0, config.block), Errc::InvalidArgument, "blocks.0.modulation");

  bt = block(0, config.block);
  bt.erase(std::find_if(bt.begin(), bt.end(), [](const Tensor& t) { return t.name == "blocks.0.self_attn.q.weight._scale"; }));
  auto missing_pair = open_set(bt);
  ZT_CHECK_ERR_MSG(wan::load_block_weights(missing_pair, 0, config.block), Errc::NotFound, "blocks.0.self_attn.q.weight._scale");
  bt.push_back(plain("blocks.0.self_attn.q.weight", DType::BF16, {128, 128}, 1));
  auto fallback = open_set(bt);
  ZT_CHECK_ERR_MSG(wan::load_block_weights(fallback, 0, config.block), Errc::Unsupported, "blocks.0.self_attn.q.weight");
  auto gt = globals(config);
  gt.push_back(fixtures::make_tensor("time_embedding.0.weight._data", DType::I8, {128, 8}));
  auto quantized_global = open_set(gt);
  ZT_CHECK_ERR_MSG(wan::load_model_weights(quantized_global, config), Errc::Unsupported, "time_embedding.0.weight._data");
  bt = block(0, config.block);
  bt.push_back(plain("blocks.0.norm1.weight", DType::BF16, {128}, 1));
  auto affine = open_set(bt);
  ZT_CHECK_ERR_MSG(wan::load_block_weights(affine, 0, config.block), Errc::Unsupported, "blocks.0.norm1.weight");
}

ZT_TEST(wan22_checkpoint, config_caps_checked_before_lookup_or_allocation) {
  const auto valid = small_config();
  auto file = open_set({});
  std::vector<wan::BlockConfig> bad_blocks;
  for (auto dim : {0u, 127u, 129u, 5248u, std::numeric_limits<std::uint32_t>::max()}) {
    auto c = valid.block;
    c.dim = dim;
    bad_blocks.push_back(c);
  }
  for (auto heads : {0u, 3u, 2u}) {
    auto c = valid.block;
    c.num_heads = heads;
    bad_blocks.push_back(c);
  }
  for (auto ffn : {0u, 13825u, std::numeric_limits<std::uint32_t>::max()}) {
    auto c = valid.block;
    c.ffn_dim = ffn;
    bad_blocks.push_back(c);
  }
  for (auto eps : {0.0f, -1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    auto c = valid.block;
    c.eps = eps;
    bad_blocks.push_back(c);
  }
  for (const auto& b : bad_blocks) {
    ZT_CHECK_ERR_MSG(wan::load_block_weights(file, 0, b), Errc::InvalidArgument, "BlockConfig");
    auto c = valid;
    c.block = b;
    ZT_CHECK_ERR_MSG(wan::load_model_weights(file, c), Errc::InvalidArgument, "BlockConfig");
  }
  for (auto value : {0u, 257u, 7u}) {
    auto c = valid;
    c.frequency_dim = value;
    ZT_CHECK_ERR_MSG(wan::load_model_weights(file, c), Errc::InvalidArgument, "ModelConfig");
  }
  for (auto value : {0u, 4097u}) {
    auto c = valid;
    c.text_dim = value;
    ZT_CHECK_ERR_MSG(wan::load_model_weights(file, c), Errc::InvalidArgument, "ModelConfig");
  }
  for (auto value : {0u, 41u}) {
    auto c = valid;
    c.blocks = value;
    ZT_CHECK_ERR_MSG(wan::load_model_weights(file, c), Errc::InvalidArgument, "ModelConfig");
  }
  for (auto value : {0u, 513u}) {
    auto c = valid;
    c.text_tokens = value;
    ZT_CHECK_ERR_MSG(wan::load_model_weights(file, c), Errc::InvalidArgument, "ModelConfig");
  }
  for (auto index : {40u, std::numeric_limits<std::uint32_t>::max()}) {
    ZT_CHECK_ERR_MSG(wan::load_block_weights(file, index, valid.block), Errc::InvalidArgument, "block index");
  }
}

ZT_TEST(wan22_checkpoint, nonfinite_payloads_of_every_float_binding_and_dequant_overflow_are_refused) {
  const auto config = small_config();
  for (bool is_block : {false, true}) {
    const auto original = is_block ? block(0, config.block) : globals(config);
    for (std::size_t i = 0; i < original.size(); ++i) {
      if (original[i].dtype == DType::I8) continue;
      auto tensors = original;
      const float value = i % 2 == 0 ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
      store(tensors[i], elements(tensors[i]) - 1, value);  // full payload, not only the first element
      auto file = open_set(tensors);
      if (is_block) {
        ZT_CHECK_ERR_MSG(wan::load_block_weights(file, 0, config.block), Errc::Corrupt, tensors[i].name);
      } else {
        ZT_CHECK_ERR_MSG(wan::load_model_weights(file, config), Errc::Corrupt, tensors[i].name);
      }
    }
  }
  auto tensors = block(0, config.block);
  auto& scale = *std::find_if(tensors.begin(), tensors.end(), [](const Tensor& t) { return t.name == "blocks.0.self_attn.q.weight._scale"; });
  store(scale, 0, std::bit_cast<float>(0x7f7f0000u));  // finite BF16, product exceeds BF16/F32 range
  auto file = open_set(tensors);
  ZT_CHECK_ERR_MSG(wan::load_block_weights(file, 0, config.block), Errc::Corrupt, "blocks.0.self_attn.q.weight._data");
}

ZT_TEST(wan22_checkpoint, cancel_before_first_read_at_every_tensor_and_reuse_after_cancel) {
  const auto config = small_config();
  for (bool is_block : {false, true}) {
    auto file = open_set(is_block ? block(0, config.block) : globals(config));
    std::uint32_t total = 0;
    const std::function<bool()> count = [&] { ++total; return false; };
    if (is_block) ZT_REQUIRE_OK(wan::load_block_weights(file, 0, config.block, count));
    else ZT_REQUIRE_OK(wan::load_model_weights(file, config, count));
    ZT_CHECK(total > 30);
    for (std::uint32_t stop = 1; stop <= total; ++stop) {
      std::uint32_t asked = 0;
      const std::function<bool()> cancel = [&] { return ++asked == stop; };
      if (is_block) ZT_CHECK_ERR(wan::load_block_weights(file, 0, config.block, cancel), Errc::Cancelled);
      else ZT_CHECK_ERR(wan::load_model_weights(file, config, cancel), Errc::Cancelled);
      ZT_CHECK_EQ(asked, stop);  // no work continues after a yes
    }
    if (is_block) ZT_REQUIRE_OK(wan::load_block_weights(file, 0, config.block));
    else ZT_REQUIRE_OK(wan::load_model_weights(file, config));
    file.close();
    const std::function<bool()> immediate = [] { return true; };
    if (is_block) ZT_CHECK_ERR(wan::load_block_weights(file, 0, config.block, immediate), Errc::Cancelled);
    else ZT_CHECK_ERR(wan::load_model_weights(file, config, immediate), Errc::Cancelled);
  }
}

ZT_TEST(wan22_checkpoint, cancellation_between_six_million_element_plain_conversion_chunks) {
  const auto config = small_config(1024);
  auto file = open_set(globals(config));
  std::uint32_t metadata_asks = 0;
  ZT_REQUIRE_OK(wan::validate_model_checkpoint(file.index(), config, [&] { ++metadata_asks; return false; }));
  std::uint32_t asked = 0;
  // Five preceding linears have two tensors each, each with a read and first conversion poll.
  // The next weight has read, first chunk and second chunk polls; cancellation lands on the latter.
  const std::uint32_t second_chunk = metadata_asks + 5 * 4 + 3;
  ZT_CHECK_ERR_MSG(wan::load_model_weights(file, config, [&] { return ++asked == second_chunk; }),
                   Errc::Cancelled, "time_projection.1.weight");
  ZT_CHECK_EQ(asked, second_chunk);
  ZT_REQUIRE_OK(wan::load_model_weights(file, config));
}

ZT_TEST(wan22_checkpoint, cancellation_inside_quanto_row_blocks_and_bf16_widen_chunks) {
  auto config = small_config(384).block;
  config.ffn_dim = 13824;  // 5,308,416 elements: crosses both dequant and widening's 16 MiB boundaries
  auto file = open_set(block(0, config));
  std::uint32_t metadata_asks = 0;
  ZT_REQUIRE_OK(wan::validate_block_checkpoint(file.index(), 0, config, [&] { ++metadata_asks; return false; }));
  // Each of the eight preceding small linears polls twice for its four small float tensors,
  // once before generic dequant and once before widening. FFN up has the same prelude,
  // followed by an internal row-block poll, then first/second widening chunk polls.
  const auto row_boundary = metadata_asks + 8 * 10 + 10;
  const auto widen_boundary = row_boundary + 2;
  for (const auto stop : {row_boundary, widen_boundary}) {
    std::uint32_t asked = 0;
    ZT_CHECK_ERR_MSG(wan::load_block_weights(file, 0, config, [&] { return ++asked == stop; }),
                     Errc::Cancelled, "blocks.0.ffn.0");
    ZT_CHECK_EQ(asked, stop);
  }
  auto weights = wan::load_block_weights(file, 0, config);
  ZT_REQUIRE_OK(weights);
  ZT_CHECK_EQ(weights->ffn_up.weight.size(), 5'308'416u);
  ZT_CHECK_EQ(weights->ffn_down.weight.size(), 5'308'416u);
}

ZT_TEST(wan22_checkpoint, closed_mapping_is_named_and_returned_weights_own_their_storage) {
  const auto config = small_config();
  const auto gt = globals(config);
  auto globals_file = open_set(gt);
  auto weights = wan::load_model_weights(globals_file, config);
  ZT_REQUIRE_OK(weights);
  globals_file.close();
  check_plain(weights->patch.weight, named(gt, "patch_embedding.weight"));
  ZT_CHECK_ERR_MSG(wan::load_model_weights(globals_file, config), Errc::Internal, "patch_embedding.weight");
  const auto bt = block(0, config.block);
  auto block_file = open_set(bt);
  auto bw = wan::load_block_weights(block_file, 0, config.block);
  ZT_REQUIRE_OK(bw);
  block_file.close();
  check_block(*bw, bt, 0, config.block);
  ZT_CHECK_ERR_MSG(wan::load_block_weights(block_file, 0, config.block), Errc::Internal, "blocks.0.self_attn.q.weight._scale");
}

ZT_TEST(wan22_checkpoint, real_high_checkpoint_header_only_all_forty_blocks) {
  const char* override_path = std::getenv("ZETHUS_WAN22_HEADER_CHECKPOINT");
  const std::filesystem::path path = override_path ? override_path :
      "S:/Zethus/ckpts/wan_2_2/wan2.2_image2video_14B_high_quanto_mbf16_int8.safetensors";
  if (!std::filesystem::exists(path)) ZT_SKIP("real Wan high checkpoint is absent; header-only check unavailable");
  std::ifstream input(path, std::ios::binary);
  ZT_REQUIRE(input.good());
  std::vector<std::byte> prefix(8);
  input.read(reinterpret_cast<char*>(prefix.data()), 8);
  ZT_REQUIRE(input.good());
  std::uint64_t length = 0;
  for (std::size_t i = 0; i < 8; ++i) length |= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(prefix[i])) << (8 * i);
  ZT_REQUIRE(length <= SafetensorsLimits{}.max_header_bytes);
  prefix.resize(8 + static_cast<std::size_t>(length));
  input.read(reinterpret_cast<char*>(prefix.data() + 8), static_cast<std::streamsize>(length));
  ZT_REQUIRE(input.good());
  auto index = parse_safetensors_header(prefix, std::filesystem::file_size(path));
  ZT_REQUIRE_OK(index);
  ZT_REQUIRE_OK(wan::validate_model_checkpoint(*index));
  for (std::uint32_t i = 0; i < 40; ++i) ZT_REQUIRE_OK(wan::validate_block_checkpoint(*index, i));
  // Only the prefix is read; no mapping, dequantization, torch or device exists in this case.
}
