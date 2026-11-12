#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../formats/fixtures.hpp"
#include "zethus/core/wan22_weights.hpp"
#include "zethus/models/wan22_checkpoint.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace model = zethus::models::wan22;
namespace core = zethus::wan22;
using fixtures::Tensor;

namespace {

constexpr std::array<const char*, 10> linears{
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
    "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2"};
constexpr std::array<const char*, 7> parameters{
    "self_attn.norm_q.weight", "self_attn.norm_k.weight", "norm3.weight", "norm3.bias",
    "cross_attn.norm_q.weight", "cross_attn.norm_k.weight", "modulation"};

model::BlockConfig config(std::uint32_t dim = 128) { return {dim, 17, dim / 128, 1e-6f}; }
std::string prefix(std::uint32_t index) { return "blocks." + std::to_string(index) + "."; }

std::size_t elements(const Tensor& tensor) {
  std::size_t count = 1;
  for (const auto dim : tensor.shape) count *= static_cast<std::size_t>(dim);
  return count;
}

void store(Tensor& tensor, std::size_t i, float value) {
  if (tensor.dtype == DType::F32) {
    std::memcpy(tensor.data.data() + i * 4, &value, sizeof value);
  } else {
    const auto bits = f32_to_bf16(value);
    std::memcpy(tensor.data.data() + i * 2, &bits, sizeof bits);
  }
}

float value_at(const Tensor& tensor, std::size_t i) {
  if (tensor.dtype == DType::F32) {
    float value;
    std::memcpy(&value, tensor.data.data() + i * 4, sizeof value);
    return value;
  }
  const auto bits = static_cast<std::uint32_t>(tensor.data[i * 2]) |
                    (static_cast<std::uint32_t>(tensor.data[i * 2 + 1]) << 8);
  return std::bit_cast<float>(bits << 16);
}

Tensor floats(std::string name, DType dtype, std::vector<std::uint64_t> shape, int seed, float base = 0) {
  Tensor tensor{std::move(name), dtype, std::move(shape), {}};
  tensor.data.resize(elements(tensor) * dtype_size(dtype));
  for (std::size_t i = 0; i < elements(tensor); ++i)
    store(tensor, i, base + static_cast<float>(static_cast<int>((i * 19 + seed * 13) % 97) - 48) * 0.00037f);
  return tensor;
}

std::vector<Tensor> tensors(std::uint32_t index = 0, model::BlockConfig cfg = config(), int seed = 3) {
  const auto p = prefix(index);
  std::vector<Tensor> result;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    const auto out = i == 8 ? cfg.ffn_dim : cfg.dim;
    const auto in = i == 9 ? cfg.ffn_dim : cfg.dim;
    const auto stem = p + linears[i];
    Tensor data{stem + ".weight._data", DType::I8, {out, in}, {}};
    data.data.resize(static_cast<std::size_t>(out) * in);
    for (std::size_t j = 0; j < data.data.size(); ++j)
      data.data[j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>((j * 13 + seed) % 31) - 15));
    data.data[0] = 128;
    data.data[1] = 127;
    result.push_back(std::move(data));
    auto scales = floats(stem + ".weight._scale", DType::BF16, {out, 1}, seed);
    for (std::uint32_t row = 0; row < out; ++row)
      store(scales, row, (row % 2 ? -1.0f : 1.0f) * 0.0037f * static_cast<float>((row + seed) % 7 + 1));
    result.push_back(std::move(scales));
    result.push_back(floats(stem + ".bias", DType::BF16, {out}, seed + 1));
    auto input = floats(stem + ".input_scale", DType::BF16, {}, seed);
    store(input, 0, 11.5f);
    result.push_back(std::move(input));
    auto output = floats(stem + ".output_scale", DType::BF16, {}, seed);
    store(output, 0, 0.0234375f);
    result.push_back(std::move(output));
    seed += 7;
  }
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    const auto dtype = i == 2 || i == 3 ? DType::F32 : DType::BF16;
    const auto shape = i == 6 ? std::vector<std::uint64_t>{1, 6, cfg.dim} : std::vector<std::uint64_t>{cfg.dim};
    const float base = i == 3 || i == 6 ? 0.0f : 1.0f;
    result.push_back(floats(p + parameters[i], dtype, shape, seed++, base));
  }
  return result;
}

Tensor& named(std::vector<Tensor>& set, const std::string& name) {
  const auto found = std::find_if(set.begin(), set.end(), [&](const Tensor& t) { return t.name == name; });
  ZT_REQUIRE(found != set.end());
  return *found;
}

SafetensorsFile open_file(const std::vector<Tensor>& set) {
  static std::uint32_t serial = 0;
  const auto path = zt::scratch_dir() / ("wan22_mapped_" + std::to_string(++serial) + ".safetensors");
  zt::write_file(path, fixtures::build_file(set));
  auto file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  return std::move(file).value();
}

void check_float_span(std::span<const float> values, const Tensor& tensor) {
  ZT_REQUIRE_EQ(values.size(), elements(tensor));
  for (std::size_t i = 0; i < values.size(); ++i) ZT_CHECK_EQ(values[i], value_at(tensor, i));
}

void check_view(const core::QuantoBlockView& view, const SafetensorsFile& file, std::vector<Tensor>& set,
                std::uint32_t index, model::BlockConfig cfg) {
  for (std::size_t i = 0; i < linears.size(); ++i) {
    const auto& linear = view.linears[i];
    const auto stem = prefix(index) + linears[i];
    const auto* info = file.index().find(stem + ".weight._data");
    ZT_REQUIRE(info != nullptr);
    auto bytes = file.tensor_bytes(*info);
    ZT_REQUIRE_OK(bytes);
    ZT_CHECK_EQ(static_cast<const void*>(linear.data.data()), static_cast<const void*>(bytes->data()));
    ZT_CHECK_EQ(linear.out, i == 8 ? cfg.ffn_dim : cfg.dim);
    ZT_CHECK_EQ(linear.in, i == 9 ? cfg.ffn_dim : cfg.dim);
    ZT_REQUIRE_EQ(linear.data.size(), static_cast<std::size_t>(linear.out) * linear.in);
    const auto& raw = named(set, stem + ".weight._data").data;
    ZT_CHECK_EQ(std::memcmp(linear.data.data(), raw.data(), raw.size()), 0);
    ZT_CHECK_EQ(linear.data[0], -128);
    ZT_CHECK_EQ(linear.data[1], 127);
    check_float_span(linear.scale, named(set, stem + ".weight._scale"));
    check_float_span(linear.bias, named(set, stem + ".bias"));
  }
  for (std::size_t i = 0; i < parameters.size(); ++i)
    check_float_span(view.parameters[i], named(set, prefix(index) + parameters[i]));
}

void check_identity(const core::QuantoBlockView& before, const core::QuantoBlockView& after) {
  for (std::size_t i = 0; i < linears.size(); ++i) {
    ZT_CHECK_EQ(before.linears[i].data.data(), after.linears[i].data.data());
    ZT_CHECK_EQ(before.linears[i].scale.data(), after.linears[i].scale.data());
    ZT_CHECK_EQ(before.linears[i].bias.data(), after.linears[i].bias.data());
    ZT_CHECK_EQ(before.linears[i].out, after.linears[i].out);
    ZT_CHECK_EQ(before.linears[i].in, after.linears[i].in);
  }
  for (std::size_t i = 0; i < parameters.size(); ++i)
    ZT_CHECK_EQ(before.parameters[i].data(), after.parameters[i].data());
}

host::Context mock_context() {
  auto plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  auto context = plugin->create_context();
  ZT_REQUIRE_OK(context);
  return std::move(context).value();
}

std::vector<float> gen(std::size_t count, int seed) {
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i)
    values[i] = static_cast<float>(static_cast<int>((i * 37 + seed * 11) % 101) - 50) * 0.003f;
  return values;
}

void compare(std::span<const float> actual, std::span<const float> expected) {
  ZT_REQUIRE_EQ(actual.size(), expected.size());
  double error = 0, magnitude = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    ZT_REQUIRE(std::isfinite(actual[i]));
    const double delta = static_cast<double>(actual[i]) - expected[i];
    error += delta * delta;
    magnitude += static_cast<double>(expected[i]) * expected[i];
  }
  ZT_CHECK_NEAR(std::sqrt(error / std::max(magnitude, 1e-30)), 0, 1e-4);
}

}

static_assert(!std::is_copy_constructible_v<core::MappedQuantoBlock>);
static_assert(!std::is_copy_assignable_v<core::MappedQuantoBlock>);
static_assert(std::is_nothrow_move_constructible_v<core::MappedQuantoBlock>);
static_assert(std::is_nothrow_move_assignable_v<core::MappedQuantoBlock>);

ZT_TEST(wan22_mapped_weights, aliases_raw_payload_and_decodes_every_binding_in_order) {
  for (const auto dim : {128u, 256u}) {
    const auto cfg = config(dim);
    auto set = tensors(3, cfg);
    auto file = open_file(set);
    auto mapped = core::MappedQuantoBlock::open(file, 3, cfg);
    ZT_REQUIRE_OK(mapped);
    const auto& owner = mapped.value();
    check_view(owner.view(), file, set, 3, cfg);
    check_identity(owner.view(), owner.view());
    std::size_t float_count = 0;
    for (const auto& linear : owner.view().linears) float_count += linear.scale.size() + linear.bias.size();
    for (const auto parameter : owner.view().parameters) float_count += parameter.size();
    ZT_CHECK_EQ(float_count, 30 * cfg.dim + 2 * cfg.ffn_dim);
  }
}

ZT_TEST(wan22_mapped_weights, unaligned_bf16_and_f32_payloads_use_exact_widening) {
  auto set = tensors();
  set.insert(set.begin(), Tensor{"alignment_shift", DType::U8, {1}, {42}});
  auto file = open_file(set);
  for (const auto& tensor : set) {
    if (tensor.dtype == DType::BF16 || tensor.dtype == DType::F32) {
      const auto* info = file.index().find(tensor.name);
      ZT_REQUIRE(info != nullptr);
      ZT_CHECK(!file.index().is_naturally_aligned(*info));
    }
  }
  auto mapped = core::MappedQuantoBlock::open(file, 0, config());
  ZT_REQUIRE_OK(mapped);
  check_view(mapped->view(), file, set, 0, config());
  const auto& f32 = named(set, "blocks.0.norm3.weight");
  ZT_CHECK(value_at(f32, 0) != bf16_to_f32(f32_to_bf16(value_at(f32, 0))));
}

ZT_TEST(wan22_mapped_weights, move_construction_assignment_and_source_destruction_preserve_identity) {
  auto set = tensors();
  auto file = open_file(set);
  auto opened = core::MappedQuantoBlock::open(file, 0, config());
  ZT_REQUIRE_OK(opened);
  auto source = std::make_unique<core::MappedQuantoBlock>(std::move(opened).value());
  const auto before = source->view();
  auto moved = std::move(*source);
  source.reset();
  check_identity(before, moved.view());
  auto second = core::MappedQuantoBlock::open(file, 0, config());
  ZT_REQUIRE_OK(second);
  auto destination = std::move(second).value();
  destination = std::move(moved);
  check_identity(before, destination.view());
  check_view(before, file, set, 0, config());
  check_view(destination.view(), file, set, 0, config());
}

ZT_TEST(wan22_mapped_weights, only_requested_block_no_global_or_all_block_inventory) {
  auto set = tensors(39);
  set.push_back(Tensor{"blocks.0.self_attn.q.weight", DType::U8, {1}, {42}});
  set.push_back(Tensor{"patch_embedding.weight", DType::U8, {1}, {42}});
  auto file = open_file(set);
  auto mapped = core::MappedQuantoBlock::open(file, 39, config());
  ZT_REQUIRE_OK(mapped);
  check_view(mapped->view(), file, set, 39, config());
  ZT_CHECK_ERR(core::MappedQuantoBlock::open(file, 38, config()), Errc::NotFound);
}

ZT_TEST(wan22_mapped_weights, rejects_every_missing_required_tensor_before_payload) {
  const auto original = tensors();
  for (std::size_t i = 0; i < original.size(); ++i) {
    auto set = original;
    const auto name = set[i].name;
    set.erase(set.begin() + static_cast<std::ptrdiff_t>(i));
    auto file = open_file(set);
    file.close();
    ZT_CHECK_ERR_MSG(core::MappedQuantoBlock::open(file, 0, config()), Errc::NotFound, name);
  }
}

ZT_TEST(wan22_mapped_weights, rejects_every_wrong_dtype_before_payload) {
  const auto original = tensors();
  for (std::size_t i = 0; i < original.size(); ++i) {
    auto set = original;
    auto& tensor = set[i];
    tensor.dtype = tensor.dtype == DType::BF16 ? DType::F32 : tensor.dtype == DType::F32 ? DType::BF16 : DType::U8;
    tensor.data.resize(elements(tensor) * dtype_size(tensor.dtype));
    auto file = open_file(set);
    file.close();
    ZT_CHECK_ERR_MSG(core::MappedQuantoBlock::open(file, 0, config()), Errc::Unsupported, tensor.name);
  }
}

ZT_TEST(wan22_mapped_weights, rejects_every_wrong_shape_before_payload) {
  const auto original = tensors();
  for (std::size_t i = 0; i < original.size(); ++i) {
    auto set = original;
    set[i].shape.insert(set[i].shape.begin(), 1);
    auto file = open_file(set);
    file.close();
    ZT_CHECK_ERR_MSG(core::MappedQuantoBlock::open(file, 0, config()), Errc::InvalidArgument, set[i].name);
  }
}

ZT_TEST(wan22_mapped_weights, final_metadata_preflight_wins_over_poisoned_first_payload) {
  auto set = tensors();
  store(named(set, "blocks.0.self_attn.q.weight._scale"), 0, std::numeric_limits<float>::quiet_NaN());
  named(set, "blocks.0.modulation").name += ".weight";
  auto file = open_file(set);
  ZT_CHECK_ERR_MSG(core::MappedQuantoBlock::open(file, 0, config()), Errc::NotFound, "blocks.0.modulation");
}

ZT_TEST(wan22_mapped_weights, rejects_nonfinite_in_every_small_float_payload_and_recovers) {
  const auto original = tensors();
  for (std::size_t i = 0; i < original.size(); ++i) {
    if (original[i].dtype == DType::I8) continue;
    for (const auto value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity()}) {
      auto set = original;
      store(set[i], elements(set[i]) - 1, value);
      auto file = open_file(set);
      ZT_CHECK_ERR_MSG(core::MappedQuantoBlock::open(file, 0, config()), Errc::Corrupt, set[i].name);
    }
  }
  auto file = open_file(original);
  ZT_REQUIRE_OK(core::MappedQuantoBlock::open(file, 0, config()));
}

ZT_TEST(wan22_mapped_weights, enforces_signed_bf16_row_scale_product_bound) {
  const float limit = 0x1.fep127f / 128.0f;
  for (const auto sign : {-1.0f, 1.0f}) {
    auto set = tensors();
    auto& scale = named(set, "blocks.0.ffn.2.weight._scale");
    store(scale, elements(scale) - 1, sign * limit);
    auto file = open_file(set);
    auto mapped = core::MappedQuantoBlock::open(file, 0, config());
    ZT_REQUIRE_OK(mapped);
    ZT_CHECK_EQ(mapped->view().linears[9].scale.back(), sign * limit);
    store(scale, elements(scale) - 1, sign * std::bit_cast<float>(std::bit_cast<std::uint32_t>(limit) + 0x10000u));
    auto bad_file = open_file(set);
    ZT_CHECK_ERR_MSG(core::MappedQuantoBlock::open(bad_file, 0, config()), Errc::Corrupt, scale.name);
  }
}

ZT_TEST(wan22_mapped_weights, invalid_configuration_and_index_precede_payload_access) {
  auto file = open_file(tensors());
  file.close();
  for (int bad = 0; bad < 8; ++bad) {
    auto cfg = config();
    switch (bad) {
      case 0: cfg.dim = 0; break;
      case 1: cfg.dim = 5248; cfg.num_heads = 41; break;
      case 2: cfg.ffn_dim = 0; break;
      case 3: cfg.ffn_dim = 13825; break;
      case 4: cfg.num_heads = 0; break;
      case 5: cfg.num_heads = 2; break;
      case 6: cfg.eps = 0; break;
      case 7: cfg.eps = std::numeric_limits<float>::quiet_NaN(); break;
    }
    ZT_CHECK_ERR(core::MappedQuantoBlock::open(file, 0, cfg), Errc::InvalidArgument);
  }
  ZT_CHECK_ERR(core::MappedQuantoBlock::open(file, 40, config()), Errc::InvalidArgument);
  ZT_CHECK_ERR(core::MappedQuantoBlock::open(file, std::numeric_limits<std::uint32_t>::max(), config()), Errc::InvalidArgument);
}

ZT_TEST(wan22_mapped_weights, cancellation_before_first_read_and_at_every_tensor_preserves_prior_view) {
  auto set = tensors();
  auto file = open_file(set);
  int preflight_polls = 0;
  ZT_REQUIRE_OK(model::validate_block_checkpoint(file.index(), 0, config(), [&] { ++preflight_polls; return false; }));
  int polls = 0;
  auto original = core::MappedQuantoBlock::open(file, 0, config(), [&] { ++polls; return false; });
  ZT_REQUIRE_OK(original);
  ZT_REQUIRE(polls >= preflight_polls + static_cast<int>(set.size()) + 1);
  const auto before = original->view();
  for (int stop = 1; stop <= polls; ++stop) {
    int count = 0;
    auto cancelled = core::MappedQuantoBlock::open(file, 0, config(), [&] { return ++count == stop; });
    ZT_CHECK_ERR(cancelled, Errc::Cancelled);
    ZT_CHECK_EQ(count, stop);
    check_identity(before, original->view());
  }
  check_view(original->view(), file, set, 0, config());
  ZT_REQUIRE_OK(core::MappedQuantoBlock::open(file, 0, config()));
  file.close();
  int count = 0;
  ZT_CHECK_ERR(core::MappedQuantoBlock::open(file, 0, config(), [&] { return ++count == preflight_polls + 1; }), Errc::Cancelled);
  ZT_CHECK_EQ(count, preflight_polls + 1);
  ZT_CHECK_ERR(core::MappedQuantoBlock::open(file, 0, config(), [] { return true; }), Errc::Cancelled);
}

ZT_TEST(wan22_mapped_weights, callback_not_retained_and_external_mapping_controls_raw_lifetime) {
  auto set = tensors();
  auto file = open_file(set);
  auto mapping = file.mapping();
  ZT_REQUIRE(mapping != nullptr);
  auto token = std::make_shared<int>(0);
  std::weak_ptr<int> weak = token;
  auto mapped = core::MappedQuantoBlock::open(file, 0, config(), [token] { ++*token; return false; });
  ZT_REQUIRE_OK(mapped);
  ZT_REQUIRE(*token > 0);
  token.reset();
  ZT_CHECK(weak.expired());
  ZT_CHECK_EQ(mapping.use_count(), 2);
  const auto before = mapped->view();
  file.close();
  ZT_CHECK_EQ(mapping.use_count(), 1);
  check_identity(before, mapped->view());
  for (std::size_t i = 0; i < linears.size(); ++i) {
    const auto& raw = named(set, prefix(0) + linears[i] + ".weight._data").data;
    ZT_CHECK_EQ(std::memcmp(mapped->view().linears[i].data.data(), raw.data(), raw.size()), 0);
  }
  ZT_CHECK_ERR_MSG(core::MappedQuantoBlock::open(file, 0, config()), Errc::Internal, "closed");
  ZT_CHECK_ERR_MSG(core::MappedQuantoBlock::open(file, 0, config()), Errc::Internal, "blocks.0.self_attn.q.weight._data");
}

ZT_TEST(wan22_mapped_weights, mock_quantized_execution_matches_host_loaded_fresh_dense_and_cpu_golden) {
  const auto cfg = config();
  const core::BlockGeometry grid{2, 1, 2, 3};
  const auto x = gen(4 * cfg.dim, 29), time = gen(6 * cfg.dim, 28), context = gen(3 * cfg.dim, 30);
  auto set = tensors();
  auto file = open_file(set);
  auto opened = core::MappedQuantoBlock::open(file, 0, cfg);
  ZT_REQUIRE_OK(opened);
  auto mapped = std::move(opened).value();
  auto dense = model::load_block_weights(file, 0, cfg);
  ZT_REQUIRE_OK(dense);
  auto ctx = mock_context();
  for (const auto type : {DType::F32, DType::BF16}) {
    core::BlockOptions options;
    options.activation = type;
    options.score_budget_elements = 4;
    auto block = core::Wan22Block::create_quantized(ctx, mapped.view(), cfg, grid, options);
    ZT_REQUIRE_OK(block);
    auto actual = block->forward(x, time, context);
    ZT_REQUIRE_OK(actual);
    auto fresh = core::Wan22Block::create(ctx, *dense, cfg, grid, options);
    ZT_REQUIRE_OK(fresh);
    auto golden = fresh->forward(x, time, context);
    ZT_REQUIRE_OK(golden);
    ZT_CHECK(actual.value() == golden.value());
    if (type == DType::F32) {
      std::vector<float> oracle(x.size());
      ZT_REQUIRE_OK(model::block_forward(*dense, cfg, x.data(), time.data(), context.data(), 3, 2, 1, 2, oracle.data()));
      compare(actual.value(), oracle);
    }
  }
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
}

ZT_TEST(wan22_mapped_weights, scalar_metadata_is_validated_but_never_changes_quantized_math) {
  const auto cfg = config();
  auto original = tensors();
  auto changed = original;
  for (auto& tensor : changed) {
    if (tensor.name.ends_with(".input_scale")) store(tensor, 0, 0x1.fep127f);
    if (tensor.name.ends_with(".output_scale")) store(tensor, 0, -123.0f);
  }
  auto first_file = open_file(original), second_file = open_file(changed);
  auto first = core::MappedQuantoBlock::open(first_file, 0, cfg);
  auto second = core::MappedQuantoBlock::open(second_file, 0, cfg);
  ZT_REQUIRE_OK(first);
  ZT_REQUIRE_OK(second);
  auto ctx = mock_context();
  auto a = core::Wan22Block::create_quantized(ctx, first->view(), cfg);
  auto b = core::Wan22Block::create_quantized(ctx, second->view(), cfg);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  const auto x = gen(cfg.dim, 29), time = gen(6 * cfg.dim, 28), context = gen(cfg.dim, 30);
  auto actual = a->forward(x, time, context), expected = b->forward(x, time, context);
  ZT_REQUIRE_OK(actual);
  ZT_REQUIRE_OK(expected);
  ZT_CHECK(actual.value() == expected.value());
}

ZT_TEST(wan22_mapped_weights, mapped_views_refill_standby_without_new_block_allocations) {
  const auto cfg = config();
  auto first_file = open_file(tensors(0)), second_file = open_file(tensors(39, cfg, 11));
  auto first = core::MappedQuantoBlock::open(first_file, 0, cfg);
  auto second = core::MappedQuantoBlock::open(second_file, 39, cfg);
  ZT_REQUIRE_OK(first);
  ZT_REQUIRE_OK(second);
  auto dense = model::load_block_weights(second_file, 39, cfg);
  ZT_REQUIRE_OK(dense);
  auto ctx = mock_context();
  auto block = core::Wan22Block::create_quantized(ctx, first->view(), cfg);
  ZT_REQUIRE_OK(block);
  const auto allocations = ctx.allocation_stats().allocations;
  ZT_REQUIRE_OK(block->prefetch_quantized(second->view()));
  ZT_REQUIRE_OK(block->activate_prefetched());
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
  const auto x = gen(cfg.dim, 29), time = gen(6 * cfg.dim, 28), context = gen(cfg.dim, 30);
  auto actual = block->forward(x, time, context);
  ZT_REQUIRE_OK(actual);
  auto fresh = core::Wan22Block::create(ctx, *dense, cfg);
  ZT_REQUIRE_OK(fresh);
  auto expected = fresh->forward(x, time, context);
  ZT_REQUIRE_OK(expected);
  ZT_CHECK(actual.value() == expected.value());
}
